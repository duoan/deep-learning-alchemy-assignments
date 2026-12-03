from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import checkpointing
from checkpointing import (
    CHECKPOINT_VERSION,
    AsyncCheckpointManager,
    TrainingCheckpoint,
    TrainingCheckpointer,
    _to_cpu_snapshot,
)


def test_to_cpu_snapshot_isolates_from_in_place_mutations():
    cpu_tensor = torch.tensor([1.0, 2.0, 3.0])
    cuda_tensor = (
        torch.tensor([4.0, 5.0], device="cuda:0") if torch.cuda.is_available() else None
    )
    payload: dict[str, object] = {"cpu": cpu_tensor, "nested": [cpu_tensor]}
    if cuda_tensor is not None:
        payload["cuda"] = cuda_tensor

    snapshot = _to_cpu_snapshot(payload)
    cpu_tensor.zero_()
    if cuda_tensor is not None:
        cuda_tensor.zero_()

    assert isinstance(snapshot, dict)
    cpu_snap = snapshot["cpu"]
    nested_snap = snapshot["nested"]
    assert isinstance(cpu_snap, torch.Tensor)
    assert isinstance(nested_snap, list)
    assert isinstance(nested_snap[0], torch.Tensor)
    assert torch.equal(cpu_snap, torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(nested_snap[0], torch.tensor([1.0, 2.0, 3.0]))
    if cuda_tensor is not None:
        cuda_snap = snapshot["cuda"]
        assert isinstance(cuda_snap, torch.Tensor)
        assert cuda_snap.device.type == "cpu"
        assert torch.equal(cuda_snap, torch.tensor([4.0, 5.0]))


def test_async_checkpoint_manager_cpu_round_trip_and_isolation(tmp_path: Path):
    tensor = torch.arange(8, dtype=torch.float32)
    payload: TrainingCheckpoint = {
        "version": CHECKPOINT_VERSION,
        "completed_steps": 5,
        "model_state": {"weight": tensor},
        "optimizer_state": {"state": {}, "param_groups": []},
    }
    manager = AsyncCheckpointManager(tmp_path)
    try:
        assert manager.save_latest_async(payload, force=True)
        tensor.zero_()
        manager.wait()
        loaded = manager.load_latest()
        assert loaded is not None
        assert loaded["completed_steps"] == 5
        loaded_weight = loaded["model_state"]["weight"]
        assert isinstance(loaded_weight, torch.Tensor)
        assert torch.equal(loaded_weight, torch.arange(8, dtype=torch.float32))
    finally:
        manager.close()
        assert manager._pinned_buffers == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_async_checkpoint_manager_cuda_pinned_reuse_and_war_safety(tmp_path: Path):
    weight = torch.arange(1024, dtype=torch.float32, device="cuda:0")
    payload: TrainingCheckpoint = {
        "version": CHECKPOINT_VERSION,
        "completed_steps": 1,
        "model_state": {"weight": weight},
        "optimizer_state": {"state": {}, "param_groups": []},
    }
    manager = AsyncCheckpointManager(tmp_path)
    try:
        assert manager.save_latest_async(payload, force=True)
        assert weight.device in manager._copy_streams
        assert manager._copy_streams[weight.device] != torch.cuda.current_stream(
            weight.device
        )
        assert len(manager._pending_copy_events) == 1
        # GPU-side WAR barrier before mutating the GPU tensor on the default stream.
        manager.wait_for_pending_copy()
        assert manager._pending_copy_events == []
        weight.fill_(-1.0)
        manager.wait()

        first_buf = manager._pinned_buffers[("model_state", "weight")]
        assert first_buf.is_pinned()
        loaded = manager.load_latest()
        assert loaded is not None
        loaded_weight = loaded["model_state"]["weight"]
        assert isinstance(loaded_weight, torch.Tensor)
        assert torch.equal(loaded_weight, torch.arange(1024, dtype=torch.float32))

        # Second save should reuse the exact same pinned buffer storage.
        payload["completed_steps"] = 2
        assert manager.save_latest_async(payload, force=True)
        manager.wait_for_pending_copy()
        manager.wait()
        second_buf = manager._pinned_buffers[("model_state", "weight")]
        assert second_buf.data_ptr() == first_buf.data_ptr()
        loaded = manager.load_latest()
        assert loaded is not None
        assert loaded["completed_steps"] == 2
        loaded_weight_2 = loaded["model_state"]["weight"]
        assert isinstance(loaded_weight_2, torch.Tensor)
        assert torch.equal(
            loaded_weight_2,
            torch.full((1024,), -1.0, dtype=torch.float32),
        )
    finally:
        manager.close()
        assert manager._pinned_buffers == {}
        assert manager._copy_streams == {}
        assert manager._pending_copy_events == []


def test_checkpointer_deduplicates_simultaneous_latest_and_step_save(tmp_path: Path):
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checkpointer = TrainingCheckpointer(
        run_dir=tmp_path,
        run_name="test-run",
        latest_checkpoint_frequency=10,
        keep_checkpoint_steps=(10,),
    )
    try:
        with patch(
            "checkpointing._atomic_torch_save",
            wraps=checkpointing._atomic_torch_save,
        ) as save_spy:
            saved = checkpointer.maybe_save_training_checkpoint(
                completed_steps=10,
                total_steps=20,
                model=model,
                optimizer=optimizer,
            )
            assert saved
            checkpointer.manager.wait()
            assert save_spy.call_count == 1

        latest_ckpt = torch.load(
            tmp_path / "latest.pt", map_location="cpu", weights_only=False
        )
        step_ckpt = torch.load(
            tmp_path / "step_10.pt", map_location="cpu", weights_only=False
        )
        assert latest_ckpt["completed_steps"] == 10
        assert step_ckpt["completed_steps"] == 10
        assert torch.equal(
            latest_ckpt["model_state"]["weight"],
            step_ckpt["model_state"]["weight"],
        )
    finally:
        checkpointer.close()


def test_wait_for_pending_copy_is_noop_when_idle(tmp_path: Path):
    checkpointer = TrainingCheckpointer(
        run_dir=tmp_path,
        run_name="idle-run",
        latest_checkpoint_frequency=10,
    )
    try:
        checkpointer.wait_for_pending_copy()
        assert checkpointer.manager._pending_copy_events == []
    finally:
        checkpointer.close()
