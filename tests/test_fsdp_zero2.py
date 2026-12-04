"""CPU multi-rank tests for FSDP2 (fully_shard) ZeRO-2 training."""

from __future__ import annotations

import json
import os
import shutil
import socket
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FSDPModule

from data import TokenDatasetConfig
from model_config import LMConfig
from model_io import load_model
from train import (
    TrainConfig,
    checked_train_config,
    train,
    training_checkpoint_name,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_tiny_dataset(root: Path, num_sequences: int = 32, seq_len: int = 8) -> None:
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        rng.integers(0, 32, size=(num_sequences, seq_len), dtype=np.uint16).tofile(
            split_dir / "tokens.bin"
        )
        (split_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "dtype": "uint16",
                    "num_sequences": num_sequences,
                    "seq_len": seq_len,
                }
            )
        )


def _tiny_config(root: Path, **overrides: object) -> TrainConfig:
    base = TrainConfig(
        model_config=LMConfig("tiny", 32, 8, 16, 32, 2, 2, 2, head_dim=8),
        train_dataset=TokenDatasetConfig("train", "test", 8, path=str(root / "train")),
        val_dataset=TokenDatasetConfig("val", "test", 8, path=str(root / "val")),
        num_train_sequences=32,
        batch_size=8,
        num_micro_batches=2,
        precision="fp32",
        num_evals=2,
        data_seed=None,
        lr_schedule="wsd0.0",
        warmup_steps=1,
        metrics_backend="none",
        module_rms_every=None,
        torch_compile_mode=None,
        model_dir=str(root / "models"),
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def _set_dist_env(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"


def _worker_zero2_train_phase1(
    rank: int,
    world_size: int,
    port: int,
    root_str: str,
) -> None:
    _set_dist_env(rank, world_size, port)
    root = Path(root_str)
    torch.set_num_threads(1)

    with (
        patch("torch.cuda.device_count", return_value=0),
        patch("torch.cuda.is_available", return_value=False),
    ):
        cfg_phase1 = _tiny_config(
            root,
            run_name="fsdp-zero2-test",
            stop_at_step=2,
            latest_checkpoint_frequency=2,
            keep_checkpoint_steps=(2,),
            save_model=True,
        )
        model = train(cfg_phase1)
        assert isinstance(model, FSDPModule)
        # Verify ZeRO-2: reshard_after_forward is False on sharded modules.
        state = model._get_fsdp_state()
        assert state._fsdp_param_group is not None
        assert state._fsdp_param_group.post_forward_mesh_info is None
        assert not dist.is_initialized()


def _worker_zero2_resume_phase2(
    rank: int,
    world_size: int,
    port: int,
    root_str: str,
) -> None:
    _set_dist_env(rank, world_size, port)
    root = Path(root_str)
    torch.set_num_threads(1)

    with (
        patch("torch.cuda.device_count", return_value=0),
        patch("torch.cuda.is_available", return_value=False),
    ):
        cfg_phase2 = _tiny_config(
            root,
            run_name="fsdp-zero2-test",
            latest_checkpoint_frequency=2,
            keep_checkpoint_steps=(2,),
            save_model=True,
        )
        resumed_model = train(cfg_phase2)
        assert isinstance(resumed_model, FSDPModule)
        assert not dist.is_initialized()


def _worker_invalid_fsdp_none(
    rank: int,
    world_size: int,
    port: int,
    root_str: str,
) -> None:
    _set_dist_env(rank, world_size, port)
    root = Path(root_str)
    with (
        patch("torch.cuda.device_count", return_value=0),
        patch("torch.cuda.is_available", return_value=False),
    ):
        cfg = _tiny_config(root, fsdp="none")
        with pytest.raises(ValueError, match="Multi-rank training requires"):
            train(cfg)


def _worker_invalid_batch_divisibility(
    rank: int,
    world_size: int,
    port: int,
    root_str: str,
) -> None:
    _set_dist_env(rank, world_size, port)
    root = Path(root_str)
    with (
        patch("torch.cuda.device_count", return_value=0),
        patch("torch.cuda.is_available", return_value=False),
    ):
        # batch_size=6 is divisible by num_micro_batches=2, but not by 2 * world_size (4).
        cfg = _tiny_config(root, batch_size=6, num_micro_batches=2)
        with pytest.raises(ValueError, match="num_micro_batches \\* world_size"):
            train(cfg)


def test_fsdp_config_defaults_and_validation() -> None:
    cfg = TrainConfig()
    assert cfg.fsdp == "zero2"
    checked_train_config(replace(cfg, fsdp="none"))
    checked_train_config(replace(cfg, fsdp="zero2"))
    checked_train_config(replace(cfg, fsdp="zero3"))
    assert training_checkpoint_name(cfg) == training_checkpoint_name(
        replace(cfg, fsdp="none")
    )
    assert training_checkpoint_name(cfg) == training_checkpoint_name(
        replace(cfg, fsdp="zero3")
    )
    with pytest.raises(ValueError, match="fsdp must be"):
        checked_train_config(replace(cfg, fsdp="ddp"))  # type: ignore[arg-type]


def test_fsdp_zero2_multirank_train_checkpoint_resume_and_save() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _write_tiny_dataset(root)
        mp.spawn(  # type: ignore[attr-defined]
            _worker_zero2_train_phase1,
            args=(2, _free_port(), str(root)),
            nprocs=2,
            join=True,
        )
        cfg_phase1 = _tiny_config(
            root,
            run_name="fsdp-zero2-test",
            stop_at_step=2,
            latest_checkpoint_frequency=2,
            keep_checkpoint_steps=(2,),
            save_model=True,
        )
        cfg_phase2 = _tiny_config(
            root,
            run_name="fsdp-zero2-test",
            latest_checkpoint_frequency=2,
            keep_checkpoint_steps=(2,),
            save_model=True,
        )
        phase1_dir = root / "models" / training_checkpoint_name(cfg_phase1)
        phase2_dir = root / "models" / training_checkpoint_name(cfg_phase2)
        phase2_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(phase1_dir / "latest.pt", phase2_dir / "latest.pt")
        mp.spawn(  # type: ignore[attr-defined]
            _worker_zero2_resume_phase2,
            args=(2, _free_port(), str(root)),
            nprocs=2,
            join=True,
        )
        assert (phase1_dir / "step_2.pt").is_file()
        assert (phase1_dir / "latest.pt").is_file()
        assert (phase1_dir / "model.pt").is_file()
        assert (phase2_dir / "model.pt").is_file()

        loaded = load_model(phase2_dir, device="cpu", precision="fp32")
        assert loaded.config.name == "tiny"
        logits = loaded(torch.zeros((1, 8), dtype=torch.long))
        assert logits.shape == (1, 8, 32)


def test_fsdp_none_rejected_on_multirank() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _write_tiny_dataset(root)
        mp.spawn(  # type: ignore[attr-defined]
            _worker_invalid_fsdp_none,
            args=(2, _free_port(), str(root)),
            nprocs=2,
            join=True,
        )


def test_fsdp_batch_divisibility_rejected_on_multirank() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _write_tiny_dataset(root)
        mp.spawn(  # type: ignore[attr-defined]
            _worker_invalid_batch_divisibility,
            args=(2, _free_port(), str(root)),
            nprocs=2,
            join=True,
        )
