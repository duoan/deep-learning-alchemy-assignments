from __future__ import annotations

import json
import os
import random
import shutil
import signal
import time
import uuid
from collections.abc import Generator, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import FSDPModule
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lr_schedules import set_scheduler_to_completed_steps
from model_io import (
    TRAINING_CHECKPOINT_VERSION,
    Device,
    PathLike,
    load_model,
    save_model,
)

if TYPE_CHECKING:
    from model_io import LanguageModel

CHECKPOINT_VERSION = TRAINING_CHECKPOINT_VERSION
EMAState = dict[str, list[Tensor]]
_MetricsRun = Mapping[str, str | None]
_NumPyRNGState = dict[str, object] | tuple[str, NDArray[np.uint32], int, int, float]


class RNGState(TypedDict, total=False):
    python: tuple[int, tuple[int, ...], float | None]
    numpy: _NumPyRNGState
    torch: Tensor
    cuda: list[Tensor]


class _MetricsState(TypedDict, total=False):
    metrics_run: _MetricsRun | None
    metadata: Mapping[str, object]
    wandb_run_id: str | None


class _RunState(_MetricsState, total=False):
    run_name: str
    config: Mapping[str, object]
    wandb_project: str | None
    wandb_entity: str | None


class _CheckpointExtraState(TypedDict, total=False):
    ema_state: EMAState


class _OptionalCheckpointState(_MetricsState, _CheckpointExtraState, total=False):
    rng_state: RNGState


class TrainingCheckpoint(_OptionalCheckpointState):
    version: int
    completed_steps: int
    model_state: dict[str, object]
    optimizer_state: dict[str, object]


def is_fsdp_module(model: nn.Module) -> bool:
    return isinstance(model, FSDPModule)


def get_training_state_dicts(
    model: nn.Module, optimizer: Optimizer
) -> tuple[dict[str, object], dict[str, object]]:
    if is_fsdp_module(model):
        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        model_state = cast(
            "dict[str, object]",
            get_model_state_dict(model, options=options),
        )
        optimizer_state = cast(
            "dict[str, object]",
            get_optimizer_state_dict(model, optimizer, options=options),
        )
        return model_state, optimizer_state
    return model.state_dict(), optimizer.state_dict()


def set_training_state_dicts(
    model: nn.Module,
    optimizer: Optimizer,
    model_state: dict[str, object],
    optimizer_state: dict[str, object],
) -> None:
    if is_fsdp_module(model):
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
        set_model_state_dict(
            model,
            cast("dict[str, Any]", model_state),
            options=options,
        )
        set_optimizer_state_dict(
            model,
            optimizer,
            optim_state_dict=cast("Any", optimizer_state),
            options=options,
        )
        return
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)


def _to_cpu_snapshot(obj: object) -> object:
    if torch.is_tensor(obj):
        detached = obj.detach()
        return detached.cpu() if detached.is_cuda else detached.clone()
    if isinstance(obj, dict):
        return {key: _to_cpu_snapshot(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_snapshot(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_snapshot(value) for value in obj)
    return obj


def _snapshot_to_pinned_cpu(
    obj: object,
    pinned_buffers: dict[tuple[object, ...], Tensor],
    copy_streams: dict[torch.device, torch.cuda.Stream],
    path: tuple[object, ...] = (),
    synced_devices: set[torch.device] | None = None,
) -> tuple[object, list[tuple[torch.device, torch.cuda.Event]]]:
    devices = set() if synced_devices is None else synced_devices
    if torch.is_tensor(obj):
        detached = obj.detach()
        if detached.is_cuda:
            device = detached.device
            copy_stream = copy_streams.get(device)
            if copy_stream is None:
                copy_stream = torch.cuda.Stream(device=device)
                copy_streams[device] = copy_stream
            if device not in devices:
                copy_stream.wait_stream(torch.cuda.current_stream(device))
                devices.add(device)
            buf = pinned_buffers.get(path)
            if (
                buf is None
                or buf.shape != detached.shape
                or buf.dtype != detached.dtype
            ):
                buf = torch.empty(
                    detached.shape,
                    dtype=detached.dtype,
                    device="cpu",
                    pin_memory=True,
                )
                pinned_buffers[path] = buf
            with torch.cuda.stream(copy_stream):
                buf.copy_(detached, non_blocking=True)
                detached.record_stream(copy_stream)
            snapshot_obj: object = buf
        else:
            snapshot_obj = detached.clone()
    elif isinstance(obj, dict):
        snapshot_obj = {
            key: _snapshot_to_pinned_cpu(
                value, pinned_buffers, copy_streams, (*path, key), devices
            )[0]
            for key, value in obj.items()
        }
    elif isinstance(obj, list):
        snapshot_obj = [
            _snapshot_to_pinned_cpu(
                value, pinned_buffers, copy_streams, (*path, idx), devices
            )[0]
            for idx, value in enumerate(obj)
        ]
    elif isinstance(obj, tuple):
        snapshot_obj = tuple(
            _snapshot_to_pinned_cpu(
                value, pinned_buffers, copy_streams, (*path, idx), devices
            )[0]
            for idx, value in enumerate(obj)
        )
    else:
        snapshot_obj = obj

    if synced_devices is not None:
        return snapshot_obj, []

    events: list[tuple[torch.device, torch.cuda.Event]] = []
    for device in devices:
        event = torch.cuda.Event()
        event.record(copy_streams[device])
        events.append((device, event))
    return snapshot_obj, events


def capture_rng_state() -> RNGState:
    state: RNGState = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: RNGState | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = state["cuda"]
        for device_idx, device_state in enumerate(
            cuda_states[: torch.cuda.device_count()]
        ):
            torch.cuda.set_rng_state(device_state, device=device_idx)


def _atomic_torch_save(
    payload: TrainingCheckpoint,
    targets: Sequence[tuple[Path, Path]],
    events: Sequence[torch.cuda.Event] = (),
) -> None:
    for event in events:
        event.synchronize()
    if not targets:
        return
    first_tmp, _ = targets[0]
    torch.save(payload, first_tmp)
    for extra_tmp, _ in targets[1:]:
        try:
            os.link(first_tmp, extra_tmp)
        except OSError:
            shutil.copy2(first_tmp, extra_tmp)
    for tmp_path, final_path in targets:
        os.replace(tmp_path, final_path)


def _atomic_json_write(payload: _RunState, tmp_path: Path, final_path: Path) -> None:
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, final_path)


class AsyncCheckpointManager:
    def __init__(self, run_dir: PathLike, enabled: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.enabled = enabled
        self.latest_path = self.run_dir / "latest.pt"
        self.run_state_path = self.run_dir / "run_state.json"
        self._executor = ThreadPoolExecutor(max_workers=1) if enabled else None
        self._pending_future: Future[None] | None = None
        self._pinned_buffers: dict[tuple[object, ...], Tensor] = {}
        self._copy_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._pending_copy_events: list[tuple[torch.device, torch.cuda.Event]] = []

    def close(self) -> None:
        self.wait()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._pinned_buffers.clear()
        self._pending_copy_events.clear()
        self._copy_streams.clear()

    def wait_for_pending_copy(self) -> None:
        if not self._pending_copy_events:
            return
        for device, event in self._pending_copy_events:
            torch.cuda.current_stream(device).wait_event(event)
        self._pending_copy_events = []

    def wait(self) -> None:
        if self._pending_future is not None:
            self._pending_future.result()
            self._pending_future = None

    def has_pending_write(self) -> bool:
        if self._pending_future is None:
            return False
        if self._pending_future.done():
            self.wait()
            return False
        return True

    def cleanup_stale_temp_files(self) -> None:
        if not self.run_dir.exists():
            return
        for path in self.run_dir.glob("*.tmp.*.pt"):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def load_latest(
        self, max_attempts: int = 5, sleep_seconds: float = 2.0
    ) -> TrainingCheckpoint | None:
        if not self.enabled or not self.latest_path.exists():
            return None
        print(f"Loading latest training checkpoint from {self.latest_path}")
        for attempt in range(1, max_attempts + 1):
            try:
                return cast(
                    TrainingCheckpoint,
                    torch.load(
                        self.latest_path, map_location="cpu", weights_only=False
                    ),
                )
            except (OSError, RuntimeError) as exc:
                if attempt == max_attempts:
                    raise
                print(
                    f"Checkpoint load failed on attempt {attempt}/{max_attempts}: "
                    f"{exc}. Retrying in {sleep_seconds}s."
                )
                time.sleep(sleep_seconds)
        return None

    def load_run_state(self) -> _RunState:
        if not self.run_state_path.exists():
            return {}
        with open(self.run_state_path) as f:
            return cast(_RunState, json.load(f))

    def write_run_state(self, state: _RunState) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.run_dir / f"run_state.tmp.{os.getpid()}.{uuid.uuid4().hex}.json"
        _atomic_json_write(state, tmp_path, self.run_state_path)

    def save_targets_async(
        self,
        payload: TrainingCheckpoint,
        final_paths: Sequence[PathLike],
        force: bool = False,
    ) -> bool:
        if not self.enabled or not final_paths:
            return False
        resolved_paths = [Path(path) for path in final_paths]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.has_pending_write():
            completed_steps = payload.get("completed_steps", "unknown")
            if not force:
                print(
                    f"Skipping async checkpoint for step {completed_steps} "
                    "because the previous checkpoint write is still pending."
                )
                return False
            self.wait()
        snapshot_obj, events = _snapshot_to_pinned_cpu(
            payload, self._pinned_buffers, self._copy_streams
        )
        snapshot = cast(TrainingCheckpoint, snapshot_obj)
        self._pending_copy_events = events
        targets = [
            (
                final_path.with_name(
                    f"{final_path.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
                    f"{final_path.suffix}"
                ),
                final_path,
            )
            for final_path in resolved_paths
        ]
        target_desc = ", ".join(str(path) for path in resolved_paths)
        print(
            f"Saving async checkpoint for step {snapshot['completed_steps']} "
            f"to {target_desc}"
        )
        assert self._executor is not None
        self._pending_future = self._executor.submit(
            _atomic_torch_save,
            snapshot,
            targets,
            [event for _, event in events],
        )
        return True

    def _save_async(
        self, payload: TrainingCheckpoint, final_path: PathLike, force: bool = False
    ) -> bool:
        return self.save_targets_async(payload, [final_path], force=force)

    def save_latest_async(
        self, payload: TrainingCheckpoint, force: bool = False
    ) -> bool:
        return self.save_targets_async(payload, [self.latest_path], force=force)

    def step_checkpoint_path(self, completed_steps: int) -> Path:
        return self.run_dir / f"step_{completed_steps}.pt"

    def save_step_async(
        self, payload: TrainingCheckpoint, completed_steps: int
    ) -> bool:
        return self.save_targets_async(
            payload,
            [self.step_checkpoint_path(completed_steps)],
            force=True,
        )


@dataclass
class InterruptState:
    stop_requested: bool = False
    received_signal: int | None = None


def normalize_checkpoint_steps(checkpoint_steps: Iterable[object]) -> tuple[int, ...]:
    normalized = []
    seen = set()
    for step in checkpoint_steps:
        if not isinstance(step, int) or isinstance(step, bool):
            raise TypeError(f"keep_checkpoint_steps must contain ints, got {step!r}.")
        if step <= 0:
            raise ValueError(f"keep_checkpoint_steps must be positive, got {step}.")
        if step in seen:
            raise ValueError(f"keep_checkpoint_steps contains duplicate step {step}.")
        seen.add(step)
        normalized.append(step)
    return tuple(sorted(normalized))


class TrainingCheckpointer:
    def __init__(
        self,
        run_dir: PathLike,
        run_name: str,
        save_model: bool = True,
        resume_from_checkpoint: bool = True,
        latest_checkpoint_frequency: int | None = 1000,
        keep_checkpoint_steps: Iterable[int] = (),
        metadata: Mapping[str, object] | None = None,
        is_main: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_name = run_name
        self.save_model = save_model
        self.resume_from_checkpoint = resume_from_checkpoint
        self.latest_checkpoint_frequency = latest_checkpoint_frequency
        self.keep_checkpoint_steps = frozenset(
            normalize_checkpoint_steps(keep_checkpoint_steps)
        )
        self.latest_enabled = (
            save_model
            and latest_checkpoint_frequency is not None
            and latest_checkpoint_frequency > 0
        )
        self.step_checkpoints_enabled = save_model and bool(self.keep_checkpoint_steps)
        self.enabled = self.latest_enabled or self.step_checkpoints_enabled
        self.metadata = metadata or {}
        self.is_main = is_main
        self.manager = AsyncCheckpointManager(
            self.run_dir, enabled=self.enabled and self.is_main
        )
        self.latest_checkpoint: TrainingCheckpoint | None = None
        if self.is_main:
            self.manager.cleanup_stale_temp_files()

    @property
    def mode(self) -> str:
        if not self.enabled:
            return "disabled"
        kinds = []
        if self.latest_enabled:
            kinds.append("latest")
        if self.step_checkpoints_enabled:
            kinds.append("kept_steps")
        return "async:" + "+".join(kinds)

    @property
    def latest_path(self) -> Path:
        return self.manager.latest_path

    def __enter__(self) -> TrainingCheckpointer:
        self.manager.cleanup_stale_temp_files()
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self.manager.close()

    def wait_for_pending_copy(self) -> None:
        self.manager.wait_for_pending_copy()

    def set_metadata(self, metadata: Mapping[str, object]) -> None:
        self.metadata = metadata

    def load_completed_model_if_available(
        self, device: Device, precision: str, force_run: bool = False
    ) -> LanguageModel | None:
        if force_run or not self.save_model:
            return None
        try:
            print(f"Trying to load model from {self.run_dir}")
            model = load_model(
                self.run_dir,
                device=device,
                precision=precision,
            )
            print(f"Model already exists at {self.run_dir}; returning checkpoint")
            return model
        except Exception as exc:
            print(f"Exception: {exc}")
            print(f"No model found at {self.run_dir}; training from scratch")
            return None

    def restore_if_available(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        total_steps: int,
    ) -> int:
        if not (self.resume_from_checkpoint and self.latest_enabled):
            return 0

        checkpoint = self.manager.load_latest() if self.is_main else None
        self.latest_checkpoint = checkpoint
        if is_fsdp_module(model):
            meta_list: list[dict[str, object] | None] = [
                None
                if checkpoint is None
                else {
                    "version": checkpoint.get("version"),
                    "completed_steps": int(checkpoint["completed_steps"]),
                    "checkpoint_run_name": checkpoint.get("metadata", {}).get(
                        "run_name"
                    ),
                    "rng_state": checkpoint.get("rng_state"),
                }
            ]
            dist.broadcast_object_list(meta_list, src=0)
            meta = meta_list[0]
            if meta is None:
                return 0
            version = meta["version"]
            if version != CHECKPOINT_VERSION:
                raise ValueError(f"Unsupported checkpoint version: {version}")
            checkpoint_run_name = meta["checkpoint_run_name"]
            if checkpoint_run_name is not None and checkpoint_run_name != self.run_name:
                raise ValueError(
                    f"Checkpoint run_name mismatch: {checkpoint_run_name} != {self.run_name}"
                )
            start_step = int(cast(int, meta["completed_steps"]))
            if start_step > total_steps:
                raise ValueError(
                    f"Checkpoint completed_steps={start_step} exceeds submitted "
                    f"total_steps={total_steps}"
                )
            set_training_state_dicts(
                model,
                optimizer,
                checkpoint["model_state"] if checkpoint is not None else {},
                checkpoint["optimizer_state"] if checkpoint is not None else {},
            )
            set_scheduler_to_completed_steps(scheduler, start_step)
            restore_rng_state(cast("RNGState | None", meta["rng_state"]))
            if self.is_main:
                print(
                    f"Resuming training from completed step {start_step}/{total_steps}"
                )
            return start_step

        if checkpoint is None:
            return 0

        checkpoint_run_name = checkpoint.get("metadata", {}).get("run_name")
        if checkpoint_run_name is not None and checkpoint_run_name != self.run_name:
            raise ValueError(
                f"Checkpoint run_name mismatch: {checkpoint_run_name} != {self.run_name}"
            )

        start_step = self._restore_training_state(
            model,
            optimizer,
            scheduler,
            checkpoint,
        )
        if start_step > total_steps:
            raise ValueError(
                f"Checkpoint completed_steps={start_step} exceeds submitted "
                f"total_steps={total_steps}"
            )
        print(f"Resuming training from completed step {start_step}/{total_steps}")
        return start_step

    def _restore_training_state(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        checkpoint: TrainingCheckpoint,
    ) -> int:
        version = checkpoint.get("version")
        if version != CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported checkpoint version: {version}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        completed_steps = int(checkpoint["completed_steps"])
        set_scheduler_to_completed_steps(scheduler, completed_steps)
        restore_rng_state(checkpoint.get("rng_state"))
        return completed_steps

    def metrics_run_id(self, identity: _MetricsRun) -> str | None:
        if not self.resume_from_checkpoint:
            return None
        states: list[TrainingCheckpoint | _RunState] = [self.latest_checkpoint or {}]
        if self.latest_enabled:
            states.append(self.manager.load_run_state())
        for state in states:
            if metrics := state.get("metrics_run"):
                if all(metrics.get(key) == value for key, value in identity.items()):
                    return metrics["id"]
            elif identity["backend"] == "wandb" and state.get("wandb_run_id"):
                metadata = state.get("metadata", state)
                if all(
                    metadata.get(f"wandb_{key}", identity[key]) == identity[key]
                    for key in ("project", "entity")
                ):
                    return state["wandb_run_id"]
        return None

    def write_metrics_run_state(self, metrics_run: _MetricsRun) -> None:
        if self.is_main and self.latest_enabled:
            self.manager.write_run_state(
                {
                    "metrics_run": metrics_run,
                    "run_name": self.run_name,
                    "config": self.metadata,
                }
            )

    def maybe_save_training_checkpoint(
        self,
        completed_steps: int,
        total_steps: int,
        model: nn.Module,
        optimizer: Optimizer,
        metrics_run: _MetricsRun | None = None,
        force: bool = False,
        extra_state: _CheckpointExtraState | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        completed_training = completed_steps >= total_steps
        should_save_latest = (
            self.latest_enabled
            and self.latest_checkpoint_frequency is not None
            and (
                completed_steps % self.latest_checkpoint_frequency == 0
                or completed_training
                or force
            )
        )
        should_save_step = completed_steps in self.keep_checkpoint_steps
        if not (should_save_latest or should_save_step):
            return False

        model_state, optimizer_state = get_training_state_dicts(model, optimizer)
        if not self.is_main:
            return False

        payload: TrainingCheckpoint = {
            "version": CHECKPOINT_VERSION,
            "completed_steps": completed_steps,
            "model_state": model_state,
            "optimizer_state": optimizer_state,
            "rng_state": capture_rng_state(),
            "metrics_run": metrics_run,
            "metadata": self.metadata,
            **(extra_state or {}),
        }
        targets: list[Path] = []
        if should_save_latest:
            targets.append(self.manager.latest_path)
        if should_save_step:
            targets.append(self.manager.step_checkpoint_path(completed_steps))
        return self.manager.save_targets_async(
            payload,
            targets,
            force=completed_training or force or should_save_step,
        )

    def save_final_model(
        self,
        model: LanguageModel,
        completed_training: bool,
        last_completed_step: int,
        total_steps: int,
    ) -> None:
        if self.save_model and completed_training:
            model_state: Mapping[str, object] | None = None
            if is_fsdp_module(model):
                model_state = get_model_state_dict(
                    model,
                    options=StateDictOptions(full_state_dict=True, cpu_offload=True),
                )
            if self.is_main:
                print(f"Saving model to {self.run_dir}")
                save_model(
                    model,
                    self.run_dir,
                    metadata=self.metadata,
                    model_state=model_state,
                )
        elif self.save_model:
            if not self.is_main:
                return
            checkpoint_message = "no training checkpoint is configured"
            if self.latest_enabled:
                checkpoint_message = (
                    f"latest training checkpoint is saved at {self.latest_path}"
                )
            elif self.step_checkpoints_enabled:
                checkpoint_message = (
                    f"kept step checkpoints are saved under {self.run_dir}"
                )
            print(
                f"Not saving final model because training stopped at step "
                f"{last_completed_step}/{total_steps}; {checkpoint_message}"
            )
        elif self.is_main:
            print("Not saving model since save_model is False")

    def report_interrupted(
        self,
        interrupt_state: InterruptState,
        completed_steps: int,
        total_steps: int,
        checkpoint_saved: bool,
    ) -> None:
        if checkpoint_saved:
            print(
                f"Received signal {interrupt_state.received_signal}; saved checkpoint "
                f"at completed step {completed_steps}/{total_steps} and stopping."
            )
        else:
            print(
                f"Received signal {interrupt_state.received_signal}; stopping at "
                f"completed step {completed_steps}/{total_steps} with no checkpoint "
                "written for this step."
            )

    @contextmanager
    def capture_interrupts(self) -> Generator[InterruptState, None, None]:
        state = InterruptState()

        def request_stop(signum: int, _frame: FrameType | None) -> None:
            state.stop_requested = True
            state.received_signal = signum

        old_signal_handlers = {
            signal.SIGTERM: signal.getsignal(signal.SIGTERM),
            signal.SIGINT: signal.getsignal(signal.SIGINT),
        }
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        try:
            yield state
        finally:
            for sig, handler in old_signal_handlers.items():
                signal.signal(sig, handler)
