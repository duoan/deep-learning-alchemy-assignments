"""Training-side interface for recording one run's metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from checkpointing import TrainingCheckpointer
    from train import TrainConfig

MetricsBackend = Literal["trackio", "wandb", "none"]
TRACKIO_PROJECT = "dl-alchemy"


class MetricTracker(ABC):
    run_id: str | None = None
    checkpoint_state: dict[str, str] | None = None

    @abstractmethod
    def log(self, metrics: dict, *, step: int, event: str) -> None:
        """Record the metrics measured at an optimizer step."""

    @abstractmethod
    def finish(self, stats: dict, *, step: int, interrupted: bool) -> None:
        """Record final timing and completion status."""

    @abstractmethod
    def close(self) -> None:
        """Flush and release the tracker, including after an exception."""


class _DisabledTracker(MetricTracker):
    def log(self, metrics: dict, *, step: int, event: str) -> None:
        pass

    def finish(self, stats: dict, *, step: int, interrupted: bool) -> None:
        pass

    def close(self) -> None:
        pass


def _new_metrics_run_id(backend: MetricsBackend) -> str:
    run_id = uuid4().hex
    return run_id[:8] if backend == "wandb" else run_id


_active_tracker: ContextVar[MetricTracker | None] = ContextVar(
    "active_metric_tracker", default=None
)


def start_metric_tracker(
    config: TrainConfig,
    *,
    name: str,
    metadata: dict,
    output: Path | None,
    checkpointer: TrainingCheckpointer,
    cleanup: ExitStack,
) -> MetricTracker:
    backend = config.resolved_metrics_backend
    identity = {"backend": backend, "project": config.resolved_metrics_project}
    if backend == "wandb":
        identity["entity"] = config.wandb_entity
    run_id = None
    if backend != "none" and checkpointer.enabled:
        run_id = checkpointer.metrics_run_id(identity)
        if run_id is None:
            run_id = _new_metrics_run_id(backend)
            checkpointer.write_metrics_run_state({**identity, "id": run_id})

    if backend == "trackio":
        from training_metrics.backends.trackio import TrackioTracker

        tracker = TrackioTracker(
            project=config.resolved_metrics_project,
            name=name,
            metadata=metadata,
            run_id=run_id or _new_metrics_run_id(backend),
            output=output,
        )
    elif backend == "wandb":
        from training_metrics.backends.wandb import WandbTracker

        tracker = WandbTracker(
            project=config.resolved_metrics_project,
            entity=config.wandb_entity,
            tags=config.metrics_tags or config.wandb_tags,
            name=name,
            metadata=metadata,
            run_id=run_id,
        )
    else:
        tracker = _DisabledTracker()
    cleanup.callback(tracker.close)
    cleanup.callback(_active_tracker.reset, _active_tracker.set(tracker))
    if tracker.run_id is not None:
        tracker.checkpoint_state = {**identity, "id": tracker.run_id}
        if tracker.run_id != run_id:
            checkpointer.write_metrics_run_state(tracker.checkpoint_state)
    return tracker


def log_training_metrics(metrics: dict, *, step: int, event: str) -> None:
    """Record metrics emitted by a callback outside the trainer's main loop."""
    tracker = _active_tracker.get()
    if tracker is not None:
        tracker.log(metrics, step=step, event=event)
