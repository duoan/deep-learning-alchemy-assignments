"""Training-side interface for recording one run's metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from utils import WANDB_ENTITY, running_on_modal

if TYPE_CHECKING:
    from checkpointing import TrainingCheckpointer
    from train import TrainConfig

MetricsBackend = Literal["trackio", "wandb", "none"]
AlertLevel = Literal["info", "warn", "error"]
TRACKIO_PROJECT = "dl-alchemy"
PROFILE_TRACKIO_PROJECT = "dl-alchemy-profile"


def format_metrics_group(
    group: str | None, *, env: Literal["local", "modal"] | None = None
) -> str:
    """Prefix an experiment group with the run environment (local or modal)."""
    prefix = env or ("modal" if running_on_modal() else "local")
    if group is None or not group.strip():
        return prefix
    cleaned = group.strip()
    if cleaned in ("local", "modal") or cleaned.startswith(("local_", "modal_")):
        return cleaned
    return f"{prefix}_{cleaned}"


class MetricTracker(ABC):
    run_id: str | None = None
    checkpoint_state: dict[str, str] | None = None

    @abstractmethod
    def log(self, metrics: dict, *, step: int, event: str) -> None:
        """Record the metrics measured at an optimizer step."""

    def log_table(
        self,
        name: str,
        columns: list[str],
        rows: list[list[Any]],
        *,
        step: int,
        event: str,
    ) -> None:
        """Record a structured table at a given step."""
        raise NotImplementedError

    def alert(
        self,
        title: str,
        text: str,
        *,
        level: AlertLevel = "warn",
        step: int | None = None,
        alert_id: str | None = None,
    ) -> None:
        """Emit a structured diagnostic alert for this run."""
        raise NotImplementedError

    @abstractmethod
    def finish(self, stats: dict, *, step: int, interrupted: bool) -> None:
        """Record final timing and completion status."""

    @abstractmethod
    def close(self) -> None:
        """Flush and release the tracker, including after an exception."""


class _DisabledTracker(MetricTracker):
    def log(self, metrics: dict, *, step: int, event: str) -> None:
        pass

    def log_table(
        self,
        name: str,
        columns: list[str],
        rows: list[list[Any]],
        *,
        step: int,
        event: str,
    ) -> None:
        pass

    def alert(
        self,
        title: str,
        text: str,
        *,
        level: AlertLevel = "warn",
        step: int | None = None,
        alert_id: str | None = None,
    ) -> None:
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


def open_metric_tracker(
    *,
    backend: MetricsBackend,
    project: str,
    name: str,
    metadata: dict[str, Any],
    tags: tuple[str, ...] = (),
    group: str | None = None,
    wandb_entity: str = WANDB_ENTITY,
    run_id: str | None = None,
    output: Path | None = None,
) -> MetricTracker:
    """Create a standalone MetricTracker for non-training callers such as profiling."""
    if backend == "trackio":
        from metrics.backends.trackio import TrackioTracker

        return TrackioTracker(
            project=project,
            name=name,
            metadata=metadata,
            run_id=run_id or _new_metrics_run_id(backend),
            output=output,
            group=group,
        )
    if backend == "wandb":
        from metrics.backends.wandb import WandbTracker

        return WandbTracker(
            project=project,
            entity=wandb_entity,
            tags=tags,
            name=name,
            metadata=metadata,
            run_id=run_id,
            group=group,
        )
    return _DisabledTracker()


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
        from metrics.backends.trackio import TrackioTracker

        tracker = TrackioTracker(
            project=config.resolved_metrics_project,
            name=name,
            metadata=metadata,
            run_id=run_id or _new_metrics_run_id(backend),
            output=output,
            group=config.resolved_metrics_group,
        )
    elif backend == "wandb":
        from metrics.backends.wandb import WandbTracker

        tracker = WandbTracker(
            project=config.resolved_metrics_project,
            entity=config.wandb_entity,
            tags=config.metrics_tags or config.wandb_tags,
            name=name,
            metadata=metadata,
            run_id=run_id,
            group=config.resolved_metrics_group,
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
