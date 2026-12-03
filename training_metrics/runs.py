"""Read experiment runs and their measurements for analysis and plots."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from training_metrics.tracker import TRACKIO_PROJECT, MetricsBackend
from utils import WANDB_ENTITY, WANDB_PROJECT


@dataclass(frozen=True)
class MetricSample:
    step: int
    values: Mapping[str, Any]


@dataclass(frozen=True)
class RunMetrics:
    name: str
    created_at: str
    config: Mapping[str, Any]
    url: str
    read_samples: Callable[[], Iterable[MetricSample]]
    read_state: Callable[[], str]
    summary: Mapping[str, Any] = field(default_factory=dict)

    @cached_property
    def samples(self) -> tuple[MetricSample, ...]:
        return tuple(self.read_samples())

    @cached_property
    def state(self) -> str:
        return self.read_state()

    def series(self, metric: str) -> list[tuple[int, Any]]:
        points = {
            sample.step: sample.values[metric]
            for sample in self.samples
            if sample.values.get(metric) is not None
        }
        return sorted(points.items())

    def latest(self, metric: str) -> Any:
        value = self.summary.get(metric)
        if value is not None:
            return value
        points = self.series(metric)
        return points[-1][1] if points else None


def find_runs(
    *,
    tag: str | None = None,
    name: str | None = None,
    backend: MetricsBackend | None = None,
    trackio_project: str = TRACKIO_PROJECT,
    wandb_project: str = WANDB_PROJECT,
    wandb_entity: str = WANDB_ENTITY,
) -> list[RunMetrics]:
    """Find runs by tag or name. Auto selection looks for local runs first."""
    if backend in (None, "trackio"):
        from training_metrics.backends.trackio import find_trackio_runs

        runs = find_trackio_runs(trackio_project, tag=tag, name=name)
        if runs or backend == "trackio":
            return runs
    if backend in (None, "wandb"):
        from training_metrics.backends.wandb import find_wandb_runs

        return find_wandb_runs(wandb_entity, wandb_project, tag=tag, name=name)
    return []
