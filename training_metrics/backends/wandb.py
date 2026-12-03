"""Write and query experiment metrics in Weights & Biases."""

from functools import partial

from training_metrics.runs import MetricSample, RunMetrics
from training_metrics.tracker import MetricTracker


class WandbTracker(MetricTracker):
    def __init__(
        self,
        *,
        project: str,
        entity: str,
        tags: tuple[str, ...],
        name: str,
        metadata: dict,
        run_id: str | None,
    ):
        import wandb

        self.wandb = wandb
        self.run = wandb.init(
            entity=entity,
            project=project,
            name=name,
            config=metadata,
            tags=list(tags),
            id=run_id,
            resume="allow" if run_id else None,
        )
        self.run_id = self.run.id
        self.closed = False
        wandb.define_metric("optimizer_step")
        wandb.define_metric("*", step_metric="optimizer_step")
        print(f"WANDB_RUN_URL={self.run.url}")

    def log(self, metrics: dict, *, step: int, event: str) -> None:
        self.wandb.log({**metrics, "optimizer_step": step})

    def finish(self, stats: dict, *, step: int, interrupted: bool) -> None:
        self.run.summary.update(stats)
        self._finish(255 if interrupted else 0)

    def _finish(self, exit_code: int) -> None:
        if not self.closed:
            self.closed = True
            self.wandb.finish(exit_code=exit_code)

    def close(self) -> None:
        self._finish(1)


def _read_samples(run):
    for index, row in enumerate(run.scan_history()):
        step = row.get("optimizer_step")
        if step is None:
            step = row.get("_step")
        yield MetricSample(index if step is None else int(step), row)


def _read_state(run) -> str:
    return run.state


def find_wandb_runs(
    entity: str, project: str, *, tag: str | None, name: str | None
) -> list[RunMetrics]:
    import wandb

    filters = {}
    if tag is not None:
        filters["tags"] = {"$in": [tag]}
    if name is not None:
        filters["display_name"] = name
    return [
        RunMetrics(
            name=run.name,
            created_at=run.created_at or "",
            config=dict(run.config),
            url=run.url,
            read_samples=partial(_read_samples, run),
            read_state=partial(_read_state, run),
            summary=run.summary,
        )
        for run in wandb.Api().runs(f"{entity}/{project}", filters=filters)
    ]
