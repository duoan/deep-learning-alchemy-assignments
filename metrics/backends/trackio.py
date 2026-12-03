"""Write, import, and query experiment metrics in Trackio."""

import os
from collections.abc import Iterable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from metrics.runs import MetricSample, RunMetrics
from metrics.tracker import AlertLevel, MetricTracker
from utils import REPO_ROOT

BATCH_SIZE = 128

# Trackio resolves its storage directory when it is first imported.
if not os.environ.get("TRACKIO_DIR"):
    os.environ["TRACKIO_DIR"] = str(REPO_ROOT / "cache" / "trackio")


class TrackioTracker(MetricTracker):
    def __init__(
        self,
        *,
        project: str,
        name: str,
        metadata: dict,
        run_id: str,
        output: Path | None,
        group: str | None = None,
    ):
        from trackio.sqlite_storage import SQLiteStorage
        from trackio.utils import to_json_safe

        self.project = project
        SQLiteStorage.validate_project_name(self.project)
        self.name = name
        self.run_id = run_id
        self.metadata = to_json_safe(metadata)
        if group is not None and "_Group" not in self.metadata:
            self.metadata["_Group"] = group
        self.output = output
        self.records: list[dict] = []
        self.log_config = True

    def log(self, metrics: dict, *, step: int, event: str) -> None:
        from trackio.fragments import metric_record

        self.records.append(
            metric_record(
                {
                    "project": self.project,
                    "run": self.name,
                    "run_id": self.run_id,
                    "step": step,
                    "metrics": {**metrics, "optimizer_step": step},
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "config": self.metadata if self.log_config else None,
                    "log_id": f"{self.run_id}:{event}:{step}",
                }
            )
        )
        self.log_config = False
        if len(self.records) >= BATCH_SIZE:
            self.flush()

    def log_table(
        self,
        name: str,
        columns: list[str],
        rows: list[list[Any]],
        *,
        step: int,
        event: str,
    ) -> None:
        from trackio.table import Table
        from trackio.utils import to_json_safe

        table = Table(columns=columns, data=rows)
        self.log(
            {name: to_json_safe(table._to_dict(self.project, self.name, step))},
            step=step,
            event=event,
        )

    def alert(
        self,
        title: str,
        text: str,
        *,
        level: AlertLevel = "warn",
        step: int | None = None,
        alert_id: str | None = None,
    ) -> None:
        from trackio.fragments import alert_record

        self.records.append(
            alert_record(
                {
                    "project": self.project,
                    "run": self.name,
                    "run_id": self.run_id,
                    "title": title,
                    "text": text,
                    "level": level,
                    "step": step,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "alert_id": f"{self.run_id}:{alert_id}" if alert_id else None,
                }
            )
        )
        if len(self.records) >= BATCH_SIZE:
            self.flush()

    def flush(self) -> None:
        from trackio.fragments import FragmentWriter, import_records

        if not self.records:
            return
        if self.output is None:
            import_records(self.records)
        else:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with self.output.open("ab") as stream:
                stream.write(FragmentWriter.serialize_records(self.records))
        self.records.clear()

    def finish(self, stats: dict, *, step: int, interrupted: bool) -> None:
        self.log(
            {**stats, "timing/finished": int(not interrupted)},
            step=step,
            event="summary",
        )
        self.flush()

    def close(self) -> None:
        self.flush()


def import_metrics(lines: Iterable[bytes]) -> int:
    """Merge a Trackio fragment in bounded batches, using its stable log IDs."""
    from trackio.fragments import import_records, parse_fragment_bytes

    records: list[dict] = []
    count = 0
    for line in lines:
        records.extend(parse_fragment_bytes(line))
        if len(records) >= BATCH_SIZE:
            count += import_records(records)
            records.clear()
    return count + import_records(records)


def _read_samples(project: str, name: str, run_id: str | None):
    from trackio.sqlite_storage import SQLiteStorage

    series = SQLiteStorage.get_snapshot(project, run=name, run_id=run_id)
    rows = {}
    for key, points in series.items():
        for point in points:
            row_id = (point["step"], point["timestamp"])
            rows.setdefault(row_id, {})[key] = point["value"]
    for (step, _), values in sorted(rows.items()):
        yield MetricSample(step, values)


def _read_state(project: str, name: str, run_id: str | None) -> str:
    from trackio.sqlite_storage import SQLiteStorage

    status = SQLiteStorage.get_metric_values(
        project, name, "timing/finished", run_id=run_id, max_points=1
    )
    if not status:
        return "running"
    return "finished" if status[-1]["value"] == 1 else "interrupted"


def find_trackio_runs(
    project: str, *, tag: str | None, name: str | None
) -> list[RunMetrics]:
    from trackio.sqlite_storage import SQLiteStorage

    runs = []
    for record in SQLiteStorage.get_run_records(project):
        run_name = record["name"]
        if run_name is None or (name is not None and run_name != name):
            continue
        run_id = record["id"]
        config = (
            SQLiteStorage.get_run_config(project, run=run_name, run_id=run_id) or {}
        )
        if tag is not None and tag not in config.get("metrics_tags", []):
            continue
        runs.append(
            RunMetrics(
                name=run_name,
                created_at=record["created_at"] or "",
                config=config,
                url="",
                read_samples=partial(_read_samples, project, run_name, run_id),
                read_state=partial(_read_state, project, run_name, run_id),
            )
        )
    return runs
