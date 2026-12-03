"""Tag Problem 1 Trackio runs with ablation group and environment metadata."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.a1_basics.p1_hyperparameters import RUNS as P1_RUNS  # noqa: E402
from train import training_run_name  # noqa: E402
from utils import REPO_ROOT  # noqa: E402

DEFAULT_DB_PATH = REPO_ROOT / "cache" / "trackio" / "dl-alchemy.db"


def _p1_part_for_group(ablation_group: str) -> str:
    if ablation_group == "00_baseline":
        return "baseline"
    if ablation_group.startswith(("1a_", "1b_", "1c_")):
        return ablation_group[:2]
    return "other"


def build_p1_group_map() -> dict[str, tuple[str, str]]:
    """Map each Problem 1 run_name to (p1_part, ablation_group) from RUNS."""
    group_map: dict[str, tuple[str, str]] = {}
    for cfg in P1_RUNS:
        if cfg.metrics_group is None:
            raise AssertionError(
                f"Expected metrics_group on {training_run_name(cfg)!r}."
            )
        group_map.setdefault(
            training_run_name(cfg),
            (_p1_part_for_group(cfg.metrics_group), cfg.metrics_group),
        )
    return group_map


def tag_trackio_database(db_path: Path, *, backup: bool = True) -> dict[str, list[str]]:
    """Tag all runs in the Trackio SQLite database and return runs per group."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Trackio database not found: {db_path}")

    if backup:
        backup_path = db_path.with_suffix(f"{db_path.suffix}.bak")
        if not backup_path.exists():
            shutil.copy2(db_path, backup_path)
            print(f"Created backup: {backup_path}")

    group_map = build_p1_group_map()
    grouped_runs: dict[str, list[str]] = defaultdict(list)

    with sqlite3.connect(db_path, timeout=10.0) as conn:
        rows = conn.execute(
            "SELECT id, run_name, config FROM configs ORDER BY id"
        ).fetchall()

        parsed_rows: list[tuple[int, str, dict[str, object], str]] = []
        latest_modal_id: dict[str, int] = {}
        for row_id, run_name, cfg_json in rows:
            cfg = json.loads(cfg_json) if cfg_json else {}
            model_dir = str(cfg.get("model_dir", ""))
            run_env = "modal" if model_dir.startswith("/root/") else "local"
            if run_env == "modal":
                latest_modal_id[run_name] = row_id
            parsed_rows.append((row_id, run_name, cfg, run_env))

        for row_id, run_name, cfg, run_env in parsed_rows:
            if run_env == "local":
                p1_part, ablation_group = "legacy", "00_legacy_local"
            elif row_id != latest_modal_id.get(run_name):
                p1_part, ablation_group = "legacy", "00_legacy_modal_duplicate"
            else:
                p1_part, ablation_group = group_map.get(run_name, ("other", "99_other"))

            cfg["ablation_group"] = ablation_group
            cfg["_Group"] = ablation_group
            cfg["p1_part"] = p1_part
            cfg["run_env"] = run_env

            conn.execute(
                "UPDATE configs SET config = ? WHERE id = ?",
                (json.dumps(cfg), row_id),
            )
            grouped_runs[ablation_group].append(f"{run_name} (id={row_id}, {run_env})")

        conn.commit()

    return dict(sorted(grouped_runs.items()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tag Problem 1 Trackio runs with ablation group metadata."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to the Trackio SQLite database.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a .bak backup before updating the database.",
    )
    args = parser.parse_args()

    grouped = tag_trackio_database(args.db, backup=not args.no_backup)
    total = sum(len(runs) for runs in grouped.values())
    print(f"Tagged {total} run(s) across {len(grouped)} group(s) in {args.db}:")
    for group_name, runs in grouped.items():
        print(f"  {group_name} ({len(runs)}):")
        for run in runs:
            print(f"    - {run}")


if __name__ == "__main__":
    main()
