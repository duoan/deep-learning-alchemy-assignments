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
from train import TrainConfig, training_run_name  # noqa: E402
from utils import REPO_ROOT  # noqa: E402

DEFAULT_DB_PATH = REPO_ROOT / "cache" / "trackio" / "dl-alchemy.db"


def build_p1_group_map() -> dict[str, tuple[str, str]]:
    """Map each Problem 1 run_name to (p1_part, ablation_group) in definition order."""
    grouped_configs: list[tuple[str, str, list[TrainConfig]]] = [
        ("baseline", "00_baseline", [TrainConfig()]),
        (
            "1a",
            "1a_lr",
            [TrainConfig(learning_rate=lr) for lr in (0.0003, 0.001, 0.009, 0.027)],
        ),
        (
            "1a",
            "1a_batch_size",
            [TrainConfig(batch_size=bs) for bs in (16, 32, 128, 256)],
        ),
        (
            "1a",
            "1a_weight_decay",
            [TrainConfig(weight_decay=wd) for wd in (0.0, 0.03, 0.3, 1.0)],
        ),
        (
            "1a",
            "1a_warmup",
            [TrainConfig(warmup_percent=wu) for wu in (0.0, 0.003, 0.03, 0.1)],
        ),
        (
            "1b",
            "1b_bs_x_lr",
            [
                TrainConfig(batch_size=bs, learning_rate=lr)
                for bs in (16, 64, 128, 256)
                for lr in (0.001, 0.003, 0.009)
            ],
        ),
        (
            "1b",
            "1b_lr_x_wd",
            [
                TrainConfig(learning_rate=lr, weight_decay=wd)
                for lr in (0.001, 0.003, 0.009)
                for wd in (0.03, 0.1, 0.3, 1.0)
            ],
        ),
        (
            "1b",
            "1b_lr_x_warmup",
            [
                TrainConfig(learning_rate=lr, warmup_percent=wu)
                for lr in (0.003, 0.009, 0.027)
                for wu in (0.0, 0.01, 0.1)
            ],
        ),
        (
            "1b",
            "1b_bs_x_wd",
            [
                TrainConfig(batch_size=bs, weight_decay=wd)
                for bs in (16, 256)
                for wd in (0.03, 0.3)
            ],
        ),
        (
            "1c",
            "1c_schedule_x_lr",
            [
                TrainConfig(lr_schedule=schedule, learning_rate=lr)
                for schedule in ("cos", "constant", "wsd0.2")
                for lr in (0.001, 0.003, 0.009)
            ],
        ),
        (
            "1c",
            "1c_wsd_interactions",
            [
                TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.0),
                TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.1),
                TrainConfig(lr_schedule="wsd0.2", weight_decay=0.3),
            ],
        ),
        (
            "1c",
            "1c_optimizer",
            [
                TrainConfig(beta1=0.8),
                TrainConfig(beta1=0.95),
                TrainConfig(beta2=0.99),
                TrainConfig(beta2=0.999),
                TrainConfig(grad_norm=0.5),
                TrainConfig(grad_norm=None),
            ],
        ),
    ]

    group_map: dict[str, tuple[str, str]] = {}
    for p1_part, ablation_group, configs in grouped_configs:
        for cfg in configs:
            run_name = training_run_name(cfg)
            group_map.setdefault(run_name, (p1_part, ablation_group))

    expected_names = {training_run_name(cfg) for cfg in P1_RUNS}
    missing = expected_names - set(group_map)
    if missing:
        raise AssertionError(
            f"Missing {len(missing)} Problem 1 runs in group map: {sorted(missing)}"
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
