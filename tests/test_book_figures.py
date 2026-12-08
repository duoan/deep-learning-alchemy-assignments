import math
from pathlib import Path

import numpy as np
import pandas as pd

from book.figures.ch02_a1 import FIGURES, make_figures
from book.tools.runs import SUMMARY_COLUMNS


def _run(run_id: str, **overrides: object) -> dict:
    row: dict = {column: None for column in SUMMARY_COLUMNS}
    row.update(
        run_id=run_id,
        run_name=run_id,
        depth=8,
        learning_rate=0.003,
        batch_size=64,
        weight_decay=0.1,
        warmup_percent=0.01,
        lr_schedule="linear",
        beta1=0.9,
        beta2=0.95,
        grad_norm=1.0,
        dropout=0.0,
        model_seed=42,
        deterministic=False,
        final_val_loss=3.5,
        min_val_loss=3.5,
        diverged=False,
        finished=True,
        steps_completed=100,
        extra="",
    )
    row.update(overrides)
    return row


def _fixture(root: Path) -> Path:
    runs = [
        _run("base", late_jitter=0.04),
        _run("lr_low", learning_rate=0.001, final_val_loss=3.6),
        _run("lr_high", learning_rate=0.027, final_val_loss=math.nan, diverged=True),
        _run("bs16", batch_size=16, final_val_loss=3.55, late_jitter=0.08),
        _run("wd03", weight_decay=0.3, final_val_loss=3.52),
        _run("cos", lr_schedule="cos", final_val_loss=3.51),
        _run("b2", beta2=0.99, final_val_loss=3.49),
        _run("noclip", grad_norm=None, final_val_loss=3.5),
        _run("warm", warmup_percent=0.1, final_val_loss=3.5),
    ]
    rundata = root / "rundata"
    (rundata / "curves").mkdir(parents=True)
    (rundata / "rms").mkdir()
    pd.DataFrame(runs, columns=pd.Index(SUMMARY_COLUMNS)).to_csv(
        rundata / "runs.csv", index=False
    )
    steps = np.arange(0, 100, 10)
    for run in runs:
        curve = pd.DataFrame(
            {
                "step": steps,
                "train_loss": 8 - np.log1p(steps),
                "val_loss": 8 - np.log1p(steps),
                "learning_rate": 0.003 * (1 - steps / 100),
            }
        )
        curve.to_csv(rundata / "curves" / f"{run['run_id']}.csv", index=False)
        rms = pd.DataFrame(
            [
                {
                    "step": s,
                    "module": f"model.layers.{i}",
                    "kind": "activation",
                    "rms": 1.0 + i,
                }
                for s in (0, 50, 90)
                for i in range(8)
            ]
        )
        rms.to_csv(rundata / "rms" / f"{run['run_id']}.csv", index=False)
    return rundata


def test_make_figures_from_fixture(tmp_path: Path) -> None:
    rundata = _fixture(tmp_path)
    paths = make_figures(rundata, tmp_path / "out")
    assert sorted(p.name for p in paths) == sorted(FIGURES)
    assert all(p.stat().st_size > 0 for p in paths)


def test_diverged_run_is_plotted_not_dropped(tmp_path: Path) -> None:
    rundata = _fixture(tmp_path)
    make_figures(rundata, tmp_path / "out")
    points = pd.read_csv(tmp_path / "out" / "lr_sweep_points.csv")
    assert "lr_high" in set(points["run_id"])
    assert bool(points.loc[points["run_id"] == "lr_high", "diverged"].item())


def test_unfinished_attempts_are_excluded(tmp_path: Path) -> None:
    from book.figures.ch02_a1 import load_runs

    rundata = _fixture(tmp_path)
    runs = pd.read_csv(rundata / "runs.csv")
    aborted = runs.iloc[[0]].copy()
    aborted["run_id"] = "aborted"
    aborted["finished"] = False
    aborted["final_val_loss"] = math.nan
    pd.concat([runs, aborted]).to_csv(rundata / "runs.csv", index=False)
    assert "aborted" not in set(load_runs(rundata)["run_id"])
    assert "lr_high" in set(load_runs(rundata)["run_id"])


def test_jitter_ratio_is_relative_to_batch_64(tmp_path: Path) -> None:
    rundata = _fixture(tmp_path)
    make_figures(rundata, tmp_path / "out")
    points = pd.read_csv(tmp_path / "out" / "jitter_points.csv")
    ratio = points.set_index("batch_size")["ratio_to_bs64"]
    assert ratio[64] == 1.0
    assert abs(ratio[16] - 2.0) < 1e-9


def test_repeated_config_is_averaged_into_one_point(tmp_path: Path) -> None:
    from book.figures.ch02_a1 import load_runs

    rundata = _fixture(tmp_path)
    runs = pd.read_csv(rundata / "runs.csv")
    repeat = runs.iloc[[0]].copy()
    repeat["run_id"] = "base_repeat"
    repeat["final_val_loss"] = 3.7
    # The repeat comes first in the file; the representative run must not.
    pd.concat([repeat, runs]).to_csv(rundata / "runs.csv", index=False)
    base = load_runs(rundata).query("run_name == 'base'")
    assert len(base) == 1
    assert abs(base["final_val_loss"].item() - 3.6) < 1e-12
    assert base["run_id"].item() == "base"


def test_lr_sweep_keeps_only_the_p1_grid(tmp_path: Path) -> None:
    rundata = _fixture(tmp_path)
    runs = pd.read_csv(rundata / "runs.csv")
    # P2's 10x learning rate sits next to the 0.027 grid point.
    off_grid = runs.iloc[[0]].assign(
        run_id="p2_lr", run_name="p2_lr", learning_rate=0.03
    )
    pd.concat([runs, off_grid]).to_csv(rundata / "runs.csv", index=False)
    make_figures(rundata, tmp_path / "out")
    points = pd.read_csv(tmp_path / "out" / "lr_sweep_points.csv")
    assert "p2_lr" not in set(points["run_id"])
