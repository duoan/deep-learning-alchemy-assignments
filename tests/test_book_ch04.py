"""Tests for the chapter 4 figure helpers."""

import pandas as pd
import pytest

from book.figures.ch04_a2 import depth_optima


def _run(depth: int, rule: str, lr: float, loss: float, width_rule: str = "mup"):
    return {
        "optimizer": "adamw",
        "width": 512,
        "depth": depth,
        "depth_rule": rule,
        "width_rule": width_rule,
        "learning_rate": lr,
        "final_val_loss": loss,
    }


def test_depth_optima_reuses_depth8_sweep_for_every_rule():
    sweep = ((0.0015, 3.30), (0.003, 3.25), (0.006, 3.35))
    rows = [_run(8, "none", lr, loss, "baseline") for lr, loss in sweep]
    deep = ((0.0015, 3.20), (0.003, 3.22), (0.006, 3.30))
    rows += [_run(16, "completep", lr, loss) for lr, loss in deep]
    table = depth_optima(pd.DataFrame(rows)).set_index(["depth_rule", "depth"])
    assert set(table.index) == {
        ("none", 8),
        ("depth_mup", 8),
        ("completep", 8),
        ("completep", 16),
    }
    row = table.loc[("completep", 16)]
    assert row["loss_at_source"] == pytest.approx(3.22)
    assert row["best_sampled"] == pytest.approx(3.20)
    assert bool(row["edge"])
    assert table.loc[("depth_mup", 8), "best_lr"] == pytest.approx(
        table.loc[("none", 8), "best_lr"]
    )
