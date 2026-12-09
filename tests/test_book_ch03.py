import numpy as np
import pandas as pd

from book.figures.ch02_a1 import DEFAULTS
from book.figures.ch03_a2 import (
    fit_surface,
    lm_batch_optima,
    optimum_by_budget,
    surface_optimum,
)


def test_surface_optimum_recovers_the_bowl_center() -> None:
    lrs, wds = np.meshgrid([0.001, 0.002, 0.004, 0.008], [0.05, 0.1, 0.2, 0.4])
    x, y = np.log(lrs), np.log(wds)
    x0, y0 = np.log(0.003), np.log(0.15)
    # A tilted bowl: the cross term makes LR and WD trade off.
    loss = 2.9 + (x - x0) ** 2 + 0.8 * (x - x0) * (y - y0) + (y - y0) ** 2
    coefs = fit_surface(lrs.ravel(), wds.ravel(), loss.ravel())
    lr, wd = surface_optimum(coefs)
    assert abs(lr - 0.003) / 0.003 < 1e-9
    assert abs(wd - 0.15) / 0.15 < 1e-9


def test_optimum_by_budget_uses_a_parabola_in_log_lr() -> None:
    rows = [
        {"tokens": tokens, "learning_rate": lr, "final_val_loss": loss}
        for tokens, center in [(1e8, 0.002), (2e8, 0.004)]
        for lr in (0.001, 0.002, 0.004, 0.008)
        for loss in [3.0 + (np.log(lr) - np.log(center)) ** 2]
    ]
    optima = optimum_by_budget(pd.DataFrame(rows))
    assert np.allclose(optima["best_lr"], [0.002, 0.004])
    assert np.allclose(optima["best_loss"], [3.0, 3.0])


def _batch_runs(points: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    """Finished 614.4M-token runs from (batch, learning rate, weight decay, loss)."""
    return pd.DataFrame(
        [
            {
                **DEFAULTS,
                "batch_size": batch,
                "learning_rate": lr,
                "weight_decay": wd,
                "train_tokens": 614_400_000.0,
                "final_val_loss": loss,
            }
            for batch, lr, wd, loss in points
        ]
    )


def test_lm_batch_optimum_at_the_grid_edge_is_a_lower_bound() -> None:
    runs = _batch_runs(
        [
            (256, 0.003, wd, loss)
            for wd, loss in [(0.1, 3.02), (0.3, 3.00), (0.65, 2.98)]
        ]
        + [(256, lr, 0.1, loss) for lr, loss in [(0.001, 3.1), (0.009, 3.1)]]
    )
    row = lm_batch_optima(runs).iloc[0]
    assert np.isnan(row["best_weight_decay"])
    assert row["bound_weight_decay"] == 0.65
    assert np.isclose(row["best_learning_rate"], 0.003)


def test_lm_batch_two_point_sweep_still_gives_a_bound() -> None:
    runs = _batch_runs([(128, 0.003, 0.1, 2.95), (128, 0.003, 0.36, 2.94)])
    row = lm_batch_optima(runs).iloc[0]
    assert np.isnan(row["best_weight_decay"])
    assert row["bound_weight_decay"] == 0.36


def test_lm_batch_vertex_inside_the_grid_counts_even_if_an_end_is_lowest() -> None:
    center = np.log(0.0017)
    runs = _batch_runs(
        [
            (16, lr, 0.1, 2.9 + (np.log(lr) - center) ** 2)
            for lr in (0.001, 0.003, 0.009)
        ]
    )
    row = lm_batch_optima(runs).iloc[0]
    assert np.isclose(row["best_learning_rate"], 0.0017)
