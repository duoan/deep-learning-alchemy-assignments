import numpy as np
import pandas as pd

from book.figures.ch03_a2 import fit_surface, optimum_by_budget, surface_optimum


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
