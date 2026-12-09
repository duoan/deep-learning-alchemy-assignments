import json

import numpy as np
import pytest

from experiments.a5_capacity.book_fetch import _complete_lines, counts
from experiments.a5_capacity.efficiency import (
    dense_equivalent,
    effective_rank,
    efficiency,
    fit_reference,
)


def test_fit_reference_recovers_power_law():
    c0 = 1e18
    flops = c0 * np.array([0.1, 0.2, 0.4, 0.8, 1.0, 1.6, 3.2])
    loss = 2.5 + 0.43 * (flops / c0) ** -0.35
    fit = fit_reference(flops, loss, c0=c0)
    assert fit.l_inf == pytest.approx(2.5, abs=1e-3)
    assert fit.a == pytest.approx(0.43, rel=1e-3)
    assert fit.alpha == pytest.approx(0.35, rel=1e-3)


def test_dense_equivalent_inverts_the_fit():
    c0 = 1e18
    flops = c0 * np.array([0.1, 0.3, 1.0, 3.0])
    fit = fit_reference(flops, 2.0 + 1.0 * (flops / c0) ** -0.5, c0=c0)
    assert dense_equivalent(fit.predict(2 * c0), fit) == pytest.approx(2 * c0)
    # Below the asymptote no dense model reaches the loss.
    assert dense_equivalent(1.9, fit) == np.inf


def test_efficiency_is_one_on_the_reference_curve():
    c0 = 1e18
    flops = c0 * np.array([0.1, 0.3, 1.0, 3.0])
    fit = fit_reference(flops, 2.0 + (flops / c0) ** -0.5, c0=c0)
    assert efficiency(fit.predict(c0), c0, fit) == pytest.approx(1.0)
    # Lower loss at the same cost means a larger dense-equivalent cost.
    assert efficiency(fit.predict(c0) - 0.01, c0, fit) > 1.0


def test_effective_rank_interpolates_in_log_rank():
    ranks = [32, 64, 128]
    losses = [3.2, 3.1, 3.0]
    assert effective_rank(3.1, ranks, losses) == pytest.approx(64)
    # Halfway between the rank-64 and rank-128 losses is rank 64 * sqrt(2).
    assert effective_rank(3.05, ranks, losses) == pytest.approx(64 * 2**0.5)
    # Outside the ladder the answer is open-ended.
    assert effective_rank(2.9, ranks, losses) == np.inf
    assert effective_rank(3.3, ranks, losses) == 0.0


def test_complete_lines_drops_partial_json():
    good = json.dumps({"step": 1})
    assert _complete_lines(good + "\n" + '{"step": 2, "lo') == [good]


def test_counts_charges_every_active_expert():
    top1 = counts("a5-moe-learned-d8-w512-lr0.003")
    full = counts("a5-moe-full-d8-w512-lr0.003")
    assert full["parameters"] == top1["parameters"]
    # d8: 8 blocks x 3 x 512 x 1792 MLP weights; three extra experts per token.
    extra = 6 * 3 * (8 * 3 * 512 * 1792) * 614_400_000
    assert full["train_flops"] - top1["train_flops"] == extra
