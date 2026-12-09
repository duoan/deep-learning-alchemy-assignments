import math

import numpy as np

from experiments.a2_hparam_scaling.p3_nqm import (
    NQM_2D,
    Problem,
    best_lr,
    final_losses,
    fit_power_law,
)


def test_noiseless_sgd_matches_closed_form() -> None:
    # Without noise each coordinate contracts by (1 - lr * h) per step.
    problem = Problem(curvatures=(1.0, 10.0), init_variances=(1.0, 0.1), sigma=0.0)
    lr, steps = 0.05, 10
    loss = final_losses(
        problem,
        "sgd",
        np.array([lr]),
        batch_size=8,
        examples=8 * steps,
        samples=200_000,
        seed=0,
    )[0]
    expected = sum(
        0.5 * h * v * (1 - lr * h) ** (2 * steps)
        for h, v in zip(problem.curvatures, problem.init_variances)
    )
    assert abs(loss - expected) / expected < 0.01


def test_noise_floor_scales_inversely_with_batch() -> None:
    # Near stationarity, SGD on h=1 settles at lr * sigma^2 / (B * (2 - lr)) / 2.
    problem = Problem(curvatures=(1.0,), init_variances=(0.0,), sigma=1.0)
    lr = 0.1
    losses = [
        final_losses(
            problem,
            "sgd",
            np.array([lr]),
            batch_size=b,
            examples=4000 * b,
            samples=20_000,
            seed=1,
        )[0]
        for b in (1, 4)
    ]
    expected = [0.5 * lr / (b * (2 - lr)) for b in (1, 4)]
    for got, want in zip(losses, expected):
        assert abs(got - want) / want < 0.03


def test_divergent_lr_reports_infinity() -> None:
    losses = final_losses(
        NQM_2D,
        "sgd",
        np.array([0.01, 0.5]),
        batch_size=8,
        examples=8192,
        samples=64,
        seed=0,
    )
    assert math.isfinite(losses[0])
    assert losses[1] == math.inf


def test_rmsprop_is_adam_without_momentum() -> None:
    lrs = np.array([0.003, 0.03])
    rmsprop = final_losses(NQM_2D, "rmsprop", lrs, 16, 8192, samples=64, seed=3)
    adam = final_losses(NQM_2D, "adam", lrs, 16, 8192, samples=64, seed=3, beta1=0.0)
    assert np.allclose(rmsprop, adam)


def test_best_lr_refines_the_grid_minimum() -> None:
    lrs = np.geomspace(1e-3, 1e-1, 9)
    losses = (np.log(lrs) - np.log(0.0123)) ** 2
    assert abs(best_lr(lrs, losses) - 0.0123) / 0.0123 < 1e-6


def test_fit_power_law_recovers_exponent() -> None:
    batches = np.array([1, 2, 4, 8, 16])
    c, p = fit_power_law(batches, 0.002 * batches**0.8)
    assert abs(p - 0.8) < 1e-9
    assert abs(c - 0.002) < 1e-9
