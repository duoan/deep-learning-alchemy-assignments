"""Checks for the A6 scaling-law helpers used by the companion book."""

import math

import numpy as np

from experiments.a6_generalization.analysis import (
    effective_samples,
    power_law,
    predict,
)


def test_effective_samples_inverts_the_scratch_law():
    fit = {"offset": 1.25, "amplitude": 3.0, "exponent": 0.5}
    n = np.array([100.0, 3000.0, 1e5])
    np.testing.assert_allclose(effective_samples(fit, predict(fit, n)), n)


def test_effective_samples_is_infinite_below_the_floor():
    fit = {"offset": 1.25, "amplitude": 3.0, "exponent": 0.5}
    assert math.isinf(float(effective_samples(fit, 1.2)))
    assert math.isinf(float(effective_samples(fit, 1.25)))


def test_effective_samples_round_trip_through_a_fit():
    x = np.array([1e3, 3e3, 1e4, 3e4, 1e5])
    y = 1.3 + 2.0 * x**-0.4
    fit = power_law(x, y)
    np.testing.assert_allclose(effective_samples(fit, y), x, rtol=0.05)
