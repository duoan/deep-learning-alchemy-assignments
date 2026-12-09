"""Checks of the helpers that compact A3 results for the book (chapters 5 and 6)."""

import math

import numpy as np
import pandas as pd
import pytest

from experiments.a3_optimization.book_data import (
    complete_json_lines,
    connectivity_table,
    first_crossing,
    interpolate_at,
    random_partition_fraction,
    regret,
    symlog,
    within_block_fraction,
)


def test_connectivity_table_parses_runs_and_computes_the_barrier() -> None:
    rows = [
        {
            "run_a": "model-d8-lr0.003-tok614M-wsd0.0-order1-fork100-dbe76e-stop600-x",
            "run_b": "model-d8-lr0.003-tok614M-wsd0.0-order2-fork100-dbe76e-stop600-y",
            "step_a": 150,
            "step_b": 150,
            "alphas": [0.0, 0.25, 0.5, 0.75, 1.0],
            "interpolation": [4.0, 3.9, 3.95, 3.92, 4.1],
            "ensemble": 3.8,
        },
        {
            "run_a": "model-d8-lr0.01-tok614M-wsd0.0-order1-stop500-x",
            "run_b": "model-d8-lr0.01-tok614M-wsd0.0-order2-stop500-y",
            "step_a": 25,
            "step_b": 25,
            "alphas": [0.0, 0.25, 0.5, 0.75, 1.0],
            "interpolation": [6.0, 7.0, 8.0, 7.0, 6.2],
            "ensemble": 5.9,
        },
    ]
    table = connectivity_table(rows)
    first = table.iloc[0]
    assert (first["learning_rate"], first["x"], first["y"]) == (0.003, 100, 50)
    assert first["best"] == 4.0
    assert first["average"] == 3.95
    assert math.isclose(first["barrier"], 3.95 - 4.05)
    second = table.iloc[1]
    assert (second["learning_rate"], second["x"], second["y"]) == (0.01, 0, 25)
    assert math.isclose(second["barrier"], 8.0 - 6.1)


def test_regret_aligns_on_shared_steps() -> None:
    run = pd.Series([3.0, 2.9, 2.8], index=[100, 200, 300])
    ref = pd.Series([3.1, 2.85, 2.7, 2.6], index=[100, 200, 300, 400])
    out = regret(run, ref)
    assert list(out.index) == [100, 200, 300]
    assert np.allclose(out.to_numpy(), [-0.1, 0.05, 0.1])


def test_interpolate_at_reads_a_curve_between_evaluations() -> None:
    curve = pd.Series([3.0, 2.0], index=[100, 200])
    assert interpolate_at(curve, 150) == pytest.approx(2.5)
    assert interpolate_at(curve, 200) == pytest.approx(2.0)


def test_first_crossing_returns_the_first_measured_step_above_threshold() -> None:
    steps = [0, 25, 50, 75, 100]
    values = [0.5, 1.5, 2.1, 1.9, 2.3]
    assert first_crossing(steps, values, 2.0) == 50
    assert first_crossing(steps, values, 3.0) is None


def test_within_block_fraction_uses_the_mean_over_probes() -> None:
    # Two probes of a 2x2 block energy matrix.
    energy = np.array([[[3.0, 1.0], [1.0, 1.0]], [[5.0, 1.0], [1.0, 3.0]]])
    # Mean: [[4, 1], [1, 2]] -> diagonal 6 of total 8.
    assert within_block_fraction(energy) == pytest.approx(0.75)


def test_random_partition_fraction_is_the_sum_of_squared_block_shares() -> None:
    assert random_partition_fraction([1, 1]) == pytest.approx(0.5)
    assert random_partition_fraction([3, 1]) == pytest.approx(0.625)
    assert random_partition_fraction([10]) == pytest.approx(1.0)


def test_symlog_is_odd_and_linear_near_zero() -> None:
    x = np.array([-100.0, -1e-3, 0.0, 1e-3, 100.0])
    y = symlog(x, linthresh=1.0)
    assert np.allclose(y, -y[::-1])
    assert y[2] == 0.0
    assert y[3] == pytest.approx(1e-3, rel=1e-3)
    assert y[4] == pytest.approx(np.log10(100.0) + 1.0)


def test_complete_json_lines_drops_blank_and_half_written_lines() -> None:
    text = '{"a": 1}\n\n{"b": 2}\n{"c": '
    assert complete_json_lines(text) == ['{"a": 1}\n', '{"b": 2}\n']
