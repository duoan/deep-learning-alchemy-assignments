"""Checks for the chapter 7 and 8 figure helpers."""

import math

import numpy as np
import pandas as pd

from book.figures import ch07_a4, ch08_a4


def test_routing_matrix_leaves_unreadable_sources_empty():
    rows = pd.DataFrame(
        dict(router=[0, 1, 1, 2, 2, 2], source=[0, 0, 1, 0, 1, 2], weight=[1.0] * 6)
    )
    matrix = ch07_a4.routing_matrix(rows)
    assert matrix.shape == (3, 3)
    assert np.isnan(matrix[0, 1]) and np.isnan(matrix[1, 2])
    assert matrix[2, 2] == 1.0


def test_component_gains_sign_and_missing_runs():
    best = pd.Series({"d8": 2.9, "d8-no-residual": 6.9, "rnn": 3.3, "rnn-rope": 3.25})
    gains = ch08_a4.component_gains(best).set_index("component")
    assert gains.loc["depth residual", "transformer"] == 6.9 - 2.9
    assert math.isnan(gains.loc["depth residual", "rnn"])
    assert gains.loc["RoPE", "rnn"] == 3.3 - 3.25


def test_best_by_variant_takes_the_minimum_over_rates():
    runs = pd.DataFrame(
        dict(variant=["gru", "gru", "rnn"], final_val_loss=[3.1, 3.0, 3.3])
    )
    assert ch08_a4.best_by_variant(runs).to_dict() == {"gru": 3.0, "rnn": 3.3}
