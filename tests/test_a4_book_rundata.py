"""Checks for compacting the book's A4 metrics and probe results."""

import math

import pytest

from experiments.a4_stability import book_rundata


def test_sample_positions_keep_both_ends():
    kept = book_rundata.sample_positions(100, every=16, edge=3)
    assert kept[:3] == [0, 1, 2]
    assert kept[-3:] == [97, 98, 99]
    assert 16 in kept and 17 not in kept
    assert book_rundata.sample_positions(4, every=16, edge=8) == [0, 1, 2, 3]


def test_run_table_marks_divergence_and_final_loss():
    records = {
        "a": [
            dict(run_name="a4-d8-lr0.003", step=0, train_loss=9.0, val_loss=8.0),
            dict(step=1, train_loss=4.0),
            dict(step=2, train_loss=3.5, val_loss=3.0),
        ],
        "b": [
            dict(run_name="a4-rnn4-lr0.001", step=0, train_loss=9.0, val_loss=8.0),
            dict(step=1, train_loss=math.nan, val_loss=math.nan),
        ],
        "other": [dict(run_name="model-d8-lr0.003", step=0, val_loss=1.0)],
        "cancelled": [dict(run_name="a4-gru-lr0.002", step=0, val_loss=8.0)],
    }
    table, curves = book_rundata.run_table(records, total_steps=3)
    rows = table.set_index("run")
    assert set(rows.index) == {"a4-d8-lr0.003", "a4-rnn4-lr0.001"}
    assert rows.loc["a4-d8-lr0.003", "final_val_loss"] == 3.0
    assert not rows.loc["a4-d8-lr0.003", "diverged"]
    assert rows.loc["a4-rnn4-lr0.001", "diverged"]
    assert rows.loc["a4-rnn4-lr0.001", "family"] == "rnn"
    assert rows.loc["a4-rnn4-lr0.001", "min_val_loss"] == 8.0
    assert len(curves) == 4


def test_attention_rows_average_heads_and_late_queries():
    stats = dict(
        attention={
            "model.layers.0.attention.operation": dict(
                query_positions=[1, 64, 128],
                first_mass=[[0.5, 0.2, 0.4], [0.5, 0.4, 0.6]],
                self_mass=[[0.5, 0.1, 0.1], [0.5, 0.3, 0.1]],
                uniform_first_self=[0.5, 1 / 65, 1 / 129],
                mean_lag=[[0.5, 10.0, 20.0], [0.5, 30.0, 40.0]],
            )
        }
    )
    by_query, by_head = book_rundata.attention_rows("r", "final", stats)
    assert len(by_query) == 3 and len(by_head) == 2
    assert by_query[1]["first_mass"] == pytest.approx(0.3)
    assert by_head[0]["first_mass"] == pytest.approx(0.3)
    assert by_head[1]["mean_lag"] == 35.0
