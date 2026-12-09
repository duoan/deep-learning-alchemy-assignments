import json
import math

import pytest

from experiments.a7_rl.summarize import (
    bin_series,
    load_rows,
    summarize_run,
    tail_mean,
)


def test_tail_mean_uses_last_values_and_skips_missing():
    assert tail_mean([1.0, 2.0, 3.0, 4.0], last=3) == pytest.approx(3.0)
    assert tail_mean([1.0, None, 5.0], last=2) == pytest.approx(3.0)
    assert math.isnan(tail_mean([], last=3))


def test_bin_series_takes_medians_per_equal_width_bin():
    x = [0, 1, 2, 3, 10, 11, 12, 13]
    y = [1, 2, 3, 100, 5, 6, 7, 8]
    centers, medians = bin_series(x, y, bins=2, x_max=14)
    assert centers == [3.5, 10.5]
    assert medians == [pytest.approx(2.5), pytest.approx(6.5)]


def test_bin_series_drops_empty_bins_and_missing_values():
    centers, medians = bin_series([0, 1, 9], [1.0, None, 3.0], bins=5, x_max=10)
    assert centers == [1.0, 9.0]
    assert medians == [1.0, 3.0]


def _row(step, **extra):
    return {"env_step": step, "kl_update": 0.02, "lr": 3e-5, **extra}


def test_summarize_run_reports_final_and_mean_over_training():
    rows = [
        _row(10),
        _row(20, eval_true_return=0.0, eval_return=100.0, eval_length=10.0),
        _row(30, eval_true_return=30.0, eval_return=200.0, eval_length=20.0),
        _row(40, eval_true_return=60.0, eval_return=300.0, eval_length=30.0),
        _row(50, eval_true_return=90.0, eval_return=400.0, eval_length=40.0),
    ]
    config = {"run_name": "x", "lr": 3e-5, "hidden": [64, 64], "env_kwargs": {"a": 1}}
    out = summarize_run(rows, config)
    assert out["name"] == "x"
    assert out["depth"] == 2 and out["width"] == 64
    assert out["env_kwargs"] == json.dumps({"a": 1}, sort_keys=True)
    assert out["final_true"] == pytest.approx(60.0)
    assert out["mean_true"] == pytest.approx(45.0)
    assert out["final_proxy"] == pytest.approx(300.0)
    assert out["final_length"] == pytest.approx(30.0)
    assert out["median_kl_update"] == pytest.approx(0.02)
    assert out["final_env_step"] == 50


def test_summarize_run_includes_extra_evaluations():
    rows = [_row(10, eval_true_return=1.0, eval_up_true_return=2.0)]
    out = summarize_run(rows, {"run_name": "y", "hidden": [64]})
    assert out["final_up_true"] == pytest.approx(2.0)


def test_load_rows_reads_jsonl(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"env_step": 1}\n{"env_step": 2, "x": NaN}\n')
    rows = load_rows(path)
    assert [r["env_step"] for r in rows] == [1, 2]
    assert rows[1]["x"] is None
