import json
import math
import os
from datetime import datetime
from pathlib import Path

import pytest

from book.tools.runs import (
    curve_frame,
    late_jitter,
    read_metric_records,
    rms_frame,
    summarize_run,
)


def _write_jsonl(path: Path, run_id: str, run_name: str, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for metrics in rows:
            record = {
                "v": 1,
                "kind": "metric",
                "run": run_name,
                "run_id": run_id,
                "step": metrics["step"],
                "metrics": metrics,
            }
            handle.write(json.dumps(record) + "\n")
    return path


def _train_rows(steps: range, loss: float) -> list[dict]:
    return [{"step": step, "train_loss": loss, "learning_rate": 1e-3} for step in steps]


def test_resumed_run_is_merged_by_step(tmp_path: Path) -> None:
    first = _write_jsonl(
        tmp_path / "a" / "x.jsonl",
        "r1",
        "model-d8-lr0.003-tok614M",
        _train_rows(range(0, 6), 1.0),
    )
    second = _write_jsonl(
        tmp_path / "b" / "y.jsonl",
        "r1",
        "model-d8-lr0.003-tok614M",
        _train_rows(range(3, 9), 2.0),
    )
    records = read_metric_records([first, second])["r1"]
    steps = [record["step"] for record in records]
    assert steps == list(range(9))
    assert [r["train_loss"] for r in records if 3 <= r["step"] <= 5] == [2.0] * 3
    assert records[0]["train_loss"] == 1.0


def test_val_record_merges_into_train_step(tmp_path: Path) -> None:
    rows = _train_rows(range(0, 3), 1.0) + [{"step": 1, "val_loss": 0.5}]
    path = _write_jsonl(tmp_path / "x.jsonl", "r1", "model-d8-lr0.003-tok614M", rows)
    records = read_metric_records([path])["r1"]
    assert len(records) == 3
    assert records[1]["train_loss"] == 1.0
    assert records[1]["val_loss"] == 0.5


def test_diverged_run_is_kept(tmp_path: Path) -> None:
    rows = _train_rows(range(0, 4), 1.0) + [
        {"step": 1, "val_loss": 3.0},
        {"step": 3, "val_loss": float("nan")},
    ]
    path = _write_jsonl(tmp_path / "x.jsonl", "r1", "model-d8-lr0.027-tok614M", rows)
    records = read_metric_records([path])["r1"]
    summary = summarize_run("r1", records, None)
    assert summary["diverged"] is True
    assert math.isnan(summary["final_val_loss"])
    assert summary["min_val_loss"] == 3.0


def test_same_name_different_run_id(tmp_path: Path) -> None:
    name = "model-d8-lr0.003-bs32-tok614M"
    a = _write_jsonl(tmp_path / "a.jsonl", "r1", name, _train_rows(range(2), 1.0))
    b = _write_jsonl(tmp_path / "b.jsonl", "r2", name, _train_rows(range(2), 1.0))
    grouped = read_metric_records([a, b])
    summaries = [summarize_run(run_id, recs, None) for run_id, recs in grouped.items()]
    assert sorted(s["run_id"] for s in summaries) == ["r1", "r2"]
    assert {s["run_name"] for s in summaries} == {name}


def test_config_from_run_name_when_no_metadata(tmp_path: Path) -> None:
    name = "model-d8-lr0.009-bs16-tok614M-wd0.3"
    path = _write_jsonl(tmp_path / "x.jsonl", "r1", name, _train_rows(range(2), 1.0))
    summary = summarize_run("r1", read_metric_records([path])["r1"], None)
    assert summary["depth"] == 8
    assert summary["learning_rate"] == 0.009
    assert summary["batch_size"] == 16
    assert summary["weight_decay"] == 0.3
    assert summary["lr_schedule"] == "linear"
    assert summary["beta1"] == 0.9


def test_beta_tokens_are_not_confused(tmp_path: Path) -> None:
    for name, beta1, beta2 in [
        ("model-d8-lr0.003-tok614M-b10.8", 0.8, 0.95),
        ("model-d8-lr0.003-tok614M-b0.999", 0.9, 0.999),
    ]:
        path = _write_jsonl(
            tmp_path / f"{name}.jsonl", name, name, _train_rows(range(1), 1.0)
        )
        summary = summarize_run(name, read_metric_records([path])[name], None)
        assert (summary["beta1"], summary["beta2"]) == (beta1, beta2)


def test_metadata_overrides_name_parsing(tmp_path: Path) -> None:
    name = "model-d8-lr0.003-tok614M"
    path = _write_jsonl(tmp_path / "x.jsonl", "r1", name, _train_rows(range(1), 1.0))
    metadata = {"learning_rate": 0.003, "batch_size": 64, "model_seed": 7}
    summary = summarize_run("r1", read_metric_records([path])["r1"], metadata)
    assert summary["model_seed"] == 7


def test_curve_frame_downsamples_train_keeps_val(tmp_path: Path) -> None:
    rows = _train_rows(range(100), 1.0) + [
        {"step": step, "val_loss": 0.5} for step in (3, 21, 47, 66, 99)
    ]
    path = _write_jsonl(tmp_path / "x.jsonl", "r1", "model-d8-lr0.003-tok614M", rows)
    frame = curve_frame(read_metric_records([path])["r1"], train_every=10)
    assert frame["train_loss"].notna().sum() == 10
    assert frame["val_loss"].notna().sum() == 5
    assert list(frame.columns) == ["step", "train_loss", "val_loss", "learning_rate"]


def test_rms_frame_parses_module_and_kind(tmp_path: Path) -> None:
    rows = [
        {
            "step": 0,
            "train_loss": 1.0,
            "logging/rms/model.layers.0.mlp/activation": 0.5,
            "logging/rms/model.layers.0.mlp/gradient": 0.01,
        }
    ]
    path = _write_jsonl(tmp_path / "x.jsonl", "r1", "model-d8-lr0.003-tok614M", rows)
    frame = rms_frame(read_metric_records([path])["r1"])
    assert set(frame["kind"]) == {"activation", "gradient"}
    assert set(frame["module"]) == {"model.layers.0.mlp"}
    assert list(frame.columns) == ["step", "module", "kind", "rms"]


def test_sync_skips_checkpoints_without_metadata(tmp_path: Path, monkeypatch) -> None:
    from book.tools import runs

    listing = {
        "/metrics": ["metrics/fc-1"],
        "/metrics/fc-1": ["metrics/fc-1/a.jsonl"],
        "/ckpts": ["ckpts/done", "ckpts/unfinished"],
        "/ckpts/done": ["ckpts/done/metadata.json", "ckpts/done/model.pt"],
        "/ckpts/unfinished": ["ckpts/unfinished/latest.pt"],
    }
    fetched: list[str] = []

    def fake_modal(*args: str) -> str:
        if args[0] == "ls":
            return json.dumps([{"filename": f} for f in listing[args[-1]]])
        fetched.append(args[2])
        Path(args[3]).write_text("{}")
        return ""

    monkeypatch.setattr(runs, "_modal", fake_modal)
    runs.sync_volume("vol", tmp_path)
    assert sorted(fetched) == ["/ckpts/done/metadata.json", "/metrics/fc-1/a.jsonl"]


def test_sync_refetches_files_written_after_the_cached_copy(
    tmp_path: Path, monkeypatch
) -> None:
    from book.tools import runs

    # A copy fetched while its run was still training must not be kept forever.
    modified = {
        "metrics/fc-1/partial.jsonl": "2026-12-07 22:39 CST",
        "metrics/fc-1/settled.jsonl": "2026-12-07 20:00 CST",
    }
    listing = {
        "/metrics": [{"filename": "metrics/fc-1"}],
        "/metrics/fc-1": [
            {"filename": name, "created_modified": stamp}
            for name, stamp in modified.items()
        ],
        "/ckpts": [],
    }
    downloaded_at = datetime(2026, 12, 7, 22, 39, 28).timestamp()
    for name in modified:
        cached = tmp_path / name
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text("{}")
        os.utime(cached, (downloaded_at, downloaded_at))
    fetched: list[str] = []

    def fake_modal(*args: str) -> str:
        if args[0] == "ls":
            return json.dumps(listing[args[-1]])
        fetched.append(args[2])
        Path(args[3]).write_text("{}")
        return ""

    monkeypatch.setattr(runs, "_modal", fake_modal)
    runs.sync_volume("vol", tmp_path)
    assert fetched == ["/metrics/fc-1/partial.jsonl"]


def test_compact_rms_keeps_block_level_modules_and_thins_steps() -> None:
    import pandas as pd

    from book.tools.runs import compact_rms

    modules = [
        "global",
        "model.embed_tokens",
        "lm_head",
        "model.layers.0",
        "model.layers.0.mlp",
        "model.layers.0.self_attn",
        "model.layers.0.mlp.down_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.self_attn.q_norm",
        "model.layers.0.mlp.gate_proj",
    ]
    rows = [
        {"step": step, "module": m, "kind": "activation", "rms": 1.0}
        for step in range(0, 1100, 100)
        for m in modules
    ]
    frame = compact_rms(pd.DataFrame(rows), every=500)
    assert sorted(frame["step"].unique()) == [0, 500, 1000]
    assert set(frame["module"]) == set(modules[:8])


def test_late_jitter_measures_step_noise_in_the_tail() -> None:
    # A smooth decline plus alternating +-0.04 noise only in the last 2000 steps.
    losses = [3.0 - 1e-5 * step for step in range(5000)]
    noisy = [
        loss + (0.04 if step % 2 else -0.04) if step >= 3000 else loss
        for step, loss in enumerate(losses)
    ]
    assert abs(late_jitter(noisy) - 0.04) < 0.002
    assert late_jitter(losses) < 1e-6
    assert math.isnan(late_jitter(losses[:100]))


def test_summary_reports_late_jitter(tmp_path: Path) -> None:
    rows = [
        {"step": step, "train_loss": 3.0 + (0.01 if step % 2 else -0.01)}
        for step in range(2100)
    ]
    path = _write_jsonl(tmp_path / "m.jsonl", "r1", "model-d8-tok614M", rows)
    records = read_metric_records([path])["r1"]
    summary = summarize_run("r1", records, None)
    assert abs(summary["late_jitter"] - 0.01) < 0.001


def test_unwritten_tail_of_a_live_log_is_ignored(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "x.jsonl", "r1", "model-d8", _train_rows(range(3), 3.0)
    )
    with path.open("ab") as handle:
        handle.write(b'{"v": 1, "kind": "met' + b"\x00" * 64)
    assert [row["step"] for row in read_metric_records([path])["r1"]] == [0, 1, 2]


def test_corrupt_line_inside_a_log_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    rows = _train_rows(range(2), 3.0)
    _write_jsonl(path, "r1", "model-d8", rows[:1])
    with path.open("a") as handle:
        handle.write("not json\n")
    _write_jsonl(tmp_path / "tail.jsonl", "r1", "model-d8", rows[1:])
    with path.open("a") as handle:
        handle.write((tmp_path / "tail.jsonl").read_text())
    with pytest.raises(json.JSONDecodeError):
        read_metric_records([path])
