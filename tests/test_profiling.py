"""Real CPU profiler smoke tests and output/input safety checks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_profile(output: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "profiling.benchmark",
            "--model",
            "d4",
            "--batch-size",
            "1",
            "--sequence-length",
            "8",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--warmup",
            "1",
            "--measure-steps",
            "1",
            "--profile-steps",
            "1",
            "--output",
            str(output),
            "--metrics-backend",
            "none",
            *extra,
        ],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_profile_exports_real_training_trace_and_separate_timing(tmp_path):
    output = tmp_path / "profile"
    result = run_profile(output)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["device"] == "cpu"
    assert summary["compiled"] is False
    assert summary["mean_step_ms"] > 0
    assert summary["tokens_per_second"] > 0
    assert summary["cuda_peak_allocated_bytes"] is None
    assert summary["measure_steps"] == summary["profile_steps"] == 1
    trace = json.loads((output / "trace.json").read_text())
    names = {event.get("name") for event in trace["traceEvents"]}
    assert {
        "train/forward_loss",
        "train/backward",
        "train/clip_grad_norm",
        "train/optimizer_step",
    } <= names
    assert "aten::" in (output / "operators.txt").read_text()


def test_profile_refuses_to_overwrite_output(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "summary.json"
    sentinel.write_text("keep me")
    result = run_profile(output)
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert sentinel.read_text() == "keep me"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--warmup", "0"),
        ("--measure-steps", "0"),
        ("--profile-steps", "0"),
        ("--sequence-length", "1"),
    ],
)
def test_profile_rejects_invalid_measurement_inputs(tmp_path, flag, value):
    output = tmp_path / "invalid"
    result = run_profile(output, flag, value)
    assert result.returncode != 0
    assert "must be" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("detailed", [False, True])
def test_training_profiler_only_collects_shapes_and_memory_when_requested(
    tmp_path, detailed
):
    import torch
    from trainxray.pytorch import training_profiler

    value = torch.randn(4, 4, requires_grad=True)
    with training_profiler(
        tmp_path, "cpu", wait=0, warmup=1, active=1, detailed=detailed
    ) as profiler:
        for _ in range(2):
            (value @ value).square().sum().backward()
            value.grad = None
            profiler.step()
    trace = json.loads(next(tmp_path.glob("profiler/*/*.trace.json")).read_text())
    events = trace["traceEvents"]
    assert any(e.get("name") == "aten::mm" for e in events)
    shapes = [
        e.get("args", {}).get("Input Dims")
        for e in events
        if e.get("name") == "aten::mm"
    ]
    assert any(bool(shape) for shape in shapes) == detailed
    assert any(e.get("name") == "[memory]" for e in events) == detailed
