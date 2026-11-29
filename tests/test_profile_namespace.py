"""The requested profile package must not break Python's standard profilers."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "imports", ["import profile; import cProfile", "import cProfile; import profile"]
)
def test_project_namespace_preserves_both_standard_profilers(tmp_path, imports):
    output = tmp_path / "cpu.pstats"
    script = f"""{imports}
from profile.pytorch import training_profiler
import pstats
import torch
profiler = cProfile.Profile()
profiler.run("sum(range(100))")
assert profiler.getstats()
profile.runctx("sum(range(100))", {{}}, {{}}, {str(output)!r})
assert pstats.Stats({str(output)!r}).total_calls > 0
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_standard_profile_cli_remains_available():
    result = subprocess.run(
        [sys.executable, "-m", "profile", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "scriptfile" in result.stdout
