#!/usr/bin/env python3
"""Run every supplied CPU experiment, preserving complete logs.

Every experiment defines its own numerical or statistical checks. A zero
return code is evidence that those checks passed, not that any real-world
training recipe has been validated. Re-running overwrites the same JSONs and
figures; copy the package first if you want to preserve the delivered values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = [
    ("v1_nqm", "vol1/research/nqm_verify.py", ["--out-dir", "vol1/research"]),
    ("v1_decay", "vol1/research/decay_verify.py", []),
    ("v1_matrix", "vol1/research/matrix_verify.py", []),
    ("v1_transfer", "vol1/research/transfer_verify.py", []),
    ("v2_geometry", "vol2/research/verify_vol2.py", []),
    ("v3_structure", "vol3/research/verify_vol3.py", []),
    ("v4_generalization_rl", "vol4/research/verify_vol4.py", []),
    ("integrated_examples", "shared/integrated_examples.py", []),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=[x[0] for x in EXPERIMENTS])
    args = parser.parse_args()
    destination = ROOT / "verification"
    destination.mkdir(exist_ok=True)
    results = []
    env = os.environ.copy()
    # Small dense matrices are more reproducible and much cheaper with one
    # BLAS thread here. This is not a performance benchmark.
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    for name, script, arguments in EXPERIMENTS:
        if args.only and name not in args.only:
            continue
        print("Running " + name + " ...", flush=True)
        script_path = ROOT / script
        began = time.perf_counter()
        log_path = destination / (name + ".log")
        with log_path.open("wb") as output:
            done = subprocess.run(
                [sys.executable, str(script_path), *arguments],
                cwd=ROOT,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        elapsed = time.perf_counter() - began
        results.append(
            dict(
                name=name,
                script=script,
                return_code=done.returncode,
                elapsed_seconds=elapsed,
                script_sha256=hashlib.sha256(script_path.read_bytes()).hexdigest(),
                log=str(log_path.relative_to(ROOT)),
            )
        )
        print(f"{name}: exit={done.returncode}, elapsed={elapsed:.2f}s", flush=True)
        if done.returncode:
            print(
                "\n".join(log_path.read_text(errors="replace").splitlines()[-60:]),
                file=sys.stderr,
            )
            break
    report = dict(
        executed_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        evidence="CPU synthetic experiments and deterministic calculations; elapsed times are execution records, not training benchmarks",
        all_selected_passed=bool(results)
        and all(x["return_code"] == 0 for x in results),
        expected_selected_count=len(args.only or EXPERIMENTS),
        results=results,
    )
    name = (
        "experiment_verification.json"
        if not args.only
        else "experiment_verification_subset.json"
    )
    (destination / name).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return (
        0
        if report["all_selected_passed"]
        and len(results) == report["expected_selected_count"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
