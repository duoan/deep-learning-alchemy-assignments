#!/usr/bin/env python3
"""Run a chapter laboratory and preserve its numerical evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def module_for(volume):
    return importlib.import_module(f"experiments.volume{volume}")


def parse_lab(text):
    import re

    match = re.fullmatch(r"V([1-4])-(\d{2})", text.upper())
    if not match:
        raise argparse.ArgumentTypeError("Use a lab ID such as V1-14")
    volume, chapter = map(int, match.groups())
    if chapter not in module_for(volume).REGISTRY:
        raise argparse.ArgumentTypeError(f"Unknown chapter: {text}")
    return volume, chapter


def parse_override(items):
    result = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected key=value, got {item!r}")
        key, raw = item.split("=", 1)
        if key in result:
            raise ValueError(f"Duplicate parameter: {key}")
        try:
            result[key] = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Use a JSON value for {key}: {raw}") from exc
    return result


def validate_result(result, directory):
    fields = {
        "lab_id",
        "title",
        "seed",
        "parameters",
        "metrics",
        "checks",
        "artifacts",
        "scope",
    }
    missing = fields - result.keys()
    if missing:
        raise ValueError(f"Missing result fields: {missing}")
    if not result["checks"]:
        raise ValueError("A lab must include meaningful checks")
    for check in result["checks"]:
        if (
            not {"name", "passed", "observed", "expected"} <= check.keys()
            or type(check["passed"]) is not bool
        ):
            raise ValueError(f"Malformed check: {check}")
    for filename in result["artifacts"]:
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise ValueError(f"Missing or unsafe artifact: {filename}")
    json.dumps(result, allow_nan=False)


def execute(volume, chapter, seed, output_root, overrides=None):
    module = module_for(volume)
    label = f"V{volume}-{chapter:02d}"
    directory = Path(output_root) / label
    started = time.perf_counter()
    result = module.run(chapter, seed, directory, overrides)
    validate_result(result, directory)
    result["execution"] = dict(
        elapsed_seconds=time.perf_counter() - started,
        python=platform.python_version(),
        source_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        backend="CPU / NumPy-SciPy; not a GPU or distributed training benchmark",
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    failed = [check for check in result["checks"] if not check["passed"]]
    print(
        f"{label} {'PASS' if not failed else 'FAIL'}  {len(result['checks']) - len(failed)}/{len(result['checks'])} checks  "
        f"{result['execution']['elapsed_seconds']:.2f}s"
    )
    for item in failed:
        print("  ", item["name"], item["observed"], "expected", item["expected"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--lab", type=parse_lab)
    choice.add_argument("--volume", type=int, choices=range(1, 5))
    choice.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.set and not args.lab:
        parser.error("--set must target one --lab; parameters are chapter-specific")
    overrides = parse_override(args.set)
    labs = (
        [args.lab]
        if args.lab
        else [
            (v, c)
            for v in ([args.volume] if args.volume else range(1, 5))
            for c in module_for(v).REGISTRY
        ]
    )
    results = [execute(v, c, args.seed, args.out, overrides) for v, c in labs]
    summary = dict(
        lab_count=len(results),
        check_count=sum(len(r["checks"]) for r in results),
        passed_checks=sum(c["passed"] for r in results for c in r["checks"]),
        seed=args.seed,
        results=[
            dict(
                lab_id=r["lab_id"],
                checks=len(r["checks"]),
                passed=all(c["passed"] for c in r["checks"]),
                elapsed_seconds=r["execution"]["elapsed_seconds"],
                source_sha256=r["execution"]["source_sha256"],
            )
            for r in results
        ],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return 0 if summary["passed_checks"] == summary["check_count"] else 1


if __name__ == "__main__":
    sys.exit(main())
