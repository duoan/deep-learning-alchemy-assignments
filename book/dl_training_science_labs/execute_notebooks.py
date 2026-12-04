#!/usr/bin/env python3
"""Execute notebooks in fresh IPython processes and embed real rich outputs (tables + PNG plots)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def execute_one(path: Path) -> dict:
    import matplotlib

    matplotlib.use("module://matplotlib_inline.backend_inline")
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    path = Path(path).resolve()
    nb = json.loads(path.read_text())

    shell = InteractiveShell.instance()
    count = 0
    started = time.perf_counter()
    warnings: list[str] = []

    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        count += 1
        source = (
            "".join(cell["source"])
            if isinstance(cell["source"], list)
            else cell["source"]
        )
        with capture_output(display=True) as captured:
            result = shell.run_cell(source, store_history=True)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(
                f"{path.name} cell {i}: {result.error_before_exec or result.error_in_exec}\n"
                + captured.stdout
                + captured.stderr
            )
        cell["execution_count"] = count
        outputs = []
        if captured.stdout:
            outputs.append(
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": captured.stdout.splitlines(keepends=True),
                }
            )
        if captured.stderr:
            warnings.append(captured.stderr)
            outputs.append(
                {
                    "output_type": "stream",
                    "name": "stderr",
                    "text": captured.stderr.splitlines(keepends=True),
                }
            )
        for output in captured.outputs:
            outputs.append(
                {
                    "output_type": "display_data",
                    "data": output.data,
                    "metadata": output.metadata,
                }
            )
        cell["outputs"] = outputs

    metadata = nb.setdefault("metadata", {}).setdefault("training_science", {})
    metadata["verification_engine"] = (
        "IPython InteractiveShell in a fresh process; inline matplotlib"
    )
    metadata["verified_code_cells"] = count
    metadata["python_runtime"] = platform.python_version()

    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    return {
        "file": path.name,
        "lab_id": metadata.get("lab_id", "index"),
        "code_cells": count,
        "embedded_images": sum(
            "image/png" in o.get("data", {})
            for c in code_cells
            for o in c.get("outputs", [])
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "warnings": warnings,
        "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pattern", default="*.ipynb")
    args = parser.parse_args()

    if args.one:
        print(json.dumps(execute_one(args.one), ensure_ascii=False))
        return

    paths = sorted((ROOT / "notebooks").glob(args.pattern))
    results = []

    def task(path: Path) -> dict:
        process = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--one", str(path)],
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ, "PYTHONHASHSEED": "0"},
        )
        if process.returncode:
            raise RuntimeError(
                f"Notebook failed: {path.name}\n{process.stdout}\n{process.stderr}"
            )
        value = json.loads(process.stdout)
        if process.stderr:
            value["process_stderr"] = process.stderr
        return value

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(task, p): p for p in paths}
        for future in as_completed(futures):
            value = future.result()
            results.append(value)
            print(
                f"PASS {value['file']} ({value['code_cells']} code cells, {value['embedded_images']} plots)",
                flush=True,
            )

    results.sort(key=lambda x: x["file"])
    report = {
        "engine": "fresh subprocess + IPython InteractiveShell",
        "hosted_colab_executed": False,
        "notebook_count": len(results),
        "code_cells": sum(v["code_cells"] for v in results),
        "embedded_images": sum(v["embedded_images"] for v in results),
        "elapsed_seconds": time.perf_counter() - started,
        "results": results,
    }
    (ROOT / "docs/notebook_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"Verified {len(results)} notebooks, {report['code_cells']} code cells, {report['embedded_images']} embedded plots in {report['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
