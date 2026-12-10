"""Fetch the book's A5 run metrics from the Modal volume and compact them.

Reads the launch records written by ``book_runs`` (run name and Modal call
ID), downloads each call's Trackio JSONL from ``/metrics/<call_id>/``, and
writes small CSVs for the chapter 9 figures:

* ``book/rundata/a5/runs.csv``: one row per run (final loss, steps, counts).
* ``book/rundata/a5/curves/<run_name>.csv``: validation loss and thinned train loss.

Usage::

    uv run python -m experiments.a5_capacity.book_fetch
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from book.tools.runs import curve_frame, read_metric_records

from .book_runs import GROUPS

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "cache" / "a5_capacity"
OUT = REPO / "book" / "rundata" / "a5"


def launches(cache: Path = CACHE) -> dict[str, str]:
    """Latest Modal call ID for each run name."""
    calls: dict[str, str] = {}
    for path in sorted(cache.glob("launches*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                calls[record["run_name"]] = record["call_id"]
    return calls


def _complete_lines(text: str) -> list[str]:
    """JSON lines that parse; a running job can leave a partial last line."""
    kept = []
    for line in text.splitlines():
        try:
            json.loads(line)
        except json.JSONDecodeError:
            continue
        kept.append(line)
    return kept


def download(call_id: str, cache: Path = CACHE) -> list[Path]:
    import modal

    from modal_utils import MODAL_ENVIRONMENT, VOLUME_NAME

    volume = modal.Volume.from_name(VOLUME_NAME, environment_name=MODAL_ENVIRONMENT)
    folder = cache / "metrics" / call_id
    folder.mkdir(parents=True, exist_ok=True)
    try:
        entries = volume.listdir(f"/metrics/{call_id}")
    except (FileNotFoundError, modal.exception.NotFoundError):
        return []
    paths = []
    for entry in entries:
        if not entry.path.endswith(".jsonl"):
            continue
        local = folder / Path(entry.path).name
        data = b"".join(volume.read_file(entry.path))
        local.write_text("\n".join(_complete_lines(data.decode(errors="replace"))))
        paths.append(local)
    return sorted(paths)


def counts(run_name: str) -> dict[str, Any]:
    """Stored parameters and the analytic training FLOPs of a run's model."""
    import torch

    from model_io import resolve_model_builder
    from modeling import AutoregressiveLM

    from .p1_depth_width import training_flops

    configs = {cfg.run_name: cfg for group in GROUPS.values() for cfg in group()}
    cfg = configs.get(run_name)
    if cfg is None or cfg.model_config is None:
        return {}
    builder = resolve_model_builder(cfg.model_builder) or AutoregressiveLM
    with torch.device("meta"):
        model = builder(cfg.model_config, **cfg.model_builder_kwargs)
    unique = {id(p): p.numel() for p in model.parameters()}
    shape = cfg.model_config
    tokens = cfg.num_train_sequences * 1024
    flops = training_flops(shape, tokens)
    # A top-k MoE runs k full-size SwiGLU experts per token instead of one.
    router = cfg.model_builder_kwargs.get("router") or {}
    extra_experts = int(router.get("top_k", 1)) - 1
    mlp = 3 * shape.hidden_size * shape.intermediate_size * shape.num_hidden_layers
    flops += 6 * extra_experts * mlp * tokens
    return dict(
        depth=shape.num_hidden_layers,
        width=shape.hidden_size,
        parameters=sum(unique.values()),
        train_flops=flops,
    )


def summarize(run_name: str, call_id: str, records: list[dict[str, Any]]) -> dict:
    val = [r["val_loss"] for r in records if "val_loss" in r]
    train = [r["train_loss"] for r in records if "train_loss" in r]
    finite = [v for v in val if isinstance(v, float) and math.isfinite(v)]
    return dict(
        run_name=run_name,
        call_id=call_id,
        final_val_loss=val[-1] if val else math.nan,
        min_val_loss=min(finite) if finite else math.nan,
        diverged=any(not math.isfinite(v) for v in val + train),
        finished=any("timing/finished" in r for r in records),
        steps_completed=max((r["step"] for r in records), default=-1) + 1,
    )


def _short(name: str) -> str:
    """Drop the shared recipe suffix: a5-loop-r2-d8-w512-lr0.003 -> loop-r2."""
    if name.startswith("model-d8"):
        return "dense"
    return name.removeprefix("a5-").removesuffix("-d8-w512-lr0.003")


def write_measurements(measure: dict[str, Any], out: Path = OUT) -> None:
    """Flatten ``book_measure`` output into one small CSV per diagnostic."""
    frames: dict[str, list[dict[str, Any]]] = {
        "energy": [],
        "routers": [],
        "passes": [],
        "signals": [],
        "switch": [],
    }
    for name, row in measure.get("energy", {}).items():
        frames["energy"].append(dict(run=_short(name), **row))
    for name, row in measure.get("routers", {}).items():
        for protocol in ("course", "large"):
            for layer, stats in enumerate(row.get(protocol) or [], start=1):
                stats = {k: v for k, v in stats.items() if k != "loads"}
                frames["routers"].append(
                    dict(run=_short(name), protocol=protocol, layer=layer, **stats)
                )
    for name, values in measure.get("passes", {}).items():
        for passes, nll in values.items():
            frames["passes"].append(
                dict(run=_short(name), eval_passes=int(passes), nll=nll)
            )
    for name, signals in measure.get("signals", {}).items():
        for signal in signals:
            frames["signals"].append(dict(run=_short(name), **signal))
    for name, events in measure.get("switch", {}).items():
        for event in events:
            frames["switch"].append(dict(run=_short(name), **event))
    for key, rows in frames.items():
        if rows:
            pd.DataFrame(rows).to_csv(
                out / f"{key}.csv", index=False, float_format="%.6g"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached JSONL.")
    parser.add_argument(
        "--measure", help="Only flatten a book_measure JSON into diagnostic CSVs."
    )
    args = parser.parse_args()
    if args.measure:
        write_measurements(json.loads(Path(args.measure).read_text()))
        return
    rows = []
    (OUT / "curves").mkdir(parents=True, exist_ok=True)
    for run_name, call_id in sorted(launches().items()):
        if args.offline:
            paths = sorted((CACHE / "metrics" / call_id).glob("*.jsonl"))
        else:
            paths = download(call_id)
        grouped = read_metric_records(paths)
        records = max(grouped.values(), key=len) if grouped else []
        row = summarize(run_name, call_id, records)
        row.update(counts(run_name))
        rows.append(row)
        if records:
            every = 1 if "spam" in run_name else 50
            curve_frame(records, train_every=every).to_csv(
                OUT / "curves" / f"{run_name}.csv", index=False, float_format="%.6g"
            )
        print(
            f"{run_name}: steps={row['steps_completed']} "
            f"final={row['final_val_loss']} finished={row['finished']}"
        )
    pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
