"""Compact the book's A4 metrics and probe JSON into small CSVs.

    uv run python -m experiments.a4_stability.book_rundata METRICS_DIR PROBE_DIR

METRICS_DIR holds the per-call JSONL metric files copied from the Modal volume
(any nesting); PROBE_DIR holds book_measure's per-run JSON. Everything is
written to book/rundata/a4/, which the chapter 7 and 8 figure scripts read.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .book_measure import parse_run_name
from .sweeps import VARIANTS

OUT = Path(__file__).resolve().parents[2] / "book" / "rundata" / "a4"
# Per-token curves are kept for initialization and the trained model only.
PER_TOKEN_STAGES = ("init", "final")


def sample_positions(length, every=32, edge=4):
    """Positions kept for per-token curves: both ends densely, the rest sparsely."""
    keep = set(range(min(edge, length))) | set(range(max(0, length - edge), length))
    keep |= set(range(0, length, every))
    return sorted(keep)


def read_metric_records(paths):
    """Group metric records by run id, merging records that share a step.

    Files still being written can end in a partial line; such lines are skipped.
    For a repeated (step, key) pair the later value wins, as after a resume.
    """
    merged = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("kind", "metric") != "metric":
                continue
            metrics = record.get("metrics") or {}
            step = record.get("step", metrics.get("step"))
            if step is None:
                continue
            steps = merged.setdefault(record["run_id"], {})
            row = steps.setdefault(int(step), {"run_name": record.get("run")})
            row.update(metrics)
            row["step"] = int(step)
    return {run: [steps[s] for s in sorted(steps)] for run, steps in merged.items()}


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def run_table(records_by_run, total_steps=9375):
    """One row per finished or diverged run; cancelled partial runs are dropped."""
    rows, curves = [], []
    for records in records_by_run.values():
        name = next((r["run_name"] for r in records if r.get("run_name")), None)
        if name is None or not name.startswith("a4-"):
            continue
        variant, lr = parse_run_name(name)
        evals = [(r["step"], r["val_loss"]) for r in records if "val_loss" in r]
        train = [r["train_loss"] for r in records if "train_loss" in r]
        last_step = max(r["step"] for r in records)
        final = evals[-1][1] if evals else math.nan
        finite = [v for _, v in evals if _finite(v)]
        diverged = not _finite(final) or not all(_finite(v) for v in train)
        if last_step + 1 < total_steps and not diverged:
            continue
        rows.append(
            dict(
                run=name,
                variant=variant,
                problem=VARIANTS[variant].problem,
                family="transformer" if variant.startswith("d8") else "rnn",
                learning_rate=lr,
                final_val_loss=final,
                min_val_loss=min(finite) if finite else math.nan,
                diverged=diverged,
                steps=last_step + 1,
            )
        )
        curves += [dict(run=name, step=s, val_loss=v) for s, v in evals]
    table = pd.DataFrame(rows).sort_values(["problem", "variant", "learning_rate"])
    return table, pd.DataFrame(curves)


def depth_rows(run, stage, stats):
    rows = []
    for objective in ("full", "last"):
        for index, row in enumerate(stats[objective]["depth"]):
            rows.append(dict(run=run, stage=stage, objective=objective, index=index))
            rows[-1].update(row)
    return rows


def temporal_rows(run, stage, stats):
    """Per-position recurrent-state statistics for the first and last layers."""
    rows = []
    for objective in ("full", "last"):
        block = stats[objective]
        layers = len(block["hidden_gradient_rms"])
        for layer, grads in enumerate(block["hidden_gradient_rms"]):
            if layer not in (0, layers - 1):
                continue
            states = block["hidden_rms"][layer]
            saturated = block["fraction_abs_gt_095"][layer]
            for t in sample_positions(len(grads)):
                rows.append(
                    dict(
                        run=run,
                        stage=stage,
                        objective=objective,
                        layer=layer + 1,
                        t=t,
                        gradient_rms=grads[t],
                        hidden_rms=states[t],
                        saturated=saturated[t],
                    )
                )
    return rows


def embedding_rows(run, stage, stats):
    rows = []
    for objective, values in stats["embedding_gradient"].items():
        rows += [
            dict(run=run, stage=stage, objective=objective, t=t, gradient_rms=values[t])
            for t in sample_positions(len(values))
        ]
    return rows


def attention_rows(run, stage, stats):
    """Per layer and query position: head-mean masses; per head: query-mean."""
    by_query, by_head = [], []
    for layer, (name, summary) in enumerate(stats.get("attention", {}).items()):
        first = np.array(summary["first_mass"])  # (heads, queries)
        self_mass = np.array(summary["self_mass"])
        lag = np.array(summary["mean_lag"])
        for q, position in enumerate(summary["query_positions"]):
            by_query.append(
                dict(
                    run=run,
                    stage=stage,
                    layer=layer + 1,
                    query=position,
                    first_mass=first[:, q].mean(),
                    self_mass=self_mass[:, q].mean(),
                    uniform=summary["uniform_first_self"][q],
                    mean_lag=lag[:, q].mean(),
                )
            )
        # Late queries, where uniform attention would put < 2% on the first token.
        late = np.array(summary["query_positions"]) >= 64
        for head in range(first.shape[0]):
            by_head.append(
                dict(
                    run=run,
                    stage=stage,
                    layer=layer + 1,
                    head=head + 1,
                    first_mass=first[head, late].mean(),
                    self_mass=self_mass[head, late].mean(),
                    uniform=np.mean(np.array(summary["uniform_first_self"])[late]),
                    mean_lag=lag[head, late].mean(),
                )
            )
    return by_query, by_head


def routing_rows(run, stage, stats):
    rows = []
    for name, weights in stats.get("routing", {}).items():
        router = int(name.split(".")[1])
        rows += [
            dict(run=run, stage=stage, router=router, source=i, weight=w)
            for i, w in enumerate(weights)
        ]
    return rows


def mix_weight_rows(run, stage, stats):
    """Learned mixing weights; router j reads the embedding and j branch outputs."""
    rows = []
    for name, weights in stats.get("mix_weights", {}).items():
        router = int(name.split(".")[1])
        rows += [
            dict(run=run, stage=stage, router=router, source=i, weight=w)
            for i, w in enumerate(weights[: router + 1])
        ]
    return rows


def gate_rows(run, stage, stats):
    rows = []
    for gate, entry in stats.get("gates", {}).items():
        row = dict(run=run, stage=stage, gate=gate)
        row.update({k: v for k, v in entry.items() if k != "histogram"})
        row.update({f"bin{i:02d}": v for i, v in enumerate(entry["histogram"])})
        rows.append(row)
    return rows


def temporal_cosine_rows(run, stage, stats):
    """Lagged cosines of recurrent states per layer; layer 0 is the readout input."""
    rows = [
        dict(run=run, stage=stage, layer=layer + 1, lag=int(lag), cosine=value)
        for layer, lags in enumerate(stats.get("temporal_cosine", []))
        for lag, value in lags.items()
    ]
    rows += [
        dict(run=run, stage=stage, layer=0, lag=int(lag), cosine=value)
        for lag, value in stats.get("readout_lag_cosine", {}).items()
    ]
    return rows


def context_rows(run, stats):
    context = stats.get("context")
    if not context:
        return []
    return [
        dict(run=run, keep=int(keep), increase=v["mean"], sem=v["sem"])
        for keep, v in context["increase"].items()
    ] + [dict(run=run, keep=1023, increase=0.0, sem=0.0)]


def write(frame, name, digits=5):
    if frame.empty:
        return
    for column in frame.columns:
        if frame[column].dtype.kind == "f":
            frame[column] = frame[column].map(
                lambda v: float(f"{v:.{digits}g}") if _finite(v) else v
            )
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False)


def main(metrics_dir, probe_dir):
    records = read_metric_records(sorted(Path(metrics_dir).rglob("*.jsonl")))
    runs, curves = run_table(records)
    write(runs, "runs.csv")
    write(curves, "curves.csv")
    tables = {
        name: []
        for name in (
            "depth",
            "temporal",
            "embedding_gradient",
            "attention_query",
            "attention_head",
            "routing",
            "mix_weights",
            "gates",
            "temporal_cosine",
            "context",
        )
    }
    for path in sorted(Path(probe_dir).glob("a4-*.json")):
        result = json.loads(path.read_text())
        run = result["run"]
        for stage, stats in result["stages"].items():
            tables["depth"] += depth_rows(run, stage, stats)
            if stage in PER_TOKEN_STAGES:
                tables["temporal"] += temporal_rows(run, stage, stats)
                tables["embedding_gradient"] += embedding_rows(run, stage, stats)
            # Per-query rows only matter for the trained baseline's sink plot.
            by_query, by_head = attention_rows(run, stage, stats)
            if run == "a4-d8-lr0.003":
                tables["attention_query"] += by_query
            tables["attention_head"] += by_head
            tables["routing"] += routing_rows(run, stage, stats)
            tables["mix_weights"] += mix_weight_rows(run, stage, stats)
            tables["gates"] += gate_rows(run, stage, stats)
            tables["temporal_cosine"] += temporal_cosine_rows(run, stage, stats)
            if stage == "final":
                tables["context"] += context_rows(run, stats)
    for name, rows in tables.items():
        write(pd.DataFrame(rows), f"{name}.csv")
    print(runs.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
