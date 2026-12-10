"""Compress rl-alchemy runs into the small tables chapter 12 plots from.

    uv run python -m experiments.a7_rl.summarize --runs /path/to/rl-alchemy/runs

Reads every runs/<name>/{config.json, metrics.jsonl} and writes three CSV files
into book/rundata/a7/:

- runs.csv: one row per finished or cancelled run (`complete`), its key
  settings, the final (mean of the last three evaluations) and
  mean-over-training returns, and diagnostic medians.
- evals.csv: every evaluation row (env step, optimizer step `update`, and all
  eval_*/ema_* fields).
- diag.csv: per-update diagnostics, as medians over 50 equal-width bins of
  environment steps.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parents[2] / "book" / "rundata" / "a7"
CONFIG_KEYS = (
    "seed",
    "data_seed",
    "env_id",
    "lr",
    "batch_episodes",
    "weight_decay",
    "policy_lag",
    "surrogate",
    "importance_weights",
    "is_clip",
    "epochs_per_batch",
    "gamma",
    "kl_coef",
    "ema_decay",
    "init_from",
    "target_kl",
    "res_init",
    "entropy_coef",
    "entropy_coef_end",
    "init_log_std",
    "total_env_steps",
    "lr_schedule",
)
# Per-update diagnostics: median over all updates (or the second half).
MEDIAN_ALL = ("kl_update", "clip_frac")
MEDIAN_LATE = (
    "behavior_kl_start",
    "behavior_kl_end",
    "ratio_outside_clip_start",
    "ratio_max_start",
    "is_weight_max",
    "noise_scale",
    "grad_norm",
)
# Settled values: mean of the last ten updates that log them.
SETTLED = ("lr", "log_std", "param_norm", "kl_ref", "entropy")
DIAG_KEYS = (
    "surrogate_loss",
    "kl_update",
    "clip_frac",
    "lr",
    "log_std",
    "entropy",
    "param_norm",
    "grad_norm",
    "noise_scale",
    "behavior_kl_start",
    "behavior_kl_end",
    "ratio_outside_clip_start",
    "is_weight_max",
    "kl_ref",
    "train_length",
    "train_return",
    "train_true_return",
)
DIAG_BINS = 50


def load_rows(path: Path) -> list[dict]:
    """Rows of a metrics.jsonl file; NaN and infinities become None."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line, parse_constant=lambda _: None))
    return rows


def _finite(values: Sequence[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(v)]


def tail_mean(values: Sequence[float | None], last: int = 3) -> float:
    """Mean of the last `last` finite values (NaN if there are none)."""
    kept = _finite(values)[-last:]
    return sum(kept) / len(kept) if kept else math.nan


def _mean(values: Sequence[float | None]) -> float:
    kept = _finite(values)
    return sum(kept) / len(kept) if kept else math.nan


def _median(values: Sequence[float | None]) -> float:
    kept = _finite(values)
    return float(median(kept)) if kept else math.nan


def bin_series(
    x: Sequence[float], y: Sequence[float | None], bins: int, x_max: float
) -> tuple[list[float], list[float]]:
    """Medians of y in equal-width bins of x over [0, x_max); empty bins dropped."""
    width = x_max / bins
    groups: list[list[float]] = [[] for _ in range(bins)]
    for xi, yi in zip(x, y):
        if yi is None or not math.isfinite(yi):
            continue
        groups[min(int(xi // width), bins - 1)].append(float(yi))
    centers = [(i + 0.5) * width for i, g in enumerate(groups) if g]
    medians = [float(median(g)) for g in groups if g]
    return centers, medians


def _eval_prefixes(rows: list[dict]) -> list[str]:
    """Evaluation prefixes such as 'eval', 'eval_upright', 'ema'."""
    keys = {k for row in rows for k in row}
    prefixes = {
        k.removesuffix("_true_return")
        for k in keys
        if k.endswith("_true_return") and k.startswith(("eval", "ema"))
    }
    return sorted(prefixes)


def _tag(prefix: str) -> str:
    """'eval' -> '', 'eval_upright' -> '_upright', 'ema' -> '_ema'."""
    return "" if prefix == "eval" else "_" + prefix.removeprefix("eval_")


def summarize_run(rows: list[dict], config: dict) -> dict:
    """One runs.csv row: settings, returns and diagnostic medians."""
    hidden = config.get("hidden") or []
    out: dict = {
        "name": config.get("run_name"),
        "depth": len(hidden),
        "width": hidden[0] if hidden else None,
        "env_kwargs": json.dumps(config.get("env_kwargs") or {}, sort_keys=True),
    }
    out.update({k: config.get(k) for k in CONFIG_KEYS})
    for prefix in _eval_prefixes(rows):
        tag = _tag(prefix)
        for key, label in (("_true_return", "true"), ("_return", "proxy")):
            series = [r.get(prefix + key) for r in rows if prefix + key in r]
            out[f"final{tag}_{label}"] = tail_mean(series)
            out[f"mean{tag}_{label}"] = _mean(series)
        lengths = [r.get(prefix + "_length") for r in rows if prefix + "_length" in r]
        out[f"final{tag}_length"] = tail_mean(lengths)
        out[f"mean{tag}_length"] = _mean(lengths)
    late = rows[len(rows) // 2 :]
    for key in MEDIAN_ALL:
        out[f"median_{key}"] = _median([r.get(key) for r in rows])
    for key in MEDIAN_LATE:
        out[f"late_{key}"] = _median([r.get(key) for r in late])
    for key in SETTLED:
        out[f"settled_{key}"] = tail_mean([r.get(key) for r in rows], last=10)
    out["final_env_step"] = rows[-1]["env_step"] if rows else None
    out["updates"] = len(rows)
    return out


def _eval_rows(name: str, rows: list[dict]) -> list[dict]:
    keep = [r for r in rows if "eval_true_return" in r]
    return [
        {"name": name, "env_step": r["env_step"], "update": r.get("update")}
        | {k: v for k, v in r.items() if k.startswith(("eval", "ema_"))}
        for r in keep
    ]


def _diag_rows(name: str, rows: list[dict], x_max: float) -> list[dict]:
    steps = [r["env_step"] for r in rows]
    table: dict[float, dict] = {}
    for key in DIAG_KEYS:
        centers, medians = bin_series(
            steps, [r.get(key) for r in rows], DIAG_BINS, x_max
        )
        for c, m in zip(centers, medians):
            table.setdefault(c, {"name": name, "env_step": c})[key] = m
    return [table[c] for c in sorted(table)]


def _write(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(v) for k, v in row.items()})


def _fmt(value: object) -> object:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4g}"
    return "" if value is None else value


def summarize(runs_dir: Path, out: Path = OUT) -> int:
    out.mkdir(parents=True, exist_ok=True)
    summary, evals, diags = [], [], []
    for run in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        metrics, config_path = run / "metrics.jsonl", run / "config.json"
        complete = (run / "DONE").exists()
        if not (metrics.exists() and config_path.exists()):
            continue
        if not (complete or (run / "CANCELLED").exists()):
            continue
        rows, config = load_rows(metrics), json.loads(config_path.read_text())
        # Cancelled runs keep their partial metrics, flagged by complete=False.
        summary.append(summarize_run(rows, config) | {"complete": complete})
        evals += _eval_rows(run.name, rows)
        diags += _diag_rows(run.name, rows, float(config["total_env_steps"]))
    _write(out / "runs.csv", summary)
    _write(out / "evals.csv", evals)
    _write(out / "diag.csv", diags)
    return len(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(f"summarized {summarize(args.runs, args.out)} runs into {args.out}")


if __name__ == "__main__":
    main()
