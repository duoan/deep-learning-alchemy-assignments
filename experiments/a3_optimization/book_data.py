"""Compact the A3 runs of book_core into the small files that chapters 5 and 6 read.

    uv run python -m experiments.a3_optimization.book_data fetch CALL_ID [CALL_ID ...]
    uv run python -m experiments.a3_optimization.book_data compact

`fetch` copies the metrics JSONL of the given Modal training calls into
cache/a3_book/metrics/. `compact` reads that cache, the P1 connectivity JSON
and the P4 Hessian results under results/, and writes CSV files to
book/rundata/a3/.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "cache" / "a3_book"
RESULTS = Path(__file__).resolve().parent / "results"
OUT = REPO_ROOT / "book" / "rundata" / "a3"
VOLUME = "volume-dl_alchemy"

_LR = re.compile(r"-lr([\d.]+(?:e-?\d+)?)-")
_FORK = re.compile(r"-fork(\d+)-")


# ---------- analysis helpers ----------


def connectivity_table(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """One row per (learning rate, x, y) cell of the P1 grid.

    best is the better endpoint, average the midpoint of the interpolation, and
    barrier = L(midpoint) - mean of the two endpoint losses.
    """
    out = []
    for row in rows:
        run = row["run_a"]
        lr_match = _LR.search(run)
        fork = _FORK.search(run)
        assert lr_match is not None, run
        x = int(fork[1]) if fork else 0
        alphas = list(row["alphas"])
        losses = list(row["interpolation"])
        ends = (losses[0], losses[-1])
        mid = losses[alphas.index(0.5)]
        out.append(
            {
                "learning_rate": float(lr_match[1]),
                "x": x,
                "y": int(row["step_a"]) - x,
                "loss_a": ends[0],
                "loss_b": ends[1],
                "best": min(ends),
                "ensemble": row["ensemble"],
                "average": mid,
                "barrier": mid - sum(ends) / 2,
                **{f"interp_{a:g}": v for a, v in zip(alphas, losses)},
            }
        )
    return pd.DataFrame(out)


def regret(run: pd.Series, reference: pd.Series) -> pd.Series:
    """run - reference on the steps both curves share."""
    shared = run.index.intersection(reference.index)
    return run.loc[shared] - reference.loc[shared]


def interpolate_at(curve: pd.Series, step: float) -> float:
    """Linear interpolation of a curve (indexed by step) at one step."""
    return float(np.interp(step, curve.index.to_numpy(float), curve.to_numpy(float)))


def first_crossing(
    steps: Sequence[float], values: Sequence[float], threshold: float
) -> float | None:
    """First step whose value exceeds the threshold, or None."""
    return next((s for s, v in zip(steps, values) if v > threshold), None)


def within_block_fraction(per_probe: np.ndarray) -> float:
    """Share of ||H||_F^2 inside the diagonal blocks, from [probe, block, block] energies."""
    energy = np.asarray(per_probe, float).mean(axis=0)
    return float(np.trace(energy) / energy.sum())


def random_partition_fraction(sizes: Sequence[int]) -> float:
    """Expected within-block share of ||H||_F^2 for a random split into blocks of these sizes.

    A random partition puts any two coordinates in the same block with
    probability sum_b (d_b / d)^2, whatever the matrix.
    """
    d = float(sum(sizes))
    return float(sum((s / d) ** 2 for s in sizes))


def symlog(x: np.ndarray, linthresh: float) -> np.ndarray:
    """Symmetric log: linear within +-linthresh, log10 beyond it."""
    x = np.asarray(x, float)
    scaled = np.abs(x) / linthresh
    return np.sign(x) * np.where(
        scaled <= 1, scaled, 1 + np.log10(np.maximum(scaled, 1))
    )


# ---------- fetching ----------


def fetch(call_ids: Sequence[str]) -> None:
    target = CACHE / "metrics"
    target.mkdir(parents=True, exist_ok=True)
    for call_id in call_ids:
        if not re.fullmatch(r"fc-[A-Za-z0-9]+", call_id):
            raise SystemExit(f"Not a Modal call ID: {call_id!r}")
        command = [sys.executable, "-m", "modal", "volume", "get", VOLUME]
        command += [f"/metrics/{call_id}", str(target), "--force"]
        done = subprocess.run(command, capture_output=True, text=True)
        print(call_id, "ok" if done.returncode == 0 else done.stderr.strip()[-200:])
        for path in (target / call_id).glob("*.jsonl"):
            # A run that is still training can leave a half-written last line.
            path.write_text("".join(complete_json_lines(path.read_text())))


def complete_json_lines(text: str) -> list[str]:
    """The lines of a JSONL text that parse, each ending in a newline."""
    keep = []
    for line in text.splitlines():
        try:
            json.loads(line)
        except json.JSONDecodeError:
            continue
        keep.append(line + "\n")
    return keep


def load_metrics() -> dict[str, list[dict[str, Any]]]:
    """Records per run name, merged over every cached metrics file."""
    from book.tools.runs import read_metric_records

    grouped = read_metric_records(sorted((CACHE / "metrics").glob("*/*.jsonl")))
    by_name: dict[str, list[dict[str, Any]]] = {}
    for records in grouped.values():
        name = next((r["run_name"] for r in records if r.get("run_name")), None)
        if name is not None:
            # Later calls of the same run (resumes) replace earlier ones.
            by_name[name] = records
    return by_name


# ---------- compaction ----------


def _write(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV, or remove a stale one when there is nothing to write."""
    if frame.empty:
        path.unlink(missing_ok=True)
        print(f"skip {path.name}: no rows")
        return
    frame.to_csv(path, index=False, float_format="%.6g")


def _bin_mean(steps: np.ndarray, values: np.ndarray, width: int) -> pd.DataFrame:
    bins = steps // width
    frame = pd.DataFrame({"bin": bins, "step": steps, "value": values})
    out = frame.groupby("bin").agg(step=("step", "mean"), value=("value", "mean"))
    return out.reset_index(drop=True)


def compact_p1(out: Path) -> None:
    path = RESULTS / "book-mode-connectivity.json"
    if not path.exists():
        print(f"skip P1: {path} missing")
        return
    table = connectivity_table(json.loads(path.read_text()))
    table = table.sort_values(["learning_rate", "x", "y"])
    table.round(5).to_csv(out / "p1_cells.csv", index=False)


def _p2_labels() -> dict[str, str]:
    from experiments.a3_optimization.book_core import P2_QUIZ_RUNS, P2_RUNS
    from train import training_run_name

    labels = [
        "constant",
        "linear",
        "cosine",
        "wsd0.2",
        "dip_deep",
        "dip_shallow",
        "invsqrt",
        "sgdr",
        "linear_25pct",
        "linear_50pct",
        "constant_lr0.0015",
        "constant_lr0.006",
        "wsd0.5",
    ]
    runs = P2_RUNS + P2_QUIZ_RUNS
    return {training_run_name(c): label for c, label in zip(runs, labels, strict=True)}


def compact_p2(metrics: dict[str, list[dict[str, Any]]], out: Path) -> None:
    curves, finals = [], []
    for name, label in _p2_labels().items():
        records = metrics.get(name)
        if not records:
            print(f"skip P2 {label}: no metrics for {name}")
            continue
        evals = [r for r in records if "val_loss" in r]
        for r in evals:
            curves.append(
                {
                    "run": label,
                    "update": r["step"] + 1,
                    "kind": "eval",
                    "val_loss": r["val_loss"],
                    "val_ema0.99_loss": r.get("val_ema0.99_loss", math.nan),
                    "val_ema0.999_loss": r.get("val_ema0.999_loss", math.nan),
                }
            )
        train = [r for r in records if "train_loss" in r]
        steps = np.array([r["step"] for r in train])
        binned = _bin_mean(steps, np.array([r["train_loss"] for r in train]), 25)
        lrs = _bin_mean(steps, np.array([r["learning_rate"] for r in train]), 25)
        for (_, b), (_, lr) in zip(binned.iterrows(), lrs.iterrows()):
            curves.append(
                {
                    "run": label,
                    "update": b["step"] + 1,
                    "kind": "train",
                    "train_loss": b["value"],
                    "learning_rate": lr["value"],
                }
            )
        last = evals[-1] if evals else {}
        finals.append(
            {
                "run": label,
                "updates": max(steps) + 1 if len(steps) else 0,
                "final_val_loss": last.get("val_loss", math.nan),
                "final_val_ema0.99_loss": last.get("val_ema0.99_loss", math.nan),
                "final_val_ema0.999_loss": last.get("val_ema0.999_loss", math.nan),
            }
        )
    frame = pd.DataFrame(curves)
    _write(frame, out / "p2_curves.csv")
    _write(pd.DataFrame(finals), out / "p2_finals.csv")


def _p3_labels() -> dict[str, str]:
    from experiments.a3_optimization.book_core import P3_RUNS
    from train import training_run_name

    labels = [
        "clean",
        "halve",
        "double",
        "n256_lr0.2",
        "depth4",
        "depth16",
        "minibatch",
        "minibatch_bs256",
        "minibatch_lr0.001",
    ]
    return {
        training_run_name(c): label for c, label in zip(P3_RUNS, labels, strict=True)
    }


SHARPNESS_KEYS = (
    "lambda_max",
    "eta_lambda",
    "lambda_max_pre",
    "eta_lambda_pre",
    "probe_loss",
    "residual",
)


def compact_p3(metrics: dict[str, list[dict[str, Any]]], out: Path) -> None:
    rows, losses = [], []
    for name, label in _p3_labels().items():
        records = metrics.get(name)
        if not records:
            print(f"skip P3 {label}: no metrics for {name}")
            continue
        for r in records:
            if "train_loss" in r:
                losses.append(
                    {
                        "run": label,
                        "step": r["step"],
                        "train_loss": r["train_loss"],
                        "learning_rate": r.get("learning_rate"),
                    }
                )
            keys = {
                k: r.get(f"logging/sharpness/{k}")
                for k in SHARPNESS_KEYS
                if f"logging/sharpness/{k}" in r
            }
            if keys:
                mass = {
                    k.removeprefix("logging/sharpness/"): v
                    for k, v in r.items()
                    if k.startswith("logging/sharpness/mass_")
                }
                rows.append(
                    {
                        "run": label,
                        "step": r["step"],
                        "learning_rate": r.get("learning_rate"),
                        "train_loss": r.get("train_loss"),
                        **keys,
                        **mass,
                    }
                )
    _write(pd.DataFrame(rows), out / "p3_sharpness.csv")
    frame = pd.DataFrame(losses)
    if not frame.empty:
        # Minibatch losses are noisy and long: keep 10-update means.
        long_runs = frame["run"].str.startswith("minibatch")
        thinned = [frame[~long_runs]]
        for label, group in frame[long_runs].groupby("run"):
            b = _bin_mean(group["step"].to_numpy(), group["train_loss"].to_numpy(), 10)
            thinned.append(
                pd.DataFrame(
                    {"run": label, "step": b["step"], "train_loss": b["value"]}
                )
            )
        frame = pd.concat(thinned, ignore_index=True)
    _write(frame, out / "p3_losses.csv")


def _hessian_results() -> dict[str, Any]:
    folder = RESULTS / "a3-inside-the-hessian"
    results: dict[str, Any] = {}
    for path in sorted(folder.glob("*.json")):
        results[path.stem] = json.loads(path.read_text())
    for path in sorted(folder.glob("*.jsonl")):
        results[path.stem] = [json.loads(x) for x in path.read_text().splitlines() if x]
    return results


def compact_p4(out: Path) -> None:
    from experiments.a3_optimization import hessian as hs

    results = _hessian_results()
    look, layers, density = [], [], []
    for name, r in results.items():
        if not name.startswith("a-adamw-"):
            continue
        top = r["top"]
        row = {
            "step": r["step"],
            "tokens": r["tokens"],
            "probe_loss": r["probe_loss"],
            "size": r["size"],
            "lambda_max": r["lambda_max"],
            "lambda_max_residual": top["residuals"][0],
            "lambda_min": r["lambda_min"],
            "lambda_min_residual": r["bottom"]["residuals"][0],
            **{f"top{i + 1}": v for i, v in enumerate(top["values"])},
            **{f"top_mass_{k}": v for k, v in top["family_fractions"][0].items()},
            **{f"family_{k}": v["lambda_max"] for k, v in r["families"].items()},
        }
        family_sizes = {k: v["size"] for k, v in r["families"].items()}
        for part in ("family", "layer"):
            energy = r["energy"][part]
            per_probe = np.asarray(energy["per_probe"], float)
            row[f"within_{part}"] = within_block_fraction(per_probe)
            row[f"trH2_per_param_{part}"] = (
                float(per_probe.mean(axis=0).sum()) / r["size"]
            )
            sizes = [
                hs.block_size(ranges)
                for ranges in hs.partition(
                    r["names"],
                    r["sizes"],
                    hs.family_of if part == "family" else hs.layer_of,
                ).values()
            ]
            row[f"random_{part}"] = random_partition_fraction(sizes)
            if part == "layer":
                mean = per_probe.mean(axis=0)
                block_sizes = dict(
                    zip(
                        energy["blocks"],
                        [
                            hs.block_size(v)
                            for v in hs.partition(
                                r["names"], r["sizes"], hs.layer_of
                            ).values()
                        ],
                    )
                )
                for i, block in enumerate(energy["blocks"]):
                    layers.append(
                        {
                            "step": r["step"],
                            "block": block,
                            "diag_energy": mean[i, i],
                            "row_energy": mean[i].sum(),
                            "size": block_sizes.get(block),
                        }
                    )
        assert family_sizes
        look.append(row)
        if r.get("density_runs"):
            grid = np.linspace(-7.5, 7.5, 1201)
            runs = [
                {
                    "ritz": symlog(np.asarray(d["ritz"]), linthresh=1e-3),
                    "weights": d["weights"],
                }
                for d in r["density_runs"]
            ]
            dens = hs.density(runs, grid, width=0.12)
            for g, v in zip(grid, dens):
                density.append(
                    {"step": r["step"], "symlog_eigenvalue": g, "density": v}
                )
            for k, d in enumerate(r["density_runs"]):
                for theta, w in zip(d["ritz"], d["weights"]):
                    density.append(
                        {"step": r["step"], "ritz": theta, "weight": w, "run": k}
                    )
    if look:
        pd.DataFrame(look).sort_values("step").to_csv(
            out / "p4_look.csv", index=False, float_format="%.6g"
        )
        pd.DataFrame(layers).to_csv(
            out / "p4_layers.csv", index=False, float_format="%.6g"
        )
        pd.DataFrame(density).to_csv(
            out / "p4_density.csv", index=False, float_format="%.6g"
        )

    finals = []
    for name, r in results.items():
        if not name.startswith("b-"):
            continue
        row = {
            "job": name,
            "run": r["run"],
            "probe_loss": r["probe_loss"],
            "lambda_max": r["lambda_max"],
            "lambda_max_residual": r["top"]["residuals"][0],
            "lambda_min": r["lambda_min"],
            "scale": json.dumps(r.get("scale") or {}),
            **{f"top_mass_{k}": v for k, v in r["top"]["family_fractions"][0].items()},
            **{f"family_{k}": v["lambda_max"] for k, v in r["families"].items()},
        }
        for tensor, t in (r.get("tensors") or {}).items():
            short = tensor.removesuffix(".weight").replace("model.", "")
            row[f"tensor_{short}_lambda"] = t["lambda_max"]
            row[f"tensor_{short}_rms"] = t["rms"]
        finals.append(row)
    if finals:
        pd.DataFrame(finals).to_csv(
            out / "p4_final.csv", index=False, float_format="%.6g"
        )

    steps = []
    for name, records in results.items():
        if not name.startswith("c-"):
            continue
        arm = name.removeprefix("c-")
        for rec in records:
            steps.append(
                {
                    "arm": arm,
                    **{
                        k: rec.get(k)
                        for k in (
                            "kind",
                            "step",
                            "lr",
                            "loss",
                            "val_loss",
                            "top_fraction",
                            "gradient_norm",
                            "lambda_max",
                            "heavy_ball_threshold",
                            "probe_gradient_fraction",
                            "basis_overlap",
                        )
                    },
                }
            )
    if steps:
        pd.DataFrame(steps).to_csv(
            out / "p4_subspace.csv", index=False, float_format="%.6g"
        )


def compact() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    compact_p1(OUT)
    metrics = load_metrics()
    compact_p2(metrics, OUT)
    compact_p3(metrics, OUT)
    compact_p4(OUT)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_parser = sub.add_parser("fetch")
    fetch_parser.add_argument("call_ids", nargs="+")
    sub.add_parser("compact")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.call_ids)
    else:
        compact()


if __name__ == "__main__":
    main()
