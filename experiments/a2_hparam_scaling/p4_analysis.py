"""Fetch and summarize the A2 P4 runs; fit loss-LR curves and width laws.

Conventions follow Quiz 2: the fitted optimum of a loss-LR curve is the vertex
of the quadratic in log LR through the best sampled LR and its two grid
neighbours, and the fitted minimum loss is the quadratic at that vertex. The
transfer penalty is the loss at a transferred LR minus the fitted minimum.

``uv run python -m experiments.a2_hparam_scaling.p4_analysis fetch`` copies
the per-run JSON from the Modal volume to a cache directory and writes the
compact CSV/JSON summaries the book reads into ``book/rundata/a2/p4``. Stress
cells run on the local GPU (``p4_stress_sweeps --local``) are read from
``cache/a2p4/local_stress`` and marked ``source = local``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "cache" / "a2p4"
RUNDATA = REPO_ROOT / "book" / "rundata" / "a2" / "p4"
VOLUME = "volume-dl_alchemy"


@dataclass(frozen=True)
class VertexFit:
    lr: float
    loss: float
    edge: bool  # The best sampled LR sits at the end of the grid.


def vertex_fit(lrs: Sequence[float], losses: Sequence[float]) -> VertexFit:
    """Vertex in log LR of the parabola through the best point and neighbours."""
    order = np.argsort(lrs)
    x = np.log(np.asarray(lrs, float)[order])
    y = np.asarray(losses, float)[order]
    y = np.where(np.isfinite(y), y, np.inf)
    best = int(np.argmin(y))
    edge = best in (0, len(y) - 1)
    i = int(np.clip(best, 1, len(y) - 2))
    xs, ys = x[i - 1 : i + 2], y[i - 1 : i + 2]
    if len(xs) < 3 or not np.all(np.isfinite(ys)):
        return VertexFit(float(np.exp(x[best])), float(y[best]), edge)
    a, b, c = np.polyfit(xs, ys, 2)
    vertex = -b / (2 * a) if a > 0 else math.nan
    if not xs[0] <= vertex <= xs[-1]:
        # No interior minimum: never extrapolate past the sampled grid.
        return VertexFit(float(np.exp(x[best])), float(y[best]), edge)
    return VertexFit(float(np.exp(vertex)), float(c - b * b / (4 * a)), edge)


def power_law(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Least-squares y = c x^p on log axes; returns (c, p)."""
    p, log_c = np.polyfit(np.log(xs), np.log(ys), 1)
    return float(math.exp(log_c)), float(p)


def penalty(lrs: Sequence[float], losses: Sequence[float], lr: float) -> float:
    """Measured loss at ``lr`` minus the fitted minimum of the curve."""
    fit = vertex_fit(lrs, losses)
    index = int(np.argmin(np.abs(np.log(np.asarray(lrs)) - math.log(lr))))
    return float(losses[index]) - fit.loss


# --------------------------------------------------------------------------
# Fetch and summarize
# --------------------------------------------------------------------------


def fetch(cache: Path = CACHE) -> None:
    """Download the P4 summaries from the Modal volume (overwriting the cache)."""
    cache.mkdir(parents=True, exist_ok=True)
    for remote in ("a2p4/runs", "a2p4/stress"):
        subprocess.run(
            [
                "uv", "run", "python", "-m", "modal", "volume", "get", "--force",
                "--env", "main", VOLUME, f"/{remote}", str(cache),
            ],
            check=True,
        )  # fmt: skip


def _load(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]


def _finite(value: Any) -> float:
    return float(value) if value is not None and math.isfinite(value) else math.inf


def _stress_results(cache: Path) -> list[tuple[str, dict[str, Any]]]:
    """Stress cells from Modal (H100) and the local GPU; local wins on overlap."""
    results: dict[str, tuple[str, dict[str, Any]]] = {}
    for source, directory in (("h100", "stress"), ("local", "local_stress")):
        for result in _load(cache / directory):
            if "history" in result:
                results[result["name"]] = (source, result)
    return [results[name] for name in sorted(results)]


def stress_tables(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per stress cell, and per (cell, update, matrix type) mean alpha."""
    rows, alphas = [], []
    for source, result in _stress_results(cache):
        c = result["config"]
        first, last = result["history"][0], result["history"][-1]
        rows.append(
            {
                "name": result["name"],
                "source": source,
                "width": c["width"],
                "depth": c["depth"],
                "policy": c["policy"],
                "tied": c["tied"],
                "learning_rate": c["learning_rate"],
                "final_val_loss": _finite(result["final_val_loss"]),
                "init_val_loss": first["val_loss"],
                "init_residual_rms": first["final_residual_rms"],
                "final_residual_rms": last["final_residual_rms"],
                "final_logit_rms": last["logit_rms"],
                "final_feature_movement": last["feature_movement"],
                "final_omega_move": last.get("omega_move"),
            }
        )
        for row in result["history"]:
            by_type: dict[str, list[float]] = {}
            for matrix, alpha in (row.get("alpha_upd") or {}).items():
                if alpha is not None:
                    by_type.setdefault(matrix.split(".")[-1], []).append(alpha)
            for matrix_type, values in by_type.items():
                alphas.append(
                    {
                        "name": result["name"],
                        "width": c["width"],
                        "depth": c["depth"],
                        "policy": c["policy"],
                        "learning_rate": c["learning_rate"],
                        "step": row["step"],
                        "matrix_type": matrix_type,
                        "alpha_upd": float(np.mean(values)),
                        "omega_move": row.get("omega_move"),
                        "logit_rms": row["logit_rms"],
                        "feature_movement": row["feature_movement"],
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(alphas)


def stress_residuals(cache: Path) -> pd.DataFrame:
    """Residual-stream RMS after selected blocks, per stress cell and update."""
    rows = []
    for source, result in _stress_results(cache):
        c = result["config"]
        for record in result["history"]:
            for key, value in (record.get("residual_rms") or {}).items():
                block = int(key.removeprefix("block"))
                rows.append(
                    {
                        "name": result["name"],
                        "source": source,
                        "width": c["width"],
                        "depth": c["depth"],
                        "policy": c["policy"],
                        "tied": c["tied"],
                        "learning_rate": c["learning_rate"],
                        "step": record["step"],
                        "block": block,
                        "relative_depth": (block + 1) / c["depth"],
                        "residual_rms": value,
                    }
                )
    return pd.DataFrame(rows)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def run_tables(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Final losses of the 153.6M runs, and their probes with alpha averaged
    over the hidden matrices (``alpha_hidden``) next to the readout's."""
    rows, probes = [], []
    for result in _load(cache / "runs"):
        key = {
            "run_name": result["run_name"],
            "width": result["width"],
            "depth": result["depth"],
            "width_rule": result.get("width_rule", "baseline"),
            "depth_rule": result.get("depth_rule", "none"),
            "optimizer": result["optimizer"],
            "learning_rate": result["learning_rate"],
        }
        rows.append({**key, "final_val_loss": _finite(result["final_val_loss"])})
        for record in result["probes"]:
            alpha = {k: v for k, v in (record.get("alpha_upd") or {}).items() if v}
            hidden = [v for k, v in alpha.items() if k != "lm_head"]
            probes.append(
                {
                    **key,
                    **{k: v for k, v in record.items() if k != "alpha_upd"},
                    "alpha_hidden": _mean(hidden),
                    "alpha_readout": alpha.get("lm_head", math.nan),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(probes)


def summarize(cache: Path = CACHE, out: Path = RUNDATA) -> None:
    """Write the compact tables the chapter 4 figures read."""
    out.mkdir(parents=True, exist_ok=True)
    if (cache / "stress").is_dir() or (cache / "local_stress").is_dir():
        cells, alphas = stress_tables(cache)
        cells.sort_values(["depth", "width", "policy", "tied", "learning_rate"]).to_csv(
            out / "stress_cells.csv", index=False, float_format="%.6g"
        )
        alphas.to_csv(out / "stress_alignment.csv", index=False, float_format="%.5g")
        stress_residuals(cache).to_csv(
            out / "stress_residual.csv", index=False, float_format="%.5g"
        )
    if (cache / "runs").is_dir():
        runs, probes = run_tables(cache)
        runs.sort_values(
            ["optimizer", "depth", "width", "width_rule", "learning_rate"]
        ).to_csv(out / "runs.csv", index=False, float_format="%.6g")
        probes.to_csv(out / "run_probes.csv", index=False, float_format="%.5g")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fetch", "summarize"))
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    summarize()


if __name__ == "__main__":
    main()
