"""Original, synthetic calculations for the training-efficiency chapter.

This script is not a financial model or a GPU benchmark. It evaluates exact
finite-sample formulas and a two-cluster sampling example in float64.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def effective_batch(batch, rho):
    lag = np.arange(1, batch, dtype=np.float64)
    inflation = 1.0 + 2.0 * np.sum((1.0 - lag / batch) * rho**lag)
    return float(batch / inflation), float(inflation)


def recency_mse(recent, old, drift, noise_variance=1.0):
    total = recent + old
    bias = old / total * drift
    return float(bias * bias + noise_variance / total)


def main():
    p = np.array([0.9, 0.1])
    q = np.array([0.5, 0.5])
    cluster_grad = np.array([1.0, -3.0])
    target = float(p @ cluster_grad)
    uncorrected = float(q @ cluster_grad)
    corrected = float(q @ ((p / q) * cluster_grad))
    assert np.isclose(corrected, target)
    assert np.isclose(recency_mse(100, 900, 0.02), 0.001324)
    assert np.isclose(recency_mse(100, 900, 0.20), 0.0334)
    beff, inflation = effective_batch(576, 0.8)
    results = {
        "kind": "CPU float64 exact synthetic calculations",
        "recent_only_mse": 0.01,
        "recent_100_old_900": {
            "drift_0.02_mse": recency_mse(100, 900, 0.02),
            "drift_0.20_mse": recency_mse(100, 900, 0.20),
        },
        "ar1_contiguous_batch": {
            "batch": 576,
            "rho": 0.8,
            "variance_inflation": inflation,
            "effective_batch": beff,
        },
        "cluster_sampling": {
            "p": p.tolist(),
            "q": q.tolist(),
            "cluster_grad": cluster_grad.tolist(),
            "target_gradient": target,
            "uncorrected_gradient": uncorrected,
            "importance_corrected_gradient": corrected,
        },
        "clock_example": {
            "A_steps": 10000,
            "A_seconds_per_step": 0.4,
            "B_steps": 7000,
            "B_seconds_per_step": 0.55,
            "A_seconds": 4000.0,
            "B_seconds": 3850.0,
            "time_reduction_fraction": 0.0375,
        },
    }
    (ROOT / "transfer_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    old = np.linspace(0, 1400, 280)
    for drift, color in [(0.02, "#2563a6"), (0.20, "#c46d28")]:
        vals = [recency_mse(100, n, drift) for n in old]
        axes[0].plot(
            old, vals, color=color, lw=2, label=f"Old-data mean shift = {drift}"
        )
    axes[0].axhline(0.01, color="#6b7280", ls="--", label="Recent 100 only")
    axes[0].set(
        xlabel="Number of old observations",
        ylabel="MSE for current mean",
        title="More data: variance reduction and distribution bias",
    )
    axes[0].legend(fontsize=8)
    batches = np.arange(1, 577)
    for rho, color in [(0.0, "#6b7280"), (0.5, "#2563a6"), (0.8, "#c46d28")]:
        vals = [effective_batch(int(b), rho)[0] for b in batches]
        axes[1].plot(
            batches, vals, lw=2, color=color, label=f"AR(1) correlation = {rho}"
        )
    axes[1].set(
        xlabel="Contiguous batch size",
        ylabel="Effective batch size",
        title="Positive correlation reduces averaging gains",
    )
    axes[1].legend(fontsize=8)
    fig.savefig(FIG / "data_efficiency_tradeoffs.png", dpi=190)
    plt.close(fig)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
