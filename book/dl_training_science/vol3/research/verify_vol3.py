#!/usr/bin/env python3
"""Reproduce the synthetic experiments in Volume 3, CPU only.

These are mathematical/synthetic demonstrations, not trained-language-model
experiments or financial backtests. All figures and numbers are regenerated.
Run: python book/vol3/research/verify_vol3.py
"""

import json
import platform
from pathlib import Path
from typing import TypedDict

import matplotlib
import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial.hermite import hermgauss

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
SEED = 20261123
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 140,
        "savefig.dpi": 180,
    }
)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def mean_field():
    nodes, weights = hermgauss(80)
    z, w = np.sqrt(2) * nodes, weights / np.sqrt(np.pi)
    bias_std = 0.05

    def fixed(sw):
        q = 0.4
        for step in range(20000):
            new = sw**2 * np.dot(w, np.tanh(np.sqrt(q) * z) ** 2) + bias_std**2
            if abs(new - q) < 1e-13:
                q = new
                break
            q = new
        chi = sw**2 * np.dot(w, (1 - np.tanh(np.sqrt(q) * z) ** 2) ** 2)
        return float(q), float(chi)

    critical = brentq(lambda sw: fixed(sw)[1] - 1, 1.0, 1.8, xtol=1e-12)
    settings = [(0.8, "ordered"), (critical, "critical"), (1.4, "chaotic")]
    fig, ax = plt.subplots(1, 2, figsize=(10.3, 3.7))
    info = []
    grid = np.linspace(0, 1, 101)
    for sw, label in settings:
        q, chi = fixed(sw)
        u = np.sqrt(q) * z[:, None]

        def cmap(c):
            v = np.sqrt(q) * (c * z[:, None] + np.sqrt(max(0, 1 - c * c)) * z[None, :])
            value = (
                sw**2 * np.sum(w[:, None] * w[None, :] * np.tanh(u) * np.tanh(v))
                + bias_std**2
            ) / q
            return float(np.clip(value, -1, 1))

        curve = [0.2]
        for _ in range(120):
            curve.append(cmap(curve[-1]))
        ax[0].plot(grid, [cmap(c) for c in grid], label=f"{label}: chi={chi:.3f}")
        ax[1].plot(curve, label=label)
        info.append(
            {
                "label": label,
                "weight_std": sw,
                "q_star": q,
                "chi_at_c1": chi,
                "c_initial": 0.2,
                "c_after_120": curve[-1],
            }
        )
    ax[0].plot(grid, grid, "k--", lw=1, label="identity")
    ax[0].set(
        xlabel="correlation c",
        ylabel="next correlation C(c)",
        title="Tanh correlation maps at fixed variance",
    )
    ax[1].set(xlabel="depth", ylabel="correlation", title="Propagation from c = 0.2")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.2)
    save(fig, "01_mean_field.png")
    assert abs(fixed(critical)[1] - 1) < 1e-8
    return {
        "activation": "tanh",
        "bias_std": bias_std,
        "quadrature_nodes": 80,
        "critical_weight_std": critical,
        "settings": info,
    }


def sinkhorn(logits, iters=10000, tol=1e-13):
    p = np.exp(logits - np.max(logits))
    for _ in range(iters):
        p /= p.sum(axis=1, keepdims=True)
        p /= p.sum(axis=0, keepdims=True)
        if (
            max(np.max(np.abs(p.sum(axis=0) - 1)), np.max(np.abs(p.sum(axis=1) - 1)))
            < tol
        ):
            break
    else:
        raise RuntimeError("Sinkhorn did not satisfy the requested marginal tolerance")
    return p


def residual_and_mhc():
    rng = np.random.default_rng(SEED + 1)
    n, depth = 50000, 96
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.8))
    variance = []
    for rho in [-0.08, 0.0, 0.08]:
        x = rng.normal(size=n)
        empirical, theory = [float(np.mean(x * x))], [1.0]
        covariances = []
        for _ in range(depth):
            q_emp = np.mean(x * x)
            delta = rho * x / np.sqrt(q_emp) + np.sqrt(1 - rho * rho) * rng.normal(
                size=n
            )
            covariances.append(float(np.mean(x * delta)))
            x = x + delta
            empirical.append(float(np.mean(x * x)))
            theory.append(theory[-1] + 1 + 2 * rho * np.sqrt(theory[-1]))
        color = ax[0].plot(empirical, label=f"sample rho={rho:+.2f}")[0].get_color()
        ax[0].plot(theory, "--", color=color, lw=1)
        variance.append(
            {
                "rho": rho,
                "sample_q96": empirical[-1],
                "theory_q96": theory[-1],
                "relative_error": abs(empirical[-1] / theory[-1] - 1),
                "mean_x_delta_at_layer96": covariances[-1],
            }
        )
    k = 4
    raw, constrained = np.eye(k), np.eye(k)
    z = np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2)
    raw_norm, top, smallest, zero_sum = [1.0], [1.0], [1.0], [1.0]
    marginal_error = 0.0
    for _ in range(depth):
        h = np.eye(k) + 0.15 * rng.normal(size=(k, k))
        p = sinkhorn(3 * np.eye(k) + 0.8 * rng.normal(size=(k, k)))
        marginal_error = max(
            marginal_error,
            float(np.max(np.abs(p.sum(0) - 1))),
            float(np.max(np.abs(p.sum(1) - 1))),
        )
        raw = h @ raw
        constrained = p @ constrained
        s = np.linalg.svd(constrained, compute_uv=False)
        raw_norm.append(float(np.linalg.norm(raw, 2)))
        top.append(float(s[0]))
        smallest.append(float(s[-1]))
        zero_sum.append(float(np.linalg.norm(constrained @ z)))
    ax[1].semilogy(raw_norm, label="raw product: largest singular value")
    ax[1].semilogy(top, label="DS product: largest singular value")
    ax[2].semilogy(
        np.maximum(smallest, 1e-18), label="DS product: smallest singular value"
    )
    ax[2].semilogy(np.maximum(zero_sum, 1e-18), label="norm of a zero-sum input")
    ax[0].set(
        xlabel="depth",
        ylabel="mean square",
        title="Residual variance: covariance matters",
    )
    ax[1].set(
        xlabel="depth", ylabel="spectral norm", title="Direct mixing does not expand"
    )
    ax[2].set(
        xlabel="depth",
        ylabel="magnitude (numerical floor)",
        title="Other directions may contract",
    )
    for a in ax:
        a.grid(alpha=0.2)
        a.legend(fontsize=7)
    save(fig, "02_residual_mhc.png")
    d, slope = 0.8, 3.0
    p = expit(slope * d)
    dynamic_jac = 2 * p - 1 + 2 * slope * d * p * (1 - p)
    assert marginal_error < 1e-10
    assert max(abs(np.asarray(top) - 1)) < 1e-10
    assert dynamic_jac > 1
    return {
        "population_coordinates": n,
        "depth": depth,
        "variance": variance,
        "mhc": {
            "streams": k,
            "sinkhorn_max_iterations": 10000,
            "sinkhorn_tolerance": 1e-13,
            "max_row_column_sum_error": marginal_error,
            "raw_final_top_singular": raw_norm[-1],
            "ds_final_top_singular": top[-1],
            "ds_final_min_singular": smallest[-1],
            "zero_sum_retained_norm": zero_sum[-1],
            "dynamic_ds_example": {
                "difference": d,
                "sigmoid_slope": slope,
                "matrix_p": float(p),
                "jacobian_difference_gain": float(dynamic_jac),
            },
        },
    }


def memory():
    rng = np.random.default_rng(SEED + 2)
    dk, dv, trials, recent = 32, 8, 96, 8
    lengths = [8, 16, 32, 64, 128, 256]
    methods = {"outer": (1.0, None), "delta": (1.0, 1.0), "gdn_0.97": (0.97, 1.0)}
    records = []
    for length in lengths:
        errors = {name: [] for name in methods}
        for _ in range(trials):
            keys = rng.normal(size=(length, dk))
            keys /= np.linalg.norm(keys, axis=1, keepdims=True)
            values = rng.normal(size=(length, dv))
            values /= np.linalg.norm(values, axis=1, keepdims=True)
            for name, (alpha, beta) in methods.items():
                state = np.zeros((dv, dk))
                for key, value in zip(keys, values):
                    if beta is None:
                        state += np.outer(value, key)
                    else:
                        state *= alpha
                        state += beta * np.outer(value - state @ key, key)
                prediction = keys @ state.T
                e = np.sum((prediction - values) ** 2, axis=1)
                alignment = np.sum(prediction * values, axis=1)
                errors[name].append(
                    [
                        e.mean(),
                        e[-recent:].mean(),
                        e[:recent].mean(),
                        alignment.mean(),
                        alignment[-recent:].mean(),
                    ]
                )
        for name in methods:
            a = np.array(errors[name])
            records.append(
                {
                    "length": length,
                    "method": name,
                    "mse_all": float(a[:, 0].mean()),
                    "mse_recent8": float(a[:, 1].mean()),
                    "mse_oldest8": float(a[:, 2].mean()),
                    "alignment_all": float(a[:, 3].mean()),
                    "alignment_recent8": float(a[:, 4].mean()),
                    "mse_all_mc_standard_error": float(
                        a[:, 0].std(ddof=1) / np.sqrt(trials)
                    ),
                }
            )
    fig, ax = plt.subplots(1, 3, figsize=(12.8, 3.8))
    for name in methods:
        rows = [r for r in records if r["method"] == name]
        ax[0].plot(lengths, [r["mse_all"] for r in rows], "o-", label=name)
        ax[1].plot(lengths, [r["mse_recent8"] for r in rows], "o-", label=name)
        ax[2].plot(lengths, [r["alignment_all"] for r in rows], "o-", label=name)
    ax[0].plot(
        lengths,
        [(m - 1) / dk for m in lengths],
        "k--",
        lw=1,
        label="outer expected (M-1)/d",
    )
    for a in ax[:2]:
        a.axhline(1, color="grey", ls=":", label="zero-output MSE")
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xlabel("stored pairs M")
        a.grid(alpha=0.2)
        a.legend(fontsize=7)
    ax[0].set(title="Recall of all stored values", ylabel="mean squared vector error")
    ax[1].set(title="Recall of the latest 8 values", ylabel="mean squared vector error")
    ax[2].set(
        title="Signal retained for all values", ylabel="mean prediction dot target"
    )
    save(fig, "03_memory.png")
    # Exact special cases: independent orthogonal keys and repeated overwrite.
    keys = np.eye(8, dk)
    values = rng.normal(size=(8, dv))
    state = np.zeros((dv, dk))
    for key, value in zip(keys, values):
        state += np.outer(value - state @ key, key)
    orthogonal_error = float(np.max(np.abs(keys @ state.T - values)))
    key = np.eye(dk)[0]
    first = rng.normal(size=dv)
    second = rng.normal(size=dv)
    s = np.outer(first, key)
    s += np.outer(second - s @ key, key)
    overwrite_error = float(np.max(np.abs(s @ key - second)))
    assert orthogonal_error < 1e-12 and overwrite_error < 1e-12
    return {
        "key_dimension": dk,
        "value_dimension": dv,
        "trials": trials,
        "recent_count": recent,
        "key_value_normalization": "independent unit vectors",
        "zero_predictor_mse": 1.0,
        "records": records,
        "orthogonal_keys_max_error": orthogonal_error,
        "repeat_key_overwrite_max_error": overwrite_error,
    }


def tent_experiment():
    def tent(x):
        return np.maximum(0, np.minimum(2 * x, 2 - 2 * x))

    def compose(x, k):
        y = x.copy()
        for _ in range(k):
            y = tent(y)
        return y

    x = np.linspace(0, 1, 65537)
    epsilon = 2**-12
    ks = list(range(1, 14))
    maxima = []
    rms = []
    for k in ks:
        err = compose(x + epsilon, k) - compose(x, k)
        maxima.append(float(np.max(np.abs(err))))
        rms.append(float(np.sqrt(np.mean(err * err))))
    fig, ax = plt.subplots(1, 2, figsize=(10.3, 3.7))
    for k in [1, 2, 3]:
        ax[0].plot(x[::64], compose(x[::64], k), label=f"k={k}")
    ax[0].set(
        xlabel="x",
        ylabel="f composed k times",
        title="Tent maps: a constructed function",
    )
    ax[1].semilogy(ks, maxima, "o-", label="measured max error")
    ax[1].semilogy(ks, rms, "s-", label="measured RMS error")
    ax[1].semilogy(
        ks,
        [min(1, 2**k * epsilon) for k in ks],
        "k--",
        label="Lipschitz / range upper bound",
    )
    ax[1].set(
        xlabel="composition count",
        ylabel="output perturbation",
        title="Fixed input shift: epsilon = 2^-12",
    )
    for a in ax:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    save(fig, "04_tent_perturbation.png")
    assert max(maxima) <= 1 + 1e-12
    return {
        "grid_points": len(x),
        "input_shift": epsilon,
        "k": ks,
        "sup_error_on_grid": maxima,
        "rms_error_on_grid": rms,
        "interpretation": "deterministic input sensitivity, no training or weight noise",
    }


class ProjectionCase(TypedDict):
    name: str
    kept_energy: float
    lost_energy: float
    lost_norm_fraction: float
    hidden_grad_norm: float


def projection():
    rng = np.random.default_rng(SEED + 3)
    d = 32
    samples = 4096
    records = []
    for v in [64, 128, 512, 2048]:
        u = rng.normal(size=(d, v)) / np.sqrt(v)
        q, _ = np.linalg.qr(u.T, mode="reduced")
        g = rng.normal(size=(v, samples))
        energy = np.sum((q.T @ g) ** 2, axis=0) / np.sum(g * g, axis=0)
        records.append(
            {
                "V": v,
                "d": d,
                "samples": samples,
                "expected_kept_energy": d / v,
                "sample_kept_energy": float(energy.mean()),
                "sample_lost_energy": float((1 - energy).mean()),
                "mean_lost_norm_fraction": float(np.sqrt(1 - energy).mean()),
                "mean_kept_norm_fraction": float(np.sqrt(energy).mean()),
            }
        )
    v = 512
    u = rng.normal(size=(d, v)) / np.sqrt(v)
    q, _ = np.linalg.qr(u.T, mode="reduced")
    random = rng.normal(size=v)
    inspace = q @ rng.normal(size=d)
    null = random - q @ (q.T @ random)
    h = rng.normal(size=d)
    logits = u.T @ h
    p = np.exp(logits - logits.max())
    p /= p.sum()
    ce = p.copy()
    ce[7] -= 1
    cases: list[ProjectionCase] = []
    for name, g in [
        ("in row space", inspace),
        ("in null space", null),
        ("isotropic draw", random),
        ("synthetic CE", ce),
    ]:
        a = q @ (q.T @ g)
        kept = np.dot(a, a) / np.dot(g, g)
        cases.append(
            {
                "name": name,
                "kept_energy": float(kept),
                "lost_energy": float(1 - kept),
                "lost_norm_fraction": float(np.sqrt(max(0, 1 - kept))),
                "hidden_grad_norm": float(np.linalg.norm(u @ g)),
            }
        )
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    xx = np.arange(len(records))
    width = 0.25
    ax[0].bar(
        xx - width,
        [r["sample_lost_energy"] for r in records],
        width,
        label="lost squared norm",
    )
    ax[0].bar(
        xx,
        [r["mean_lost_norm_fraction"] for r in records],
        width,
        label="lost component norm",
    )
    ax[0].bar(
        xx + width,
        [r["mean_kept_norm_fraction"] for r in records],
        width,
        label="retained component norm",
    )
    ax[0].set_xticks(xx, [str(r["V"]) for r in records])
    ax[0].set(
        xlabel="V, with d=32",
        ylabel="fraction",
        title="Different denominators / powers",
    )
    ax[1].bar([r["name"] for r in cases], [r["lost_energy"] for r in cases])
    ax[1].set(
        ylabel="lost squared norm fraction",
        title="Same dimensions, different directions",
        ylim=(0, 1.06),
    )
    ax[1].tick_params(axis="x", labelsize=8)
    ax[0].legend(fontsize=7)
    ax[0].grid(axis="y", alpha=0.2)
    ax[1].grid(axis="y", alpha=0.2)
    save(fig, "05_gradient_projection.png")
    assert abs(cases[0]["lost_energy"]) < 1e-12 and cases[1]["lost_energy"] > 1 - 1e-12
    return {
        "monte_carlo": records,
        "direction_cases": cases,
        "synthetic_ce_gradient_sum": float(ce.sum()),
        "hidden_gradient_scaling_when_U_times_10": 10.0,
        "reference_example_4096_128000": {
            "lost_energy": 1 - 4096 / 128000,
            "lost_norm_fraction": float(np.sqrt(1 - 4096 / 128000)),
        },
    }


def gating_and_clock():
    logits = np.array([2.5, -1.0, 0.5, -0.3])
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    values = np.array(
        [[0.1, 0.4, -0.2], [1.0, -1.0, 0.5], [0.3, 0.5, 1.0], [-0.5, 0.3, 0.2]]
    )
    output = weights @ values
    scalar = 0.05
    vector = np.array([0.05, 0.9, 0.2])
    gaps = np.array([1.0] * 20 + [30.0] + [1.0] * 20 + [80.0] + [1.0] * 20)
    times = np.cumsum(gaps)
    tau = 30.0
    physical = np.exp(-times / tau)
    per_event = np.exp(-np.arange(1, len(gaps) + 1) / tau)
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.6))
    xx = np.arange(4)
    ax[0].bar(xx - 0.15, weights, 0.3, label="before output gate")
    ax[0].bar(xx + 0.15, weights, 0.3, label="after output gate")
    ax[0].set(
        xlabel="key position",
        ylabel="attention weight",
        title="A fixed post-attention gate leaves A unchanged",
    )
    ii = np.arange(3)
    ax[1].bar(ii - 0.23, output, 0.23, label="ungated")
    ax[1].bar(ii, scalar * output, 0.23, label="scalar gate .05")
    ax[1].bar(ii + 0.23, vector * output, 0.23, label="elementwise gate")
    ax[1].set(
        xlabel="output channel",
        ylabel="output coordinate",
        title="Gates act on the readout",
    )
    ax[2].plot(np.arange(1, len(gaps) + 1), physical, label="elapsed-time decay")
    ax[2].plot(np.arange(1, len(gaps) + 1), per_event, label="one-unit-per-event decay")
    ax[2].set(
        xlabel="event index",
        ylabel="retained amplitude",
        title="Irregular timestamps, tau=30 time units",
    )
    for a in ax:
        a.grid(alpha=0.2)
        a.legend(fontsize=7)
    save(fig, "06_gate_and_clock.png")
    return {
        "attention_weights": weights.tolist(),
        "output": output.tolist(),
        "scalar_gate": scalar,
        "scalar_output": (scalar * output).tolist(),
        "elementwise_gate": vector.tolist(),
        "elementwise_output": (vector * output).tolist(),
        "weights_max_change": 0.0,
        "clock": {
            "time_unit": "arbitrary",
            "event_count": len(gaps),
            "elapsed_time": float(times[-1]),
            "tau": tau,
            "retained_elapsed_time": float(physical[-1]),
            "retained_event_count": float(per_event[-1]),
        },
    }


def main():
    result = {
        "evidence_type": "CPU NumPy synthetic experiments; no model training or market backtest",
        "seed": SEED,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "mean_field": mean_field(),
        "residual_and_mhc": residual_and_mhc(),
        "memory": memory(),
        "tent": tent_experiment(),
        "projection": projection(),
        "gating_and_clock": gating_and_clock(),
    }
    (ROOT / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # A copy at the volume root is provided for the book editor's interface.
    (ROOT.parent / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "seed": SEED,
                "figures": sorted(p.name for p in FIG.glob("*.png")),
                "critical_weight_std": result["mean_field"]["critical_weight_std"],
                "variance": result["residual_and_mhc"]["variance"],
                "mhc": result["residual_and_mhc"]["mhc"],
                "memory_at_64": [
                    r for r in result["memory"]["records"] if r["length"] == 64
                ],
                "projection": result["projection"]["monte_carlo"],
                "clock": result["gating_and_clock"]["clock"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
