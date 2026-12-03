"""Reproducible CPU experiments for Volume 4.

No network, torch, finance data, or clinical data are used. All reported results
are generated here. Run with the bundled Python interpreter. Paths are relative
to this file. The experiments test stated mechanisms, not domain performance.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import digamma, expit

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 170,
        "figure.dpi": 110,
    }
)
COLORS = ["#21618c", "#b03a2e", "#148f77", "#884ea0"]


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def risk(w, truth, cov, noise_sd):
    return float(0.5 * (noise_sd**2 + np.sum(cov * (w - truth) ** 2)))


class RegressionSummary(TypedDict):
    mean_population_risk: float
    sd_across_datasets: float
    mean_training_risk: float
    per_dataset: list[dict]


class RegressionResult(TypedDict):
    data_seed_base: int
    truth_seed: int
    dimensions: int
    n_train: int
    n_validation: int
    updates: int
    batch_size: int
    exposures_per_candidate: int
    equivalent_epochs: float
    dataset_replicates: int
    learning_rates: list[float]
    weight_decays: list[float]
    candidates_per_method: int
    ema_beta: float
    noise_sd: float
    noise_floor: float
    mean_risk_ranking: list[str]
    summary: dict[str, RegressionSummary]
    note: str


def regression_experiment() -> RegressionResult:
    d, n, nv, steps, batch, repeats = 96, 80, 320, 1200, 16, 10
    beta, noise_sd = 0.99, 0.8
    lrs, decays = [0.01, 0.03, 0.1], [0.0, 0.03]
    cov = np.exp(-np.linspace(0, 3, d))
    truth = np.zeros(d)
    truth[:12] = np.random.default_rng(1101).normal(size=12) * 2 / np.sqrt(12)
    methods = ["Constant", "Linear", "Short cooldown", "Constant + EMA"]
    trace_steps = np.arange(20, steps + 1, 20)
    selected = {m: [] for m in methods}
    traces = {m: [] for m in methods}
    for rep in range(repeats):
        rng = np.random.default_rng(1200 + rep)
        x = rng.normal(size=(n, d)) * np.sqrt(cov)
        y = x @ truth + rng.normal(scale=noise_sd, size=n)
        xv = rng.normal(size=(nv, d)) * np.sqrt(cov)
        yv = xv @ truth + rng.normal(scale=noise_sd, size=nv)
        indices = rng.integers(0, n, size=(steps, batch))
        candidates = {m: [] for m in methods}
        for lr in lrs:
            for wd in decays:
                for schedule in ["Constant", "Linear", "Short cooldown"]:
                    w, ema = np.zeros(d), np.zeros(d)
                    raw_trace, avg_trace = [], []
                    for t, idx in enumerate(indices, 1):
                        frac = (t - 1) / (steps - 1)
                        mult = 1.0
                        if schedule == "Linear":
                            mult = max(0.0, 1.0 - frac)
                        elif schedule == "Short cooldown":
                            mult = 1.0 if frac <= 0.8 else (1.0 - frac) / 0.2
                        xb = x[idx]
                        g = xb.T @ (xb @ w - y[idx]) / batch + wd * w
                        w -= lr * mult * g
                        ema = beta * ema + (1 - beta) * w
                        avg = ema / (1 - beta**t)
                        if t % 20 == 0:
                            raw_trace.append(
                                [
                                    float(np.mean((x @ w - y) ** 2) / 2),
                                    risk(w, truth, cov, noise_sd),
                                ]
                            )
                            if schedule == "Constant":
                                avg_trace.append(
                                    [
                                        float(np.mean((x @ avg - y) ** 2) / 2),
                                        risk(avg, truth, cov, noise_sd),
                                    ]
                                )
                    candidates[schedule].append(
                        {
                            "lr": lr,
                            "weight_decay": wd,
                            "validation_risk": float(np.mean((xv @ w - yv) ** 2) / 2),
                            "population_risk": risk(w, truth, cov, noise_sd),
                            "training_risk": float(np.mean((x @ w - y) ** 2) / 2),
                            "trace": raw_trace,
                        }
                    )
                    if schedule == "Constant":
                        candidates["Constant + EMA"].append(
                            {
                                "lr": lr,
                                "weight_decay": wd,
                                "validation_risk": float(
                                    np.mean((xv @ avg - yv) ** 2) / 2
                                ),
                                "population_risk": risk(avg, truth, cov, noise_sd),
                                "training_risk": float(np.mean((x @ avg - y) ** 2) / 2),
                                "trace": avg_trace,
                            }
                        )
        for method in methods:
            best = min(candidates[method], key=lambda c: c["validation_risk"])
            traces[method].append(best.pop("trace"))
            selected[method].append(best)
    summary: dict[str, RegressionSummary] = {}
    for method in methods:
        vals = np.array([r["population_risk"] for r in selected[method]])
        summary[method] = {
            "mean_population_risk": float(vals.mean()),
            "sd_across_datasets": float(vals.std(ddof=1)),
            "mean_training_risk": float(
                np.mean([r["training_risk"] for r in selected[method]])
            ),
            "per_dataset": selected[method],
        }
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, method in enumerate(methods):
        arr = np.asarray(traces[method])
        for j in range(2):
            mean = arr[:, :, j].mean(axis=0)
            se = arr[:, :, j].std(axis=0, ddof=1) / np.sqrt(repeats)
            ax[j].plot(trace_steps, mean, label=method, color=COLORS[i])
            ax[j].fill_between(
                trace_steps, mean - se, mean + se, color=COLORS[i], alpha=0.12
            )
            ax[j].set_xlabel("Optimizer updates")
            ax[j].set_ylabel("Half mean squared error")
    ax[0].set_title("Fixed training data: selected trajectories")
    ax[1].set_title("Exact population risk; shading = 1 SE")
    ax[1].axhline(noise_sd**2 / 2, color="gray", ls="--", label="Noise floor")
    ax[1].legend(fontsize=8)
    savefig(fig, "schedule_trajectories.png")
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, method in enumerate(methods):
        vals = np.array([r["population_risk"] for r in selected[method]])
        ax.bar(i, vals.mean(), width=0.6, color=COLORS[i], alpha=0.28)
        ax.scatter(i + np.linspace(-0.16, 0.16, repeats), vals, color=COLORS[i], s=24)
    ax.set_xticks(range(4), methods)
    ax.set_ylabel("Final exact population risk")
    ax.set_title("Equal search budgets; each point is one finite-data replicate")
    ax.axhline(noise_sd**2 / 2, color="gray", ls="--", label="Noise floor")
    ax.legend()
    savefig(fig, "schedule_summary.png")
    ranking = sorted(methods, key=lambda m: summary[m]["mean_population_risk"])
    return {
        "data_seed_base": 1200,
        "truth_seed": 1101,
        "dimensions": d,
        "n_train": n,
        "n_validation": nv,
        "updates": steps,
        "batch_size": batch,
        "exposures_per_candidate": steps * batch,
        "equivalent_epochs": steps * batch / n,
        "dataset_replicates": repeats,
        "learning_rates": lrs,
        "weight_decays": decays,
        "candidates_per_method": 6,
        "ema_beta": beta,
        "noise_sd": noise_sd,
        "noise_floor": noise_sd**2 / 2,
        "mean_risk_ranking": ranking,
        "summary": summary,
        "note": "Validation chooses among six candidates. Population risk is never used for selection.",
    }


def binary_nll(p, y):
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def binary_ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    assert p.shape == y.shape and p.ndim == 1
    assert np.all((p >= 0) & (p <= 1)) and np.all((y == 0) | (y == 1))
    memberships = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(
            np.mean(memberships == b)
            * abs(y[memberships == b].mean() - p[memberships == b].mean())
            for b in range(bins)
            if np.any(memberships == b)
        )
    )


def ensemble_experiment():
    rng = np.random.default_rng(2201)
    a, b, draws, kmax = 6.0, 4.0, 40000, 64
    p = rng.beta(a, b, size=(draws, kmax))
    k = np.arange(1, kmax + 1)
    averages = np.cumsum(p, axis=1) / k
    losses = -np.log(averages)
    individual_mean_loss = np.cumsum(-np.log(p), axis=1) / k
    gap = individual_mean_loss - losses
    assert gap.min() > -1e-12
    mu = a / (a + b)
    variance = a * b / ((a + b) ** 2 * (a + b + 1))
    limit, coeff = -math.log(mu), variance / (2 * mu**2)
    mean = losses.mean(axis=0)
    se = losses.std(axis=0, ddof=1) / np.sqrt(draws)
    y = np.array([0, 0, 0, 1])
    pa, pb = np.array([0, 0, 0.5, 0.5]), np.array([0, 0.5, 0, 0.5])
    pm = (pa + pb) / 2
    calibration = {
        name: {
            "probabilities": probs.tolist(),
            "nll": binary_nll(probs, y),
            "ece": binary_ece(probs, y),
        }
        for name, probs in [("A", pa), ("B", pb), ("Mean", pm)]
    }
    assert calibration["Mean"]["nll"] < calibration["A"]["nll"]
    assert calibration["Mean"]["ece"] > calibration["A"]["ece"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(k, mean, color=COLORS[0], label="Monte Carlo mean NLL")
    ax[0].fill_between(
        k,
        mean - 2 * se,
        mean + 2 * se,
        color=COLORS[0],
        alpha=0.15,
        label="2 Monte Carlo SE",
    )
    ax[0].plot(
        k, limit + coeff / k, ls="--", color=COLORS[1], label="Local 1/K approximation"
    )
    ax[0].axhline(limit, color="gray", ls=":", label="-log E[p]")
    ax[0].set(
        xlabel="Independent members K",
        ylabel="NLL for one positive event",
        title="Specified toy probability law: Beta(6,4)",
    )
    ax[0].legend(fontsize=8)
    pos = np.arange(3)
    ax[1].bar(
        pos - 0.17,
        [calibration[m]["nll"] for m in ["A", "B", "Mean"]],
        0.32,
        label="NLL",
        color=COLORS[0],
    )
    ax[1].bar(
        pos + 0.17,
        [calibration[m]["ece"] for m in ["A", "B", "Mean"]],
        0.32,
        label="ECE",
        color=COLORS[1],
    )
    ax[1].set_xticks(pos, ["A", "B", "Mean"])
    ax[1].set(
        title="Exact four-type calibration counterexample",
        ylabel="Metric (dimensionless)",
    )
    ax[1].legend()
    savefig(fig, "ensemble_and_calibration.png")
    return {
        "seed": 2201,
        "distribution": "Beta(6,4), independent members; one positive event",
        "monte_carlo_replicates": draws,
        "max_members": kmax,
        "probability_mean": mu,
        "probability_variance": variance,
        "limit_minus_log_mean": limit,
        "delta_method_coefficient": coeff,
        "exact_single_member_expected_nll": float(digamma(a + b) - digamma(a)),
        "minimum_jensen_gap": float(gap.min()),
        "curve": [
            {
                "K": int(ki),
                "mean_nll": float(mi),
                "mc_se": float(si),
                "local_approximation": float(limit + coeff / ki),
            }
            for ki, mi, si in zip(k, mean, se)
        ],
        "best_member_counterexample": {
            "true_label": 1,
            "probabilities": [0.9, 0.1],
            "best_nll": -math.log(0.9),
            "ensemble_nll": -math.log(0.5),
            "mean_individual_nll": (-math.log(0.9) - math.log(0.1)) / 2,
        },
        "calibration_counterexample": {"labels": y.tolist(), "metrics": calibration},
        "note": "The limiting NLL is a property of the specified prediction distribution; it is not a Bayes entropy claim.",
    }


def mdp_exact(theta, gamma):
    p0 = expit(theta)
    rows = []
    for a in [0, 1]:
        p1 = expit(theta + (-0.4 if a == 0 else 0.7))
        for b in [0, 1]:
            prob = (p0 if a else 1 - p0) * (p1 if b else 1 - p1)
            r0 = 0.2 * a
            r1 = float(b) if a == 0 else (2.0 if b else -0.5)
            rows.append((prob, a - p0, b - p1, r0, r1, p1))
    objective = sum(p * (r0 + gamma * r1) for p, s0, s1, r0, r1, p1 in rows)
    grad = sum(
        p * (s0 * (r0 + gamma * r1) + gamma * s1 * r1) for p, s0, s1, r0, r1, p1 in rows
    )
    wrong = sum(
        p * (s0 * (r0 + gamma * r1) + s1 * r1) for p, s0, s1, r0, r1, p1 in rows
    )
    return objective, grad, wrong


def ppo_surrogate(log_ratio, adv, eps=0.2):
    ratio = np.exp(log_ratio)
    return np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)


def vtrace_targets(rewards, values, discounts, ratios, rho_cap=1.0, c_cap=1.0):
    rho, c = np.minimum(ratios, rho_cap), np.minimum(ratios, c_cap)
    out = np.empty(len(rewards))
    future = values[-1]
    for t in range(len(rewards) - 1, -1, -1):
        delta = rho[t] * (rewards[t] + discounts[t] * values[t + 1] - values[t])
        out[t] = values[t] + delta + discounts[t] * c[t] * (future - values[t + 1])
        future = out[t]
    return out


def rl_experiment():
    cases = []
    for adv in [1.0, -1.0]:
        for ratio in [0.6, 1.4]:
            z, h = math.log(ratio), 1e-6
            fd = float(
                (ppo_surrogate(z + h, adv) - ppo_surrogate(z - h, adv)) / (2 * h)
            )
            clipped = (adv > 0 and ratio > 1.2) or (adv < 0 and ratio < 0.8)
            exact = 0.0 if clipped else ratio * adv
            assert abs(fd - exact) < 1e-8
            cases.append(
                {
                    "advantage": adv,
                    "ratio": ratio,
                    "outside_interval": True,
                    "ppo_log_ratio_gradient": exact,
                    "finite_difference": fd,
                    "clipped_is_score_coefficient": min(ratio, 1.0) * adv,
                }
            )
    rewards, values = np.array([1.0, 0.3, -0.2]), np.array([0.4, 0.2, 0.1, 0.0])
    discounts = np.array([0.9, 0.9, 0.0])
    vt = vtrace_targets(rewards, values, discounts, np.ones(3))
    mc = np.array([1 + 0.9 * 0.3 - 0.9**2 * 0.2, 0.3 - 0.9 * 0.2, -0.2])
    assert np.allclose(vt, mc, atol=1e-12)
    rows = []
    for gamma in [0.2, 0.5, 0.9, 0.99]:
        theta, h = 0.3, 1e-6
        objective, gradient, wrong = mdp_exact(theta, gamma)
        finite = (mdp_exact(theta + h, gamma)[0] - mdp_exact(theta - h, gamma)[0]) / (
            2 * h
        )
        assert abs(gradient - finite) < 1e-8
        rows.append(
            {
                "theta": theta,
                "gamma": gamma,
                "objective": objective,
                "correct_gradient": gradient,
                "finite_difference": finite,
                "gradient_without_outer_discount": wrong,
                "absolute_verification_error": abs(gradient - finite),
            }
        )
    w = np.linspace(0.05, 2.4, 500)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for j, adv in enumerate([1.0, -1.0]):
        objective = ppo_surrogate(np.log(w), adv)
        active = ~(((adv > 0) & (w > 1.2)) | ((adv < 0) & (w < 0.8)))
        ax[0, j].plot(
            w, w * adv, ls=":", color="gray", label="Unclipped ratio objective"
        )
        ax[0, j].plot(w, objective, color=COLORS[0], label="PPO surrogate")
        ax[1, j].plot(
            w, w * adv * active, color=COLORS[0], label="PPO dL / d(log ratio)"
        )
        ax[1, j].plot(
            w,
            np.minimum(w, 1.5) * adv,
            color=COLORS[1],
            ls="--",
            label="Truncated IS score coefficient (cap 1.5)",
        )
        for i in range(2):
            ax[i, j].axvspan(0.8, 1.2, color="gray", alpha=0.08)
            ax[i, j].set_xlabel("Importance ratio w")
            ax[i, j].legend(fontsize=8)
        ax[0, j].set_title(f"Fixed advantage A = {adv:+.0f}")
        ax[0, j].set_ylabel("Objective value")
        ax[1, j].set_ylabel("Local ascent-gradient coefficient")
    savefig(fig, "ppo_and_truncated_is.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    gammas = [r["gamma"] for r in rows]
    ax.plot(
        gammas,
        [r["correct_gradient"] for r in rows],
        marker="o",
        color=COLORS[0],
        label="Exact discounted policy gradient",
    )
    ax.scatter(
        gammas,
        [r["finite_difference"] for r in rows],
        marker="x",
        s=65,
        color="black",
        label="Finite difference of J",
    )
    ax.plot(
        gammas,
        [r["gradient_without_outer_discount"] for r in rows],
        marker="s",
        color=COLORS[1],
        label="Omitting outer gamma^t",
    )
    ax.set(
        xlabel="Discount gamma",
        ylabel="dJ / dtheta",
        title="Enumerated two-step MDP, shared policy parameter",
    )
    ax.legend(fontsize=8)
    savefig(fig, "discounted_policy_gradient.png")
    return {
        "ppo_four_cases": cases,
        "gradient_coordinate": "log importance ratio; advantage held constant",
        "vtrace_onpolicy_targets": vt.tolist(),
        "exact_nstep_returns": mc.tolist(),
        "discounted_mdp": rows,
        "mdp_definition": {
            "p_a0_1": "sigmoid(theta)",
            "p_a1_1": "sigmoid(theta + (-0.4 if a0=0 else 0.7))",
            "r0": "0.2*a0",
            "r1": "a1 if a0=0, otherwise 2 if a1=1 else -0.5",
        },
        "note": "No RL training benchmark was run. These are exact finite-environment identities and local gradient checks.",
    }


def bootstrap_experiment():
    n, phi, mu, replicates, boots, block = 240, 0.8, 0.05, 300, 500, 12
    rng = np.random.default_rng(4401)
    covered = {"IID": [], "Circular blocks": []}
    widths = {"IID": [], "Circular blocks": []}
    allmeans = []
    first_draws = {}
    first_intervals = {}
    for rep in range(replicates):
        x = np.empty(n)
        x[0] = rng.normal()
        innovations = rng.normal(scale=np.sqrt(1 - phi**2), size=n - 1)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + innovations[t - 1]
        x += mu
        allmeans.append(float(x.mean()))
        idx = rng.integers(0, n, size=(boots, n))
        iid = x[idx].mean(axis=1)
        starts = rng.integers(0, n, size=(boots, math.ceil(n / block)))
        bidx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
        blocked = x[bidx.reshape(boots, -1)[:, :n]].mean(axis=1)
        for name, draws in [("IID", iid), ("Circular blocks", blocked)]:
            lo, hi = np.quantile(draws, [0.025, 0.975])
            covered[name].append(bool(lo <= mu <= hi))
            widths[name].append(float(hi - lo))
            if rep == 0:
                first_draws[name] = draws
                first_intervals[name] = [float(lo), float(hi)]
    first_sample_mean = allmeans[0]
    lags = np.arange(1, n)
    variance_mean = float((n + 2 * np.sum((n - lags) * phi**lags)) / n**2)
    summary = {}
    for name in covered:
        cov = float(np.mean(covered[name]))
        summary[name] = {
            "empirical_coverage": cov,
            "coverage_monte_carlo_se": math.sqrt(cov * (1 - cov) / replicates),
            "mean_interval_width": float(np.mean(widths[name])),
            "sd_interval_width": float(np.std(widths[name], ddof=1)),
        }
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    names = list(summary)
    for i, name in enumerate(names):
        s = summary[name]
        ax[0].bar(i, s["empirical_coverage"], color=COLORS[i], alpha=0.7)
        ax[0].errorbar(
            i,
            s["empirical_coverage"],
            yerr=2 * s["coverage_monte_carlo_se"],
            color="black",
            capsize=4,
        )
        ax[1].bar(i, s["mean_interval_width"], color=COLORS[i], alpha=0.7)
        ax[2].hist(
            first_draws[name],
            bins=30,
            density=True,
            alpha=0.45,
            color=COLORS[i],
            label=name,
        )
    ax[0].axhline(0.95, ls="--", color="gray", label="Nominal 95%")
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Finite-sample coverage; bars +/- 2 MC SE")
    ax[0].set_ylabel("Coverage probability")
    ax[0].legend(fontsize=8)
    ax[1].set_title("Mean percentile-interval width")
    ax[1].set_ylabel("Width in outcome units")
    for a in ax[:2]:
        a.set_xticks(range(2), ["IID", "Blocks (L=12)"])
    ax[2].axvline(first_sample_mean, color="black", ls=":", label="First sample mean")
    ax[2].axvline(mu, color="gray", ls="--", label="True mean")
    ax[2].set_title("Resampling one observed series")
    ax[2].set_xlabel("Resampled mean")
    ax[2].legend(fontsize=7)
    savefig(fig, "dependent_bootstrap.png")
    return {
        "seed": 4401,
        "process": "Stationary Gaussian AR(1), marginal variance 1",
        "n": n,
        "phi": phi,
        "true_mean": mu,
        "dataset_replicates": replicates,
        "bootstrap_replicates": boots,
        "circular_block_length": block,
        "interval": "95% percentile interval",
        "summary": summary,
        "exact_sd_of_mean": math.sqrt(variance_mean),
        "iid_population_sd_of_mean": 1 / math.sqrt(n),
        "empirical_sd_of_sample_means": float(np.std(allmeans, ddof=1)),
        "first_dataset": {
            "sample_mean": first_sample_mean,
            "intervals": first_intervals,
        },
        "note": "Block resampling is not forced to achieve nominal coverage. This stationary synthetic example is not evidence about real market dependence.",
    }


def main():
    results = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "numpy_version": np.__version__,
            "experiment_type": "CPU synthetic and exact numerical verification",
            "real_financial_data": False,
            "clinical_data": False,
            "gpu_training": False,
        }
    }
    print("Running finite_data_regression...", flush=True)
    regression = regression_experiment()
    results["finite_data_regression"] = regression
    for name, func in [
        ("ensembles", ensemble_experiment),
        ("policy_gradients", rl_experiment),
        ("dependent_bootstrap", bootstrap_experiment),
    ]:
        print(f"Running {name}...", flush=True)
        results[name] = func()
    results["validation"] = {
        "all_assertions_passed": True,
        "figure_count": len(list(FIG.glob("*.png"))),
    }
    encoded = json.dumps(results, ensure_ascii=False, indent=2)
    (ROOT / "results.json").write_text(encoded, encoding="utf-8")
    (ROOT.parent / "results.json").write_text(encoded, encoding="utf-8")
    print(
        json.dumps(
            {
                "regression_ranking": regression["mean_risk_ranking"],
                "regression_means": {
                    k: v["mean_population_risk"]
                    for k, v in regression["summary"].items()
                },
                "bootstrap": results["dependent_bootstrap"]["summary"],
                "validation": results["validation"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
