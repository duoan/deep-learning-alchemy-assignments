"""CPU-only, synthetic checks for chapters 2--4 of the optimization notes.

Run: python nqm_verify.py --out-dir nqm-output
Requires numpy, scipy and matplotlib. No dataset, GPU or network is used.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import solve_discrete_lyapunov


def scalar_loss(h, c, batch, eta, steps, theta0):
    """Finite-horizon recurrence, including eta*h == 2 without singularities."""
    second = float(theta0) ** 2
    history = [0.5 * h * second]
    a = 1.0 - eta * h
    for _ in range(steps):
        second = a * a * second + eta * eta * c / batch
        history.append(0.5 * h * second)
    return np.asarray(history)


def finite_diagonal_loss(h, c, batch, eta, steps, theta0, p=None):
    """Exact risk for a diagonal quadratic and fixed diagonal preconditioner."""
    p = np.ones_like(h) if p is None else p
    a2 = (1 - eta * p * h) ** 2
    # eta is strictly inside the stability region in callers of this helper.
    geometric = -np.expm1(steps * np.log(a2 + 1e-300)) / (1 - a2)
    second = a2**steps * theta0**2 + eta**2 * p**2 * c / batch * geometric
    return float(np.sum(0.5 * h * second))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    out = args.out_dir
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261123)
    results = {
        "seed": 20261123,
        "device": "CPU",
        "data": "synthetic only",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }

    # Experiment 1: exact finite-horizon NQM against independent Monte Carlo runs.
    h, c, batch, eta, theta0, steps, trials = 2.0, 9.0, 32, 0.2, 3.0, 40, 100_000
    exact = scalar_loss(h, c, batch, eta, steps, theta0)
    theta = np.full(trials, theta0)
    mc = [float(0.5 * h * np.mean(theta * theta))]
    rows = []
    for step in range(1, steps + 1):
        theta = (1 - eta * h) * theta - eta * rng.normal(0, np.sqrt(c / batch), trials)
        losses = 0.5 * h * theta**2
        mean = float(losses.mean())
        se = float(losses.std(ddof=1) / np.sqrt(trials))
        mc.append(mean)
        if step in (1, 5, 10, 40):
            assert abs(mean - exact[step]) < 6 * se
            rows.append(
                {"step": step, "exact": float(exact[step]), "mc": mean, "se": se}
            )
    results["scalar_nqm"] = {
        "h": h,
        "c": c,
        "batch": batch,
        "eta": eta,
        "theta0": theta0,
        "trials": trials,
        "checkpoints": rows,
        "stationary_loss": eta * c / (2 * batch * (2 - eta * h)),
    }
    boundary = scalar_loss(h, c, batch, 2 / h, steps, theta0)
    boundary_expected = 0.5 * h * theta0**2 + 2 * c * steps / (batch * h)
    assert np.isclose(boundary[-1], boundary_expected)
    results["stability_boundary"] = {
        "eta": 2 / h,
        "steps": steps,
        "finite_risk": float(boundary[-1]),
    }

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.5), layout="constrained")
    ax[0].semilogy(exact, color="#173e66", label="Exact expectation")
    ax[0].semilogy(
        np.arange(0, steps + 1, 2),
        np.asarray(mc)[::2],
        "o",
        markersize=3.6,
        color="#b45c36",
        label="100,000 CPU trajectories",
    )
    ax[0].set(
        xlabel="Optimizer steps",
        ylabel="Expected quadratic loss",
        title="Finite-horizon check",
    )
    ax[0].legend(fontsize=8)
    for rate in (0.2, 0.9, 1.0, 1.05):
        ax[1].semilogy(
            scalar_loss(h, c, batch, rate, steps, theta0), label=f"eta={rate:g}"
        )
    ax[1].set(
        xlabel="Optimizer steps",
        ylabel="Expected quadratic loss",
        title="Boundary is finite at fixed time",
    )
    ax[1].legend(fontsize=8)
    fig.savefig(figdir / "nqm_finite_horizon.png", dpi=200)
    fig.savefig(figdir / "nqm_finite_horizon.pdf")
    plt.close(fig)

    # Experiment 2: a noncommuting covariance still gives the eigenbasis risk formula.
    H = np.diag([1.0, 4.0])
    C = np.array([[1.0, 0.8], [0.8, 1.0]])
    eta2, batch2 = 0.2, 16
    A = np.eye(2) - eta2 * H
    cov = solve_discrete_lyapunov(A, eta2**2 * C / batch2)
    a = np.diag(A)
    entrywise = eta2**2 * C / (batch2 * (1 - a[:, None] * a[None, :]))
    risk_trace = float(0.5 * np.trace(H @ cov))
    risk_diag = float(
        np.sum(eta2 * np.diag(C) / (2 * batch2 * (2 - eta2 * np.diag(H))))
    )
    assert not np.allclose(H @ C, C @ H)
    assert np.allclose(cov, entrywise, atol=1e-14)
    assert np.isclose(risk_trace, risk_diag, atol=1e-14)
    results["noncommuting_covariance"] = {
        "H": H.tolist(),
        "C": C.tolist(),
        "eta": eta2,
        "batch": batch2,
        "stationary_covariance": cov.tolist(),
        "risk": risk_trace,
    }

    # Experiment 3: heavy-ball stationary risk, exact covariance, Monte Carlo.
    h3, c3, batch3, beta, eta3 = 1.0, 4.0, 16, 0.9, 0.01
    A3 = np.array([[1 - eta3 * h3, -eta3 * beta], [h3, beta]])
    u = np.array([-eta3, 1.0])
    S3 = solve_discrete_lyapunov(A3, c3 / batch3 * np.outer(u, u))
    predicted3 = (
        eta3
        * c3
        * (1 + beta)
        / (2 * batch3 * (1 - beta) * (2 * (1 + beta) - eta3 * h3))
    )
    assert np.isclose(0.5 * h3 * S3[0, 0], predicted3, atol=1e-14)
    theta3, velocity = np.zeros(60_000), np.zeros(60_000)
    for _ in range(600):
        velocity = (
            beta * velocity
            + h3 * theta3
            + rng.normal(0, np.sqrt(c3 / batch3), theta3.size)
        )
        theta3 -= eta3 * velocity
    losses3 = 0.5 * h3 * theta3**2
    se3 = float(losses3.std(ddof=1) / np.sqrt(theta3.size))
    assert abs(float(losses3.mean()) - predicted3) < 6 * se3
    results["heavy_ball"] = {
        "h": h3,
        "c": c3,
        "batch": batch3,
        "beta": beta,
        "eta_sum_convention": eta3,
        "effective_eta": eta3 / (1 - beta),
        "spectral_radius": float(max(abs(np.linalg.eigvals(A3)))),
        "exact_stationary_risk": predicted3,
        "mc_risk": float(losses3.mean()),
        "mc_se": se3,
        "mc_trajectories": int(theta3.size),
        "mc_steps": 600,
        "sgd_same_effective_eta_risk": 0.1 * c3 / (2 * batch3 * (2 - 0.1 * h3)),
    }

    # Experiment 4: correlation refers to joint sampling, not merely stored data overlap.
    corr_batch, rho, trials4 = 128, 0.8, 100_000
    ks = np.arange(1, corr_batch)
    tau = float(1 + 2 * np.sum((1 - ks / corr_batch) * rho**ks))
    z = rng.normal(size=trials4)
    total = z.copy()
    for _ in range(1, corr_batch):
        z = rho * z + np.sqrt(1 - rho * rho) * rng.normal(size=trials4)
        total += z
    average = total / corr_batch
    measured_var = float(np.mean(average * average))
    var_se = float(np.std(average * average, ddof=1) / np.sqrt(trials4))
    expected_var = tau / corr_batch
    assert abs(measured_var - expected_var) < 6 * var_se
    results["correlated_batch"] = {
        "batch": corr_batch,
        "rho": rho,
        "variance_inflation": tau,
        "effective_batch": corr_batch / tau,
        "exact_variance": expected_var,
        "mc_second_moment": measured_var,
        "mc_se": var_se,
    }

    # Experiment 5: fixed-example-budget optimum with a common log-spaced LR grid.
    hs = np.geomspace(1.0, 0.001, 80)
    cs = hs.copy()
    x0 = np.ones_like(hs)
    budget = 8192
    batches = 2 ** np.arange(0, 13)
    rates = np.geomspace(1e-5, 1.999, 1800)
    sweep = []
    for B in batches:
        T = budget // int(B)
        values = np.asarray(
            [finite_diagonal_loss(hs, cs, int(B), rate, T, x0) for rate in rates]
        )
        best = int(values.argmin())
        sweep.append(
            {
                "batch": int(B),
                "steps": T,
                "best_eta_on_grid": float(rates[best]),
                "best_final_loss_on_grid": float(values[best]),
            }
        )
    results["fixed_example_sweep"] = {
        "examples": budget,
        "dimension": len(hs),
        "spectrum": "geomspace(1, .001, 80)",
        "C_diagonal": "same as H",
        "theta0": "all ones",
        "lr_grid_points": len(rates),
        "rows": sweep,
    }
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.5), layout="constrained")
    ax[0].loglog(batches, [r["best_eta_on_grid"] for r in sweep], "o-", color="#173e66")
    ax[0].axhline(2.0, color="#b45c36", linestyle="--", label="Stability ceiling: 2")
    anchor = sweep[0]["best_eta_on_grid"]
    ax[0].loglog(
        batches,
        anchor * batches,
        linestyle=":",
        color="#677785",
        label="Linear reference",
    )
    ax[0].set(
        xlabel="Batch size",
        ylabel="Best learning rate on grid",
        title="Finite-budget optimum",
    )
    ax[0].legend(fontsize=8)
    ax[1].loglog(
        batches, [r["best_final_loss_on_grid"] for r in sweep], "o-", color="#173e66"
    )
    ax[1].set(
        xlabel="Batch size",
        ylabel="Final expected loss",
        title="Exactly 8,192 processed examples",
    )
    fig.savefig(figdir / "nqm_batch_scaling.png", dpi=200)
    fig.savefig(figdir / "nqm_batch_scaling.pdf")
    plt.close(fig)

    # Numeric hand calculations used in the prose.
    H4, C4, x04 = np.array([1.0, 0.01]), np.ones(2), np.ones(2)
    pre_rows = []
    for B in (32, 32768):
        pre_rows.append(
            {
                "batch": B,
                "SGD_risk_at_step20": finite_diagonal_loss(H4, C4, B, 0.5, 20, x04),
                "inverse_H_risk_at_step20": finite_diagonal_loss(
                    H4, C4, B, 0.5, 20, x04, 1 / H4
                ),
            }
        )
    results["preconditioning_example"] = {
        "H": H4.tolist(),
        "C": C4.tolist(),
        "theta0": x04.tolist(),
        "eta": 0.5,
        "rows": pre_rows,
        "note": "Fixed-LR teaching example; not a tuned optimizer ranking.",
    }
    results["wall_clock_toy"] = [
        {
            "batch": B,
            "steps": 1000 + 1024000 / B,
            "seconds_per_step": 0.05 + 0.0001 * B,
            "total_seconds": (1000 + 1024000 / B) * (0.05 + 0.0001 * B),
        }
        for B in (128, 512, 2048, 8192)
    ]
    results["checks"] = (
        "All deterministic identities and all 6-standard-error Monte Carlo checks passed."
    )
    (out / "nqm_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(out / "nqm_results.json"),
                "checks": results["checks"],
                "scalar_final": results["scalar_nqm"]["checkpoints"][-1],
                "momentum": results["heavy_ball"],
                "correlation": results["correlated_batch"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
