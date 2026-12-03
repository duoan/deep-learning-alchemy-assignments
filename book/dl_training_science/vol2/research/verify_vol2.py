#!/usr/bin/env python3
"""CPU, offline synthetic experiments accompanying Volume 2.

Run with the bundled Python. All losses and curves are computed from the
declared functions or recurrences. No fitted or hand-drawn training curves.
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 140,
        "savefig.dpi": 180,
    }
)
RESULTS: dict[str, object] = {
    "seed_policy": "Independent fixed NumPy Generator seeds documented per experiment",
    "evidence_type": "Executed CPU synthetic experiments; no neural-language-model training",
    "software": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    },
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def permutation():
    x = np.linspace(-2.5, 2.5, 401)
    # Each row contains incoming weight, hidden bias, outgoing weight.
    p = np.array([[1.4, -0.7, 1.2], [-0.8, 0.4, -0.9], [2.2, 1.1, 0.6]])
    q = p[[2, 0, 1]].copy()

    def f(theta):
        return np.tanh(x[:, None] * theta[:, 0] + theta[:, 1]) @ theta[:, 2] + 0.15

    target = f(p)
    cost = ((p[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(cost)
    aligned = q[cols]
    ts = np.linspace(0, 1, 101)

    def loss(a):
        return float(np.mean((f(a) - target) ** 2))

    raw = np.array([loss((1 - t) * p + t * q) for t in ts])
    match = np.array([loss((1 - t) * p + t * aligned) for t in ts])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(x, target, label="Original = permuted = aligned")
    ax[0].plot(x, f((p + q) / 2), "--", label="Unaligned midpoint")
    ax[0].set(
        xlabel="Input x", ylabel="Network output", title="Exact functional symmetry"
    )
    ax[0].legend(fontsize=8)
    ax[1].plot(ts, raw, label="Before hidden-unit alignment")
    ax[1].plot(ts, match, "--", label="After alignment")
    ax[1].set(
        xlabel="Interpolation fraction",
        ylabel="Mean squared error",
        title="Whole-path loss",
    )
    ax[1].legend(fontsize=8)
    save(fig, "v2_01_permutation.png")
    RESULTS["permutation"] = {
        "architecture": "1-3-1 tanh; output bias 0.15",
        "parameters_rows_w_b_a": p.tolist(),
        "permutation": [2, 0, 1],
        "alignment_columns": cols.tolist(),
        "grid_points": len(x),
        "max_function_error_between_endpoints": float(np.max(np.abs(f(p) - f(q)))),
        "midpoint_mse_unaligned": raw[50],
        "maximum_path_mse_unaligned": float(raw.max()),
        "maximum_path_mse_aligned": float(match.max()),
        "interpretation": "Permuted copies of one fixed network, not independently trained models",
    }
    assert np.max(np.abs(f(p) - f(q))) < 1e-12 and match.max() < 1e-24


def spectra():
    rng = np.random.default_rng(1202)
    n, samples = 240, 40
    a = rng.normal(size=(n, n))
    goe = (a + a.T) / np.sqrt(2 * n)
    e = np.linalg.eigvalsh(goe)
    j = rng.normal(size=(samples, n)) / np.sqrt(samples)
    psd = np.linalg.eigvalsh(j.T @ j)
    matrix_free = lanczos(lambda v: j.T @ (j @ v), n, 48, seed=1202)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    shifts = [0.0, 1.2, 2.1]
    for s in shifts:
        ax[0].hist(
            e + s,
            bins=35,
            density=True,
            histtype="step",
            linewidth=1.5,
            label=f"GOE + {s:g} I",
        )
    ax[0].axvline(0, color="black", ls=":", lw=1)
    ax[0].set(
        xlabel="Eigenvalue", ylabel="Density", title="Chosen shifts of a random matrix"
    )
    ax[0].legend(fontsize=8)
    ax[1].hist(psd, bins=35, color="#267d8d")
    ax[1].set(
        xlabel="Eigenvalue", ylabel="Count", title="Least-squares Hessian: J.T @ J"
    )
    ax[1].text(
        0.97,
        0.9,
        f"Parameters: {n}\nObservations: {samples}\nNumerical nullity: {(np.abs(psd) < 1e-10).sum()}",
        transform=ax[1].transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    save(fig, "v2_02_spectra.png")
    RESULTS["spectra"] = {
        "seed": 1202,
        "dimension": n,
        "least_squares_observations": samples,
        "goe_negative_fraction_by_shift": {
            str(s): float(np.mean(e + s < 0)) for s in shifts
        },
        "goe_eigenvalue_min_max": [float(e.min()), float(e.max())],
        "least_squares_nullity_tolerance_1e_minus_10": int((np.abs(psd) < 1e-10).sum()),
        "least_squares_exact_top": float(psd[-1]),
        "matrix_free_JTJ_lanczos_max_min_residual_orth_error": list(matrix_free),
        "interpretation": "No energy/critical-point sampling; no claim about a neural-network Hessian",
    }
    assert abs(matrix_free[0] - psd[-1]) < 1e-8


def river():
    rng = np.random.default_rng(1203)
    steps, runs = 800, 512
    h_r, h_h, lr, sig, beta, decay_start = 0.015, 8.0, 0.2, 0.7, 0.97, 600
    lrs = np.full(steps, lr)
    lrs[decay_start:] = np.linspace(lr, 0, steps - decay_start)
    noises = rng.normal(size=(steps, runs))
    all_records = {}
    summary = {}
    for noisy in (False, True):
        x = np.full(runs, 4.0)
        y = np.full(runs, 0.5)
        xd = x.copy()
        yd = y.copy()
        ex = x.copy()
        ey = y.copy()
        records = {k: [] for k in ("constant", "ema", "wsd")}
        for t in range(steps + 1):
            for k, a, b in [("constant", x, y), ("ema", ex, ey), ("wsd", xd, yd)]:
                riv = 0.5 * h_r * a * a
                hill = 0.5 * h_h * b * b
                records[k].append(
                    [
                        riv.mean(),
                        hill.mean(),
                        (riv + hill).mean(),
                        (riv + hill).std(ddof=1) / np.sqrt(runs),
                    ]
                )
            if t == steps:
                break
            eps = sig * noises[t] if noisy else np.zeros(runs)
            x = (1 - lr * h_r) * x
            y = (1 - lr * h_h) * y - lr * eps
            xd = (1 - lrs[t] * h_r) * xd
            yd = (1 - lrs[t] * h_h) * yd - lrs[t] * eps
            ex = beta * ex + (1 - beta) * x
            ey = beta * ey + (1 - beta) * y
        label = "noisy" if noisy else "deterministic"
        all_records[label] = {k: np.array(v) for k, v in records.items()}
        summary[label] = {
            k: {
                "river_loss": v[-1][0],
                "hill_loss": v[-1][1],
                "total_loss": v[-1][2],
                "standard_error_total": v[-1][3],
            }
            for k, v in all_records[label].items()
        }
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    colors = {"constant": "#cb7624", "ema": "#238b8d", "wsd": "#334a76"}
    for idx, label in enumerate(("deterministic", "noisy")):
        for k, r in all_records[label].items():
            ax[0, idx].semilogy(r[:, 2], color=colors[k], label=k.upper())
        ax[0, idx].axvline(decay_start, color="gray", ls=":")
        ax[0, idx].set(
            xlabel="Step",
            ylabel="Mean loss",
            title=f"{label.capitalize()} quadratic valley",
        )
        ax[0, idx].legend(fontsize=8)
    for k, r in all_records["noisy"].items():
        ax[1, 0].semilogy(r[:, 0], color=colors[k], label=k.upper())
        ax[1, 1].semilogy(r[:, 1], color=colors[k], label=k.upper())
    theory = lr * sig**2 / (2 * (2 - lr * h_h))
    ax[1, 1].axhline(
        theory, color="black", ls="--", lw=1, label="Constant-LR stationary theory"
    )
    for a, name in zip(ax[1], ("River component", "Hill component")):
        a.axvline(decay_start, color="gray", ls=":")
        a.set(xlabel="Step", ylabel="Mean component loss", title=name + " with noise")
        a.legend(fontsize=8)
    save(fig, "v2_03_river.png")
    a = 1 - lr * h_h
    ema_factor = (1 - beta) / (1 + beta) * (1 + beta * a) / (1 - beta * a)
    RESULTS["river"] = {
        "seed": 1203,
        "steps": steps,
        "independent_runs": runs,
        "h_river": h_r,
        "h_hill": h_h,
        "constant_lr": lr,
        "noise_std_hill": sig,
        "noise_std_river": 0.0,
        "ema_beta": beta,
        "initial_x_y": [4, 0.5],
        "decay_start": decay_start,
        "decay": "Linear from 0.2 to zero, inclusive, for final 200 updates",
        "constant_stationary_hill_loss": theory,
        "ema_stationary_hill_loss": theory * ema_factor,
        "final": summary,
        "noisy_constant_hill_mean_last_200": float(
            all_records["noisy"]["constant"][-200:, 1].mean()
        ),
        "noisy_ema_hill_mean_last_200": float(
            all_records["noisy"]["ema"][-200:, 1].mean()
        ),
    }
    deterministic = all_records["deterministic"]
    noisy = all_records["noisy"]
    np.savez_compressed(
        ROOT / "river_curves.npz",
        learning_rates=lrs,
        deterministic_constant=deterministic["constant"],
        deterministic_ema=deterministic["ema"],
        deterministic_wsd=deterministic["wsd"],
        noisy_constant=noisy["constant"],
        noisy_ema=noisy["ema"],
        noisy_wsd=noisy["wsd"],
    )


def nonlinear():
    # L = (x-1)^2/2 + a*x^2*y^2/2 + k*z^2/2.
    a, k, eta, steps = 10.0, 0.01, 0.22, 1400

    def loss(w):
        x, y, z = w
        return 0.5 * (x - 1) ** 2 + 0.5 * a * x * x * y * y + 0.5 * k * z * z

    def grad(w):
        x, y, z = w
        return np.array([x - 1 + a * x * y * y, a * x * x * y, k * z])

    def hess(w):
        x, y, z = w
        return np.array(
            [
                [1 + a * y * y, 2 * a * x * y, 0],
                [2 * a * x * y, a * x * x, 0],
                [0, 0, k],
            ]
        )

    w = np.array([0.7, 0.08, 3.0])
    trajectory = [w.copy()]
    for _ in range(steps):
        w = w - eta * grad(w)
        trajectory.append(w.copy())
    trajectory = np.array(trajectory)
    losses = np.array([loss(w) for w in trajectory])
    raw_s = np.array([np.linalg.eigvalsh(hess(w))[-1] for w in trajectory])
    projected_s = np.maximum(1, a * trajectory[:, 0] ** 2)
    center_loss = 0.5 * (trajectory[:, 0] - 1) ** 2 + 0.5 * k * trajectory[:, 2] ** 2
    xstar = np.sqrt(2 / (eta * a))
    ystar = np.sqrt((1 - xstar) / (a * xstar))
    expected_w = np.array([xstar, ystar, 0.0])
    cycle_error = np.linalg.norm(
        expected_w - eta * grad(expected_w) - np.array([xstar, -ystar, 0.0])
    )
    b = 1 - eta / xstar
    c = 2 * eta * a * xstar * ystar
    Jplus = np.array([[b, -c], [-c, -1.0]])
    Jminus = np.array([[b, c], [c, -1.0]])
    Jtwo = Jminus @ Jplus
    cycle_radius = float(np.max(np.abs(np.linalg.eigvals(Jtwo))))
    # Independent finite-difference validation of the analytic derivatives.
    rng = np.random.default_rng(1204)
    ge, he = [], []
    eps = 1e-5
    for _ in range(8):
        v = rng.normal(size=3)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        ge.append(
            abs((loss(v + eps * d) - loss(v - eps * d)) / (2 * eps) - grad(v) @ d)
        )
        he.append(
            np.linalg.norm(
                (grad(v + eps * d) - grad(v - eps * d)) / (2 * eps) - hess(v) @ d
            )
        )
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    ax[0, 0].semilogy(losses, label="L at actual iterate")
    ax[0, 0].semilogy(center_loss, label="L at (x, 0, z)")
    ax[0, 0].set(xlabel="Step", ylabel="Loss", title="Actual GD on a smooth polynomial")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].plot(raw_s, label="Top eigenvalue at actual iterate")
    ax[0, 1].plot(projected_s, label="Top eigenvalue at (x, 0, z)")
    ax[0, 1].axhline(2 / eta, ls="--", color="black", label="2 / eta")
    ax[0, 1].set(
        xlabel="Step",
        ylabel="Sharpness",
        title="Iterate curvature is not center curvature",
    )
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(trajectory[:400, 0], trajectory[:400, 1], ".-", ms=2, lw=0.5)
    ax[1, 0].scatter(
        [xstar, xstar], [ystar, -ystar], marker="x", color="red", label="Exact 2-cycle"
    )
    ax[1, 0].set(xlabel="x", ylabel="y", title="Computed trajectory, first 400 steps")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(np.arange(1300, 1341), trajectory[1300:1341, 1], ".-")
    ax[1, 1].axhline(ystar, color="gray", ls=":")
    ax[1, 1].axhline(-ystar, color="gray", ls=":")
    ax[1, 1].set(
        xlabel="Step", ylabel="y", title="Actual late iterates: persistent alternation"
    )
    save(fig, "v2_04_nonlinear.png")
    RESULTS["nonlinear"] = {
        "seed_derivative_check": 1204,
        "objective": "0.5*(x-1)^2 + 0.5*a*x^2*y^2 + 0.5*k*z^2",
        "a": a,
        "k": k,
        "eta": eta,
        "steps": steps,
        "initial": [0.7, 0.08, 3],
        "predicted_cycle_x": float(xstar),
        "predicted_cycle_abs_y": float(ystar),
        "cycle_recurrence_error": float(cycle_error),
        "threshold": 2 / eta,
        "two_step_xy_jacobian": Jtwo.tolist(),
        "two_step_xy_spectral_radius": cycle_radius,
        "two_step_xy_trace": float(np.trace(Jtwo)),
        "two_step_xy_determinant": float(np.linalg.det(Jtwo)),
        "two_step_z_multiplier": float((1 - eta * k) ** 2),
        "final_point": trajectory[-1].tolist(),
        "final_loss": float(losses[-1]),
        "final_raw_sharpness": float(raw_s[-1]),
        "final_projected_sharpness": float(projected_s[-1]),
        "late_x_mean": float(trajectory[-200:, 0].mean()),
        "late_abs_y_mean": float(np.abs(trajectory[-200:, 1]).mean()),
        "max_directional_gradient_error": max(ge),
        "max_hessian_vector_error": max(he),
        "interpretation": "Mechanism model with an exact nonzero-loss 2-cycle, not a general convergence or neural-network EoS theorem",
    }
    assert cycle_error < 1e-12 and max(ge) < 1e-6 and max(he) < 1e-6
    assert cycle_radius < 1 and abs((1 - eta * k) ** 2) < 1
    np.savez_compressed(
        ROOT / "nonlinear_trajectory.npz",
        weights=trajectory,
        loss=losses,
        raw_sharpness=raw_s,
        projected_sharpness=projected_s,
    )


def momentum():
    betas = np.linspace(0, 0.94, 180)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, ema, xmax in zip(axs, (False, True), (4.5, 65)):
        q = np.linspace(0.001, xmax, 360)
        b, qq = np.meshgrid(betas, q, indexing="ij")
        c = 1 + b - qq * ((1 - b) if ema else 1)
        disc = np.sqrt((c * c - 4 * b).astype(complex))
        radius = np.maximum(np.abs((c + disc) / 2), np.abs((c - disc) / 2))
        ax.pcolormesh(
            q, betas, radius < 1, cmap="Blues", vmin=0, vmax=1, shading="auto"
        )
        boundary = 2 * (1 + betas) / ((1 - betas) if ema else 1)
        ax.plot(boundary, betas, "r--", lw=1.4, label="Analytic stability boundary")
        ax.set(
            xlabel="eta * lambda",
            ylabel="Momentum beta",
            xlim=(0, xmax),
            title="EMA-normalized momentum" if ema else "Unnormalized heavy ball",
        )
        ax.legend(fontsize=8)
    save(fig, "v2_05_momentum.png")
    checks = []
    for b in (0.0, 0.5, 0.9):
        for ema in (False, True):
            threshold = 2 * (1 + b) / ((1 - b) if ema else 1)

            def rho(q):
                c = 1 + b - q * ((1 - b) if ema else 1)
                return float(np.max(np.abs(np.roots([1, -c, b]))))

            checks.append(
                {
                    "beta": b,
                    "ema_normalized": ema,
                    "threshold": threshold,
                    "rho_at_99pct": rho(0.99 * threshold),
                    "rho_at_101pct": rho(1.01 * threshold),
                }
            )
    RESULTS["momentum"] = {
        "checks": checks,
        "evidence_type": "Exact 2-by-2 recurrence eigenvalues",
    }
    assert all(r["rho_at_99pct"] < 1 and r["rho_at_101pct"] > 1 for r in checks)


def lanczos(matvec, n, m, seed=1205):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=n)
    q /= np.linalg.norm(q)
    basis, alphas, off = [], [], []
    prev = np.zeros(n)
    bprev = 0.0
    for j in range(min(m, n)):
        basis.append(q.copy())
        w = matvec(q) - bprev * prev
        alpha = float(q @ w)
        w -= alpha * q
        Q = np.column_stack(basis)
        for _ in range(2):
            w -= Q @ (Q.T @ w)
        b = np.linalg.norm(w)
        alphas.append(alpha)
        if b < 1e-12 or j == min(m, n) - 1:
            break
        off.append(float(b))
        prev, q, bprev = q, w / b, b
    T = np.diag(alphas)
    if off:
        T += np.diag(off, 1) + np.diag(off, -1)
    vals, vecs = np.linalg.eigh(T)
    Q = np.column_stack(basis)
    u = Q @ vecs[:, -1]
    return (
        float(vals[-1]),
        float(vals[0]),
        float(np.linalg.norm(matvec(u) - vals[-1] * u)),
        float(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]))),
    )


def spectral_probes():
    rng = np.random.default_rng(1205)

    def power(H, steps=40):
        v = np.ones(H.shape[0])
        v /= np.linalg.norm(v)
        for _ in range(steps):
            v = H @ v
            v /= np.linalg.norm(v)
        return float(v @ H @ v)

    counter = np.diag([-10.0, 1.0])
    c_lan = lanczos(lambda v: counter @ v, 2, 2)
    n = 96
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigenvalues = np.r_[-10.0, -4.0, np.linspace(-1.5, 3.5, n - 2)]
    H = (Q * eigenvalues) @ Q.T
    exact = np.linalg.eigvalsh(H)
    ms = [4, 8, 12, 20, 32, 48]
    outputs = [lanczos(lambda v: H @ v, n, m) for m in ms]
    reps, max_samples = 128, 128
    Z = rng.choice(np.array([-1.0, 1.0]), size=(reps, max_samples, n))
    Zflat = Z.reshape(-1, n)
    estimates = ((Zflat @ H) * Zflat).sum(axis=1).reshape(reps, max_samples)
    cumulative = np.cumsum(estimates, axis=1) / np.arange(1, max_samples + 1)
    counts = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    errors = np.sqrt(np.mean((cumulative[:, counts - 1] - np.trace(H)) ** 2, axis=0))
    variance_one = 2 * (np.sum(H * H) - np.sum(np.diag(H) ** 2))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].bar(
        ["True max", "Power", "Lanczos max"],
        [1, power(counter), c_lan[0]],
        color=["#238b8d", "#cb7624", "#334a76"],
    )
    ax[0].axhline(0, color="black", lw=0.7)
    ax[0].set(ylabel="Estimated eigenvalue", title="Counterexample: diag(-10, 1)")
    ax[1].semilogy(
        ms,
        [max(abs(v[0] - exact[-1]), 1e-16) for v in outputs],
        "o-",
        label="Top eigenvalue error",
    )
    ax[1].semilogy(ms, [v[2] for v in outputs], "s-", label="Ritz residual norm")
    ax[1].set(
        xlabel="Lanczos steps",
        ylabel="Absolute error / residual",
        title="Reorthogonalized Lanczos",
    )
    ax[1].legend(fontsize=8)
    ax[2].loglog(counts, errors, "o-", label="Empirical RMSE, 128 repetitions")
    ax[2].loglog(
        counts,
        np.sqrt(variance_one / counts),
        "--",
        label="Theoretical standard deviation",
    )
    ax[2].set(
        xlabel="Rademacher probes",
        ylabel="Trace-estimate error",
        title="Hutchinson trace estimator",
    )
    ax[2].legend(fontsize=7)
    save(fig, "v2_06_probes.png")
    RESULTS["spectral_probes"] = {
        "seed": 1205,
        "counterexample": {
            "diagonal": [-10, 1],
            "true_max": 1.0,
            "power_result": power(counter),
            "lanczos_max_min_residual_orth_error": list(c_lan),
        },
        "matrix_dimension": n,
        "true_max": exact[-1],
        "true_min": exact[0],
        "true_trace": float(np.trace(H)),
        "power_result": power(H),
        "lanczos": [
            {
                "iterations": m,
                "maximum_ritz": v[0],
                "minimum_ritz": v[1],
                "top_residual_norm": v[2],
                "orthogonality_error": v[3],
            }
            for m, v in zip(ms, outputs)
        ],
        "hutchinson_repetitions": reps,
        "hutchinson_probe_counts": counts.tolist(),
        "hutchinson_rmse": errors.tolist(),
        "hutchinson_theoretical_sd": np.sqrt(variance_one / counts).tolist(),
    }
    assert abs(c_lan[0] - 1) < 1e-10 and abs(c_lan[1] + 10) < 1e-10
    assert abs(outputs[-1][0] - exact[-1]) < 1e-5 and outputs[-1][2] < 0.01


if __name__ == "__main__":
    permutation()
    spectra()
    river()
    nonlinear()
    momentum()
    spectral_probes()
    RESULTS["figures"] = sorted(p.name for p in FIG.glob("*.png"))
    RESULTS["checks_passed"] = True
    text = json.dumps(RESULTS, ensure_ascii=False, indent=2, allow_nan=False)
    (ROOT / "results.json").write_text(text + "\n", encoding="utf-8")
    (ROOT.parent / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)
