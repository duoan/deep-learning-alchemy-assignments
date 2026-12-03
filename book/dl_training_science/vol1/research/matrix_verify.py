"""CPU/float64 experiments accompanying chapters 7-9.
Run: OPENBLAS_NUM_THREADS=1 python matrix_verify.py
This is an original didactic reference, not a production Muon implementation.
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


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def quintic(x):
    return 3.4445 * x - 4.775 * x**3 + 2.0315 * x**5


def iterate(x, k=5):
    z = np.asarray(x, dtype=np.float64).copy()
    for _ in range(k):
        z = quintic(z)
    return z


def matrix_ns(g, steps=5):
    n = np.linalg.norm(g)
    if n == 0:
        return np.zeros_like(g)
    x = g / n
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return x.T if transposed else x


def initialize(n, d, c, n0, mode, seed):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(size=(n, d)) / np.sqrt(d),
        rng.normal(size=(n, n)) / np.sqrt(n),
        rng.normal(size=(c, n)) / np.sqrt(n0 if mode == "mup" else n),
    ]


def forward(p, x, multiplier):
    z1 = x @ p[0].T
    h1 = np.tanh(z1)
    z2 = h1 @ p[1].T
    h2 = np.tanh(z2)
    f = (h2 @ p[2].T) / multiplier
    return z1, h1, z2, h2, f


def loss_grad(p, x, y, multiplier):
    z1, h1, z2, h2, f = forward(p, x, multiplier)
    df = (f - y) / f.size
    g2 = df.T @ h2 / multiplier
    dz2 = (df @ p[2] / multiplier) * (1 - h2 * h2)
    g1 = dz2.T @ h1
    dz1 = (dz2 @ p[1]) * (1 - h1 * h1)
    g0 = dz1.T @ x
    return float(0.5 * np.mean((f - y) ** 2)), [g0, g1, g2]


def gradient_check():
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(5, 3)), rng.normal(size=(5, 2))
    p = initialize(4, 3, 2, 2, "mup", 1)
    loss, g = loss_grad(p, x, y, 2)
    err = []
    for j, idx in enumerate([(1, 2), (2, 1), (0, 3)]):
        old = p[j][idx]
        eps = 1e-6
        p[j][idx] = old + eps
        lp = loss_grad(p, x, y, 2)[0]
        p[j][idx] = old - eps
        lm = loss_grad(p, x, y, 2)[0]
        p[j][idx] = old
        err.append(abs((lp - lm) / (2 * eps) - g[j][idx]))
    assert max(err) < 1e-7, err
    return max(err)


def coord_checks():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(32, 8))
    y = np.column_stack(
        [
            np.sin(x[:, 0]) + 0.3 * x[:, 1] * x[:, 2],
            -0.8 * np.cos(x[:, 2]) + 0.4 * x[:, 3],
        ]
    )
    records = []
    for mode in ["sp", "mup"]:
        for n in [32, 64, 128, 256, 512]:
            for seed in [11, 22, 33]:
                n0 = 32
                mult = n / n0 if mode == "mup" else 1.0
                p = initialize(n, 8, 2, n0, mode, seed)
                m = [np.zeros_like(a) for a in p]
                v = [np.zeros_like(a) for a in p]
                base = forward(p, x, mult)
                for t in range(1, 11):
                    loss, grads = loss_grad(p, x, y, mult)
                    for j, g in enumerate(grads):
                        m[j] = 0.9 * m[j] + 0.1 * g
                        v[j] = 0.99 * v[j] + 0.01 * g * g
                        lr = 0.01 / (n / n0) if (mode == "mup" and j == 1) else 0.01
                        eps = 1e-12 / (n / n0) if mode == "mup" else 1e-12
                        p[j] -= (
                            lr
                            * (m[j] / (1 - 0.9**t))
                            / (np.sqrt(v[j] / (1 - 0.99**t)) + eps)
                        )
                    after = forward(p, x, mult)
                    if t in [1, 5, 10]:
                        records.append(
                            dict(
                                mode=mode,
                                width=n,
                                seed=seed,
                                step=t,
                                z1_rms=rms(after[0]),
                                z2_rms=rms(after[2]),
                                dz2_rms=rms(after[2] - base[2]),
                                df_rms=rms(after[4] - base[4]),
                                f_rms=rms(after[4]),
                                loss=float(0.5 * np.mean((after[4] - y) ** 2)),
                            )
                        )
    return records


def main():
    result = {
        "dtype": "float64",
        "device": "CPU",
        "gradient_check_max_abs_error": gradient_check(),
    }
    s = np.array([0, 1e-6, 1e-3, 0.01, 0.05, 0.1, 0.5, 1.0])
    result["quintic_phi_at_1"] = float(quintic(1.0))
    result["quintic_scalar"] = [
        {"s0": float(a), "s5": float(b)} for a, b in zip(s, iterate(s))
    ]
    rng = np.random.default_rng(17)
    u, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    v, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    sig = np.array([3.0, 1.0, 0.2])
    g = (u[:, :3] * sig) @ v[:, :3].T
    q = u[:, :3] @ v[:, :3].T
    rho = 0.1
    d1 = -rho * q
    d2 = d1 + 0.05 * np.outer(u[:, 3], v[:, 3])
    target = -rho * sig.sum()
    assert abs(np.sum(g * d1) - target) < 1e-12
    assert abs(np.sum(g * d2) - target) < 1e-12
    assert np.linalg.norm(d2, 2) <= rho + 1e-12
    ns = matrix_ns(g)
    predicted = (u[:, :3] * iterate(sig / np.linalg.norm(g))) @ v[:, :3].T
    result["polar_rank_deficient"] = {
        "rank": 3,
        "shape": [7, 5],
        "objective_first": float(np.sum(g * d1)),
        "objective_second": float(np.sum(g * d2)),
        "theoretical_lower_bound": float(target),
        "spectral_norm_first": float(np.linalg.norm(d1, 2)),
        "spectral_norm_second": float(np.linalg.norm(d2, 2)),
        "distinct_solution_distance": float(np.linalg.norm(d1 - d2)),
        "matrix_scalar_ns_max_abs_error": float(np.max(np.abs(ns - predicted))),
    }
    assert result["polar_rank_deficient"]["matrix_scalar_ns_max_abs_error"] < 1e-10
    rec = coord_checks()
    result["coord_checks"] = rec
    coord_means_step1 = []
    for mode in ["sp", "mup"]:
        for n in [32, 64, 128, 256, 512]:
            rs = [
                a
                for a in rec
                if a["mode"] == mode and a["width"] == n and a["step"] == 1
            ]
            coord_means_step1.append(
                dict(
                    mode=mode,
                    width=n,
                    dz2_rms=float(np.mean([a["dz2_rms"] for a in rs])),
                    df_rms=float(np.mean([a["df_rms"] for a in rs])),
                    z2_rms=float(np.mean([a["z2_rms"] for a in rs])),
                )
            )
    result["coord_means_step1"] = coord_means_step1
    # One sample rank-one sign update has an exact aligned summation formula.
    result["rankone_sign_expected_dz"] = [
        {
            "width": n,
            "sp_expected": 0.01 * n * np.sqrt(2 / np.pi),
            "mup_expected": 0.01 * 32 * np.sqrt(2 / np.pi),
        }
        for n in [32, 64, 128, 256, 512]
    ]
    with open(ROOT / "matrix_results.json", "w") as f:
        json.dump(result, f, indent=2)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    sx = np.geomspace(1e-7, 1, 500)
    axs[0].semilogx(sx, iterate(sx), label="Quintic, 5 steps")
    axs[0].axhline(1, color="black", lw=0.8, ls="--", label="Exact polar target")
    axs[0].set(
        xlabel="Initial singular value after normalization",
        ylabel="Output singular value",
        ylim=(0, 1.3),
    )
    axs[0].legend(fontsize=8)
    points = np.arange(11)
    z = np.array([1.0])
    vals = [float(z[0])]
    for _ in range(10):
        z = quintic(z)
        vals.append(float(z[0]))
    axs[1].plot(points, vals, "o-", label="Starts at s=1")
    axs[1].axhline(1, color="black", lw=0.8, ls="--")
    axs[1].set(
        xlabel="Iteration", ylabel="Signed scalar polynomial value", ylim=(0.6, 1.3)
    )
    fig.savefig(FIG / "muon_quintic_limits.png", dpi=180)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for mode in ["sp", "mup"]:
        rows = [a for a in coord_means_step1 if a["mode"] == mode]
        for ax, key, label in [
            (axs[0], "dz2_rms", "Hidden preactivation change RMS"),
            (axs[1], "df_rms", "Prediction change RMS"),
        ]:
            ax.loglog(
                [r["width"] for r in rows],
                [r[key] for r in rows],
                "o-",
                label=mode.upper(),
            )
            ax.set(xlabel="Width", ylabel=label)
            ax.legend()
    fig.savefig(FIG / "mup_coordinate_check.png", dpi=180)
    plt.close(fig)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ["coord_checks"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
