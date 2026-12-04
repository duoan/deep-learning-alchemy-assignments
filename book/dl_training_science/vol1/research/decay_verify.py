"""Original CPU experiments for chapters 5-6. Requires numpy and matplotlib.
Run from project root: python research/decay_verify.py
No neural-network or GPU performance claim is made.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "research"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261123)
results = {"kind": "CPU synthetic and analytic verification", "seed": 20261123}


def grad(w, target):
    r = np.linalg.norm(w)
    q = w / r
    return -(target - q * np.dot(q, target)) / r


w = rng.normal(size=32)
target = rng.normal(size=32)
target /= np.linalg.norm(target)
g = grad(w, target)
results["scale_identity"] = {
    "absolute_radial_dot": float(abs(w @ g)),
    "gradient_scale_relative_error_c7": float(
        np.linalg.norm(7 * grad(7 * w, target) - g) / np.linalg.norm(g)
    ),
}
assert abs(w @ g) < 1e-12
assert results["scale_identity"]["gradient_scale_relative_error_c7"] < 1e-12

w2 = np.array([1.0, 1.0])
g2 = np.array([1.0, -1.0])
u2 = np.array([1.0, -2.0])
eta = 0.1
actual = np.linalg.norm(w2 - eta * u2) ** 2
complete = np.dot(w2, w2) - 2 * eta * np.dot(w2, u2) + eta**2 * np.dot(u2, u2)
results["cross_term"] = {
    "raw_dot": float(w2 @ g2),
    "preconditioned_dot": float(w2 @ u2),
    "exact_next_r2": float(actual),
    "incorrect_orthogonal_prediction": float(w2 @ w2 + eta**2 * (u2 @ u2)),
}
assert abs(actual - complete) < 1e-12


# Exact tangent updates in two dimensions: rotate current direction by 90 degrees.
def tangent_path(eta, decay, steps=3500, r0=1.0):
    v = np.array([r0, 0.0])
    rs = []
    angles = []
    for t in range(steps):
        q = v / np.linalg.norm(v)
        u = np.array([-q[1], q[0]])
        nxt = (1 - eta * decay) * v - eta * u
        angles.append(np.arccos(np.clip(np.dot(q, nxt / np.linalg.norm(nxt)), -1, 1)))
        v = nxt
        rs.append(np.linalg.norm(v))
    return np.array(rs), np.array(angles)


r_a, ang_a = tangent_path(0.01, 0.2)
r_b, ang_b = tangent_path(0.02, 0.1, r0=2.0)
a = 0.998
rstar = np.sqrt(0.01**2 / (1 - a * a))
results["tangent_equilibrium"] = {
    "eta": 0.01,
    "lambda": 0.2,
    "U": 1.0,
    "r_star_exact": float(rstar),
    "r_after_3500": float(r_a[-1]),
    "angle_rad_exact": float(np.arccos(a)),
    "angle_last_rad": float(ang_a[-1]),
    "scaling_path_relative_error": float(np.max(abs(r_b - 2 * r_a))),
}
assert np.max(abs(r_b - 2 * r_a)) < 1e-10

# Stationary correlated-update model, not a scale-invariant neural network.
beta = 0.9
eta = 0.01
decay = 0.2
a = 1 - eta * decay
A = np.array([[a, -eta * beta], [0, beta]])
b = np.sqrt(1 - beta**2) * np.array([-eta, 1.0])
Q = np.outer(b, b)
P = np.linalg.solve(np.eye(4) - np.kron(A, A), Q.reshape(4)).reshape(2, 2)
factor = (1 + a * beta) / (1 - a * beta)
S = eta**2 / (1 - a * a) * factor
assert np.isclose(P[0, 0], S, rtol=1e-12)
# Independent replicas provide a direct Monte Carlo check.
v = np.zeros(8192)
u = np.zeros(8192)
for t in range(6500):
    u = beta * u + np.sqrt(1 - beta**2) * rng.normal(size=u.shape)
    v = a * v - eta * u
mc = float(np.mean(v * v))
results["correlated_update"] = {
    "beta": beta,
    "radial_factor_vs_independent": float(factor),
    "r2_theory": float(S),
    "r2_covariance_solve": float(P[0, 0]),
    "r2_monte_carlo": mc,
    "relative_mc_error": float(abs(mc - S) / S),
    "chord_squared_proxy": float(2 * (1 - a) * (1 - beta) / (1 + a * beta)),
}
# Statistical check deliberately loose: randomness is not exact arithmetic.
assert abs(mc - S) / S < 0.08

# Linear learning-rate decay: the quasi-static equilibrium need not be tracked.
steps = 2500
etas = np.linspace(0.02, 0, steps)
decay = 0.1
U = 1.0
s = 0.02 / (2 * decay - 0.02 * decay * decay)
rs = []
quasi = []
for lr in etas:
    aa = 1 - lr * decay
    s = aa * aa * s + lr * lr * U * U
    rs.append(np.sqrt(s))
    quasi.append(np.sqrt(lr / (2 * decay - lr * decay * decay)) if lr > 0 else 0.0)
results["decay_lag"] = {
    "steps": steps,
    "peak_eta": 0.02,
    "lambda": 0.1,
    "final_actual_norm": float(rs[-1]),
    "final_quasistatic_norm": float(quasi[-1]),
}
assert rs[-1] > 0.01 and quasi[-1] == 0

# Hyperball: exact angular relation including alignment.
records = []
for k in [-0.9, 0.0, 0.9]:
    eta = 0.2
    q = np.array([1.0, 0.0])
    u = np.array([k, np.sqrt(1 - k * k)])
    z = q - eta * u
    qn = z / np.linalg.norm(z)
    measured = np.arccos(np.clip(q @ qn, -1, 1))
    exact = np.arctan2(eta * np.sqrt(1 - k * k), 1 - eta * k)
    assert abs(measured - exact) < 1e-12
    records.append(
        {
            "cos_weight_update": k,
            "eta": eta,
            "angle_rad": float(exact),
            "chord": float(np.linalg.norm(qn - q)),
        }
    )
results["hyperball_angle"] = records

plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
axs[0].plot(r_a, label="eta=.01, decay=.2")
axs[0].plot(r_b / 2, ls="--", label="eta=.02, decay=.1; norm / 2")
axs[0].axhline(rstar, c="gray", lw=1, ls=":")
axs[0].set(
    xlabel="Step", ylabel="Weight norm", title="Tangent toy: exact rescaling symmetry"
)
axs[0].legend(fontsize=8)
axs[1].plot(rs, label="Exact recurrence")
axs[1].plot(quasi, ls="--", label="Instantaneous equilibrium")
axs[1].set(
    xlabel="Step", ylabel="Weight norm", title="Finite schedule: norm lags equilibrium"
)
axs[1].legend(fontsize=8)
fig.savefig(FIG / "decay_geometry.png", dpi=190)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
ks = np.linspace(-0.999, 0.999, 400)
for eta in [0.05, 0.2, 0.5]:
    ang = np.arctan2(eta * np.sqrt(1 - ks * ks), 1 - eta * ks)
    ax.plot(ks, ang, label=f"eta={eta}")
ax.set(
    xlabel="cos(weight, update)",
    ylabel="Angular movement (radians)",
    title="Hyperball angle depends on alignment",
)
ax.legend()
fig.savefig(FIG / "hyperball_angle.png", dpi=190)
plt.close(fig)

(OUT / "decay_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
