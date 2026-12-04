"""CPU experiments for volume II. All plotted numerical series come from the simulations."""

import csv
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment


def _lab(title, parameters, description, minutes):
    return dict(
        title=title, parameters=parameters, description=description, minutes=minutes
    )


REGISTRY = {
    1: _lab(
        "同函数端点能否直接平均", {"grid": 81}, "用错配、对齐和分叉建立路径对照。", 50
    ),
    2: _lab(
        "负曲率、逃离时间与矩阵结构",
        {"epsilon": 0.04},
        "固定初始投影并检验鞍点逃离与条件谱。",
        55,
    ),
    3: _lab(
        "拆开山壁噪声与河道进展",
        {"sigma": 1.0},
        "逐步推进带噪递推并核对有限时间矩。",
        45,
    ),
    4: _lab(
        "冷却与参数平均的代价",
        {"beta": 0.93},
        "从同一暖启动比较更新、平均和位置滞后。",
        55,
    ),
    5: _lab(
        "从真实梯度走到非线性二周期",
        {"eta": 0.22},
        "独立求解周期点再核对瞬时、中心曲率。",
        65,
    ),
    6: _lab(
        "给动量阈值标上更新约定",
        {"beta": 0.85},
        "用实际状态递推区分归一化、预处理与冻结。",
        60,
    ),
    7: _lab(
        "中心流的投影与动态边界",
        {"eta_rms": 1.0},
        "对比GD投影和标量RMSProp局部活跃分支。",
        70,
    ),
    8: _lab(
        "SAM看见的是哪一个邻域",
        {"rho": 0.08},
        "对比两次梯度、球内最大值和参数重标度。",
        55,
    ),
    9: _lab(
        "把谱探针接到可校准的算子",
        {"probes": 32},
        "用已知真谱校验方向、相对残差和迹估计。",
        75,
    ),
    10: _lab(
        "一次能推翻自己的分叉研究",
        {"noise": 1.0},
        "以配对种子、固定预算和无噪声反事实检验解释。",
        75,
    ),
}


def _check(name, observed, expected, condition):
    return dict(name=name, observed=observed, expected=expected, passed=bool(condition))


def _table(path, headers, columns):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(zip(*columns))


def _finish(out, fig, metrics, checks, scope, tables=()):
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return dict(
        metrics=metrics,
        checks=checks,
        scope=scope,
        artifacts=["comparison.png", *tables],
    )


def _in_range(value, lo, hi, integer=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not lo <= value <= hi
    ):
        raise ValueError(f"参数必须在 [{lo}, {hi}] 内")
    if integer and int(value) != value:
        raise ValueError("参数必须是整数")
    return int(value) if integer else float(value)


def _net(w, x):
    return np.tanh(x[:, None] * w[:, 0] + w[:, 1]) @ w[:, 2]


def _step_net(w, x, y):
    a = np.tanh(x[:, None] * w[:, 0] + w[:, 1])
    error = (a @ w[:, 2] - y) / len(x)
    delta = error[:, None] * w[:, 2] * (1 - a * a)
    return w - 0.1 * np.column_stack((x @ delta, delta.sum(0), error @ a))


def _geometry(rng, out, p):
    n = _in_range(p["grid"], 5, 801, True)
    x = np.linspace(-2, 2, 161)
    w = np.array([[1.6, -0.5, 1.2], [-0.6, 0.7, -0.9], [2.1, 1.1, 0.5]])
    b = w[[2, 0, 1]].copy()
    y = _net(w, x)
    _, order = linear_sum_assignment(((w[:, None] - b) ** 2).sum(2))
    wrong = b.copy()
    wrong[:, 2] = w[:, 2]
    grid = np.linspace(0, 1, n)

    def path(a, b):
        loss = np.array(
            [np.mean((_net((1 - s) * a + s * b, x) - y) ** 2) for s in grid]
        )
        return loss, np.max(loss - ((1 - grid) * loss[0] + grid * loss[-1]))

    raw, barrier = path(w, b)
    aligned, low = path(w, b[order])
    # Each pair starts from the identical prefix. Suffix examples differ across branches.
    init = w + rng.normal(0, 0.18, w.shape)
    idx = rng.integers(len(x), size=(2, 40, 12))
    forks = {}
    for fork in (0, 20, 40):
        endpoints = []
        for branch in range(2):
            state = init.copy()
            for t in range(40):
                ids = idx[0 if t < fork else branch, t]
                state = _step_net(state, x[ids], y[ids])
            endpoints.append(state)
        forks[str(fork)] = dict(
            distance=np.linalg.norm(endpoints[1] - endpoints[0]),
            barrier=path(*endpoints)[1],
        )
    function_gap = np.max(abs(_net(b, x) - y))
    negative = np.max(abs(_net(wrong, x) - y))
    probe = np.sin(2 * np.pi * grid) ** 2
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(x, y, label="endpoint A")
    ax[0].plot(x, _net((w + b) / 2, x), label="weight midpoint")
    ax[0].plot(x, (_net(b, x) + y) / 2, "--", label="prediction mean")
    ax[0].set(xlabel="input", ylabel="prediction")
    ax[1].plot(grid, raw, label="original labels")
    ax[1].plot(grid, aligned, label="matched labels")
    ax[1].set(xlabel="interpolation fraction", ylabel="MSE")
    for a in ax:
        a.legend(fontsize=8)
    _table(
        out / "path.csv",
        ["alpha", "raw_mse", "aligned_mse", "three_point_counterexample"],
        [grid, raw, aligned, probe],
    )
    return _finish(
        out,
        fig,
        dict(
            parameter_distance=np.linalg.norm(w - b),
            endpoint_gap=function_gap,
            unmatched_output_gap=negative,
            matching=order.tolist(),
            barrier=barrier,
            aligned_barrier=low,
            peak_alpha=grid[np.argmax(raw)],
            fork_results=forks,
        ),
        [
            _check("整组置换保函数", function_gap, "<1e-12", function_gap < 1e-12),
            _check("遗漏一个消费者改变函数", negative, ">0.1", negative > 0.1),
            _check(
                "对齐消掉错配势垒",
                [barrier, low],
                "前者>0.1，后者<1e-24",
                barrier > 0.1 and low < 1e-24,
            ),
            _check(
                "共享全部训练步得到同端点",
                forks["40"]["distance"],
                "0",
                forks["40"]["distance"] == 0,
            ),
        ],
        "单隐层教师的精确置换与小批量分叉。网格势垒是连续最大值的下界。",
        ["path.csv"],
    )


def _hessian(rng, out, p):
    eps = _in_range(p["epsilon"], 0.001, 0.3)
    eta, start, radius = 0.2, 0.001, 0.02
    escape = {}
    for e in (eps, eps / 2):
        y, t = start, 0
        while y < radius:
            y -= eta * (-2 * e * y)
            t += 1
        escape[str(e)] = [
            t,
            int(np.ceil(np.log(radius / start) / np.log1p(2 * eta * e))),
        ]
    a = rng.normal(size=(48, 48))
    goe = (a + a.T) / np.sqrt(96)
    shifts = [0.0, 1.0, 3.0]
    spec = [np.linalg.eigvalsh(goe + s * np.eye(48)) for s in shifts]
    j = rng.normal(size=(11, 48)) / np.sqrt(48)
    gram = np.linalg.eigvalsh(j.T @ j)
    null = int(np.sum(abs(gram) < 1e-10))
    v = np.array([0.0, 1.0])
    # Difference quotient of L(.); origin gradient vanishes here.
    d = 0.001

    def objective(w):
        return w[0] ** 2 - eps * w[1] ** 2

    h_fd = (objective(d * v) + objective(-d * v) - 2 * objective(0 * v)) / d**2
    shift_error = max(np.max(abs(row - spec[0] - s)) for row, s in zip(spec, shifts))
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for s, row in zip(shifts, spec):
        ax[0].plot(row, label=f"shift {s:g}")
    ax[0].plot(gram, "--", label="Gram")
    ax[0].set(xlabel="ordered index", ylabel="eigenvalue")
    ax[0].legend(fontsize=8)
    count = escape[str(eps)][0]
    for e in (eps, eps / 2):
        ax[1].semilogy(
            np.arange(2 * count + 2),
            start * (1 + 2 * eta * e) ** np.arange(2 * count + 2),
            label=f"eps={e:g}",
        )
    ax[1].axhline(radius, ls=":", color="k")
    ax[1].set(xlabel="GD update", ylabel="unstable coordinate")
    ax[1].legend(fontsize=8)
    return _finish(
        out,
        fig,
        dict(
            curvature_fd=h_fd,
            escape_steps_iterated_and_predicted=escape,
            negative_fractions=[np.mean(row < 0) for row in spec],
            gram_nullity=null,
            shift_max_error=shift_error,
            quartic_values_at_0p1=[0.1**4, -(0.1**4)],
        ),
        [
            _check("负方向二阶差商", h_fd, -2 * eps, abs(h_fd + 2 * eps) < 1e-12),
            _check(
                "越界步数对数解",
                list(escape.values()),
                "每行两项相等",
                all(a == b for a, b in escape.values()),
            ),
            _check("同一矩阵平移全谱", shift_error, "<1e-12", shift_error < 1e-12),
            _check("最小二乘零空间", null, 37, null == 37 and gram[0] > -1e-10),
        ],
        "二维鞍点和两类48维矩阵。没有抽样给定能量的随机场临界点。",
    )


def _valley(rng, out, p):
    sigma = _in_range(p["sigma"], 0, 4)
    eta, h, slow, steps, runs = 0.18, 10.0, 0.07, 160, 4096
    a = 1 - eta * h
    y = np.ones(runs) * 0.5
    x = 2.0
    records = []
    for t in range(steps + 1):
        theory = a ** (2 * t) * 0.25 + eta**2 * sigma**2 * (1 - a ** (2 * t)) / (
            1 - a * a
        )
        wall = h * y * y / 2
        records.append(
            (
                t,
                slow * x * x / 2,
                wall.mean(),
                h * theory / 2,
                wall.std(ddof=1) / np.sqrt(runs),
                h * 0.25 * a ** (2 * t) / 2,
            )
        )
        if t < steps:
            x *= 1 - eta * slow
            y = a * y - eta * sigma * rng.normal(size=runs)
    t, channel, wall, exact, se, dry = np.array(records).T
    # Standard errors vary by time. Permit round-off at zero variance.
    within = np.abs(wall - exact) <= 6 * se + 1e-12
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(t, wall + channel, label="total")
    ax[0].plot(t, channel, label="slow component")
    ax[0].plot(t, wall, label="wall component")
    ax[1].plot(t, wall, label="sample mean")
    ax[1].plot(t, exact, "--", label="finite-time theory")
    ax[1].plot(t, dry, ":", label="noiseless wall")
    for xax in ax:
        xax.set(xlabel="SGD update", ylabel="expected loss component")
        xax.legend(fontsize=8)
    _table(
        out / "moments.csv",
        ["step", "channel", "wall", "wall_exact", "wall_se", "wall_dry"],
        [t, channel, wall, exact, se, dry],
    )
    return _finish(
        out,
        fig,
        dict(
            wall_multiplier=a,
            late_empirical=wall[-1],
            finite_time=exact[-1],
            stationary_wall=h * eta**2 * sigma**2 / (2 * (1 - a * a)),
            late_se=se[-1],
            channel_ratio=channel[-1] / channel[0],
            dry_wall_at_20=dry[20],
            replicates=runs,
        ),
        [
            _check(
                "有限时间矩落在逐点六个标准误带", int(within.sum()), len(t), all(within)
            ),
            _check(
                "慢方向闭式解",
                channel[-1],
                slow * 2 * (1 - eta * slow) ** (2 * steps),
                abs(channel[-1] - slow * 2 * (1 - eta * slow) ** (2 * steps)) < 1e-12,
            ),
            _check(
                "反号时无噪山壁仍衰减",
                dry[20] / dry[0],
                "<0.001",
                a < 0 and dry[20] / dry[0] < 0.001,
            ),
        ],
        "固定直交二次谷、墙方向独立同分布白噪声。标准误带用于数值校准，不是同时置信区间。",
        ["moments.csv"],
    )


def _cooling(rng, out, p):
    beta = _in_range(p["beta"], 0.3, 0.99)
    steps, fork, runs = 110, 70, 4096
    h, k, eta = 9.0, 0.1, 0.19
    rates = np.r_[np.full(fork, eta), np.linspace(eta, 0.01, steps - fork)]
    rates[:8] = np.linspace(0.03, eta, 8)
    fixed = rates.copy()
    fixed[fork:] = eta
    noise = rng.normal(size=(steps, runs))
    tracks = {}
    for name, lr, b, amp in [
        ("raw", fixed, 0, 1),
        ("cool", rates, 0, 1),
        ("ema", fixed, beta, 1),
        ("dry_raw", fixed, 0, 0),
        ("dry_cool", rates, 0, 0),
        ("dry_ema", fixed, beta, 0),
    ]:
        y = np.zeros(runs)
        ym = np.zeros(runs)
        x = xm = 2.0
        cov = np.zeros((2, 2))
        records = []
        for t, r in enumerate(lr):
            a = 1 - r * h
            x *= 1 - r * k
            y = a * y - r * amp * noise[t]
            xm = b * xm + (1 - b) * x
            ym = b * ym + (1 - b) * y
            transition = np.array([[a, 0], [(1 - b) * a, b]])
            g = -r * amp * np.array([1.0, 1 - b])
            cov = transition @ cov @ transition.T + np.outer(g, g)
            records.append(
                [k * xm * xm / 2, h * (ym @ ym) / runs / 2, h * cov[1, 1] / 2, xm]
            )
        tracks[name] = np.array(records)
    ramp = 0.0
    for t in range(1, 2001):
        ramp = beta * ramp + (1 - beta) * t
    lag = 2000 - ramp
    theory_lag = beta / (1 - beta)
    vals = {
        key: dict(
            channel=v[-1, 0], wall=v[-1, 1], wall_exact=v[-1, 2], slow_position=v[-1, 3]
        )
        for key, v in tracks.items()
    }
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for key in ("raw", "cool", "ema"):
        z = tracks[key]
        ax[0].plot(range(1, steps + 1), z[:, 1], label=key)
        ax[1].plot(range(1, steps + 1), z[:, 0], label=key)
    for a, label in zip(ax, ["wall loss", "slow loss"]):
        a.axvline(fork, ls=":", color="k")
        a.set(xlabel="update", ylabel=label)
        a.legend(fontsize=8)
    cols = [np.arange(1, steps + 1), fixed, rates]
    heads = ["step", "constant_lr", "cool_lr"]
    for key, z in tracks.items():
        for i, field in enumerate(("channel", "wall", "wall_theory", "slow_position")):
            cols.append(z[:, i])
            heads.append(f"{key}_{field}")
    _table(out / "branches.csv", heads, cols)
    err = max(
        abs(v[-1, 1] / v[-1, 2] - 1)
        for v in (tracks[n] for n in ("raw", "cool", "ema"))
    )
    return _finish(
        out,
        fig,
        dict(
            final=vals,
            ema_ramp_lag=lag,
            correlated_wall_relative_error=err,
            rate_sum_constant=sum(fixed),
            rate_sum_cooling=sum(rates),
            fork_step=fork,
        ),
        [
            _check("相关壁噪声协方差闭式传播", err, "最大相对误差<0.11", err < 0.11),
            _check("匀速输入的EMA滞后", lag, theory_lag, abs(lag - theory_lag) < 1e-5),
            _check(
                "无噪冷却保留更多偏差",
                vals["dry_cool"]["channel"],
                f"> {vals['dry_raw']['channel']:.6g}",
                vals["dry_cool"]["channel"] > vals["dry_raw"]["channel"],
            ),
            _check(
                "正向单调靠近零时EMA落后",
                vals["dry_ema"]["slow_position"],
                f"> {vals['raw']['slow_position']:.6g}",
                vals["dry_ema"]["slow_position"] > vals["raw"]["slow_position"],
            ),
        ],
        "共用预热和随机样本的可解二次谷。EMA从初始权重维护。冷却支路未重启优化器。",
        ["branches.csv"],
    )


def _poly(w):
    x, y, z = w
    return 0.5 * (x - 1) ** 2 + 5 * x * x * y * y + 0.005 * z * z


def _grad(w):
    x, y, z = w
    return np.array([x - 1 + 10 * x * y * y, 10 * x * x * y, 0.01 * z])


def _hess(w):
    x, y, _ = w
    return np.array(
        [[1 + 10 * y * y, 20 * x * y, 0], [20 * x * y, 10 * x * x, 0], [0, 0, 0.01]]
    )


def _nonlinear(rng, out, p):
    eta = _in_range(p["eta"], 0.212, 0.235)
    xstar = np.sqrt(2 / (10 * eta))
    ystar = np.sqrt((1 - xstar) / (10 * xstar))
    star = np.array([xstar, ystar, 0])
    state = np.array([0.7, 0.08, 3.0])
    rows = []
    for t in range(1601):
        center = state * np.array([1, 0, 1])
        rows.append(
            [
                t,
                *state,
                _poly(state),
                _poly(center),
                np.linalg.eigvalsh(_hess(state))[-1],
                np.linalg.eigvalsh(_hess(center))[-1],
            ]
        )
        state = state - eta * _grad(state)
    rows = np.array(rows)
    t, x, y, z, loss, closs, sharp, csharp = rows.T
    plus = star - eta * _grad(star)
    cycle_error = np.linalg.norm(plus - eta * _grad(plus) - star)
    jac = (np.eye(3) - eta * _hess(plus)) @ (np.eye(3) - eta * _hess(star))
    err = max(abs(x[-1] - xstar), abs(abs(y[-1]) - ystar))
    vec = rng.normal(size=3)
    vec /= np.linalg.norm(vec)
    w = np.array([0.92, 0.11, 1.0])
    step = 1e-5
    hvp_error = np.linalg.norm(
        (_grad(w + step * vec) - _grad(w - step * vec)) / (2 * step) - _hess(w) @ vec
    )
    quadratic = _poly(w) + _grad(w) @ vec * 0.1 + 0.005 * vec @ _hess(w) @ vec
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(t[:100], y[:100], label="fast coordinate")
    ax[0].axhline(ystar, ls=":", color="k")
    ax[0].set(xlabel="GD update", ylabel="y")
    ax[1].plot(t[:120], sharp[:120], label="iterate")
    ax[1].plot(t[:120], csharp[:120], label="center (x,0,z)")
    ax[1].axhline(2 / eta, ls=":", color="k", label="2/eta")
    ax[1].set(xlabel="GD update", ylabel="largest curvature")
    for a in ax:
        a.legend(fontsize=8)
    _table(
        out / "trajectory.csv",
        [
            "step",
            "x",
            "y",
            "z",
            "loss",
            "projected_loss",
            "sharpness",
            "projected_sharpness",
        ],
        rows.T,
    )
    return _finish(
        out,
        fig,
        dict(
            x_star=xstar,
            abs_y_star=ystar,
            period_loss=(1 - xstar) / 2,
            observed_last_loss=loss[-1],
            z_last=z[-1],
            center_threshold=2 / eta,
            instantaneous_sharpness=sharp[-1],
            two_step_radius=max(abs(np.linalg.eigvals(jac))),
            directional_hvp_error=hvp_error,
            quadratic_remainder_at_0p1=abs(_poly(w + 0.1 * vec) - quadratic),
        ),
        [
            _check("两步固定点", cycle_error, "<1e-12", cycle_error < 1e-12),
            _check(
                "无强制反号的迭代逼近周期",
                err,
                "<1e-6",
                err < 1e-6 and y[-1] * y[-2] < 0,
            ),
            _check(
                "周期的非零残余损失",
                _poly(star),
                (1 - xstar) / 2,
                abs(_poly(star) - (1 - xstar) / 2) < 1e-14 and _poly(star) > 0,
            ),
            _check("方向梯度差分核对HVP", hvp_error, "<1e-7", hvp_error < 1e-7),
            _check(
                "中心和瞬时曲率分开",
                [csharp[-1], sharp[-1]],
                "中心等于阈值至1e-6且瞬时更高",
                abs(csharp[-1] - 2 / eta) < 1e-6 and sharp[-1] > csharp[-1],
            ),
        ],
        "三维光滑多项式、固定步长全梯度。二周期局部可吸引不蕴含全局收敛或网络普遍自稳定。",
        ["trajectory.csv"],
    )


def _momentum(rng, out, p):
    beta = _in_range(p["beta"], 0.1, 0.95)
    q = 2 * (1 + beta)

    def radius(r, b):
        return np.max(abs(np.linalg.eigvals([[1 + b - r, -b], [1.0, 0.0]])))

    rates = np.linspace(0.02, 1.18 * q / (1 - beta), 350)
    radii = [[radius(r * norm, beta) for r in rates] for norm in (1, 1 - beta)]
    roots = [radius(q * r, beta) for r in (0.99, 1, 1.01)]
    seq = rng.normal(size=300)

    def weights(alpha, factor):
        x, v = 1.0, 0.0
        xs = []
        for noise in seq:
            v = beta * v + factor * (0.8 * x + noise)
            x -= alpha * v
            xs.append(x)
        return np.array(xs)

    diff = max(abs(weights(0.08, 1) - weights(0.08 / (1 - beta), 1 - beta)))
    h = np.array([[4.0, 1.0], [1.0, 3.0]])
    d = np.array([1.0, 4.0])
    s = d ** (-0.5)
    A = s[:, None] * h * s[None, :]
    direct = h / d[:, None]
    eig_err = np.max(abs(np.sort(np.linalg.eigvals(direct)) - np.linalg.eigvalsh(A)))
    # Isolate the velocity filter: noisy input without position feedback.
    v = np.zeros(4096)
    T = 180
    for _ in range(T):
        v = beta * v + rng.normal(size=len(v))
    theory = (1 - beta ** (2 * T)) / (1 - beta**2)
    var = v.var(ddof=1)

    # A live RMS accumulator exposed to a gradient pulse, versus a frozen snapshot.
    def response(decay):
        m = 1.0
        seq = []
        for magnitude in [5.0] * 4 + [1.0] * 16:
            m = decay * m + (1 - decay) * magnitude**2
            seq.append(np.linalg.eigvalsh(A / np.sqrt(m))[-1])
        return seq

    fast, slow = response(0.5), response(0.99)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for name, vals in zip(("heavy ball", "EMA momentum"), radii):
        ax[0].plot(rates, vals, label=name)
    ax[0].axhline(1, color="k", ls=":")
    ax[0].set(xlabel="nominal eta x curvature", ylabel="spectral radius", ylim=(0, 2))
    ax[1].plot(fast, label="decay .5")
    ax[1].plot(slow, label="decay .99")
    ax[1].axhline(np.linalg.eigvalsh(A)[-1], ls=":", color="k", label="frozen")
    ax[1].set(xlabel="pulse step (zero-based)", ylabel="effective top curvature")
    for a in ax:
        a.legend(fontsize=8)
    return _finish(
        out,
        fig,
        dict(
            hb_boundary=q,
            ema_boundary=q / (1 - beta),
            edge_radii=roots,
            trajectory_gap=diff,
            raw_eigenvalues=np.linalg.eigvalsh(h).tolist(),
            effective_eigenvalues=np.linalg.eigvalsh(A).tolist(),
            left_product_asymmetry=np.linalg.norm(direct - direct.T),
            velocity_variance=var,
            normalized_velocity_variance=var * (1 - beta) ** 2,
            reference_velocity_variance=theory,
            fast_and_slow_first_pulse=[fast[0], slow[0]],
        ),
        [
            _check(
                "Schur边界两侧",
                roots,
                "依次 <1、=1、>1",
                roots[0] < 1 and abs(roots[1] - 1) < 1e-12 and roots[2] > 1,
            ),
            _check("补偿名义学习率后权重路径一致", diff, "<1e-12", diff < 1e-12),
            _check("相似矩阵同谱", eig_err, "<1e-12", eig_err < 1e-12),
            _check(
                "独立噪声滤波方差",
                var,
                f"相对理论误差<0.11，理论={theory:.5g}",
                abs(var / theory - 1) < 0.11,
            ),
        ],
        "固定二次模型与受控二阶状态脉冲。独立噪声的速度方差不包括参数反馈。",
    )


def _central(rng, out, p):
    eta = _in_range(p["eta_rms"], 0.55, 1.6)
    # Local L(x,y)=-.01x + (2+x)y²/2 near (0,0).
    S, n, g, beta = 2.0, 1.0, -0.01, 0.9
    q = -n * g
    gd_var = 2 * max(q, 0) / n**2
    gd_vel = -(g + gd_var * n / 2)

    def active(r):
        variance = (beta * q + (1 - beta) * (S * S / 4 - g * g / r**2)) / (
            0.5 * beta * n * n + (1 - beta) * S * S / r**2
        )
        speed = -2 / S * (g + variance * n / 2)
        return variance, speed

    var, vel = active(eta)
    nu = (eta * S / 2) ** 2
    dnu = (1 - beta) / beta * (g * g + S * S * var - nu)
    boundary_dnu = eta**2 * S / 2 * n * vel
    # Projection for a non-normal gradient (includes a genuine tangential coordinate).
    grad = np.array([g, 0.3])
    normal = np.array([1.0, 0])
    projection = -grad - max((-grad) @ normal, 0) * normal
    proj_dL = grad @ projection
    # Trace contraction in a rotating critical subspace; diagonal-only would miss correlation.
    B = np.array([[1.0, 2.0], [2.0, -1.0]])
    Sigma = np.array([[1.0, 0.6], [0.6, 1.0]])
    R = np.array([[0.8, -0.6], [0.6, 0.8]])
    full = np.trace(B @ Sigma)
    rotated = np.trace((R.T @ B @ R) @ (R.T @ Sigma @ R))
    diagonal_only = np.trace(B @ np.diag(np.diag(Sigma)))
    # Measurement from actual discrete polynomial GD.
    w = np.array([0.7, 0.08, 0.0])
    points = []
    for _ in range(800):
        w = w - 0.22 * _grad(w)
        points.append(w.copy())
    tail = np.array(points[-100:])
    xb = tail[:, 0].mean()
    projected_var = (1 - xb) / (10 * xb)
    variance = tail[:, 1].var()
    gap = np.mean([_grad(w) for w in tail], axis=0) - _grad(tail.mean(0))
    grid = np.linspace(0.55, 1.6, 120)
    variances, speeds = np.array([active(r) for r in grid]).T
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(grid, variances, label="RMS active")
    ax[0].axhline(gd_var, ls=":", color="k", label="GD at eta=1")
    ax[0].set(xlabel="nominal RMS learning rate", ylabel="local variance")
    ax[1].plot(grid, g * speeds, label="RMS center")
    ax[1].axhline(g * gd_vel, ls=":", color="k", label="GD center")
    ax[1].set(xlabel="nominal RMS learning rate", ylabel="center loss derivative")
    for a in ax:
        a.legend(fontsize=8)
    return _finish(
        out,
        fig,
        dict(
            local_gradient=g,
            sharpness=S,
            normal=n,
            gd_variance=gd_var,
            gd_tangential_dL=proj_dL,
            rms_variance=var,
            rms_dL=g * vel,
            effective_step=2 / S,
            dnu_by_state=dnu,
            dnu_by_boundary=boundary_dnu,
            grad_average_gap_x=gap[0],
            orbit_variance_measured=variance,
            orbit_variance_predicted=projected_var,
            covariance_contraction=[full, rotated, diagonal_only],
            inward_case_q=-0.01,
            inward_case_variance=0.0,
        ),
        [
            _check(
                "投影耗散恒等式",
                proj_dL,
                -projection @ projection,
                abs(proj_dL + projection @ projection) < 1e-14,
            ),
            _check(
                "RMS活跃分支两种状态导数",
                abs(dnu - boundary_dnu),
                "<1e-12",
                abs(dnu - boundary_dnu) < 1e-12,
            ),
            _check(
                "同一局部几何可有正的RMS中心损失导数",
                g * vel,
                ">0 且方差为正",
                g * vel > 0 and var > 0,
            ),
            _check(
                "实测快方向方差",
                variance,
                projected_var,
                abs(variance - projected_var) < 1e-9,
            ),
            _check(
                "协方差收缩对旋转不变且互相关有贡献",
                [full, rotated, diagonal_only],
                "前两相等，第三相差>1",
                abs(full - rotated) < 1e-12 and abs(full - diagonal_only) > 1,
            ),
        ],
        "GD投影恒等式、标量RMSProp中心流在光滑局部点的闭合导数，以及另一多项式的实际离散GD对照。未模拟RMSProp网络轨迹。",
    )


def _sam(rng, out, p):
    rho = _in_range(p["rho"], 0.015, 0.18)
    h = np.diag([1.0, 25.0])
    w = np.array([1.0, 0])

    def objective(u):
        return np.sum((u @ h) * u, axis=-1) / 2

    g = h @ w
    eps = rho * g / np.linalg.norm(g)
    inner = w + eps
    next_sam = w - 0.03 * (h @ inner)
    angles = np.linspace(0, 2 * np.pi, 2049)
    circle = rho * np.column_stack((np.cos(angles), np.sin(angles)))
    values = objective(w + circle) - objective(w)
    stationary = objective(circle).max()
    # w=T z. The same physical perturbation pulls back to an ellipse.
    scale = np.array([3.0, 0.5])
    z = w / scale
    z_fixed = objective((z + circle) * scale) - objective(w)
    correct = objective((z + circle / scale) * scale) - objective(w)
    err = np.max(abs(correct - values))
    # Two-factor predictor f(u)=a*b*u; equivalent parameters at a zero residual.
    x = rng.normal(size=257)
    labels = 2 * x + 0.15 * rng.normal(size=len(x))
    pairs = np.array([[1.0, 2.0], [4.0, 0.5]])
    pred = np.array([a * b * x for a, b in pairs])
    heldout = np.mean((pred - labels) ** 2, axis=1)
    sharp = [np.linalg.eigvalsh(np.outer([b, a], [b, a]))[-1] for a, b in pairs]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(angles, values, label="w metric")
    ax[0].plot(angles, correct, "--", label="pulled back to z")
    ax[0].plot(angles, z_fixed, label="same number in z")
    ax[0].set(xlabel="direction angle (rad)", ylabel="neighborhood loss increase")
    radii = np.linspace(0.005, 0.18, 100)
    ax[1].plot(radii, radii + 0.5 * radii**2, label="first SAM direction")
    ax[1].plot(radii, 12.5 * radii**2, label="at stationary point")
    ax[1].set(xlabel="radius", ylabel="loss increase")
    for a in ax:
        a.legend(fontsize=8)
    return _finish(
        out,
        fig,
        dict(
            sam_direction=(eps / rho).tolist(),
            top_direction=[0.0, 1.0],
            sam_outer_gradient=(h @ inner).tolist(),
            sam_next_weights=next_sam.tolist(),
            at_w_sam_increment=objective(inner) - objective(w),
            sampled_worst=values.max(),
            sampled_worst_angle=angles[np.argmax(values)],
            at_zero_worst=stationary,
            z_same_radius_worst=z_fixed.max(),
            mapped_ellipse_gap=err,
            equivalent_model_test_mse=heldout.tolist(),
            equivalent_model_hessian_top=sharp,
            test_samples=len(x),
        ),
        [
            _check(
                "非驻点定向二次展开",
                objective(inner) - objective(w),
                rho + rho**2 / 2,
                abs(objective(inner) - objective(w) - rho - rho * rho / 2) < 1e-12,
            ),
            _check(
                "驻点最坏方向",
                stationary,
                25 * rho * rho / 2,
                abs(stationary - 25 * rho * rho / 2) < 1e-12,
            ),
            _check("同一物理邻域逐方向一致", err, "<1e-12", err < 1e-12),
            _check(
                "等价预测有不同参数谱",
                [max(abs(pred[0] - pred[1])), sharp],
                "预测相同，最大谱值不同",
                np.array_equal(pred[0], pred[1]) and sharp[0] != sharp[1],
            ),
        ],
        "精确二次目标和单输入双线性预测器。角度网格近似非驻点内层最值；测试集只比较等价预测器。",
    )


def _ritz(matvec, start):
    """Symmetric Lanczos with two reorthogonalization passes and true Ritz residuals."""
    q = start / np.linalg.norm(start)
    prev = np.zeros_like(q)
    beta = 0.0
    basis = []
    alphas = []
    betas = []
    history = []
    for _ in range(len(q)):
        basis.append(q.copy())
        aq = matvec(q)
        z = aq - beta * prev
        alpha = q @ z
        z = z - alpha * q
        Q = np.array(basis).T
        for _ in range(2):
            z -= Q @ (Q.T @ z)
        alphas.append(alpha)
        T = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        vals, vecs = np.linalg.eigh(T)
        u = Q @ vecs[:, -1]
        hu = matvec(u)
        # A relative backward residual with the sum scale. Define exact zero separately.
        scale = np.linalg.norm(hu) + abs(vals[-1]) * np.linalg.norm(u)
        residual = np.linalg.norm(hu - vals[-1] * u)
        history.append(
            [len(basis), vals[0], vals[-1], residual / scale if scale else residual]
        )
        beta = np.linalg.norm(z)
        if beta <= 100 * np.finfo(float).eps * np.linalg.norm(aq):
            break
        betas.append(beta)
        prev, q = q, z / beta
    return np.array(history)


def _probes(rng, out, p):
    m = _in_range(p["probes"], 2, 512, True)
    eigen = np.array([-12.0, -3.0, -0.4, 0.3, 1.0, 2.0, 4.0, 7.0])
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    h = (Q * eigen) @ Q.T
    v = rng.normal(size=8)
    v /= np.linalg.norm(v)

    # gradient of L(x)=x'Hx/2 + sum x_i^4/4; evaluate at a fixed checkpoint x=0.
    def grad(x):
        return h @ x + x**3

    d = 1e-5
    fd = (grad(d * v) - grad(-d * v)) / (2 * d)
    hvp_err = np.linalg.norm(fd - h @ v)
    ritz = _ritz(lambda x: h @ x, v)
    tiny = _ritz(lambda x: 1e-18 * (h @ x), v)
    poor = _ritz(lambda x: np.array([1.0, 2.0, 100.0]) * x, np.array([0.0, 1.0, 0.0]))
    q = v.copy()
    for _ in range(120):
        q = h @ q
        q /= np.linalg.norm(q)
    ray = q @ h @ q
    all_sign = np.array(list(itertools.product((-1.0, 1.0), repeat=len(v))))
    single = np.sum((all_sign @ h) * all_sign, axis=1)
    exact = h.trace()
    v_theory = 2 * np.sum((h - np.diag(h.diagonal())) ** 2)
    # Estimate finite-m RMSE over independent repetitions, never fit a rate to one draw.
    counts = sorted(set([2, 8, 32, m]))
    rmse = {}
    for k in counts:
        estimates = rng.choice(single, size=(384, k)).mean(axis=1)
        rmse[str(k)] = np.sqrt(np.mean((estimates - exact) ** 2))
    signs = rng.choice([-1.0, 1.0], size=(m, len(v)))
    samples = np.sum((signs @ h) * signs, axis=1)
    scaled = np.linspace(0.45, 1.3, len(v))
    u = rng.normal(size=len(v))

    def op(z):
        return scaled * (h @ (scaled * z))

    bilinear = abs(u @ op(v) - v @ op(u))
    # Swap the represented operator while reusing the same input.
    repeat_fault = np.linalg.norm((h @ v + v) - (h @ v))
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(ritz[:, 0], ritz[:, 2], label="largest Ritz")
    ax[0].plot(ritz[:, 0], ritz[:, 1], label="smallest Ritz")
    ax[0].axhline(eigen[-1], ls=":", color="k")
    ax[0].set(xlabel="Krylov dimension", ylabel="Ritz value")
    ax[1].loglog(counts, [rmse[str(k)] for k in counts], "o-", label="384 repeats")
    ax[1].loglog(counts, np.sqrt(v_theory / np.array(counts)), "--", label="theory")
    ax[1].set(xlabel="sign probes per estimate", ylabel="trace RMSE")
    for a in ax:
        a.legend(fontsize=8)
    _table(out / "ritz.csv", ["dimension", "min", "max", "relative_residual"], ritz.T)
    return _finish(
        out,
        fig,
        dict(
            known_spectrum=eigen.tolist(),
            power_rayleigh=ray,
            ritz_endpoints=ritz[-1, 1:3].tolist(),
            ritz_relative_residual=ritz[-1, 3],
            tiny_rescaled_top=tiny[-1, 2] / 1e-18,
            tiny_krylov_dimension=int(tiny[-1, 0]),
            missed_top=dict(
                returned=poor[-1, 2], relative_residual=poor[-1, 3], true_top=100
            ),
            trace_reference=exact,
            trace_estimate=samples.mean(),
            trace_sample_se=samples.std(ddof=1) / np.sqrt(m),
            rmse_by_probe_count=rmse,
            exact_single_probe_variance=v_theory,
            repeat_input_change_if_operator_swapped=repeat_fault,
            symmetry_gap=bilinear,
        ),
        [
            _check("固定点的HVP梯度差分", hvp_err, "<1e-8", hvp_err < 1e-8),
            _check(
                "最大模与代数最大值分离",
                [ray, ritz[-1, 2]],
                "分别为−12与7，绝对误差<1e-9",
                abs(ray + 12) < 1e-9 and abs(ritz[-1, 2] - 7) < 1e-9,
            ),
            _check(
                "小算子相对尺度仍能扩展",
                tiny[-1, 2] / 1e-18,
                7,
                abs(tiny[-1, 2] / 1e-18 - 7) < 1e-10,
            ),
            _check(
                "零残差漏掉顶方向",
                poor[-1, 1:].tolist(),
                "单维子空间仅能得到2和零残差",
                len(poor) == 1 and poor[-1, 2] == 2 and poor[-1, 3] == 0,
            ),
            _check(
                "枚举符号的迹均值与方差",
                [single.mean(), single.var()],
                [exact, v_theory],
                abs(single.mean() - exact) < 1e-12
                and abs(single.var() - v_theory) < 1e-10,
            ),
            _check(
                "对称预处理与换算子负对照",
                [bilinear, repeat_fault],
                "对称差<1e-12，切换后同输入差>0.9",
                bilinear < 1e-12 and repeat_fault > 0.9,
            ),
        ],
        "8维固定对称算子，可枚举全部符号探针。残差针对Ritz对，不能单独认证端点排序。",
        ["ritz.csv"],
    )


def _study(rng, out, p):
    amp = _in_range(p["noise"], 0, 3)
    reps, T, F = 96, 100, 55
    rates = np.full(T, 0.17)
    cool = rates.copy()
    cool[F:] = np.linspace(0.17, 0.015, T - F)
    h = np.array([0.09, 9.0])
    draw = rng.normal(size=(T, reps))
    # Synthetic held-out panels: horizon-4 outcomes share innovations. Purge the boundary.
    events = rng.normal(size=(324, 2)) * np.sqrt(h)
    events[160:, 1] *= 1.5
    innovations = rng.normal(size=328)
    target = (
        0.12 * np.convolve(innovations, np.ones(4) / 2, mode="valid")[: len(events)]
    )
    panels = [np.arange(160), np.arange(163, len(events))]

    def replay(schedule, noise, ema=False):
        w = np.tile([2.0, 0.0], (reps, 1))
        avg = w.copy()
        checkpoint = None
        hist = []
        for t, r in enumerate(schedule):
            gradient = w * h
            gradient[:, 1] += noise * draw[t]
            w = w - r * gradient
            avg = 0.93 * avg + 0.07 * w
            if t + 1 == F:
                checkpoint = w.copy()
            obs = avg if ema else w
            hist.append(np.mean(0.5 * h * obs**2, axis=0))
        return obs.copy(), checkpoint, np.array(hist)

    records = {}
    histories = {}
    ends = {}
    checkpoints = []
    for noise_name, noise in [("noisy", amp), ("dry", 0.0)]:
        for name, schedule, ema in [
            ("raw", rates, False),
            ("cool", cool, False),
            ("ema", rates, True),
        ]:
            w, cp, history = replay(schedule, noise, ema)
            key = noise_name + "_" + name
            if noise_name == "noisy":
                checkpoints.append(cp)
            ends[key] = w
            histories[key] = history
            scores = [
                np.mean((w @ events[ix].T - target[ix]) ** 2, axis=1) for ix in panels
            ]
            records[key] = dict(
                slow_loss=history[-1, 0],
                wall_loss=history[-1, 1],
                wall_coordinate_variance=w[:, 1].var(),
                panel1_mse=np.mean(scores[0]),
                panel2_mse=np.mean(scores[1]),
                mean_slow_position=w[:, 0].mean(),
            )

    def summarize_pair(a, b):
        delta = np.sum(h * (ends[a] ** 2 - ends[b] ** 2) / 2, axis=1)
        return dict(mean=delta.mean(), paired_se=delta.std(ddof=1) / np.sqrt(reps))

    paired = summarize_pair("noisy_cool", "noisy_raw")
    dry = summarize_pair("dry_cool", "dry_raw")
    pathgrid = np.linspace(0, 1, 31)
    left, right = ends["noisy_raw"], ends["noisy_cool"]
    path = []
    for a in pathgrid:
        w = (1 - a) * left + a * right
        path.append(np.mean(np.sum(0.5 * h * w * w, axis=1)))
    barrier = np.max(np.array(path) - ((1 - pathgrid) * path[0] + pathgrid * path[-1]))
    # Deliberate evaluation mismatch: duplicate all residuals twice and sum rather than mean.
    r = left @ events[panels[0]].T - target[panels[0]]
    bad = np.concatenate([r, r], axis=1)
    eval_ratio = np.sum(bad * bad) / np.sum(r * r)
    step = 0.04
    w0 = np.array([1.0, 1.0])
    w1 = w0.copy()
    w2 = w0.copy()
    filtered = w0.copy()
    for _ in range(25):
        w1 -= step * (h * w1)
        w2 -= (step / 7) * (7 * h * w2)
        filtered -= step * (h * filtered) * np.array([1, 0])
    path_gap = np.linalg.norm(w1 - w2)
    # Reproducibility fingerprint is a numerical quantity on the stored noise stream.
    replay_err = np.max(abs(replay(rates, amp)[0] - left))
    cpgap = max(np.max(abs(cp - checkpoints[0])) for cp in checkpoints)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for axis, condition in zip(ax, ("noisy", "dry")):
        for name in ("raw", "cool", "ema"):
            vals = histories[condition + "_" + name]
            axis.plot(range(1, T + 1), vals.sum(axis=1), label=name)
        axis.axvline(F, color="k", ls=":")
        axis.set(xlabel="update", ylabel=condition + " mean model loss")
        axis.legend(fontsize=8)
    cols = [np.arange(1, T + 1)]
    heads = ["step"]
    for key, vals in histories.items():
        for i, label in enumerate(("slow", "wall")):
            heads.append(key + "_" + label)
            cols.append(vals[:, i])
    _table(out / "interventions.csv", heads, cols)
    return _finish(
        out,
        fig,
        dict(
            branches=records,
            cooling_minus_raw=paired,
            dry_cooling_minus_raw=dry,
            same_prefix_gap=cpgap,
            replay_gap=replay_err,
            model_count=reps,
            updates=T,
            fork=F,
            extra_updates=T - F,
            validation_panel_counts=[len(i) for i in panels],
            purged_events=3,
            horizon=4,
            model_valid_input_gap_rms=np.sqrt(
                np.mean(((left - right) @ events.T) ** 2)
            ),
            linear_barrier=barrier,
            raw_hessian=h.tolist(),
            top_gradient_projection_residual=filtered[1],
            wrong_sum_ratio=eval_ratio,
            objective_scale_trajectory_gap=path_gap,
        ),
        [
            _check("各支路原始共同状态", cpgap, "0", cpgap == 0),
            _check("重放同一噪声流", replay_err, "0", replay_err == 0),
            _check("去噪仍有冷却推进代价", dry["mean"], ">0", dry["mean"] > 0),
            _check("凸二次目标的网格连线势垒", barrier, "<1e-12", barrier < 1e-12),
            _check(
                "归约故障与目标缩放",
                [eval_ratio, path_gap],
                "重复样本的和翻倍，缩放补偿后轨迹误差<1e-12",
                abs(eval_ratio - 2) < 1e-12 and path_gap < 1e-12,
            ),
            _check(
                "投掉顶方向会保留确定偏差",
                filtered[1],
                "保持初值1，普通GD已降至0.01以下",
                filtered[1] == 1 and abs(w1[1]) < 0.01,
            ),
        ],
        "配对96条二次目标支路，两个有依赖标签的合成评价时期。标准误只对训练随机性条件化，不衡量时间序列总体不确定性。",
        ["interventions.csv"],
    )


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


_EXPERIMENTS = [
    _geometry,
    _hessian,
    _valley,
    _cooling,
    _nonlinear,
    _momentum,
    _central,
    _sam,
    _probes,
    _study,
]


def run(chapter: int, seed: int, out_dir: Path, overrides: dict | None = None) -> dict:
    if chapter not in REGISTRY:
        raise ValueError(f"未知章号 {chapter}")
    spec = REGISTRY[chapter]
    params = dict(spec["parameters"])
    if overrides:
        unknown = overrides.keys() - params.keys()
        if unknown:
            raise ValueError(f"未知参数 {sorted(unknown)}")
        params.update(overrides)
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    result = _EXPERIMENTS[chapter - 1](np.random.default_rng(seed), out, params)
    return _plain(
        dict(
            lab_id=f"V2-{chapter:02d}",
            title=spec["title"],
            seed=seed,
            parameters=params,
            **result,
        )
    )
