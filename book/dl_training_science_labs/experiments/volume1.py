"""Volume I: first-principles training laboratories, executable on a CPU.

Finite-dimensional constructions are deliberately kept inspectable. A passing
check establishes the stated numerical relation, not a theorem about all nets.
"""

import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def _entry(title, parameters, description, minutes=60):
    return dict(
        title=title, parameters=parameters, description=description, minutes=minutes
    )


REGISTRY = {
    1: _entry(
        "先决定用哪一只时钟比较训练",
        {"tokens": 1600, "batch": 16, "lr": 0.1},
        "在同一随机二次模型里分开更新、样本和假定时间预算。",
        45,
    ),
    2: _entry(
        "均值已经收敛，风险为什么仍非零",
        {"lr": 0.12, "batch": 8, "steps": 80, "trajectories": 3000},
        "非对易曲率与噪声下，核对有限时间矩和蒙特卡洛。",
    ),
    3: _entry(
        "一批事件到底有多少独立信息",
        {"rho": 0.8, "batch": 16, "replicates": 4000},
        "比较相关样本、无放回抽样及不等大小微批量。",
    ),
    4: _entry(
        "给动量和预处理写清更新方程",
        {"beta": 0.9, "lr": 0.05, "steps": 200},
        "从完整二维状态核验稳定性、噪声和学习率换算。",
    ),
    5: _entry(
        "半径、方向与AdamW交叉项",
        {"scale": 3.0, "lr": 0.05, "decay": 0.2, "steps": 200},
        "用严格尺度不变损失与切向模型分离三种尺度结论。",
    ),
    6: _entry(
        "衰减和记忆应该按什么时间计数",
        {"steps": 500, "peak_lr": 0.003, "decay": 0.1, "batch_ratio": 4},
        "比较累计收缩、样本记忆和固定半径上的角步长。",
    ),
    7: _entry(
        "坐标一致性不等于宽度迁移成功",
        {"base_width": 16, "width_multiplier": 4, "lr": 0.01},
        "显式区分独立求和、梯度对齐和保存坐标的学习率。",
        75,
    ),
    8: _entry(
        "深度是有序的乘积",
        {"depth": 64, "strength": 0.5},
        "用可解残差链和不对易矩阵检验一阶近似的边界。",
    ),
    9: _entry(
        "Muon究竟改变了哪一种矩阵几何",
        {"iterations": 5, "beta": 0.9},
        "比较极因子、有限步多项式、动量输入和分块更新。",
        75,
    ),
    10: _entry(
        "从范数日志走到能区分原因的观测",
        {"lr": 0.05, "difference_step": 0.0001},
        "对照实际位移、有限差分HVP、噪声和微批量归一化。",
    ),
    11: _entry(
        "非平稳事件标签与采样时钟",
        {"window": 64, "horizon": 16, "drift": 0.003},
        "明确标签成熟、重叠相关、recency和采样权重。",
        75,
    ),
    12: _entry(
        "复现的是完整状态和计算协议",
        {"steps": 50, "replicates": 4000},
        "对比稳定有限步求和、随机验证及有无完整恢复。",
    ),
    13: _entry(
        "为什么训练几轮以后才失稳",
        {"lr": 0.1, "steps": 180, "lambda_end": 25.0},
        "追踪曲率越界、状态乘积、半径和Adam记忆。",
        100,
    ),
    14: _entry(
        "几次罕见冲击如何累积成故障",
        {
            "rare_scale": 30.0,
            "lr": 0.01,
            "normal_steps": 9,
            "cycles": 3,
            "shock_gap": 2,
        },
        "检验高杠杆样本、慢变量跨界和事务式状态恢复。",
        110,
    ),
    15: _entry(
        "有限梯度是否真的写进了模型",
        {"requested_step": -0.001, "repeats": 20, "beta": 0.9},
        "检查舍入、参数身份、None与零梯度、裁剪顺序及提交时钟。",
        90,
    ),
}


def _plain(v):
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _check(name, observed, expected, passed):
    return dict(
        name=name,
        observed=_plain(observed),
        expected=_plain(expected),
        passed=bool(passed),
    )


def _close(name, observed, expected, atol=1e-10, rtol=1e-8):
    return _check(
        name, observed, expected, np.allclose(observed, expected, atol=atol, rtol=rtol)
    )


def _number(p, k, low, high, integer=False):
    v = p[k]
    if (
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not np.isfinite(v)
        or not low <= v <= high
    ):
        raise ValueError(f"{k} 必须在 [{low}, {high}] 内")
    if integer and int(v) != v:
        raise ValueError(f"{k} 必须是整数")
    return int(v) if integer else float(v)


def _finish(out, fig, metrics, checks, scope, arrays=None):
    fig.tight_layout()
    fig.savefig(out / "diagnostic.png", dpi=135, bbox_inches="tight")
    plt.close(fig)
    artifacts = ["diagnostic.png"]
    if arrays is not None:
        np.savez_compressed(out / "trajectories.npz", **arrays)
        artifacts.append("trajectories.npz")
    return dict(metrics=metrics, checks=checks, scope=scope, artifacts=artifacts)


def _budgets(rng, out, p):
    tokens = _number(p, "tokens", 128, 100000, True)
    batch = _number(p, "batch", 1, tokens, True)
    eta = _number(p, "lr", 0.001, 0.9)
    batches = sorted(set([max(1, batch // 4), batch, batch * 4]))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    comparisons, checks = {}, []
    for b in batches:
        steps = tokens // b
        a = 1 - eta
        mu, var = 1.0, 0.0
        risk = [0.5]
        for _ in range(steps):
            mu, var = a * mu, a * a * var + eta * eta * 4 / b
            risk.append(0.5 * (mu * mu + var))
        exact = 0.5 * (
            a ** (2 * steps) + eta * eta * 4 / b * (1 - a ** (2 * steps)) / (1 - a * a)
        )
        comparisons[str(b)] = dict(
            steps=steps,
            used_tokens=steps * b,
            fixed_tokens_risk=risk[-1],
            fixed_100_updates_risk=0.5
            * (a**200 + eta * eta * 4 / b * (1 - a**200) / (1 - a * a)),
            assumed_seconds=steps * (0.002 + 0.00003 * b),
        )
        checks.append(_close(f"B={b} 有限递推对照闭式", risk[-1], exact))
        ax[0].semilogy(np.arange(steps + 1), risk, label=f"B={b}")
        ax[1].semilogy(np.arange(steps + 1) * b, risk, label=f"B={b}")
    ax[0].set(xlabel="Optimizer updates", ylabel="Expected quadratic risk")
    ax[1].set(xlabel="Examples consumed", ylabel="Expected quadratic risk")
    for a in ax:
        a.legend()
    return _finish(
        out,
        fig,
        dict(
            comparisons=comparisons,
            curvature=1.0,
            per_example_noise_variance=4.0,
            time_model="assumed t_step = 0.002 + 0.00003 * B seconds; not measured hardware",
        ),
        checks,
        "一维静态随机二次目标的精确期望；时间函数是教学假设，不能报告为硬件吞吐。",
    )


def _nqm(rng, out, p):
    eta = _number(p, "lr", 0.001, 0.4)
    b = _number(p, "batch", 1, 1000, True)
    steps = _number(p, "steps", 1, 500, True)
    n = _number(p, "trajectories", 100, 30000, True)
    H = np.array([[4.0, 1.0], [1.0, 2.0]])
    S = np.array([[1.0, 0.6], [0.6, 1.8]])
    A = np.eye(2) - eta * H
    start = np.array([1.0, -0.5])
    x = np.tile(start, (n, 1))
    mu, C = start.copy(), np.zeros((2, 2))
    expected, empirical, meanrisk = [], [], []
    L = np.linalg.cholesky(S / b)
    for t in range(steps + 1):
        expected.append(0.5 * (mu @ H @ mu + np.trace(H @ C)))
        losses = 0.5 * np.einsum("ni,ij,nj->n", x, H, x)
        empirical.append(losses.mean())
        meanrisk.append(0.5 * mu @ H @ mu)
        if t < steps:
            x = x @ A.T - eta * (rng.normal(size=x.shape) @ L.T)
            mu, C = A @ mu, A @ C @ A.T + eta * eta * S / b
    independent = sum(
        (
            np.linalg.matrix_power(A, k)
            @ (eta * eta * S / b)
            @ np.linalg.matrix_power(A.T, k)
            for k in range(steps)
        ),
        start=np.zeros((2, 2)),
    )
    se = losses.std(ddof=1) / np.sqrt(n)
    radius = max(abs(np.linalg.eigvalsh(A)))
    checks = [
        _close("协方差递推与矩阵幂求和", C, independent),
        _close("均值递推与矩阵幂", mu, np.linalg.matrix_power(A, steps) @ start),
        _check(
            "曲率与噪声不对易",
            np.linalg.norm(H @ S - S @ H),
            ">0",
            np.linalg.norm(H @ S - S @ H) > 0,
        ),
        _check(
            "独立轨迹均值的五标准误核验",
            abs(empirical[-1] - expected[-1]),
            5 * se,
            abs(empirical[-1] - expected[-1]) <= 5 * se,
        ),
    ]
    Cinf = solve_discrete_lyapunov(A, eta * eta * S / b)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.semilogy(expected, label="Exact total risk")
    ax.semilogy(empirical, ":", label="Monte Carlo")
    ax.semilogy(np.maximum(meanrisk, 1e-30), "--", label="Risk at mean parameter")
    ax.set(xlabel="Updates", ylabel="Risk")
    ax.legend()
    return _finish(
        out,
        fig,
        dict(
            spectral_radius=radius,
            learning_rate_limit=2 / np.linalg.eigvalsh(H)[-1],
            final_exact_risk=expected[-1],
            final_mc_risk=empirical[-1],
            final_mc_standard_error=se,
            final_mean_risk=meanrisk[-1],
            stationary_risk=0.5 * np.trace(H @ Cinf),
            commutator_norm=np.linalg.norm(H @ S - S @ H),
        ),
        checks,
        "固定正定H、独立零均值加性噪声；Monte Carlo只核验有限精度实现，理论稳定条件另由谱半径给出。",
        dict(
            expected_risk=expected,
            empirical_risk=empirical,
            mean_risk=meanrisk,
            H=H,
            Sigma=S,
        ),
    )


def _batch(rng, out, p):
    rho = _number(p, "rho", -0.9, 0.99)
    b = _number(p, "batch", 2, 256, True)
    n = _number(p, "replicates", 100, 30000, True)
    x = np.empty((n, b))
    x[:, 0] = rng.normal(size=n)
    for j in range(1, b):
        x[:, j] = rho * x[:, j - 1] + np.sqrt(1 - rho * rho) * rng.normal(size=n)

    def vm(B):
        return (B + 2 * sum((B - k) * rho**k for k in range(1, B))) / B**2

    predicted, observed = vm(b), x.mean(1).var(ddof=1)
    se = predicted * np.sqrt(2 / (n - 1))
    # Every size-2 subset of the finite population appears once, independently of an RNG.
    pop = np.array([-2.0, -1.0, 1.0, 4.0])
    means = np.array([(pop[i] + pop[j]) / 2 for i in range(4) for j in range(i + 1, 4)])
    fpc = pop.var() / 2 * (4 - 2) / (4 - 1)
    counts = np.array([10, 2])
    micro = np.array([1.0, 7.0])
    weighted = np.average(micro, weights=counts)
    gs = rng.normal(1.0, 2.0, size=(n, 8))
    noise_estimate = gs.var(axis=1, ddof=1).mean()
    Bs = np.arange(1, 129)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.loglog(Bs, [vm(int(B)) for B in Bs], label=f"AR(1), rho={rho}")
    ax.loglog(Bs, 1 / Bs, "--", label="Independent samples")
    ax.scatter([b], [observed], label="Measured replicate variance")
    ax.set(xlabel="Batch size", ylabel="Variance of batch mean")
    ax.legend()
    checks = [
        _check(
            "相关均值方差的五标准误核验",
            abs(observed - predicted),
            5 * se,
            abs(observed - predicted) < 5 * se,
        ),
        _close("有限总体无放回修正", means.var(), fpc),
        _close(
            "不等microbatch按样本计权",
            weighted,
            np.r_[np.ones(10), np.full(2, 7.0)].mean(),
        ),
        _check(
            "平均microbatch均值的反例",
            micro.mean() - weighted,
            "非零",
            not np.isclose(micro.mean(), weighted),
        ),
    ]
    return _finish(
        out,
        fig,
        dict(
            predicted_variance=predicted,
            measured_variance=observed,
            effective_sample_size=1 / predicted,
            iid_noise_variance_estimate=noise_estimate,
            true_iid_noise_variance=4.0,
            finite_population_variance=fpc,
            weighted_microbatch_gradient=weighted,
            incorrect_unweighted_gradient=micro.mean(),
        ),
        checks,
        "AR(1)序列的相关性是已知生成机制；有效样本数是本标量均值的方差等价量，不是所有任务通用的样本计数。",
    )


def _momentum(rng, out, p):
    beta = _number(p, "beta", 0.0, 0.99)
    eta = _number(p, "lr", 0.001, 0.4)
    steps = _number(p, "steps", 5, 2000, True)
    lam = 2.0
    M = np.array([[1 - eta * lam, -eta * beta], [lam, beta]])
    gradient_noise_variance = 1.0
    noise = np.array([-eta, 1.0])
    C = solve_discrete_lyapunov(M, gradient_noise_variance * np.outer(noise, noise))
    closed = (
        gradient_noise_variance
        * eta
        * (1 + beta)
        / ((1 - beta) * lam * (2 * (1 + beta) - eta * lam))
    )
    gnoise = rng.normal(0, np.sqrt(gradient_noise_variance), steps)
    x, y, m, n = 1.0, 1.0, 0.0, 0.0
    a = []
    c = []
    for z in gnoise:
        m = beta * m + lam * x + z
        x -= eta * m
        n = beta * n + (1 - beta) * (lam * y + z)
        y -= eta / (1 - beta) * n
        a.append(x)
        c.append(y)
    H = np.diag([1.0, 20.0])
    P = np.diag([1.0, 0.05])
    S = np.diag([1.0, 9.0])
    root = np.sqrt(P)
    K = root @ H @ root
    Sn = root @ S @ root
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].plot(a, label="Heavy ball")
    ax[0].plot(c, "--", label="EMA momentum, converted LR")
    ax[0].legend()
    ax[0].set(xlabel="Updates", ylabel="Parameter")
    ax[1].bar([0, 1], np.diag(H), width=0.35, label="H")
    ax[1].bar([0.35, 1.35], np.diag(K), width=0.35, label="P^1/2 H P^1/2")
    ax[1].set(xlabel="Coordinate", ylabel="Curvature")
    ax[1].legend()
    checks = [
        _close("HB与EMA动量转换后轨迹一致", np.max(abs(np.array(a) - c)), 0.0),
        _close("状态Lyapunov与解析稳态方差", C[0, 0], closed),
        _check(
            "完整状态稳定",
            max(abs(np.linalg.eigvals(M))),
            "<1",
            max(abs(np.linalg.eigvals(M))) < 1,
        ),
        _check(
            "预处理同时改变噪声", np.diag(Sn), "不等于原噪声", not np.allclose(Sn, S)
        ),
    ]
    return _finish(
        out,
        fig,
        dict(
            hb_lr=eta,
            ema_lr=eta / (1 - beta),
            hb_lr_stability_limit=2 * (1 + beta) / lam,
            stationary_theta_variance=closed,
            gradient_noise_variance=gradient_noise_variance,
            state_spectral_radius=max(abs(np.linalg.eigvals(M))),
            original_noise_diagonal=np.diag(S),
            transformed_noise_diagonal=np.diag(Sn),
            momentum_steps=-1 / np.log(beta) if beta else 0.0,
        ),
        checks,
        "标量二次目标上的线性动量系统；固定预处理器变换不能替代动态Adam状态分析。",
    )


def _scale(rng, out, p):
    scale = _number(p, "scale", 0.2, 10.0)
    eta = _number(p, "lr", 0.001, 0.2)
    wd = _number(p, "decay", 0.001, 1.0)
    steps = _number(p, "steps", 5, 2000, True)
    a = np.array([0.5, 1.5])
    w = np.array([1.0, 2.0])
    target = 0.3

    def loss(z):
        return 0.5 * (a @ (z / np.linalg.norm(z)) - target) ** 2

    def grad(z):
        r = np.linalg.norm(z)
        q = z / r
        return (a @ q - target) * (a - q * (a @ q)) / r

    eps = 1e-6
    fd = np.array(
        [(loss(w + eps * e) - loss(w - eps * e)) / (2 * eps) for e in np.eye(2)]
    )
    base = np.array([1.0, 1.0])
    g = np.array([1.0, -1.0])
    u = np.diag([1.0, 2.0]) @ g
    shrink = 1 - eta * wd
    nxt = shrink * base - eta * u
    radial = (
        shrink**2 * (base @ base) + eta**2 * (u @ u) - 2 * shrink * eta * (base @ u)
    )
    x, y = np.array([1.0, 0.0]), np.array([scale, 0.0])
    r2 = [1.0]
    mismatch = []
    for _ in range(steps):
        ux = np.array([-x[1], x[0]]) / np.linalg.norm(x)
        uy = np.array([-y[1], y[0]]) / np.linalg.norm(y)
        x = shrink * x - eta * ux
        y = (1 - (scale * eta) * (wd / scale)) * y - scale * eta * uy
        r2.append(x @ x)
        mismatch.append(np.linalg.norm(y - scale * x))
    ts = np.arange(steps + 1)
    exact = shrink ** (2 * ts) + eta**2 * (1 - shrink ** (2 * ts)) / (1 - shrink**2)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(r2, label="Iterated norm squared")
    ax.plot(exact, "--", label="Closed recurrence")
    ax.set(xlabel="Updates", ylabel="Radius squared")
    ax.legend()
    checks = [
        _close("尺度不变目标梯度有限差分", grad(w), fd, atol=1e-8),
        _close("梯度按1/c缩放", grad(scale * w), grad(w) / scale),
        _close("目标的真实梯度与当前参数正交", w @ grad(w), 0.0),
        _close("原始梯度与参数正交", base @ g, 0.0),
        _check("预处理破坏原始正交性", base @ u, "非零", base @ u != 0),
        _close("完整径向恒等式含交叉项", nxt @ nxt, radial),
        _close("切向定长模型闭式", r2, exact),
        _close("对应坐标缩放的完整轨迹", max(mismatch), 0.0, atol=1e-10),
    ]
    return _finish(
        out,
        fig,
        dict(
            raw_gradient_dot_weight=base @ g,
            preconditioned_dot_weight=base @ u,
            radial_cross_term=-2 * shrink * eta * (base @ u),
            steady_radius_squared=eta**2 / (1 - shrink**2),
            scale_equivariance_error=max(mismatch),
        ),
        checks,
        "严格尺度不变损失和人为指定的定长切向更新；后者的闭式不是一般AdamW半径定理。",
        dict(radius_squared=r2, closed=exact),
    )


def _schedules(rng, out, p):
    steps = _number(p, "steps", 10, 5000, True)
    peak = _number(p, "peak_lr", 0.00001, 0.1)
    wd = _number(p, "decay", 0.0001, 1.0)
    ratio = _number(p, "batch_ratio", 1, 32, True)
    schedules = {
        "constant": np.full(steps, peak),
        "linear": np.linspace(peak, 0, steps),
    }
    vals = {}
    checks = []
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for label, eta in schedules.items():
        w = 1.0
        series = [w]
        for z in eta:
            w *= 1 - z * wd
            series.append(w)
        exact = np.exp(np.log1p(-eta * wd).sum())
        vals[label] = dict(
            final_radius=w,
            cumulative_eta_decay=(eta * wd).sum(),
            exact_log_contraction=np.log1p(-eta * wd).sum(),
        )
        checks.append(_close(f"{label} 连乘与log1p", w, exact))
        ax[0].plot(series, label=label)
    beta = 0.99
    beta_new = beta**ratio
    checks.append(_close("改变batch后的样本记忆", beta ** (ratio * 20), beta_new**20))
    angles = np.linspace(-np.pi, np.pi, 301)
    h = 0.2
    v = np.stack([1 - h * np.cos(angles), -h * np.sin(angles)], axis=1)
    projected = v / np.linalg.norm(v, axis=1, keepdims=True)
    angle = np.arctan2(projected[:, 1], projected[:, 0])
    checks.append(
        _close(
            "球面投影只固定半径",
            np.linalg.norm(projected, axis=1),
            np.ones(len(angles)),
        )
    )
    checks.append(
        _check("固定半径仍有不同角步长", np.ptp(angle), ">0", np.ptp(angle) > 0.1)
    )
    ax[1].plot(angles, angle)
    ax[1].set(xlabel="Angle of suggested update", ylabel="Committed angle")
    ax[0].set(xlabel="Updates", ylabel="Decay-only radius")
    ax[0].legend()
    return _finish(
        out,
        fig,
        dict(
            schedules=vals,
            old_beta=beta,
            new_beta=beta_new,
            sample_clock_conversion="beta_new = beta_old ** (B_new/B_old)",
            max_projected_angle=abs(angle).max(),
        ),
        checks,
        "解耦衰减的精确连乘与固定半径的几何构造；不把衰减匹配当成所有优化动态都匹配。",
    )


def _width(rng, out, p):
    n0 = _number(p, "base_width", 4, 64, True)
    m = _number(p, "width_multiplier", 2, 8, True)
    eta = _number(p, "lr", 0.0001, 0.1)
    # Coordinate transformation is exact for SGD; Adam needs its own denominator transformation.
    W = rng.normal(0, 0.2, (4, 3))
    X = rng.normal(size=(8, 3))
    Y = rng.normal(size=(8, 4))
    s = float(m)
    gW = (X @ W.T - Y).T @ X / len(X)
    B = W / s
    gB = s * gW
    Wnew = W - eta * gW
    Bnew = B - eta / s**2 * gB
    wrong = B - eta * gB
    widths = [n0, n0 * 2, n0 * m]
    widths = sorted(set(widths))
    samples = 2000
    base = rng.normal(size=(samples, max(widths)))
    independent = [np.mean(base[:, :n].sum(1) ** 2) for n in widths]
    aligned = [float(n * n) for n in widths]
    # Reproduce the book's two-hidden-layer forward/parameter group convention.
    d = 4
    q = 2
    x = rng.normal(size=(12, d))
    z1 = rng.normal(size=(max(widths), d))
    zh = rng.normal(size=(max(widths), max(widths)))
    zo = rng.normal(size=(q, max(widths)))
    configs = {}
    for n in widths:
        mult = n / n0
        wi = z1[:n] / np.sqrt(d)
        wh = zh[:n, :n] / np.sqrt(n)
        wo = zo[:, :n] / np.sqrt(n0)
        h1 = np.tanh(x @ wi.T)
        h2 = np.tanh(h1 @ wh.T)
        output = h2 @ wo.T / mult
        configs[str(n)] = dict(
            width_multiplier=mult,
            forward_output_multiplier=1 / mult,
            saved_adam_lr=[eta, eta / mult, eta],
            saved_sgd_lr=[eta * mult, eta, eta * mult],
            output_rms=np.sqrt(np.mean(output**2)),
        )
    # A minibatch can cancel a perfectly aligned single-example gradient.
    one = np.ones((3, 4))
    minibatch = (one - one) / 2
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].loglog(widths, independent, "o-", label="Independent sum: empirical E S^2")
    ax[0].loglog(widths, widths, "--", label="Independent prediction n")
    ax[0].loglog(widths, aligned, "s-", label="Aligned sum squared n^2")
    ax[0].legend()
    ax[0].set(xlabel="Width", ylabel="Squared sum")
    ax[1].bar(
        [0, 1], [np.linalg.norm(s * Bnew - Wnew), np.linalg.norm(s * wrong - Wnew)]
    )
    ax[1].set(
        xticks=[0, 1],
        xticklabels=["Converted LR", "Unchanged LR"],
        ylabel="Actual-coordinate update error",
    )
    checks = [
        _close("W=sB的SGD坐标轨迹一步等价", s * Bnew, Wnew),
        _check(
            "不改学习率的负对照",
            np.linalg.norm(s * wrong - Wnew),
            ">0",
            np.linalg.norm(s * wrong - Wnew) > 1e-5,
        ),
        _close("两样本对齐方向可以相消", np.linalg.norm(minibatch), 0.0),
        _close("基准宽度输出乘数", configs[str(n0)]["forward_output_multiplier"], 1.0),
    ]
    return _finish(
        out,
        fig,
        dict(
            coordinate_error=np.linalg.norm(s * Bnew - Wnew),
            wrong_coordinate_error=np.linalg.norm(s * wrong - Wnew),
            width_configurations=configs,
            paired_randomness="shared normal tensors sliced, same input batch",
            single_example_gradient_norm=np.linalg.norm(one),
            two_example_gradient_norm=np.linalg.norm(minibatch),
        ),
        checks,
        "执行了坐标一致性、求和机制与书中MLP初始化；尚未训练跨宽度模型，也未验证μP超参数迁移成功。",
    )


def _depth(rng, out, p):
    depth = _number(p, "depth", 2, 1024, True)
    c = _number(p, "strength", 0.01, 2.0)
    depths = np.unique(np.r_[2, 4, 8, 16, 32, 64, 128, 256, depth]).astype(int)
    product = (1 + c / depths) ** depths
    first = np.full_like(product, 1 + c)
    # Same first-order sum, different order at second order.
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0, 0.0], [1.0, 0.0]])
    identity = np.eye(2)
    AB = (identity + c * A) @ (identity + c * B)
    BA = (identity + c * B) @ (identity + c * A)
    state = 1.0
    chain = [state]
    for _ in range(depth):
        state *= 1 + c / depth
        chain.append(state)
    square_root = (1 + c / np.sqrt(depths)) ** depths
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].plot(depths, product, "o-", label="alpha=c/L, aligned residuals")
    ax[0].plot(depths, first, "--", label="First order 1+c")
    ax[0].axhline(np.exp(c), color="k", ls=":", label="exp(c)")
    ax[0].set(xlabel="Depth", ylabel="Total gain")
    ax[0].legend()
    ax[1].semilogy(
        depths, square_root, "s-", label="alpha=c/sqrt(L), aligned residuals"
    )
    ax[1].set(xlabel="Depth", ylabel="Total gain")
    ax[1].legend()
    checks = [
        _close("残差链迭代与完整乘积", state, (1 + c / depth) ** depth),
        _close("同一阶和的差异等于二阶交换子", AB - BA, c * c * (A @ B - B @ A)),
        _check(
            "对齐分支的一阶近似误差不会消失",
            np.exp(c) - (1 + c),
            ">0",
            np.exp(c) > (1 + c),
        ),
    ]
    return _finish(
        out,
        fig,
        dict(
            full_gain=state,
            first_order_gain=1 + c,
            asymptotic_gap=np.exp(c) - 1 - c,
            order_difference=np.linalg.norm(AB - BA),
            layer_feature_changes=np.diff(chain),
            aligned_sqrt_depth_gain=float((1 + c / np.sqrt(depth)) ** depth),
        ),
        checks,
        "标量对齐分支和二维不对易构造；该反例说明缩放依赖相关结构，不否定带架构前提的Depth μP结论。",
    )


def _polar(M):
    U, s, V = np.linalg.svd(M, full_matrices=False)
    return U @ V


def _muon(rng, out, p):
    it = _number(p, "iterations", 1, 20, True)
    beta = _number(p, "beta", 0.0, 0.99)
    G = rng.normal(size=(12, 6))
    M = beta * rng.normal(size=G.shape) + (1 - beta) * G
    U, s, V = np.linalg.svd(M, full_matrices=False)
    polar = U @ V
    X = M / np.linalg.norm(M)
    values = s / np.linalg.norm(M)
    history = [values.copy()]
    for _ in range(it):
        gram = X.T @ X
        X = X @ (3.4445 * np.eye(6) - 4.775 * gram + 2.0315 * (gram @ gram))
        values = 3.4445 * values - 4.775 * values**3 + 2.0315 * values**5
        history.append(values.copy())
    one = 3.4445 - 4.775 + 2.0315
    rankG = np.diag([2.0, 0.0])
    u1 = np.diag([1.0, 0.0])
    u2 = np.eye(2)
    whole = _polar(np.array([[1.0, 1.0]]))
    blocks = np.array([[1.0, 1.0]])
    fro = M / np.linalg.norm(M)
    budget = np.sqrt(min(M.shape))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].plot(history)
    ax[0].axhline(1, color="k", ls=":")
    ax[0].set(xlabel="Polynomial iterations", ylabel="Signed singular coordinate")
    ax[1].bar(
        [0, 1, 2],
        [np.linalg.norm(polar, 2), np.linalg.norm(fro, 2), np.linalg.norm(X, 2)],
    )
    ax[1].set(
        xticks=[0, 1, 2],
        xticklabels=["Polar", "Unit Frobenius", "Polynomial"],
        ylabel="Spectral norm",
    )
    checks = [
        _close("谱范数子问题达到核范数上界", np.sum(M * polar), s.sum()),
        _close("矩阵多项式与标量复合", X, U @ np.diag(values) @ V, atol=1e-9),
        _close("秩亏的两个最优解目标一致", np.sum(rankG * u1), np.sum(rankG * u2)),
        _check(
            "分片拼接不等于整体极因子",
            np.linalg.norm(blocks - whole),
            ">0",
            np.linalg.norm(blocks - whole) > 0.1,
        ),
        _close("五次映射的1并非固定点", one, 0.701, atol=1e-12),
    ]
    return _finish(
        out,
        fig,
        dict(
            polar_objective=np.sum(M * polar),
            nuclear_norm=s.sum(),
            polynomial_error=np.linalg.norm(X - polar) / np.linalg.norm(polar),
            phi_at_one=one,
            rank_deficient_optimizer_distance=np.linalg.norm(u1 - u2),
            global_polar_spectral_norm=np.linalg.norm(whole, 2),
            sharded_polar_spectral_norm=np.linalg.norm(blocks, 2),
            raw_vs_momentum_direction_gap=np.linalg.norm(_polar(G) - polar),
            unit_fro_objective=np.sum(M * fro),
            equal_fro_polar_objective=np.sum(M * polar / budget),
        ),
        checks,
        "CPU float64矩阵几何与多项式恒等式；没有测量BF16核、分布式通信、真实网络收敛或吞吐。",
        dict(
            polynomial_singular_coordinates=np.array(history),
            matrix=M,
            polar=polar,
            polynomial=X,
        ),
    )


def _diagnosis(rng, out, p):
    eta = _number(p, "lr", 0.001, 0.4)
    eps = _number(p, "difference_step", 1e-7, 0.01)
    H = np.array([[3.0, 0.7], [0.7, 1.0]])
    w = np.array([0.7, -0.4])
    g = H @ w

    def loss(z):
        return 0.5 * z @ H @ z

    v = np.array([0.6, -0.8])
    hv = (H @ (w + eps * v) - H @ (w - eps * v)) / (2 * eps)
    direction = g / np.linalg.norm(g)
    us = [direction, -direction, np.array([-direction[1], direction[0]])]
    pred = []
    actual = []
    quadratic = []
    for u in us:
        pred.append(-eta * g @ u)
        actual.append(loss(w - eta * u) - loss(w))
        quadratic.append(-eta * g @ u + 0.5 * eta * eta * u @ H @ u)
    data = np.array([-3.0, -2.0, 1.0, 5.0])

    def norm(z):
        return (z - z.mean()) / np.sqrt(z.var() + 1e-5)

    full = norm(data)
    micro = np.r_[norm(data[:2]), norm(data[2:])]
    # Two calls using different masks fail linearity; freezing one mask restores a linear HVP.
    D1 = np.diag([1.0, 0.0])
    D2 = np.diag([0.0, 1.0])
    a = np.array([1.0, 2.0])
    b = np.array([3.0, 4.0])
    inconsistent = D1 @ H @ (a + b) - (D1 @ H @ a + D2 @ H @ b)
    frozen = H @ (a + b) - H @ a - H @ b
    micro_g = rng.normal(size=(2000, 8, 2))
    estimate = np.var(micro_g, axis=1, ddof=1).mean(axis=0)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].bar(np.arange(3) - 0.15, pred, 0.3, label="First order")
    ax[0].bar(np.arange(3) + 0.15, actual, 0.3, label="Actual loss change")
    ax[0].set(
        xticks=[0, 1, 2],
        xticklabels=["Descent", "Ascent", "Orthogonal"],
        ylabel="Loss change",
    )
    ax[0].legend()
    ax[1].plot(full, "o-", label="Global normalization")
    ax[1].plot(micro, "s--", label="Per-microbatch normalization")
    ax[1].set(xlabel="Example", ylabel="Normalized activation")
    ax[1].legend()
    checks = [
        _close("梯度有限差分HVP", hv, H @ v, atol=1e-8),
        _close("二次Taylor含二阶项精确", actual, quadratic),
        _close("三种方向范数相同", [np.linalg.norm(u) for u in us], [1.0, 1.0, 1.0]),
        _check(
            "相同范数可以相反损失变化",
            actual[:2],
            "下降/上升",
            actual[0] < 0 < actual[1],
        ),
        _check(
            "microbatch归一化反例",
            np.linalg.norm(full - micro),
            ">0",
            np.linalg.norm(full - micro) > 0.1,
        ),
        _close("冻结算子的线性检查", frozen, [0.0, 0.0]),
        _check(
            "变化掩码破坏一致性",
            np.linalg.norm(inconsistent),
            ">0",
            np.linalg.norm(inconsistent) > 0,
        ),
    ]
    return _finish(
        out,
        fig,
        dict(
            gradient_dot_directions=[g @ u for u in us],
            first_order_loss_changes=pred,
            actual_loss_changes=actual,
            hvp_error=np.linalg.norm(hv - H @ v),
            microbatch_normalization_gap=np.linalg.norm(full - micro),
            frozen_operator_error=np.linalg.norm(frozen),
            changing_mask_error=np.linalg.norm(inconsistent),
            noise_diagonal_estimate=estimate,
        ),
        checks,
        "精确二次目标和批内标准化反例；真实HVP还需冻结数据、随机层和可变缓冲区。",
    )


def _events(rng, out, p):
    window = _number(p, "window", 4, 128, True)
    h = _number(p, "horizon", 2, 64, True)
    drift = _number(p, "drift", 0.0001, 0.02)
    N = 600
    t = np.arange(N)
    mean = drift * t
    noise = rng.normal(0, 1, N)
    observed = mean + noise
    estimates = {}
    for win in sorted(set([8, window, 128])):
        pred = np.array([np.mean(observed[i - win : i]) for i in range(win, N)])
        estimates[str(win)] = dict(
            prediction_mse=np.mean((pred - mean[win:]) ** 2),
            analytic_mse=1 / win + (drift * (win + 1) / 2) ** 2,
        )
    returns = rng.normal(0, 1, N)
    labels = np.array([returns[i + 1 : i + h + 1].sum() for i in range(N - h)])
    split = 400
    index = np.arange(N - h)
    mature = index + h < split
    naive = index < split
    removed = int(np.sum(naive & ~mature))
    # Event weighting and time weighting correspond to different estimands.
    signal = np.r_[np.zeros(100), np.ones(100)]
    duration = np.r_[np.ones(100), np.full(100, 10.0)]
    eventmean = signal.mean()
    timemean = np.average(signal, weights=duration)
    pop_p = np.array([0.9, 0.1])
    sample_q = np.array([0.5, 0.5])
    group_g = np.array([1.0, 10.0])
    corrected = np.sum(sample_q * (pop_p / sample_q) * group_g)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].plot(mean, label="Latent target mean")
    for win in [8, window, 128]:
        pred = np.array([np.mean(observed[i - win : i]) for i in range(win, N)])
        ax[0].plot(np.arange(win, N), pred, alpha=0.65, label=f"Window {win}")
    ax[0].set(xlabel="Event index", ylabel="Mean estimate")
    ax[0].legend(fontsize=7)
    ax[1].plot(index, labels, alpha=0.6, label="Overlapping future sum")
    ax[1].axvspan(split - h, split, alpha=0.25, color="red", label="Unmatured at cut")
    ax[1].set(xlabel="Anchor event", ylabel=f"Future {h}-event return")
    ax[1].legend(fontsize=7)
    checks = [
        _check(
            "训练标签终点严格早于切分",
            int(np.max(index[mature] + h)),
            f"<{split}",
            np.all(index[mature] + h < split),
        ),
        _close("边界剔除锚点数", removed, h),
        _close("重采样重要性权重恢复原目标", corrected, np.sum(pop_p * group_g)),
        _check(
            "事件均值与时间均值不同",
            [eventmean, timemean],
            "不同目标",
            not np.isclose(eventmean, timemean),
        ),
    ]
    return _finish(
        out,
        fig,
        dict(
            recency_results=estimates,
            overlap_lag1_prediction=(h - 1) / h,
            overlap_lag1_measured=np.corrcoef(labels[:-1], labels[1:])[0, 1],
            purged_anchors=removed,
            event_weighted_mean=eventmean,
            time_weighted_mean=timemean,
            unweighted_resampled_gradient=np.sum(sample_q * group_g),
            original_population_gradient=np.sum(pop_p * group_g),
            importance_corrected_gradient=corrected,
        ),
        checks,
        "合成单股票事件流与明确的未来区间；未使用真实收益，不给出alpha有效性或最优窗口结论。",
        dict(
            event_index=t,
            latent_mean=mean,
            observed=observed,
            label_anchor=index,
            labels=labels,
            mature_training_mask=mature,
        ),
    )


def _repro(rng, out, p):
    steps = _number(p, "steps", 5, 500, True)
    n = _number(p, "replicates", 100, 30000, True)
    rho = 1.0 - 1e-12
    q = rho * rho
    stable = np.expm1(steps * np.log(q)) / np.expm1(np.log(q))
    iterative = sum(q**k for k in range(steps))
    unstable = (1 - q**steps) / (1 - q)
    # A stochastic momentum checkpoint includes parameters, velocity, RNG, and update counter.
    generator = np.random.default_rng(int(rng.integers(0, 2**31)))
    state = dict(w=1.0, m=0.0, step=0)

    def advance(s, r):
        s = copy.deepcopy(s)
        s["m"] = 0.9 * s["m"] + 0.1 * (s["w"] + r.normal(0, 0.1))
        s["w"] -= 0.1 * s["m"]
        s["step"] += 1
        return s

    for _ in range(10):
        state = advance(state, generator)
    checkpoint = copy.deepcopy(state)
    rng_checkpoint = copy.deepcopy(generator.bit_generator.state)
    reference = advance(state, generator)
    restored = np.random.default_rng()
    restored.bit_generator.state = copy.deepcopy(rng_checkpoint)
    complete = advance(copy.deepcopy(checkpoint), restored)
    restored.bit_generator.state = copy.deepcopy(rng_checkpoint)
    partial = advance(dict(w=checkpoint["w"], m=0.0, step=checkpoint["step"]), restored)
    draws = rng.normal(size=n)
    estimate = np.mean(draws**2)
    se = np.sqrt(2 / n)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    sizes = np.unique(np.linspace(10, n, 30, dtype=int))
    ax[0].plot(
        sizes, [np.mean(draws[:k] ** 2) for k in sizes], label="Estimated second moment"
    )
    ax[0].axhline(1, color="k", ls=":")
    ax[0].set(xlabel="Independent draws", ylabel="Second moment")
    ax[1].bar(
        [0, 1],
        [abs(complete["w"] - reference["w"]), abs(partial["w"] - reference["w"])],
    )
    ax[1].set(
        xticks=[0, 1],
        xticklabels=["Full restore", "Weights only"],
        ylabel="Next-step parameter error",
    )
    checks = [
        _close("近单位根稳定求和", stable, iterative, atol=1e-9),
        _close("完整状态恢复下一步", complete["w"], reference["w"]),
        _check(
            "只恢复权重的负对照",
            abs(partial["w"] - reference["w"]),
            ">0",
            not np.isclose(partial["w"], reference["w"]),
        ),
        _check(
            "Monte Carlo五标准误核验",
            abs(estimate - 1),
            5 * se,
            abs(estimate - 1) < 5 * se,
        ),
    ]
    return _finish(
        out,
        fig,
        dict(
            stable_geometric_sum=stable,
            naive_geometric_sum=unstable,
            iterative_sum=iterative,
            full_restore_next_parameter=complete["w"],
            weights_only_next_parameter=partial["w"],
            reference_next_parameter=reference["w"],
            mc_second_moment=estimate,
            mc_standard_error=se,
        ),
        checks,
        "同一NumPy实现内的可重复状态继续；跨硬件位级一致性、真实DataLoader和分布式恢复需要另行验证。",
    )


def _late(rng, out, p):
    eta = _number(p, "lr", 0.06, 0.15)
    steps = _number(p, "steps", 60, 500, True)
    end = _number(p, "lambda_end", 15.0, 35.0)
    curv = np.linspace(5.0, end, steps)
    eps = rng.normal(0, 1e-4, steps)
    x = 1.0
    fixed = []
    repaired = []
    y = x
    for h, e in zip(curv, eps):
        x = (1 - eta * h) * x + e
        y = (1 - min(eta, 1.5 / h) * h) * y + e
        fixed.append(x)
        repaired.append(y)
    crosses = np.flatnonzero(eta * curv >= 2)
    A1 = np.array([[0.5, 1.0], [0.0, 0.5]])
    A2 = A1.T
    prod = A2 @ A1
    # Slow clocks: these are separate mechanism constructions, not one causal model.
    r2 = (1 - 0.001) ** (2 * np.arange(steps))
    angle_gain = eta / r2
    b1, b2 = 0.9, 0.999
    k = np.arange(1, steps + 1)
    mom = 10 - 9 * b1**k
    second = 100 - 99 * b2**k
    ratio = mom / np.sqrt(second)
    v = np.array([0.2, 0.4])
    tangent = np.array([0.3, -0.1])
    beta = 0.9
    m0 = np.array([0.6, -0.2])
    full = v - 0.1 * (beta * m0 + (1 - beta) * tangent)
    weights_only = v - 0.1 * (1 - beta) * tangent
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2))
    ax[0, 0].plot(eta * curv)
    ax[0, 0].axhline(2, color="r", ls=":")
    ax[0, 0].set(xlabel="Update", ylabel="eta * curvature")
    ax[0, 1].semilogy(np.maximum(abs(np.array(fixed)), 1e-15), label="Fixed LR")
    ax[0, 1].semilogy(np.maximum(abs(np.array(repaired)), 1e-15), label="Gain <= 1.5")
    ax[0, 1].set(xlabel="Update", ylabel="Absolute parameter")
    ax[0, 1].legend()
    ax[1, 0].plot(angle_gain)
    ax[1, 0].set(xlabel="Update", ylabel="eta / radius squared (proxy)")
    ax[1, 1].plot(k, ratio)
    ax[1, 1].set(
        xlabel="Updates after gradient scale jump",
        ylabel="m / sqrt(v), mature-state model",
    )
    checks = [
        _close(
            "交换系统乘积特征值", max(np.linalg.eigvals(prod)), (3 + 2 * np.sqrt(2)) / 4
        ),
        _check(
            "单步谱半径安全仍可乘积放大",
            [max(abs(np.linalg.eigvals(A1))), max(abs(np.linalg.eigvals(prod)))],
            "第一项<1且第二项>1",
            max(abs(np.linalg.eigvals(A1))) < 1 < max(abs(np.linalg.eigvals(prod))),
        ),
        _check(
            "修复后的局部二次增益",
            np.max(np.minimum(eta, 1.5 / curv) * curv),
            "<=1.5",
            np.max(np.minimum(eta, 1.5 / curv) * curv) <= 1.5 + 1e-12,
        ),
        _check(
            "完整动量状态改变下一步",
            np.linalg.norm(full - weights_only),
            ">0",
            np.linalg.norm(full - weights_only) > 0,
        ),
        _check("Adam尺度突变暂态可超过两端稳态", ratio.max(), ">1", ratio.max() > 1),
    ]
    return _finish(
        out,
        fig,
        dict(
            first_frozen_scalar_boundary_update=int(crosses[0] + 1)
            if len(crosses)
            else None,
            max_unrepaired_parameter=max(abs(np.array(fixed))),
            max_repaired_parameter=max(abs(np.array(repaired))),
            switching_product_radius=max(np.linalg.eigvals(prod)),
            adam_transient_max=ratio.max(),
            checkpoint_next_update_gap=np.linalg.norm(full - weights_only),
            max_repaired_gain=np.max(np.minimum(eta, 1.5 / curv) * curv),
        ),
        checks,
        "时变二次两支路每步加上相同、标准差为0.0001的参数空间扰动。交换矩阵、半径代理和成熟Adam尺度跃迁各用独立构造。相似曲线不能单独识别真实根因。",
        dict(
            curvature=curv,
            raw_parameter=fixed,
            repaired_parameter=repaired,
            adam_m=mom,
            adam_v=second,
            adam_ratio=ratio,
        ),
    )


def _rare(rng, out, p):
    L = _number(p, "rare_scale", 16.0, 40.0)
    eta = _number(p, "lr", 0.003, 0.015)
    normal = _number(p, "normal_steps", 1, 50, True)
    cycles = _number(p, "cycles", 1, 8, True)
    gap = _number(p, "shock_gap", 2, 12, True)
    factors = np.tile(np.r_[np.full(normal, 1 - eta), 1 - eta * L * L], cycles)
    path = np.r_[1.0, np.cumprod(factors)]
    exact = ((1 - eta) ** normal * (1 - eta * L * L)) ** cycles
    safe_eta = min(eta, 1.5 / (L * L))
    safe_factors = np.tile(
        np.r_[np.full(normal, 1 - safe_eta), 1 - safe_eta * L * L], cycles
    )
    safe = np.r_[1.0, np.cumprod(safe_factors)]
    # A separate construction makes the third shock change the next step's transverse curvature.
    q = 0.0
    qs = []
    for _ in range(8):
        q = 0.9**gap * q + 0.4
        qs.append(q)
    transverse = 0.5 + 2 * np.array(qs) ** 2
    threshold = np.sqrt(0.75)
    cross = np.flatnonzero(np.array(qs) > threshold)
    closed = 0.4 * (1 - 0.9 ** (gap * np.arange(1, 9))) / (1 - 0.9**gap)
    # Probe the next ordinary step at each POST-shock checkpoint, with no disturbance
    # to the y=0 reference path. Differentiate the two-variable loss numerically.
    transverse_lr = 1.0

    def ordinary_loss(q, y):
        return 0.05 * q * q + 0.5 * (0.5 + 2 * q * q) * y * y

    def ordinary_y_step(q, y):
        d = 1e-4
        grad_y = (ordinary_loss(q, y + d) - ordinary_loss(q, y - d)) / (2 * d)
        return y - transverse_lr * grad_y

    probe = 1e-3
    next_gain = np.array(
        [
            (ordinary_y_step(q, probe) - ordinary_y_step(q, -probe)) / (2 * probe)
            for q in qs
        ]
    )
    # Different moment notions need not give the same verdict. These fixed values isolate the example.
    prob = 0.001
    rare_factor = -8.0
    ordinary = 0.99
    mean_multiplier = (1 - prob) * ordinary + prob * rare_factor
    ms_multiplier = (1 - prob) * ordinary**2 + prob * rare_factor**2
    log_growth = (1 - prob) * np.log(abs(ordinary)) + prob * np.log(abs(rare_factor))
    k = np.arange(100)
    b1, b2 = 0.9, 0.999
    m = (1 - b1) * 100 * b1**k
    v = (1 - b2) * 10000 * b2**k
    adam = m / np.sqrt(v)
    residual = 2.0
    huber_delta = 1.0
    huber_gradient_small = min(residual, huber_delta) * 1
    huber_gradient_large = min(residual, huber_delta) * L
    checkpoint = dict(weight=1.0, ema=0.0, count=0)
    dirty = copy.deepcopy(checkpoint)
    dirty.update(ema=0.9 * dirty["ema"] + 0.1 * 100.0, count=1)
    weight_only = dict(
        weight=checkpoint["weight"], ema=dirty["ema"], count=dirty["count"]
    )
    rollback = copy.deepcopy(checkpoint)
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2))
    ax[0, 0].semilogy(
        np.maximum(path * path / 2, 1e-25), label="Ordinary-example loss after shocks"
    )
    ax[0, 0].semilogy(
        np.maximum(safe * safe / 2, 1e-25), label="LR bounded by max sample curvature"
    )
    ax[0, 0].set(xlabel="Updates", ylabel="0.5 * theta squared")
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].plot(np.arange(1, 9), transverse, "o-")
    ax[0, 1].axhline(2, color="r", ls=":")
    ax[0, 1].set(xlabel="Shocks committed", ylabel="Next-step transverse curvature")
    ax[1, 0].semilogy(k, m, label="m")
    ax[1, 0].semilogy(k, np.sqrt(v), label="sqrt(v)")
    ax[1, 0].semilogy(k, adam, label="m/sqrt(v)")
    ax[1, 0].set(
        xlabel="Zero-gradient steps after impulse", ylabel="Mature-state approximation"
    )
    ax[1, 0].legend()
    ax[1, 1].bar([0, 1, 2], [checkpoint["ema"], weight_only["ema"], rollback["ema"]])
    ax[1, 1].set(
        xticks=[0, 1, 2],
        xticklabels=["Before", "Weights restored", "Full rollback"],
        ylabel="Forward buffer",
    )
    checks = [
        _close("多次冲击逐步乘积与闭式", path[-1], exact, atol=1e-8),
        _close("慢变量冲击递推与闭式", qs, closed),
        _check(
            "修复满足所有样本离散稳定界", safe_eta * L * L, "<2", safe_eta * L * L < 2
        ),
        _check(
            "均值稳定与均方不稳定反例",
            [mean_multiplier, ms_multiplier],
            "|mean|<1; second>1",
            abs(mean_multiplier) < 1 < ms_multiplier,
        ),
        _close(
            "Adam冲击尾部相邻比", adam[1:] / adam[:-1], np.full(99, b1 / np.sqrt(b2))
        ),
        _check(
            "Huber仍保留输入杠杆",
            [huber_gradient_small, huber_gradient_large],
            "大输入梯度更大",
            huber_gradient_large > huber_gradient_small,
        ),
        _check(
            "只拒绝权重提交未回滚buffer",
            weight_only["ema"],
            "不等于旧buffer",
            weight_only["ema"] != checkpoint["ema"],
        ),
    ]
    checks.append(
        _close(
            "已提交冲击之后普通梯度步的横向乘子",
            next_gain,
            1 - transverse_lr * transverse,
            atol=1e-7,
        )
    )
    if gap == 2:
        checks.append(_close("第三次冲击后首次跨过横向边界", int(cross[0] + 1), 3))
    return _finish(
        out,
        fig,
        dict(
            cycle_multiplier=(1 - eta) ** normal * (1 - eta * L * L),
            ordinary_loss_amplification=path[-1] ** 2,
            safe_lr=safe_eta,
            first_transverse_crossing_shock=int(cross[0] + 1) if len(cross) else None,
            shock_limit_q=0.4 / (1 - 0.9**gap),
            transverse_threshold_q=threshold,
            post_shock_q=qs,
            transverse_example_lr=transverse_lr,
            post_shock_next_ordinary_gain=next_gain,
            fixed_iid_counterexample=dict(
                probability=prob,
                mean_multiplier=mean_multiplier,
                mean_square_multiplier=ms_multiplier,
                expected_log_multiplier=log_growth,
            ),
            huber_gradient_ratio=huber_gradient_large / huber_gradient_small,
            impulse_update_decay_ratio=b1 / np.sqrt(b2),
            weights_only_buffer=weight_only["ema"],
            full_rollback_buffer=rollback["ema"],
        ),
        checks,
        "无效值、合法罕见值和高影响值应区分。构造证明的是指定模型的放大与局部越界；第三次跨界不等于必然永久发散。",
        dict(
            parameter=path,
            repaired_parameter=safe,
            post_shock_q=qs,
            transverse_curvature=transverse,
            adam_m=m,
            adam_v=v,
        ),
    )


def _bf16_round(x):
    """Round finite float32 values to nearest-even bfloat16, returned as float32.

    This emulates storage rounding only, not a GPU arithmetic implementation.
    """
    a = np.asarray(x, dtype=np.float32)
    bits = a.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _actual(rng, out, p):
    step = _number(p, "requested_step", -0.003, -0.0001)
    count = _number(p, "repeats", 5, 200, True)
    beta = _number(p, "beta", 0.1, 0.99)
    w = np.float32(1.5)
    master = np.float32(1.5)
    low = [float(w)]
    master_view = [float(w)]
    master_values = [float(master)]
    for _ in range(count):
        w = _bf16_round(np.float32(w + step))
        master = np.float32(master + step)
        low.append(float(w))
        master_view.append(float(_bf16_round(master)))
        master_values.append(float(master))
    old = np.array([1.0])
    registered = [old]
    current = old.copy()
    registered[0] -= 0.1
    beta_m = beta * 1.0
    none_w = 1.0
    zero_w = (1 - 0.1 * 0.01) * 1.0 - 0.1 * beta_m
    grads = np.array([100.0, -1.0])

    def clip(z):
        return np.clip(z, -1, 1)

    before = clip(grads).mean()
    after = clip(grads.mean())
    shards = [np.array([3.0]), np.array([4.0])]
    globalnorm = np.sqrt(sum(np.sum(s * s) for s in shards))
    duplicate_norm = np.linalg.norm(np.tile([3.0, 4.0], 2))
    logits = np.array([1.0, 2.0, 3.0])

    def soft(z):
        return np.exp(z - z.max()) / np.exp(z - z.max()).sum()

    base = np.array([1.0, 2.0])
    alias = base
    safe = base.copy()
    base -= 0.1
    attempts = 1000
    skips = 100
    commits = attempts - skips
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].plot(low, label="BF16 storage each step")
    ax[0].plot(master_values, label="FP32 master")
    ax[0].step(
        np.arange(count + 1), master_view, where="post", label="BF16 view of master"
    )
    ax[0].set(xlabel="Update attempts", ylabel="Stored parameter")
    ax[0].legend(fontsize=7)
    ax[1].bar([0, 1, 2], [1 - none_w, 1 - zero_w, abs(current[0] - 1)])
    ax[1].set(
        xticks=[0, 1, 2],
        xticklabels=["grad=None", "grad=0", "New unregistered array"],
        ylabel="Committed displacement",
    )
    checks = [
        _close("BF16小步反复丢失", low, np.full(count + 1, 1.5)),
        _check(
            "FP32主副本保留累计小步",
            abs(master_values[-1] - 1.5),
            ">0",
            master_values[-1] != 1.5,
        ),
        _check(
            "重新绑定对象未被旧优化对象修改",
            [old[0], current[0]],
            "0.9与1.0",
            old[0] == 0.9 and current[0] == 1.0,
        ),
        _check("零梯度仍可能有历史动量和衰减", zero_w, "不等于1", zero_w != 1.0),
        _check("裁剪与平均不可交换", [before, after], "不同", before != after),
        _close("唯一分片全局范数", globalnorm, 5.0),
        _close("复制参数误计双倍平方和", duplicate_norm, 5 * np.sqrt(2)),
        _close("softmax公共平移功能不变", soft(logits + 10), soft(logits)),
        _check(
            "快照别名会随原数组变化",
            np.linalg.norm(alias - safe),
            ">0",
            np.linalg.norm(alias - safe) > 0,
        ),
        _close("提交计数排除跳步", commits, 900),
    ]
    return _finish(
        out,
        fig,
        dict(
            no_master_displacement=low[-1] - 1.5,
            fp32_master_displacement=master_values[-1] - 1.5,
            bf16_view_displacement=master_view[-1] - 1.5,
            none_gradient_displacement=none_w - 1,
            zero_gradient_displacement=zero_w - 1,
            clip_then_average=before,
            average_then_clip=after,
            unique_global_norm=globalnorm,
            duplicated_norm=duplicate_norm,
            attempted_updates=attempts,
            committed_updates=commits,
            function_gauge_error=np.linalg.norm(soft(logits + 10) - soft(logits)),
        ),
        checks,
        "NumPy中模拟BF16存储舍入与优化器语义；没有调用真实PyTorch、AMP、DDP或FSDP。可在框架扩展Notebook中另行验证。",
        dict(low_precision=low, master=master_values, master_bf16_view=master_view),
    )


_RUNNERS = {
    1: _budgets,
    2: _nqm,
    3: _batch,
    4: _momentum,
    5: _scale,
    6: _schedules,
    7: _width,
    8: _depth,
    9: _muon,
    10: _diagnosis,
    11: _events,
    12: _repro,
    13: _late,
    14: _rare,
    15: _actual,
}


def run(chapter: int, seed: int, out_dir: Path, overrides: dict | None = None) -> dict:
    if chapter not in REGISTRY:
        raise ValueError(f"未知章号: {chapter}")
    entry = REGISTRY[chapter]
    p = dict(entry["parameters"])
    overrides = overrides or {}
    unknown = set(overrides) - set(p)
    if unknown:
        raise ValueError(f"未知参数: {sorted(unknown)}")
    p.update(overrides)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = _RUNNERS[chapter](np.random.default_rng(seed), out, p)
    result.update(
        lab_id=f"V1-{chapter:02d}", title=entry["title"], seed=seed, parameters=p
    )
    result = _plain(result)
    json.dumps(result, allow_nan=False, ensure_ascii=False)
    return result
