"""Volume 4: controlled finite-data, evaluation and small decision-process labs."""

import math
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import norm


def entry(title, key, value, description, minutes):
    return dict(
        title=title, parameters={key: value}, description=description, minutes=minutes
    )


REGISTRY = {
    1: entry(
        "一份数据可以重复几次", "n", 8, "枚举有限训练集，测量收缩和分布变化。", 50
    ),
    2: entry(
        "重复训练的两只时钟",
        "steps",
        30,
        "在同批次上比较两种日程、频谱滤波与随机波动。",
        60,
    ),
    3: entry(
        "衰减、权重平均与推理缓冲区",
        "beta",
        0.85,
        "拆解耦合更新、滤波和检查点的非参数状态。",
        55,
    ),
    4: entry("概率平均究竟保证什么", "rho", 0.5, "改变成员相关性并构造校准反例。", 55),
    5: entry(
        "迁移提供的是怎样的先验",
        "strength",
        4.0,
        "让源中心匹配或偏离目标，比较目标误差。",
        50,
    ),
    6: entry(
        "一只股票的两个时钟与三个分母",
        "delay",
        2,
        "按到达和成熟时刻重放事件，再核验两行反例。",
        90,
    ),
    7: entry(
        "同一批观察上的配对推断",
        "block",
        8,
        "模拟依赖序列、时间区块、跨种子与候选选择。",
        85,
    ),
    8: entry(
        "用四条轨迹检查策略梯度",
        "gamma",
        0.7,
        "穷举交互环境并对真实折现目标求差分。",
        60,
    ),
    9: entry(
        "价值误差和稀有动作怎样引入偏差",
        "lam",
        0.6,
        "在四条轨迹上检查GAE、状态覆盖与重要性采样。",
        65,
    ),
    10: entry(
        "价值目标、代理目标与策略快照",
        "rho_cap",
        1.5,
        "检查V-trace、PPO四个区域与三种KL。",
        75,
    ),
    11: entry(
        "高代理分数与低真实效用",
        "penalty",
        0.35,
        "扫描离散候选，用独立评价和覆盖区分失败原因。",
        55,
    ),
    12: entry(
        "看完结果以前写下验收规则",
        "threshold",
        0.02,
        "冻结合成研究的候选选择、最低收益和约束。",
        75,
    ),
}


def bounds(x, lo, hi, integer=False):
    if (
        isinstance(x, bool)
        or not isinstance(x, (float, int))
        or not math.isfinite(x)
        or not lo <= x <= hi
        or (integer and int(x) != x)
    ):
        raise ValueError(
            f"parameter must be {'an integer' if integer else 'a number'} in [{lo},{hi}]"
        )
    return int(x) if integer else float(x)


def check(name, passed, observed, expected):
    return dict(name=name, passed=bool(passed), observed=observed, expected=expected)


def near(name, discrepancy, tol=1e-9):
    return check(
        name, abs(discrepancy) < tol, float(discrepancy), f"absolute error < {tol:g}"
    )


def panels():
    return plt.subplots(1, 2, figsize=(9.1, 3.65), layout="constrained")


def lines(ax, x, groups, xlabel, ylabel):
    for label, values in groups.items():
        ax.plot(x, values, marker="." if len(x) < 40 else None, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize=8)


def bars(ax, labels, values, ylabel):
    ax.bar(
        labels,
        values,
        color=["#007C83", "#D16F36", "#4A6591", "#916598"][: len(labels)],
    )
    ax.set(ylabel=ylabel)
    ax.tick_params(axis="x", labelsize=8)


def clean(x):
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    return x


def run(chapter, seed, out_dir: Path, overrides=None):
    config = REGISTRY[chapter]
    pars = config["parameters"].copy()
    unknown = set(overrides or {}) - set(pars)
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    pars.update(overrides or {})
    rng = np.random.default_rng(seed)
    metrics, checks, fig, scope = LABS[chapter](rng, *pars.values())
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / "comparison.png", dpi=145)
    plt.close(fig)
    return clean(
        dict(
            lab_id=f"V4-{chapter:02d}",
            title=config["title"],
            seed=seed,
            parameters=pars,
            metrics=metrics,
            checks=checks,
            artifacts=["comparison.png"],
            scope=scope,
        )
    )


def lab1(rng, n):
    n = bounds(n, 2, 14, True)
    # All training samples have equal probability. Weighted binomial counts suffice.
    k = np.arange(n + 1)
    w = np.array([math.comb(n, int(i)) / 2**n for i in k])
    means = 0.4 + (2 * k - n) / n
    q = np.linspace(0, 1, 101)
    fit = q[:, None] * means
    train = ((fit - (0.4 + 1)) ** 2 * k + (fit - (0.4 - 1)) ** 2 * (n - k)) / n
    pop = 1 + (fit - 0.4) ** 2
    future = 1 + (fit - 1.0) ** 2
    bias2 = (fit @ w - 0.4) ** 2
    var = ((fit - (fit @ w)[:, None]) ** 2) @ w
    fixed_mean = means[n // 2]
    fig, a = panels()
    lines(
        a[0],
        q,
        {"train": train @ w, "P": pop @ w, "future Q": future @ w},
        "shrinkage q",
        "expected squared loss",
    )
    lines(
        a[1],
        q,
        {"bias squared": bias2, "variance": var},
        "shrinkage q",
        "squared parameter error",
    )
    # Select a constant by the same data, then score independent future outcomes.
    i = train.argmin(axis=0)
    oracle = 0.4**2 / (0.4**2 + 1 / n)
    return (
        dict(
            unique=n,
            four_pass_exposures=4 * n,
            variance_repeated_four=(means - 0.4) ** 2 @ w,
            variance_fresh_four=1 / (4 * n),
            q_oracle=oracle,
            q_grid=q[(pop @ w).argmin()],
            selected_train=train[i, k] @ w,
            selected_P=pop[i, k] @ w,
            selected_Q=future[i, k] @ w,
            raw_train=train[-1] @ w,
            raw_P=pop[-1] @ w,
            raw_Q=future[-1] @ w,
            one_example_mean=fixed_mean,
        ),
        [
            near("枚举风险分解", np.max(np.abs(pop @ w - (1 + bias2 + var)))),
            near("未收缩估计的训练乐观差", (pop[-1] - train[-1]) @ w - 2 / n),
            near("独立新样本的风险最优收缩", q[(pop @ w).argmin()] - oracle, 0.0051),
        ],
        fig,
        "独立对称二点噪声、常数预测器、已知分布；未来均值平移由实验指定。",
    )


def lab2(rng, steps):
    steps = bounds(steps, 8, 180, True)
    eig = np.array([1.0, 0.08])
    # Rows realize the specified Hessian; all methods use exactly the same minibatches.
    X = np.diag(np.sqrt(2 * eig))[[0, 1] * 12]
    truth = np.array([1.0, -0.4])
    y = X @ truth + rng.normal(size=len(X)) * 0.7
    draws = rng.integers(len(X), size=(64, steps, 4))
    ls = np.linalg.lstsq(X, y, rcond=None)[0]
    peak = 0.35
    schedules = {
        "constant": np.full(steps, peak / 2),
        "linear": np.linspace(peak, 0, steps),
    }
    fig, a = panels()
    summary = {}
    discrepancy = []
    for name, rates in schedules.items():
        w = np.zeros((64, 2))
        full = np.zeros(2)
        risks = []
        for t, eta in enumerate(rates):
            ids = draws[:, t]
            resid = np.einsum("rbd,rd->rb", X[ids], w) - y[ids]
            w -= eta * np.mean(resid[:, :, None] * X[ids], axis=1)
            full -= eta * (X.T @ (X @ full - y)) / len(y)
            risks.append(np.mean(((w - truth) ** 2) @ eig))
        filt = 1 - np.prod(1 - rates[:, None] * eig, axis=0)
        discrepancy.append(np.max(np.abs(full - filt * ls)))
        summary[name] = dict(
            area=rates.sum(),
            filter=filt,
            final_excess_risk=risks[-1],
            last_weight_variance=w.var(axis=0),
            full_batch=full,
        )
        a[0].plot(np.arange(1, steps + 1), risks, label=name)
        a[1].plot(np.arange(1, steps + 1), rates, label=name)
    for ax, ylabel in zip(a, ["average population excess MSE", "learning rate"]):
        ax.set(xlabel="update", ylabel=ylabel)
        ax.legend()
    return (
        dict(
            schedules=summary,
            unique_pool=len(y),
            batch=4,
            exposures_per_run=steps * 4,
            paired_runs=64,
            observed_unique_first_run=len(np.unique(draws[0])),
            peaks_tuned=0,
        ),
        [
            near("全批递推与谱解", max(discrepancy)),
            near("控制两日程面积", np.diff([r.sum() for r in schedules.values()])[0]),
            check(
                "等面积仍有不同慢方向滤波",
                abs(summary["constant"]["filter"][1] - summary["linear"]["filter"][1])
                > 1e-10,
                float(
                    summary["constant"]["filter"][1] - summary["linear"]["filter"][1]
                ),
                "慢方向差值幅度 > 1e-10",
            ),
        ],
        fig,
        "固定24行、零初始化，比较等面积日程；64条重复仅是批次随机性，未调峰值或检验最优日程。",
    )


def lab3(rng, beta):
    beta = bounds(beta, 0, 0.99)
    t = np.arange(1, 41)
    theta = 0.04 * t + 0.3 * (-1.0) ** t
    ema = []
    state = 0.0
    for k, z in enumerate(theta, 1):
        state = beta * state + (1 - beta) * z
        ema.append(state / (1 - beta**k))
    weights = (1 - beta) * beta ** (len(t) - t) / (1 - beta ** len(t))
    # A normalization buffer for hidden activation h=w*x; recalculate on fixed calibration inputs.
    cal = np.array([-1.0, 0.0, 2.0, 3.0])
    buf = theta[-1] * cal.mean()
    refreshed = np.mean(ema[-1] * cal)
    stale = np.mean(ema[-1] * cal - buf)
    w = np.array([1.0, 2.0])
    grad = np.array([0.3, -0.1])
    pre = np.array([0.2, 2.0])
    coupled = w - 0.1 * pre * (grad + 0.4 * w)
    decoupled = (1 - 0.1 * 0.4) * w - 0.1 * pre * grad
    fig, a = panels()
    lines(
        a[0],
        t,
        {"raw": theta, "EMA": ema, "trend": 0.04 * t},
        "successful update",
        "weight",
    )
    bars(
        a[1],
        ["stale", "refreshed"],
        [stale, np.mean(ema[-1] * cal - refreshed)],
        "mean centered activation",
    )
    return (
        dict(
            ema_end=ema[-1],
            raw_end=theta[-1],
            uncorrected_end=state,
            weight_age=(len(t) - t) @ weights,
            ema_oscillation_residual=weights @ (0.3 * (-1.0) ** t),
            trend_lag=0.04 * ((len(t) - t) @ weights),
            stale_buffer=buf,
            refreshed_buffer=refreshed,
            stale_center_mean=stale,
            coupled=coupled,
            decoupled=decoupled,
        ),
        [
            near("显式归一权重重建递推EMA", weights @ theta - ema[-1]),
            near("重估缓冲后校准集居中", np.mean(ema[-1] * cal - refreshed)),
            near(
                "预条件器取单位时衰减等价",
                np.max(
                    np.abs((w - 0.1 * (grad + 0.4 * w)) - ((1 - 0.04) * w - 0.1 * grad))
                ),
            ),
            check(
                "非恒等预条件器产生可观测分歧",
                np.linalg.norm(coupled - decoupled) > 0.01,
                np.linalg.norm(coupled - decoupled),
                "> 0.01",
            ),
        ],
        fig,
        "确定轨迹、固定对角预条件器与均值缓冲的玩具层；缓冲校准只使用训练期可用输入。",
    )


def lab4(rng, rho):
    rho = bounds(rho, 0, 1)
    # Symmetric +/- member errors, mixture of shared and independent draws. Enumerate binomial counts.
    sizes = np.array([1, 2, 4, 8, 16, 32])
    losses = []
    variances = []
    jensen = []
    for k in sizes:
        j = np.arange(k + 1)
        weights = (1 - rho) * np.array(
            [math.comb(int(k), int(i)) / 2 ** int(k) for i in j]
        )
        weights[[0, -1]] += rho / 2
        prob = 0.4 + 0.4 * j / k
        losses.append(weights @ (-np.log(prob)))
        variances.append(weights @ ((prob - 0.6) ** 2))
        jensen.extend(
            (-(1 - j / k) * np.log(0.4) - (j / k) * np.log(0.8) + np.log(prob)).tolist()
        )
    # Four equiprobable input types. The members reveal different calibrated partitions.
    yp = np.array([1.0, 1.0, 0.0, 0.0])
    m = np.array([[2 / 3, 2 / 3, 2 / 3, 0.0], [1.0, 1 / 3, 1 / 3, 1 / 3]])
    avg = m.mean(axis=0)

    def score(p):
        ptrue = np.where(yp == 1, p, 1 - p)
        ece = sum(abs(np.sum(yp[p == v] - v)) / len(yp) for v in np.unique(p))
        return {"nll": -np.log(ptrue).mean(), "ece_exact_groups": ece}

    member = [score(p) for p in m]
    ensemble = score(avg)
    pair = np.array([0.15, 0.55])
    fig, a = panels()
    lines(
        a[0],
        sizes,
        {"variance": variances, "independent": 0.04 / sizes},
        "members K",
        "variance of probability mean",
    )
    bars(
        a[1],
        ["member A", "member B", "mixture"],
        [s["ece_exact_groups"] for s in member + [ensemble]],
        "calibration error (exact groups)",
    )
    return (
        dict(
            K=sizes,
            nll_by_K=losses,
            variance_by_K=variances,
            member=member,
            ensemble=ensemble,
            arithmetic_example=pair.mean(),
            logit_example=expit(logit(pair).mean()),
            p_predictions=m,
            labels=yp,
        ),
        [
            near(
                "枚举方差与相关成员公式",
                max(abs(variances - 0.04 * (rho + (1 - rho) / sizes))),
            ),
            check(
                "逐组概率混合契合凸性", min(jensen) > -1e-12, min(jensen), ">= -1e-12"
            ),
            check(
                "校准反例同时满足两个方向",
                ensemble["nll"] < np.mean([v["nll"] for v in member])
                and ensemble["ece_exact_groups"]
                > max(v["ece_exact_groups"] for v in member),
                ensemble,
                "NLL低于成员平均且ECE高于两成员",
            ),
        ],
        fig,
        "枚举混合分布；校准按四类等概率输入的精确概率分组，连续alpha需换用相应风险。",
    )


def lab5(rng, strength):
    strength = bounds(strength, 0.1, 64)
    sizes = np.array([1, 2, 4, 8, 16, 32])
    risks = {}
    err = []
    for name, center in [("matched", 1.0), ("mismatched", -1.0)]:
        vals = []
        for n in sizes:
            j = np.arange(n + 1)
            means = 1 + (2 * j - n) / n
            w = np.array([math.comb(int(n), int(i)) / 2 ** int(n) for i in j])
            est = (n * means + strength * center) / (n + strength)
            vals.append(w @ ((est - 1) ** 2))
            err.append(
                vals[-1] - (n + strength**2 * (center - 1) ** 2) / (n + strength) ** 2
            )
        risks[name] = np.array(vals)
    fig, a = panels()
    lines(
        a[0],
        sizes,
        {"scratch": 1 / sizes, **risks},
        "target sample count",
        "expected squared parameter error",
    )
    lines(
        a[1],
        sizes,
        {k: 1 / v - sizes for k, v in risks.items()},
        "target sample count",
        "equivalent extra samples (toy curve)",
    )
    return (
        dict(
            n=sizes,
            scratch=1 / sizes,
            **risks,
            extra_samples={k: 1 / v - sizes for k, v in risks.items()},
            source_centres=[1, -1],
            target_mean=1,
            target_noise_variance=1,
        ),
        [
            near("有限数据枚举复核偏差与方差", max(abs(np.array(err)))),
            check(
                "匹配中心改善每档目标规模",
                np.all(risks["matched"] < 1 / sizes),
                risks["matched"],
                "各档低于1/n",
            ),
            check(
                "错误先验引入系统误差",
                np.all(risks["mismatched"] > risks["matched"]),
                risks["mismatched"] - risks["matched"],
                "各档差值正",
            ),
        ],
        fig,
        "中心已知的单坐标收缩；等效数据来自理想化1/n基线，未实施源域预训练或表示解冻。",
    )


def lab6(rng, delay):
    delay = bounds(delay, 0, 8, True)
    n = 180
    event = np.cumsum(np.resize([1, 1, 2, 1, 7, 4], n))
    arrival = event + np.resize([0, 3, 0, 1, 0], n)
    # As-of quote/feature for each decision, keyed by occurrence with arrival eligibility.
    available = (event[:, None] <= event[None, :]) & (
        arrival[:, None] <= event[None, :]
    )
    ids = np.where(available, np.arange(n)[:, None], -1).max(axis=0)
    assert ids.min() >= 0  # first event's feature is immediately available
    returns = rng.normal(0, 0.003, n)
    returns[72] = 0.12  # valid synthetic tail, kept throughout
    price = np.cumsum(returns)
    horizons = np.array([2, 8, 20])
    end = np.searchsorted(event, event[:, None] + horizons)
    in_range = end < n
    safe = np.minimum(end, n - 1)
    cutoff = event[110]
    mature = in_range & (event[safe] + delay <= cutoff)
    labels = np.where(in_range, price[safe] - price[:, None], np.nan)
    risk = [np.mean(labels[mature[:, h], h] ** 2) for h in range(3)]
    # Distinct loss contracts on two records. Unavailable cells never enter their loss.
    tiny = np.array([[0.0, 0.0], [1.0, np.nan]])

    def objective(x, kind):
        sq = (tiny - x) ** 2
        if kind == "pool":
            return np.nanmean(sq)
        return np.nanmean(sq, axis=1 if kind == "row" else 0).mean()

    kinds = ["pool", "row", "head"]
    opt = {
        k: minimize_scalar(lambda x: objective(x, k), method="brent").x for k in kinds
    }
    q = np.array([0.2, 0.8])
    theta = 0.2
    corr = 2 * np.nansum(theta - tiny, axis=1) / (3 * q)
    true_grad = (
        objective(theta + 1e-5, "pool") - objective(theta - 1e-5, "pool")
    ) / 2e-5
    # Maturity ages and event-clock distances are different even on the same price path.
    eg_events = np.stack(
        [np.minimum(np.arange(n) + h, n - 1) for h in horizons], axis=1
    )
    fig, a = panels()
    for h, H in enumerate(horizons):
        a[0].step(event, np.cumsum(mature[:, h]), where="post", label=f"{H} s")
    a[0].axvline(cutoff, color="#555", ls=":")
    a[0].set(xlabel="decision time (seconds)", ylabel="cumulative mature labels")
    a[0].legend()
    x = np.linspace(0, 1, 101)
    lines(
        a[1],
        x,
        {k: [objective(v, k) for v in x] for k in kinds},
        "constant prediction",
        "masked squared loss",
    )
    return (
        dict(
            cutoff=cutoff,
            horizons_seconds=horizons,
            mature_counts=mature.sum(axis=0),
            pending_among_started=((event[:, None] <= cutoff) & ~mature).sum(axis=0),
            naive_unavailable_features=int(np.sum(arrival > event)),
            asof_violations=int(np.sum(arrival[ids] > event)),
            forward_crossing=(
                (event[:, None] < cutoff) & in_range & (event[safe] >= cutoff)
            ).sum(axis=0),
            label_mse_zero=risk,
            elapsed_seconds_for_8_events=np.unique(
                (event[eg_events[:, 1]] - event)[:-8]
            ),
            audit_row=dict(
                start=int(event[106]),
                endpoint=event[safe[106]],
                ready=event[safe[106]] + delay,
                mask=mature[106],
            ),
            valid_tail=dict(event_index=72, log_increment=0.12, retained=True),
            minimizers=opt,
            weighted_sampler_gradient=q @ corr,
            known_availability_example=(90 + np.array([1, 5, 20]) + delay).tolist(),
        ),
        [
            near("全池最优常数", opt["pool"] - 1 / 3, 1e-7),
            near("行内先平均的最优常数", opt["row"] - 0.5, 1e-7),
            near("逐头等权最优常数", opt["head"] - 0.25, 1e-7),
            near("非均匀抽样的全池梯度", q @ corr - true_grad),
            check(
                "按到达时间重放",
                np.all(arrival[ids] <= event) and np.any(arrival > event),
                int(np.max(arrival[ids] - event)),
                "<= 0，原始当行可发生迟到",
            ),
        ],
        fig,
        "单资产合成对数价格，秒周期取首个达到阈值的事件；价格按发生时间可用，标签另有整理延迟；特征到达可能更晚。未模拟交易执行。",
    )


def blocks(rng, n, L, B):
    starts = rng.integers(n, size=(B, math.ceil(n / L)))
    return ((starts[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]


def lab7(rng, block):
    block = bounds(block, 1, 32, True)
    n = 96
    phi = 0.7
    B = 200
    datasets = 80
    # Difference series AR(1) with unit marginal variance, paired with common shocks.
    ar = rng.normal(size=(datasets, n))
    for i in range(1, n):
        ar[:, i] = phi * ar[:, i - 1] + np.sqrt(1 - phi**2) * ar[:, i]
    diff = 0.05 + ar
    common = rng.normal(size=n) * 3
    # Synthetic loss difference, both losses are positive by construction.
    base = 10 + abs(common) + abs(diff[0]) + common
    cand = base + diff[0]
    cov = {}
    width = {}
    first = {}
    for label, L in [("iid", 1), ("blocks", block)]:
        intervals = []
        for d in diff:
            ids = blocks(rng, n, L, B)
            intervals.append(np.quantile(d[ids].mean(axis=1), [0.025, 0.975]))
        ci = np.asarray(intervals)
        cov[label] = np.mean((ci[:, 0] <= 0.05) & (0.05 <= ci[:, 1]))
        width[label] = np.mean(ci[:, 1] - ci[:, 0])
        first[label] = ci[0]
    index = blocks(rng, n, block, B)
    t = np.arange(n)
    exact_se = np.sqrt(np.mean(phi ** abs(t[:, None] - t)))
    se_seed = rng.normal(0, 0.18, size=16)
    # A crossed design: each run sees the same test observations. Seed effect is constant per run.
    crossed = diff[0] + se_seed[:, None]
    centred = crossed - crossed.mean(axis=0)
    z = rng.normal(size=(3000, 16))
    adj = (z > norm.ppf(1 - 0.05 / 16)).any(axis=1).mean()
    unadj = (z > norm.ppf(0.95)).any(axis=1).mean()
    fig, a = panels()
    bars(
        a[0],
        ["iid", "blocks"],
        [width["iid"], width["blocks"]],
        "mean 95% interval width",
    )
    bars(
        a[1],
        ["unadjusted", "Bonferroni"],
        [unadj, adj],
        "null family rejection frequency",
    )
    return (
        dict(
            n=n,
            phi=phi,
            B=B,
            dataset_repetitions=datasets,
            mean_difference=diff[0].mean(),
            coverage=cov,
            width=width,
            coverage_mcse={k: np.sqrt(v * (1 - v) / datasets) for k, v in cov.items()},
            first_intervals=first,
            exact_test_mean_sd=exact_se,
            iid_assumption_sd=1 / np.sqrt(n),
            crossed_seed_sd=crossed.mean(axis=1).std(ddof=1),
            test_only_block_se=diff[0, index].mean(axis=1).std(ddof=1),
            null_familywise=[unadj, adj],
            null_candidates=16,
            independent_null_reference=1 - 0.95**16,
        ),
        [
            near(
                "同索引重抽后配对差不变",
                np.max(abs((cand[index] - base[index]) - diff[0, index])),
            ),
            near("同一测试面板分离种子效应", np.max(np.ptp(centred, axis=1))),
            near(
                "有限序列协方差与滞后求和",
                exact_se**2 - (n + 2 * np.sum((n - t[1:]) * phi ** t[1:])) / n**2,
            ),
            check(
                "校正后拒绝集合包含于原集合",
                adj <= unadj,
                [adj, unadj],
                "Bonferroni <= unadjusted",
            ),
        ],
        fig,
        "平稳合成AR差值，循环区块百分位区间；种子变动为构造的随机效应，未训练多个真实预测器。",
    )


def trajectories(theta):
    """(trajectory probability, two scores d log pi / dtheta, rewards, actions)."""
    for a, b in product(range(2), repeat=2):
        p0 = expit(theta)
        p1 = expit(theta + (0.8 if a else -0.3))
        prob = (p0 if a else 1 - p0) * (p1 if b else 1 - p1)
        yield (
            prob,
            np.array([a - p0, b - p1]),
            np.array([0.4 * a, (1 + a) * b - 0.25 * a]),
            (a, b),
        )


def objective(theta, gamma):
    # Dynamic programming independent of trajectory likelihood-score implementation.
    p = expit(theta)
    v0 = expit(theta - 0.3)
    v1 = 0.4 + gamma * (2 * expit(theta + 0.8) - 0.25)
    return (1 - p) * gamma * v0 + p * v1


def lab8(rng, gamma):
    gamma = bounds(gamma, 0, 1)
    theta = 0.25
    rows = list(trajectories(theta))

    def estimators(g):
        out = []
        for prob, score, r, _ in rows:
            G = r[0] + g * r[1]
            corrected = score[0] * G + g * score[1] * r[1]
            out.append(
                [
                    prob,
                    G,
                    score.sum() * G,
                    corrected,
                    score[0] * G + score[1] * r[1],
                    corrected - 8 * (score[0] + g * score[1]),
                ]
            )
        return np.asarray(out)

    e = estimators(gamma)
    weights = e[:, 0]
    means = weights @ e[:, 1:]
    variance = weights @ (e[:, 2:] - means[1:]) ** 2
    gs = np.linspace(0, 1, 21)
    grads = np.array([weights @ estimators(g)[:, [3, 4]] for g in gs])
    diff = (objective(theta + 1e-5, gamma) - objective(theta - 1e-5, gamma)) / 2e-5
    fig, a = panels()
    lines(
        a[0],
        gs,
        {"correct": grads[:, 0], "outer discount omitted": grads[:, 1]},
        "discount gamma",
        "expected gradient",
    )
    bars(
        a[1],
        ["whole", "to-go", "baseline 8"],
        variance[[0, 1, 3]],
        "exact gradient variance",
    )
    return (
        dict(
            weights=weights,
            rewards=[r[2] for r in rows],
            J=means[0],
            whole=means[1],
            to_go=means[2],
            omit_outer=means[3],
            poor_baseline=means[4],
            finite_difference=diff,
            gradient_variance=dict(
                whole=variance[0], to_go=variance[1], poor_baseline=variance[3]
            ),
        ),
        [
            near("轨迹总概率", weights.sum() - 1),
            near("回报与Bellman值", means[0] - objective(theta, gamma)),
            near("reward-to-go与真实目标差分", means[2] - diff),
            near("去除过去奖励保持期望", means[1] - means[2]),
            near("固定状态基线保持期望", means[4] - means[2]),
            check(
                "坏基线能提高方差",
                variance[3] > variance[1],
                variance[[3, 1]],
                "前者大于后者",
            ),
        ],
        fig,
        "已知、可枚举的两步交互环境。这里的动作会改变下一状态；纯历史监督alpha没有提供这项因果信息。",
    )


def lab9(rng, lam):
    lam = bounds(lam, 0, 1)
    g = 0.8
    t = 0.25
    rows = list(trajectories(t))
    truegrad = (objective(t + 1e-5, g) - objective(t - 1e-5, g)) / 2e-5

    def grad(gae_lambda, err):
        total = 0.0
        for prob, s, r, (a, b) in rows:
            v0 = objective(t, g)
            v1 = (
                (1 + a) * expit(t + (0.8 if a else -0.3)) - 0.25 * a + err * (2 * a - 1)
            )
            d0 = r[0] + g * v1 - v0
            d1 = r[1] - v1
            total += prob * (s[0] * (d0 + g * gae_lambda * d1) + g * s[1] * d1)
        return total

    behavior = 0.05
    target = 0.45
    actions = np.array([0, 1])
    mu = np.array([1 - behavior, behavior])
    pi = np.array([1 - target, target])
    ratio = pi / mu
    cap = np.linspace(1, 10, 91)
    estimates = np.array([mu @ (np.minimum(ratio, c) * actions) for c in cap])
    # Deterministic next state equals the first action; reward only for two consecutive ones.
    exact_is = 0.0
    last_is = 0.0
    for a, b in product(range(2), repeat=2):
        prob = mu[a] * mu[b]
        exact_is += prob * ratio[a] * ratio[b] * a * b
        last_is += prob * ratio[b] * a * b
    # Centering the advantages of a single sampled action erases every gradient.
    one_sample_centered = mu @ ((actions - behavior) * (actions - actions))
    ls = np.linspace(0, 1, 21)
    fig, axs = panels()
    lines(
        axs[0],
        ls,
        {
            "exact critic": [grad(gae_lambda, 0) - truegrad for gae_lambda in ls],
            "biased critic": [grad(gae_lambda, 0.6) - truegrad for gae_lambda in ls],
        },
        "GAE lambda",
        "expected gradient minus dJ",
    )
    lines(
        axs[1],
        cap,
        {"clipped IS": estimates, "target value": np.full(len(cap), target)},
        "importance weight cap",
        "expected reward estimate",
    )
    return (
        dict(
            exact_gradient=truegrad,
            gae_correct=grad(lam, 0),
            gae_approximate=grad(lam, 0.6),
            behavior=mu,
            target=pi,
            ratios=ratio,
            cap2_value=mu @ (np.minimum(ratio, 2) * actions),
            full_is=mu @ (ratio * actions),
            two_step_target=target**2,
            last_action_only=last_is,
            trajectory_is=exact_is,
            singleton_centered=one_sample_centered,
            uncentered_bandit_gradient=behavior * (1 - behavior),
        ),
        [
            near(
                "精确价值下各lambda保持梯度",
                max(abs(grad(gae_lambda, 0) - truegrad) for gae_lambda in ls),
            ),
            near("完整终止且lambda为1恢复梯度", grad(1, 0.6) - truegrad),
            near("完整轨迹加权恢复二步目标", exact_is - target**2),
            near("稀有动作截断反例", mu @ (np.minimum(ratio, 2) * actions) - 0.1),
            check(
                "仅末步加权遗漏状态分布",
                abs(last_is - exact_is) > 0.1,
                [last_is, exact_is],
                "两者相差超过0.1",
            ),
        ],
        fig,
        "两步终止的精确期望与二动作重要性采样；支持由生成器给定，没有从市场历史识别未采取动作的收益。",
    )


def kl(p, q):
    return np.sum(p * np.log(p / q))


def lab10(rng, rho_cap):
    rho_cap = bounds(rho_cap, 0.5, 5)
    val = np.array([0.1, -0.2, 0.4, 0.7])
    rew = np.array([1.0, 0.3, -0.2])
    gamma = 0.9

    def targets(ratios, rho, c, terminal):
        discounts = np.array([gamma, gamma, 0 if terminal else gamma])
        following = val[-1]
        vs = np.empty(3)
        for i in reversed(range(3)):
            delta = min(rho, ratios[i]) * (rew[i] + discounts[i] * val[i + 1] - val[i])
            vs[i] = (
                val[i]
                + delta
                + discounts[i] * min(c, ratios[i]) * (following - val[i + 1])
            )
            following = vs[i]
        return vs

    on = targets([1] * 3, 1, 1, True)
    cut = targets([1] * 3, 1, 1, False)
    reference = np.array([np.dot(rew[i:], gamma ** np.arange(3 - i)) for i in range(3)])
    mu, pre, cur, ref = [np.array([1 - v, v]) for v in [0.12, 0.43, 0.49, 0.67]]
    w = cur / mu
    pi_eff = np.minimum(rho_cap * mu, cur)
    pi_eff /= pi_eff.sum()
    # One-state one-step critic fixed point via zero of mean TD increment.
    root = (
        (mu * np.minimum(w, rho_cap))
        @ np.array([0.0, 1.0])
        / (mu @ np.minimum(w, rho_cap))
    )

    def surrogate(z, A):
        v = np.exp(z)
        return np.minimum(v * A, np.clip(v, 0.8, 1.2) * A)

    ws = np.array([0.6, 1.4, 0.6, 1.4])
    adv = np.array([1.0, 1.0, -1.0, -1.0])
    eps = 1e-6
    ppo = (surrogate(np.log(ws) + eps, adv) - surrogate(np.log(ws) - eps, adv)) / (
        2 * eps
    )
    x = np.linspace(0.35, 2.3, 100)
    fig, a = panels()
    lines(
        a[0],
        x,
        {
            "PPO A=+1": (surrogate(np.log(x) + eps, 1) - surrogate(np.log(x) - eps, 1))
            / (2 * eps),
            "PPO A=-1": (
                surrogate(np.log(x) + eps, -1) - surrogate(np.log(x) - eps, -1)
            )
            / (2 * eps),
            "actor A=+1": np.minimum(x, rho_cap),
        },
        "importance ratio",
        "coefficient on score",
    )
    kls = [kl(mu, cur), kl(pre, cur), kl(cur, ref)]
    bars(
        a[1],
        ["behavior/current", "pre/current", "current/ref"],
        kls,
        "KL (nats, single state)",
    )
    return (
        dict(
            onpolicy_terminal=on,
            onpolicy_truncated=cut,
            offpolicy_c025=targets([2, 0.6, 3], rho_cap, 0.25, True),
            offpolicy_c05=targets([2, 0.6, 3], rho_cap, 0.5, True),
            effective_policy=pi_eff,
            ppo_order=["+,0.6", "+,1.4", "-,0.6", "-,1.4"],
            ppo_logratio_derivatives=ppo,
            actor_score_at_ratio_2=min(2.0, rho_cap),
            snapshot_probs=dict(behavior=mu, pre=pre, current=cur, reference=ref),
            kl_nats=dict(
                behavior_current=kls[0], pre_current=kls[1], current_reference=kls[2]
            ),
        ),
        [
            near("同策略终止目标对直接回报", np.max(abs(on - reference))),
            near(
                "截断保留末值",
                np.max(abs(cut - reference - gamma ** np.arange(3, 0, -1) * val[-1])),
            ),
            near(
                "四象限独立有限差分",
                np.max(abs(ppo - np.array([0.6, 0, 0, -1.4]))),
                1e-8,
            ),
            near("归一截断策略满足一步TD平衡", pi_eff[1] - root),
            near("行为抽样的非负估计对行为KL", mu @ (w - 1 - np.log(w)) - kls[0]),
        ],
        fig,
        "有限片段价值目标和单状态策略快照；局部导数仅针对冻结优势的log-ratio，未运行PPO或异步训练。",
    )


def lab11(rng, penalty):
    penalty = bounds(penalty, 0, 3)
    # Four candidate interventions. Hidden quality measured independently of the proxy.
    proxy = np.array([0.0, 0.8, 1.2, 1.8])
    utility = np.array([0.0, 0.7, 1.0, -0.6])
    ref = np.array([0.55, 0.3, 0.14, 0.01])
    betas = np.linspace(0, 6, 61)

    def policy(b):
        z = np.log(ref) + b * proxy
        probs = np.exp(z - z.max())
        return probs / probs.sum()

    policies = np.array([policy(b) for b in betas])
    K = np.array([kl(p, ref) for p in policies])
    proxy_mean = policies @ proxy
    true_mean = policies @ utility
    # Independent triplet for measuring exploration with correctly specified reward.
    landscape = np.array([0.5, 0.1, 0.9])

    def climb(start):
        i = start
        while True:
            neighbors = np.arange(max(0, i - 1), min(len(landscape), i + 2))
            nxt = neighbors[landscape[neighbors].argmax()]
            if nxt == i:
                return i
            i = nxt

    # A first, small step toward the bad action gives a strict order reversal even at tiny KL.
    shifted = ref.copy()
    shifted[[2, 3]] += [-0.001, 0.001]
    score = proxy_mean - penalty * K
    j = score.argmax()
    fig, a = panels()
    lines(
        a[0],
        betas,
        {"proxy": proxy_mean, "independent utility": true_mean},
        "selection pressure",
        "expected score",
    )
    lines(
        a[1],
        K,
        {"regularized proxy": score, "utility": true_mean},
        "KL(policy || reference), nats",
        "expected score",
    )
    return (
        dict(
            actions=4,
            reference=ref,
            proxy=proxy,
            utility=utility,
            selected_pressure=betas[j],
            selected_proxy=proxy_mean[j],
            selected_utility=true_mean[j],
            selected_kl=K[j],
            peak_true_pressure=betas[true_mean.argmax()],
            terminal_true=true_mean[-1],
            terminal_proxy=proxy_mean[-1],
            tiny_shift=dict(
                kl=kl(shifted, ref),
                proxy_gain=(shifted - ref) @ proxy,
                utility_gain=(shifted - ref) @ utility,
            ),
            local_optima_from_starts=[climb(i) for i in range(3)],
            exploration_payoffs=landscape,
        ),
        [
            check(
                "存在代理与效用逆序",
                proxy[3] > proxy[2] and utility[3] < utility[2],
                [proxy[3] - proxy[2], utility[3] - utility[2]],
                "代理差正、效用差负",
            ),
            check(
                "小KL内依然可以逆序",
                kl(shifted, ref) < 0.001
                and (shifted - ref) @ utility < 0
                and (shifted - ref) @ proxy > 0,
                [kl(shifted, ref), (shifted - ref) @ utility],
                "KL < .001 且效用下降",
            ),
            check(
                "同一正确目标出现局部吸引域",
                climb(0) == 0 and climb(2) == 2 and landscape[0] < landscape[2],
                [climb(0), climb(2)],
                "[0,2]",
            ),
        ],
        fig,
        "独立指定代理和真实效用，研究者在此知道两者；另用三动作地形隔离探索。没有人类偏好或交易执行数据。",
    )


def lab12(rng, threshold):
    threshold = bounds(threshold, 0, 0.15)
    # First two columns are validation panels, final three panels are frozen holdouts.
    candidates = ["baseline", "short-specialist", "balanced", "slow"]
    # Positive values are improvements in MSE units on common observations.
    effect = np.array([[0, 0], [0.10, -0.06], [0.045, 0.025], [0.08, 0.07]])
    latency = np.array(
        [1.0, 1.2, 1.4, 3.2]
    )  # synthetic costs, supplied, not benchmark timings
    tol = 0.02
    limit = 2.0
    periods = 5
    blocks_per_period = 6
    gains = effect[:, None, None, :] + rng.normal(
        0, 0.035, (4, periods, blocks_per_period, 2)
    )
    gains[0] = 0

    def select(panels):
        h = panels[:, :2].mean(axis=(1, 2))
        eligible = (h.min(axis=1) >= -tol) & (latency <= limit)
        idx = np.flatnonzero(eligible)
        return int(idx[np.argmax(h[idx].mean(axis=1))])

    winner = select(gains)
    held = gains[winner, 2:]
    by_head = held.mean(axis=(0, 1))
    # Resample paired complete time blocks separately within each holdout period.
    idx = rng.integers(blocks_per_period, size=(500, 3, blocks_per_period))
    boot = held[np.arange(3)[None, :, None], idx].mean(axis=(1, 2, 3))
    ci = np.quantile(boot, [0.025, 0.975])
    accept = bool(
        ci[0] >= threshold and by_head.min() >= -tol and latency[winner] <= limit
    )
    all_held = gains[:, 2:].mean(axis=(1, 2, 3))
    peak = gains[:, 2:].mean(axis=2).max()
    fig, a = panels()
    for j, name in enumerate(candidates):
        a[0].plot(np.arange(1, 6), gains[j].mean(axis=(1, 2)), marker="o", label=name)
    a[0].axvline(2.5, color="k", ls=":")
    a[0].set(xlabel="chronological panel (1-2 validation)", ylabel="paired mean gain")
    a[0].legend(fontsize=7)
    bars(
        a[1],
        ["head 1", "head 2", "CI low"],
        [*by_head, ci[0]],
        "frozen candidate: gain (MSE units)",
    )
    a[1].axhline(threshold, color="k", ls=":", label="joint threshold")
    a[1].legend(fontsize=7)
    mutated = gains.copy()
    mutated[:, 2:] = mutated[:, 2:][::-1] + 99
    return (
        dict(
            candidates=candidates,
            validation_gains=gains[:, :2].mean(axis=(1, 2)),
            latency_synthetic_ms=latency,
            selected=candidates[winner],
            selected_index=winner,
            holdout_head_gain=by_head,
            holdout_window_gain=held.mean(axis=1),
            joint_ci=ci,
            accepted=accept,
            threshold=threshold,
            per_head_floor=-tol,
            latency_limit_ms=limit,
            all_holdout_joint=all_held,
            all_candidates_best_slice=peak,
            candidate_count=4,
            bootstrap_draws=len(boot),
        ),
        [
            check(
                "更换保留结果不会改变验证选择",
                select(mutated) == winner,
                candidates[select(mutated)],
                candidates[winner],
            ),
            check(
                "慢候选由冻结的资源上限排除",
                latency[3] > limit and winner != 3,
                latency[3],
                ">2 ms",
            ),
            check(
                "选择性单切片相对全量汇总的上界",
                peak >= all_held.max() - 1e-12,
                [peak, all_held.max()],
                "最佳单切片 >= 最佳全量均值",
            ),
            near("共同窗口及各头等权汇总一致", held.mean() - by_head.mean()),
        ],
        fig,
        "人为生成的配对损失差和延迟账本；条件区间只反映合成保留窗口内的块波动。决策规则演示，未经真实训练、行情或临床验证。",
    )


LABS = {
    1: lab1,
    2: lab2,
    3: lab3,
    4: lab4,
    5: lab5,
    6: lab6,
    7: lab7,
    8: lab8,
    9: lab9,
    10: lab10,
    11: lab11,
    12: lab12,
}
