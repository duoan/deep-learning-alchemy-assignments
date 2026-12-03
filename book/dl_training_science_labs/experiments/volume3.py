"""Volume 3. Small CPU mechanism experiments with explicit interventions."""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, softmax


class LabSpec(TypedDict):
    title: str
    parameters: Mapping[str, int | float]
    description: str
    minutes: int


REGISTRY = {
    i: LabSpec(title=t, parameters=p, description=d, minutes=m)
    for i, (t, p, d, m) in enumerate(
        [
            (
                "同一个函数的三条传播路径",
                {"scale": 3.0},
                "把输入扰动、更新与任务可读性分开测量。",
                45,
            ),
            (
                "从条件二阶矩走到有限宽网络",
                {"width": 96},
                "用求积、递推和随机网络核对初始化的近似。",
                50,
            ),
            (
                "相关性固定点与谱的反例",
                {"weight_std": 1.25},
                "对两输入传播求斜率，并测定平均保持所遗漏的方向。",
                55,
            ),
            (
                "残差块的完整导数",
                {"alpha": 0.25},
                "用中央差分核对残差、归一化、协方差与写回。",
                65,
            ),
            (
                "流间混合与方向丢失",
                {"mix": 0.2},
                "对照静态、动态与有限次双随机缩放。",
                50,
            ),
            (
                "从缓存错位到输出门",
                {"length": 12},
                "用可见集、缓存及门控的对照定位偏差。",
                60,
            ),
            (
                "关联记忆的写入、受迫项与边界",
                {"forget": 0.9},
                "区分查准率、干扰、状态生命周期和训练信用。",
                75,
            ),
            (
                "显式构造、参数扰动与拟合",
                {"depth": 5},
                "将函数存在、参数鲁棒性和有限数据拟合分开检验。",
                55,
            ),
            (
                "输出梯度的规范与几何",
                {"vocab": 80},
                "利用共同平移反例核对概率、投影和梯度。",
                65,
            ),
            (
                "共享、解绑与专家派发账本",
                {"capacity_factor": 1.0},
                "记录克隆时的函数连续性与容量前后派发。",
                70,
            ),
            (
                "序列复合、学习捷径与长度外推",
                {"train_length": 8},
                "并列执行转移表算法与有限计数表模型。",
                65,
            ),
            (
                "不规则事件的多时域预测",
                {"clock_scale": 1.0},
                "用时间切分、控制输入与时钟消融验证因果预测。",
                85,
            ),
        ],
        1,
    )
}


def check(name, passed, observed, expected):
    return dict(name=name, passed=bool(passed), observed=observed, expected=expected)


def close(name, error, tol=1e-8):
    return check(name, abs(error) <= tol, float(abs(error)), f"绝对误差 ≤ {tol:g}")


def draw(out, xlabel, ylabel, series, *, log=False):
    fig, ax = plt.subplots(figsize=(6.4, 3.5), layout="constrained")
    for label, x, y in series:
        ax.plot(x, y, marker="o", markersize=3, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out / "diagnostic.png", dpi=140)
    plt.close(fig)


def jac(f, x, eps=1e-5):
    return np.column_stack(
        [(f(x + eps * v) - f(x - eps * v)) / (2 * eps) for v in np.eye(len(x))]
    )


def rms(x):
    return np.mean(np.square(x)) ** 0.5


def normal_rule(n):
    z, w = np.polynomial.hermite.hermgauss(n)
    return 2**0.5 * z, w / np.sqrt(np.pi)


def _one(rng, p, out):
    a = p["scale"]
    records = []
    for s in (1.0, a):
        w = np.array([s, 1 / s])
        x, target, lr = 1.5, 0.5, 0.01

        def f(w):
            return np.prod(w) * x

        g = (f(w) - target) * w[::-1] * x
        delta = -lr * g
        predicted = np.dot(w[::-1] * x, delta)
        records.append(
            dict(
                input_derivative=float(np.prod(w)),
                weight_step=np.linalg.norm(delta),
                predicted=predicted,
                actual=f(w + delta) - f(w),
                cross_term=x * np.prod(delta),
            )
        )
    x = rng.normal(size=(400, 4))
    y = np.sign(x[:, 3])
    probes = {}
    modes = {}
    for name, gains in (("identity", [1] * 4), ("rank2", [2**0.5, 2**0.5, 0, 0])):
        h = x * np.asarray(gains)
        # Independent test partition; the erased feature is balanced only in expectation.
        coeff = np.linalg.lstsq(h[:200], y[:200], rcond=None)[0]
        probes[name] = float(np.mean(np.sign(h[200:] @ coeff) == y[200:]))
        modes[name] = dict(
            mean_square_gain=np.mean(np.square(gains)),
            label_direction_gain=gains[3],
            backward_gain=np.linalg.norm(np.eye(4)[3] * gains),
            input_rms=rms(x),
            output_rms=rms(h),
        )
    draw(
        out,
        "parameter scale",
        "absolute change",
        [
            ("parameter displacement", [1, a], [r["weight_step"] for r in records]),
            ("function displacement", [1, a], [abs(r["actual"]) for r in records]),
        ],
    )
    return (
        dict(updates=records, probes=probes, modes=modes),
        [
            close(
                "同一输入导数",
                records[0]["input_derivative"] - records[1]["input_derivative"],
            ),
            close(
                "双线性余项",
                max(
                    abs(r["actual"] - r["predicted"] - r["cross_term"]) for r in records
                ),
            ),
            close("平均增益相等", modes["rank2"]["mean_square_gain"] - 1),
            close("标签方向反传被删", modes["rank2"]["backward_gain"]),
        ],
        "双线性单步SGD与四维冻结线性探针。",
    )


def _two(rng, p, out):
    n = p["width"]
    z, w = normal_rule(80)
    h0 = rng.normal(size=(24, n))
    curves, errors = {}, {}
    for name, sw2 in (("subcritical", 1.0), ("critical", 2.0), ("supercritical", 3.0)):
        h = h0.copy()
        q = [np.mean(h * h)]
        for _ in range(8):
            # weights are shared across these 24 inputs, independent across layers
            W = rng.normal(scale=np.sqrt(sw2 / n), size=(n, n))
            h = np.maximum(h, 0) @ W.T
            q.append(np.mean(h * h))
        curves[name] = q
        theory = q[0] * (sw2 / 2) ** np.arange(9)
        errors[name] = q[-1] / theory[-1]

    def V(q):
        return 1.4 * np.dot(w, np.tanh(np.sqrt(q) * z) ** 2) + 0.04

    qstar = brentq(lambda q: V(q) - q, 0.0, 2.0)
    h = rng.normal(size=120000)
    relu = np.maximum(h, 0)
    sample_mean = np.mean(relu)
    slope = (V(qstar + 0.0001) - V(qstar - 0.0001)) / 0.0002
    # Share one input channel across the entire current weight row.
    # Average over independently sampled output rows; all weights within each row agree.
    activ = np.maximum(h0[0], 0)
    tied_q = 2 / n * activ.sum() ** 2
    independent_q = 2 / n * np.dot(activ, activ)
    draw(
        out,
        "layer",
        "mean squared preactivation",
        [(name, range(9), q) for name, q in curves.items()]
        + [("theory, variance=2", range(9), [curves["critical"][0]] * 9)],
        log=True,
    )
    return (
        dict(
            width=n,
            curves=curves,
            final_empirical_over_theory=errors,
            fixed_point=qstar,
            map_slope=slope,
            saturated_derivative_mean=[
                np.dot(w, 1 - np.tanh(z * s) ** 2) for s in (1, 4)
            ],
            relu_second=np.mean(relu**2),
            relu_variance=np.var(relu),
            independent_conditional_q=independent_q,
            tied_conditional_q=tied_q,
        ),
        [
            close("标准正态求积二阶矩", np.dot(w, z * z) - 1),
            close("ReLU半二阶矩", np.dot(w, np.maximum(z, 0) ** 2) - 0.5),
            close(
                "二阶矩减方差为均值平方",
                np.mean(relu**2) - np.var(relu) - sample_mean**2,
            ),
            close("独立迭代到固定点", _iterate(V, 1.0, 120) - qstar, 1e-7),
        ],
        "零均值独立高斯初始化；有限宽度网络只抽取一次权重轨迹。",
    )


def _iterate(f, x, n):
    for _ in range(n):
        x = f(x)
    return x


def _three(rng, p, out):
    sw = p["weight_std"]

    def solve(sw, n):
        z, w = normal_rule(n)

        def v(q):
            return sw**2 * np.dot(w, np.tanh(np.sqrt(q) * z) ** 2) + 0.0025

        q = brentq(lambda a: v(a) - a, 0.0, sw**2 + 1)
        t = np.tanh(np.sqrt(q) * z)

        def corr(c):
            u = np.sqrt(q) * (c * z[:, None] + np.sqrt(max(0, 1 - c * c)) * z[None, :])
            return (sw**2 * np.dot(w * t, np.tanh(u) @ w) + 0.0025) / q

        chi = sw**2 * np.dot(w, (1 - t * t) ** 2)
        return corr, chi

    curves, stats = {}, {}
    for name, s in (("ordered", 0.85), ("selected", sw)):
        C, chi = solve(s, 64)
        c = [0.4]
        for _ in range(45):
            c.append(C(c[-1]))
        # Locate attracting fixed point below 1 when the identical-input fixed point repels.
        cs = brentq(lambda u: C(u) - u, 0, 1 - 1e-6) if chi > 1.00001 else 1.0
        derivative = (C(cs) - C(cs - 1e-5)) / 1e-5
        stats[name] = dict(
            chi=chi,
            fd_chi=(C(1) - C(1 - 1e-5)) / 1e-5,
            fixed=cs,
            local_slope=derivative,
            decay_length=-1 / math.log(derivative)
            if 0 < derivative < 1
            else "无局部衰减",
        )
        curves[name] = c
    W = rng.normal(size=(12, 12))
    Q = np.linalg.qr(W)[0]
    D = Q @ np.diag([np.sqrt(2.0)] * 6 + [0.0] * 6)
    spectra = {
        k: np.linalg.svd(v, compute_uv=False)
        for k, v in dict(orthogonal=Q, half_null=D).items()
    }
    draw(
        out,
        "layer",
        "two-input correlation",
        [(k, range(len(v)), v) for k, v in curves.items()],
    )
    return (
        dict(regimes=stats, curves=curves, singular_values=spectra),
        [
            close(
                "积分导数与相关性单边差分",
                max(abs(v["chi"] - v["fd_chi"]) for v in stats.values()),
                0.003,
            ),
            close(
                "两种谱的平均平方相同",
                np.mean(spectra["orthogonal"] ** 2)
                - np.mean(spectra["half_null"] ** 2),
            ),
            close("一半方向处于零空间", np.max(spectra["half_null"][6:])),
        ],
        "tanh联合高斯递推与构造的线性算子；不含训练。",
    )


def _four(rng, p, out):
    a = p["alpha"]
    n, eps = 8, 1e-4
    x = rng.normal(size=n)
    W = rng.normal(size=(n, n)) / np.sqrt(n)
    gain = np.linspace(0.7, 1.4, n)
    C = np.eye(n) - np.ones((n, n)) / n

    def ln(x):
        u = C @ x
        return gain * u / np.sqrt(np.mean(u * u) + eps)

    def jl(x):
        u = C @ x
        s = np.sqrt(np.mean(u * u) + eps)
        return gain[:, None] * (C / s - np.outer(u, u) / (n * s**3))

    def pre(x):
        return x + a * W @ ln(x)

    def post(x):
        return ln(x + a * W @ x)

    Jpre = np.eye(n) + a * W @ jl(x)
    Jpost = jl(x + a * W @ x) @ (np.eye(n) + a * W)
    errs = {
        k: np.max(abs(jac(f, x) - J))
        for k, f, J in (("pre", pre, Jpre), ("post", post, Jpost))
    }
    wrong = np.max(abs(jac(pre, x) - (np.eye(n) + a * W)))
    h = rng.normal(size=5000)
    residual = 0.7 * h + 0.3 * rng.normal(size=h.shape)
    cov = np.mean((h - h.mean()) * (residual - residual.mean()))
    actual = np.var(h + a * residual)
    additive = np.var(h) + a * a * np.var(residual)
    sn = {
        k: np.linalg.svd(j, compute_uv=False)
        for k, j in dict(pre=Jpre, post=Jpost).items()
    }
    # For depth scaling freeze the same correlated branch direction at every step.
    Ls = np.array([4, 16, 64])
    writes = {
        name: [(np.mean((h + L * sc(L) * residual) ** 2)) for L in Ls]
        for name, sc in (
            ("one_over_L", lambda L: 1 / L),
            ("one_over_sqrt_L", lambda L: 1 / np.sqrt(L)),
        )
    }
    low = float(np.float16(2048) + np.float16(0.5))
    draw(
        out,
        "singular-value index",
        "local gain",
        [(k, range(1, n + 1), s) for k, s in sn.items()],
    )
    return (
        dict(
            jacobian_error=errs,
            identity_ln_error=wrong,
            spectra=sn,
            shift_response=np.linalg.norm(jl(x) @ np.ones(n)),
            variance_actual=actual,
            variance_without_cov=additive,
            covariance=cov,
            depth_scale=writes,
            fp16_write_change=low - 2048,
            fp32_write_change=float(np.float32(2048) + np.float32(0.5) - 2048),
        ),
        [
            close("Pre与Post整体差分", max(errs.values()), 1e-7),
            close("归一化共同平移方向", np.linalg.norm(jl(x) @ np.ones(n))),
            close("协方差恢复实测方差", actual - additive - 2 * a * cov),
            close("低精度小增量被舍去", low - 2048),
        ],
        "固定小维线性残差分支、带通道增益和epsilon的LayerNorm；CPU浮点写回示例。",
    )


def _five(rng, p, out):
    a = p["mix"]
    d, L = 4, 25
    P = (1 - a) * np.eye(d) + a * np.ones((d, d)) / d
    v = np.array([1.0, -1.0, 0, 0]) / np.sqrt(2)
    prod = np.eye(d)
    norms = []
    for _ in range(L + 1):
        norms.append(np.linalg.norm(prod @ v))
        prod = prod @ P
    logits = rng.normal(size=(d, d)) + 2 * np.eye(d)
    S = np.exp(logits - logits.max())
    margins = []
    for _ in range(120):
        S = S / S.sum(1, keepdims=True)
        S = S / S.sum(0, keepdims=True)
        margins.append(max(abs(S.sum(0) - 1).max(), abs(S.sum(1) - 1).max()))

    def dynamic(x):
        b = expit(2 * (x[0] - x[1]))
        return np.array([[b, 1 - b], [1 - b, b]])

    x = np.array([0.5, -0.5])
    e = np.array([1.0, -1.0]) / np.sqrt(2)
    frozen = np.linalg.norm(dynamic(x) @ e)
    full = np.linalg.norm(jac(lambda x: dynamic(x) @ x, x) @ e)
    b = expit(2.0)
    analytic = (2 * b - 1) + 4 * b * (1 - b)
    row_only = np.linalg.norm([[1.0, 0.0], [1.0, 0.0]], 2)
    draw(
        out,
        "mixing steps",
        "direction gain",
        [("common", range(L + 1), np.ones(L + 1)), ("zero-sum", range(L + 1), norms)],
    )
    return (
        dict(
            common_gain=np.linalg.norm(P @ np.ones(d)) / np.sqrt(d),
            zero_sum_curve=norms,
            final_direct_norm=np.linalg.norm(np.linalg.matrix_power(P, L), 2),
            dynamic_frozen=frozen,
            dynamic_full=full,
            row_only_norm=row_only,
            sinkhorn_margins=[margins[i] for i in (0, 4, 19, 119)],
        ),
        [
            close(
                "零和方向的精确倍率",
                np.max(abs(np.array(norms) - (1 - a) ** np.arange(L + 1))),
            ),
            close("双随机行列边际", margins[-1], 1e-7),
            close("动态全导数", full - analytic),
            check(
                "冻结和重算跨过单位增益",
                frozen < 1 < full,
                [frozen, full],
                "冻结<1，重算>1",
            ),
        ],
        "四条标量流及二维输入相关路由，未实现mHC训练内核。",
    )


def _six(rng, p, out):
    T = p["length"]
    q, k, v = rng.normal(size=(3, T, 4))

    def attend(q, k, v, mask):
        scores = q @ k.T / 2
        weights = np.zeros_like(scores)
        for i in range(len(q)):
            if mask[i].any():
                weights[i, mask[i]] = softmax(scores[i, mask[i]])
        return weights, weights @ v

    ids = np.arange(T)
    mask = ids[:, None] >= ids[None, :]
    A, Y = attend(q, k, v, mask)
    L = 3
    _, cached = attend(q[-L:], k, v, mask[-L:])
    _, wrong = attend(q[-L:], k, v, np.arange(L)[:, None] >= ids[None, :])
    _, dropped = attend(q[-1:], k[1:], v[1:], np.ones((1, T - 1), bool))
    vf = v.copy()
    vf[T // 2 :] += 5
    _, changed = attend(q, k, vf, mask)
    g = expit(q[:, 0:1])
    channel = expit(q)
    _, empty = attend(q[:1], k, v, np.zeros((1, T), bool))
    y_gate = g * (A @ v)
    fixed = np.mean(g) * Y
    sizes = np.arange(1, T + 1)
    # identical values, identical scores, weight convention is the only change
    sig_sums = sizes * expit(-1.0)
    draw(
        out,
        "visible prefix length",
        "weight mass",
        [("softmax", sizes, np.ones(T)), ("unnormalized sigmoid", sizes, sig_sums)],
    )
    return (
        dict(
            full_cached_error=np.max(abs(Y[-L:] - cached)),
            wrong_alignment_rms=rms(wrong - cached),
            last_query_counts=[int(mask[-1].sum()), L],
            prefix_change=rms(changed[: T // 2] - Y[: T // 2]),
            drop_first_change=rms(dropped - Y[-1:]),
            first_mass=A[-1, 0],
            scalar_output_rms=rms(y_gate),
            channel_output_rms=rms(channel * Y),
            fixed_gate_output_rms=rms(fixed),
            gate_first_mass_equivalent=g[-1, 0] * A[-1, 0],
            raw_sigmoid_mass=sig_sums,
            empty_norm=np.linalg.norm(empty),
        ),
        [
            close("矩形缓存与整段一致", np.max(abs(Y[-L:] - cached))),
            close(
                "未来value改动不影响前缀", np.max(abs(changed[: T // 2] - Y[: T // 2]))
            ),
            close("标量门等价读出", np.max(abs((g * A) @ v - y_gate))),
            close(
                "非空行归一与空行约定",
                max(np.max(abs(A.sum(1) - 1)), np.linalg.norm(empty)),
            ),
            check("错位确实改变可见集", T != L, [T, L], "末行正确可读T项，错位只读3项"),
        ],
        "单头NumPy注意力，无遮挡填充、无dropout，空行输出定义为零。",
    )


def _seven(rng, p, out):
    alpha = p["forget"]
    d, m, T, B = 12, 4, 36, 72
    keys = rng.normal(size=(B, T, d))
    vals = rng.normal(size=(B, T, m))
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    vals /= np.linalg.norm(vals, axis=-1, keepdims=True)

    def update(S, k, v, a):
        old = a * S
        err = v - np.einsum("bmd,bd->bm", old, k)
        return old + err[:, :, None] * k[:, None, :]

    stats = {}
    for name, a in (("outer", 1.0), ("delta", 1.0), ("gdn", alpha), ("zero", 0.0)):
        S = np.zeros((B, m, d))
        for j in range(T):
            k, v = keys[:, j], vals[:, j]
            if name == "outer":
                S += v[:, :, None] * k[:, None, :]
            elif name != "zero":
                S = update(S, k, v, a)
        reads = np.einsum("bmd,btd->btm", S, keys)
        err = np.sum((reads - vals) ** 2, axis=-1)
        align = np.sum(reads * vals, axis=-1)
        stats[name] = dict(
            mse=err.mean(),
            trial_se=err.mean(1).std(ddof=1) / np.sqrt(B),
            oldest=err[:, :6].mean(),
            recent=err[:, -6:].mean(),
            alignment=align.mean(),
            output_energy=np.sum(reads**2, axis=-1).mean(),
        )
    forced = 0.0
    forced_curve = []
    for t in range(1, 17):
        forced = forced + 2 * ((-1.0) ** t - forced)
        forced_curve.append(forced)
    # Teach detach by propagating an explicit sensitivity to a scalar initial state.
    # b=0.5, k=1: the old-state multiplier is alpha*(1-b).
    a = 0.9 * 0.5

    def segment(state, inputs):
        for value in inputs:
            state = a * state + 0.5 * value
        return state

    events = np.array([1.0, 2.0, 3.0, -0.5])
    left = segment(0.25, events[:2])
    carry = segment(left, events[2:])
    reset = segment(0.0, events[2:])
    fd = (segment(0.25 + 1e-5, events) - segment(0.25 - 1e-5, events)) / 2e-5

    # A detached boundary treats left as a constant independent of the initial state.
    def cut(initial):
        return segment(left, events[2:])

    cut_fd = (cut(0.25 + 1e-5) - cut(0.25 - 1e-5)) / 2e-5
    old = rng.normal(size=(1, m, d))
    k, v = keys[:1, 0], vals[:1, 0]
    fresh = np.einsum("bmd,bd->bm", update(old, k, v, alpha), k)
    wrong = alpha * np.einsum("bmd,bd->bm", update(old, k, v, 1.0), k)
    draw(
        out,
        "write position (1=oldest group, 2=recent group)",
        "mean squared vector error",
        [(k, [1, 2], [s["oldest"], s["recent"]]) for k, s in stats.items()],
    )
    return (
        dict(
            retrieval=stats,
            expected_outer=(T - 1) / d,
            forcing=forced_curve,
            full=segment(0.25, events),
            carry=carry,
            detach_forward=cut(0.25),
            reset=reset,
            carry_input_grad=fd,
            detach_input_grad=cut_fd,
            reversed_order_error=np.linalg.norm(wrong - v),
            constraint_rank=int(np.linalg.matrix_rank(keys[0])),
            constraints=T,
        ),
        [
            close("先遗忘再写入单位key", np.max(abs(fresh - v))),
            close(
                "受迫边界逐步解",
                max(
                    abs(
                        np.array(forced_curve)
                        - 2 * np.arange(1, 17) * (-1.0) ** np.arange(1, 17)
                    )
                ),
            ),
            close("完整与续接", segment(0.25, events) - carry),
            close("跨界导数与切断导数", max(abs(fd - a ** len(events)), abs(cut_fd))),
            close("零基线单位误差", stats["zero"]["mse"] - 1.0),
        ],
        "单位随机键值、固定门、显式灵敏度模拟detach；不调用自动微分与GDN内核。",
    )


def _eight(rng, p, out):
    k = p["depth"]
    x = np.linspace(0, 1, 8193)

    def tent(x):
        return np.maximum(0.0, 1.0 - 2 * np.abs(x - 0.5))

    y = _iterate(tent, x, k)
    dx = 1 / 4096
    pert = _iterate(tent, np.clip(x + dx, 0, 1), k)
    werr = _iterate(lambda z: np.maximum(0.0, (1 - 0.005) - 2 * np.abs(z - 0.5)), x, k)
    # A restricted shallow family: fixed hinge locations and trainable linear readout.
    knots = np.linspace(0, 1, 11)[1:-1]

    def features(z):
        return np.column_stack((np.ones(len(z)), z, np.maximum(z[:, None] - knots, 0)))

    train = rng.uniform(0, 1, 256)
    coeff = np.linalg.lstsq(features(train), _iterate(tent, train, k), rcond=None)[0]
    fitted = features(x) @ coeff
    W = rng.normal(size=(4, 4))
    b = rng.normal(size=4)
    h = x[:, None] * rng.normal(size=4) + b
    for _ in range(k):
        h = np.maximum(h @ W.T / 2 + b, 0)
    random_y = h @ rng.normal(size=4)
    # Count sampled slope changes, not exact regions when a kink lies inside a cell.
    slopes = np.diff(random_y)
    near = np.flatnonzero(np.abs(np.diff(slopes)) > 1e-7)
    groups = int(near.size > 0) + int(np.sum(np.diff(near) > 1))
    turns = int(np.sum(np.diff(np.sign(np.diff(y))) != 0))
    budget = dict(
        hinge_readout_coefficients=len(coeff), train_points=len(train), test_grid=len(x)
    )
    draw(
        out,
        "input x",
        "function value",
        [
            ("target", x[::8], y[::8]),
            ("shallow fit", x[::8], fitted[::8]),
            ("perturbed parameter", x[::8], werr[::8]),
        ],
    )
    return (
        dict(
            target_turns=turns,
            random_kink_clusters=groups,
            input_shift=dx,
            input_sup=np.max(abs(pert - y)),
            weight_sup=np.max(abs(werr - y)),
            fit_grid_rmse=rms(fitted - y),
            fit_train_rmse=rms(features(train) @ coeff - _iterate(tent, train, k)),
            budget=budget,
        ),
        [
            close("网格命中显式转折数", turns - (2**k - 1)),
            check(
                "输入扰动受复合Lipschitz界约束",
                np.max(abs(pert - y)) <= 2**k * dx + 1e-8,
                float(np.max(abs(pert - y))),
                f"≤ {2**k * dx:g}",
            ),
            close(
                "最小二乘正规方程",
                np.max(
                    abs(
                        features(train).T
                        @ (features(train) @ coeff - _iterate(tent, train, k))
                    )
                ),
                1e-7,
            ),
        ],
        "显式一维帐篷函数、单个共享权重随机ReLU例与固定结点浅层最小二乘。不能证明深度分离或优化下界。",
    )


def _nine(rng, p, out):
    V, d = p["vocab"], 6
    U = rng.normal(size=(V, d)) / np.sqrt(d)
    # A common logit direction which disappears under centering; creates a raw projection counterexample.
    u = np.eye(V)[:, 0] - np.ones(V) / V
    u /= np.linalg.norm(u)
    wrong = u + 8 * np.ones(V) / np.sqrt(V)
    h = rng.normal(size=d)
    translation = rng.normal(size=d)
    Ug = U + translation

    def center(U):
        return U - U.mean(0, keepdims=True)

    def basis(U):
        a, s, _ = np.linalg.svd(U, full_matrices=False)
        return a[:, s > 1e-10]

    def energy(B, g):
        return np.sum((B.T @ g) ** 2, axis=0) / np.sum(g * g, axis=0)

    B = basis(center(U))
    logits = U @ h
    ce = softmax(logits) - np.eye(V)[0]
    grads = rng.normal(size=(V, 1500))
    grads -= grads.mean(0)
    fractions = energy(B, grads)
    norm_fraction = np.sqrt(fractions)
    empirical = np.mean(fractions)
    expected = B.shape[1] / (V - 1)
    shifted = softmax(Ug @ h)
    norms = [float(energy(basis(c[:, None]), u)) for c in (u, wrong)]
    ge = [float(energy(basis(center(c[:, None])), u)) for c in (u, wrong)]

    # Nonzero singular values and head scaling change transmitted magnitude even with a fixed range.
    def functional(H):
        return softmax(H @ (h - 0.01 * H.T @ (softmax(H @ h) - np.eye(V)[0])))

    contexts = rng.normal(size=(18, d))
    lp = contexts @ U.T
    lp -= np.logaddexp.reduce(lp, axis=1, keepdims=True)
    raw_rank = np.linalg.matrix_rank(lp)
    centered_rank = np.linalg.matrix_rank(lp - lp.mean(1, keepdims=True))
    draw(
        out,
        "gauge shift (common component)",
        "projection energy retained",
        [("raw head", [0, 8], norms), ("centered head", [0, 8], ge)],
    )
    return (
        dict(
            raw_counterexample=norms,
            centered_counterexample=ge,
            isotropic_energy=empirical,
            isotropic_se=fractions.std(ddof=1) / np.sqrt(len(fractions)),
            isotropic_prediction=expected,
            mean_norm_fraction=norm_fraction.mean(),
            mean_angle_degrees=np.rad2deg(
                np.arccos(np.clip(norm_fraction, 0, 1))
            ).mean(),
            ce_energy_fraction=energy(B, ce),
            ce_hidden_norm=np.linalg.norm(U.T @ ce),
            head_singular_values=np.linalg.svd(center(U), compute_uv=False),
            logprob_rank=raw_rank,
            centered_rank=centered_rank,
            gauge_probability_diff=np.max(abs(shifted - softmax(logits))),
            gauge_update_diff=np.max(abs(functional(U) - functional(Ug))),
        ),
        [
            close("规范平移保持概率", np.max(abs(shifted - softmax(logits)))),
            close("规范平移保持CE隐藏梯度", np.max(abs(U.T @ ce - Ug.T @ ce))),
            close("居中后投影保持", ge[0] - ge[1]),
            close("原始反例可解析", norms[1] - 1 / 65.0),
            check(
                "去掉规范方向后的秩界",
                centered_rank <= d and raw_rank <= d + 1,
                [int(raw_rank), int(centered_rank)],
                "分别 ≤ d+1 与 d",
            ),
        ],
        "随机线性词表头、各向同性零和向量与单个合成CE梯度；没有真实词表训练。",
    )


def _ten(rng, p, out):
    cf = p["capacity_factor"]
    d, E, B, L = 6, 4, 96, 3
    W = np.eye(d) + 0.1 * rng.normal(size=(d, d))
    x = rng.normal(size=d)
    y = rng.normal(size=d)

    def forward(weights):
        h = x
        for w in weights:
            h = w @ h
        return h

    def grads(weights):
        states = [x]
        for w in weights:
            states.append(w @ states[-1])
        g = states[-1] - y
        result = []
        for w, h in zip(reversed(weights), reversed(states[:-1])):
            result.append(np.outer(g, h))
            g = w.T @ g
        return result[::-1]

    lr = 0.0005
    for _ in range(4):
        W = W - lr * np.sum(grads([W] * L), axis=0)
    clone = [W.copy() for _ in range(L)]
    f0 = forward(clone)
    G = grads(clone)
    tied = [W - lr * np.sum(G, axis=0)] * L
    untied = [w - lr * g for w, g in zip(clone, G)]
    h = rng.normal(size=(B, d))
    router = rng.normal(size=(d, E))
    logits = h @ router + np.array([3, 0, 0, 0])
    pr = softmax(logits, axis=1)
    ids = np.argmax(pr, axis=1)
    capacity = int(np.ceil(cf * B / E))
    chosen = np.bincount(ids, minlength=E)
    executed = np.zeros(E, dtype=int)
    dropped = 0
    for i in ids:
        if executed[i] < capacity:
            executed[i] += 1
        else:
            dropped += 1
    changed = np.argmax(
        (h + 0.8 * rng.normal(size=h.shape)) @ router + [3, 0, 0, 0], axis=1
    )
    reroll = rng.integers(E, size=(2, B))
    f = chosen / B

    def aux(scores):
        return E * np.dot(f, softmax(scores, axis=1).mean(0))

    grad = E / B * pr * (f - (pr @ f)[:, None])
    direction = rng.normal(size=logits.shape)
    fd = (aux(logits + 1e-5 * direction) - aux(logits - 1e-5 * direction)) / 2e-5
    base = (4 + 8) * d * d
    T = 16
    budget = dict(
        dense_unique=L * base,
        tied_unique=base,
        block_calls=L,
        tied_and_dense_forward_flops=L * (2 * T * base + 4 * T * T * d),
        moe_unique=(4 + 8 * E) * d * d + d * E,
        moe_active_top1=(4 + 8) * d * d + d * E,
        router_params=d * E,
        measured_wall_time="未测设备吞吐",
    )
    draw(
        out,
        "expert id",
        "token count",
        [("selected", range(E), chosen), ("executed", range(E), executed)],
    )
    return (
        dict(
            selected=chosen,
            executed=executed,
            dropped=dropped,
            capacity=capacity,
            local_global_aux_example=[1.8, 1.0],
            aux=aux(logits),
            frozen_repr_change=np.mean(changed != ids),
            reroll_change=np.mean(reroll[0] != reroll[1]),
            budget=budget,
            tied_function_step=np.linalg.norm(forward(tied) - f0),
            untied_function_step=np.linalg.norm(forward(untied) - f0),
            slot_grad_norms=[np.linalg.norm(g) for g in G],
        ),
        [
            close("解绑瞬间函数连续", np.max(abs(f0 - forward([W] * L)))),
            close("容量前计数", chosen.sum() - B),
            close("执行加丢弃守恒", executed.sum() + dropped - B),
            close(
                "逐token与封顶计数一致",
                np.max(abs(executed - np.minimum(chosen, capacity))),
            ),
            close("固定派发的辅助项梯度", fd - np.sum(direction * grad), 1e-8),
        ],
        "小线性共享块SGD及单机top-1派发仿真；Transformer成本由公式估算，未计通信。",
    )


def _eleven(rng, p, out):
    n = p["train_length"]
    # Each list maps old state to new state; two non-commuting permutations on five states.
    trans = np.array([[1, 2, 3, 4, 0], [1, 0, 2, 3, 4]])

    def tree(word):
        level = [trans[i] for i in word]
        depth = 0
        while len(level) > 1:
            level = [
                level[i + 1][level[i]] if i + 1 < len(level) else level[i]
                for i in range(0, len(level), 2)
            ]
            depth += 1
        return level[0], depth

    trace = []
    word = rng.integers(2, size=3 * n + 1)
    state = 0
    for symbol in word:
        state = trans[symbol, state]
        trace.append(state)
    all_states = np.arange(5)
    for symbol in word:
        all_states = trans[symbol, all_states]
    collapsed, depth = tree(word)
    # Train on every bit count in [0,n] with randomized position; minimum-norm linear fit in a one-hot count basis.
    words = np.array([rng.permutation(np.arange(n) < c) for c in range(n + 1)])
    counts = words.sum(1)
    design = (counts[:, None] == np.arange(n + 1)).astype(float)
    targets = np.logical_xor.reduce(words, axis=1)
    weights = np.linalg.lstsq(design, targets.astype(float), rcond=None)[0]
    lengths = [n, 2 * n, 4 * n]
    reports = []
    total_threshold_errors = 0
    for T in lengths:
        test = rng.integers(2, size=(500, T))
        counts = test.sum(1)
        pred = (counts[:, None] == np.arange(n + 1)) @ weights > 0.5
        gold = np.logical_xor.reduce(test, axis=1)
        # A length-indexed threshold circuit: parity is alternating sum of count>=j.
        thresholds = np.arange(1, T + 1)
        circuit = (counts[:, None] >= thresholds) @ ((-1) ** (thresholds - 1))
        threshold_errors = int(np.sum(circuit != gold))
        total_threshold_errors += threshold_errors
        hard_count = n + 1 if (n + 1) % 2 else n + 2
        reports.append(
            dict(
                length=T,
                average_accuracy=np.mean(pred == gold),
                out_of_range=np.mean(counts > n),
                threshold_width=T,
                threshold_errors=threshold_errors,
                witness_count=hard_count if hard_count <= T else "训练范围内",
                witness_error=bool(
                    hard_count <= T
                    and (np.dot((np.arange(n + 1) == hard_count), weights) > 0.5)
                    != bool(hard_count % 2)
                ),
            )
        )
    # Change a single emitted intermediate state; propagate with the same suffix.
    pivot = len(word) // 2
    bad = (trace[pivot] + 1) % 5
    for symbol in word[pivot + 1 :]:
        bad = trans[symbol, bad]
    draw(
        out,
        "test length",
        "fraction",
        [
            (
                "learned count-table accuracy",
                lengths,
                [r["average_accuracy"] for r in reports],
            ),
            ("counts outside training", lengths, [r["out_of_range"] for r in reports]),
        ],
    )
    return (
        dict(
            reports=reports,
            tree_depth=depth,
            length=len(word),
            tree_compositions=len(word) - 1,
            trace=list(map(int, trace)),
            trace_corrupt_final=int(bad),
            trace_correct_final=int(state),
            order_witness=[int(tree([0, 1])[0][0]), int(tree([1, 0])[0][0])],
        ),
        [
            close("树归约与全部初态的顺序执行", np.max(abs(collapsed - all_states))),
            close("平衡归约深度", depth - math.ceil(math.log2(len(word)))),
            close("阈值计数对照XOR", total_threshold_errors),
            check(
                "顺序对调反例",
                tree([0, 1])[0][0] != tree([1, 0])[0][0],
                [int(tree([0, 1])[0][0]), int(tree([1, 0])[0][0])],
                "两末态不同",
            ),
            check(
                "中间状态注错留下可观测后果",
                bad != state,
                [int(bad), int(state)],
                "置换后缀保持两条轨迹不同",
            ),
        ],
        "有限长度的五状态机、计数特征最小二乘和精确阈值构造；不测Transformer或CoT训练。",
    )


def _twelve(rng, p, out):
    scale = p["clock_scale"]
    N = 1200
    dt = rng.choice([0.25, 1.0, 8.0], size=N, p=[0.45, 0.4, 0.15])
    event = rng.normal(size=N)
    horizons = [1, 6]
    taus = np.array([1.5, 9.0])

    def track(values, gaps, decay):
        state = np.zeros(len(decay))
        rows = []
        for v, g in zip(values, gaps):
            state = np.exp(-g / decay) * state + v
            rows.append(state.copy())
        return np.array(rows)

    truth = track(event, dt, taus)
    # A forecast target is a future observation. Observations share a latent linear signal plus fresh noise.
    observed = truth @ np.array([0.65, -0.4]) + rng.normal(scale=0.08, size=N)
    stop = N - max(horizons)
    train = np.arange(50, 700 - max(horizons))
    test = np.arange(800, stop)
    targets = np.column_stack([observed[np.arange(stop) + h] for h in horizons])
    scores = {}
    for name, features in (
        ("zero", np.zeros((N, 2))),
        ("event", track(event, np.ones(N), taus)),
        ("wall", track(event, dt * scale, taus)),
        ("single", np.repeat(track(event, dt * scale, taus[:1]), 2, axis=1)),
    ):
        W = np.linalg.lstsq(features[train], targets[train], rcond=None)[0]
        pred = features[test] @ W
        diff = (pred - targets[test]) ** 2
        scores[name] = dict(
            all=diff.mean(0),
            short_gap=diff[dt[test] <= 1].mean(0),
            long_gap=diff[dt[test] > 1].mean(0),
            weight=W,
            state_rank=int(np.linalg.matrix_rank(features[train])),
            state_correlation=(
                np.corrcoef(features[train].T)[0, 1] if name != "zero" else "零状态"
            ),
        )
    changed = event.copy()
    changed[801:] += 3
    future_test = track(changed, dt, taus)
    # independent explicit sum of past innovations at one fixed timestamp
    j = 800
    time = np.cumsum(dt)
    direct = np.exp(-(time[j] - time[: j + 1, None]) / taus).T @ event[: j + 1]
    chunks = [track(event[: j + 1], dt[: j + 1], taus)[-1], truth[j]]
    draw(
        out,
        "forecast horizon (events)",
        "test mean squared error",
        [(k, horizons, s["all"]) for k, s in scores.items()],
    )
    return (
        dict(
            test_by_horizon=scores,
            train_inputs=[int(train[0]), int(train[-1])],
            last_train_label=int(train[-1] + max(horizons)),
            first_test_input=int(test[0]),
            test_count=len(test),
            long_gap_count=int(np.sum(dt[test] > 1)),
            horizons=horizons,
            time_unit="synthetic interval",
            state_dims=2,
            unit_mismatch_retention=[np.exp(-10 / 1000), np.exp(-10000 / 1000)],
        ),
        [
            close("递推与历史加权求和相符", np.max(abs(direct - truth[j]))),
            close(
                "改动不可见后缀不改变前缀", np.max(abs(future_test[:801] - truth[:801]))
            ),
            close("前缀单独执行与整段一致", np.max(abs(chunks[0] - chunks[1]))),
            close(
                "空白时段可分割",
                np.max(abs(np.exp(-2 / taus) * np.exp(-3 / taus) - np.exp(-5 / taus))),
            ),
            check(
                "训练标签在测试预测之前",
                train[-1] + max(horizons) < test[0],
                [int(train[-1] + max(horizons)), int(test[0])],
                "严格递增",
            ),
        ],
        "单条公开定义的合成事件序列、两个固定状态与线性读出；长短分组按当前间隔，非真实业务预测。",
    )


_FUNCTIONS = (
    _one,
    _two,
    _three,
    _four,
    _five,
    _six,
    _seven,
    _eight,
    _nine,
    _ten,
    _eleven,
    _twelve,
)
_BOUNDS = (
    (0.1, 10),
    (16, 256),
    (0.7, 1.5),
    (0.01, 1.0),
    (0.01, 0.8),
    (6, 96),
    (0.05, 1.0),
    (2, 9),
    (12, 256),
    (0.25, 4.0),
    (3, 32),
    (0.01, 100.0),
)


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def run(chapter: int, seed: int, out_dir: Path, overrides: dict | None = None) -> dict:
    if chapter not in REGISTRY:
        raise ValueError("第三卷章号应为1—12")
    spec = REGISTRY[chapter]
    p = dict(spec["parameters"])
    overrides = {} if overrides is None else overrides
    if set(overrides) - set(p):
        raise ValueError(f"未知参数 {sorted(set(overrides) - set(p))}")
    key = next(iter(p))
    val = overrides.get(key, p[key])
    kind = type(p[key])
    low, high = _BOUNDS[chapter - 1]
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not np.isfinite(val)
        or not low <= val <= high
        or (kind is int and val != int(val))
    ):
        raise ValueError(f"{key} 必须在 [{low},{high}] 内，类型为 {kind.__name__}")
    p[key] = kind(val)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m, c, scope = _FUNCTIONS[chapter - 1](np.random.default_rng(seed), p, out)
    return _plain(
        dict(
            lab_id=f"V3-{chapter:02d}",
            title=spec["title"],
            seed=seed,
            parameters=p,
            metrics=m,
            checks=c,
            artifacts=["diagnostic.png"],
            scope=scope,
        )
    )
