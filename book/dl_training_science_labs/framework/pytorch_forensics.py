"""X01. Run on CPU, using real autograd and optimizer state. No external data."""

from copy import deepcopy
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


class LabSpec(TypedDict):
    title: str
    parameters: dict[str, int]
    description: str
    minutes: int


REGISTRY: dict[int, LabSpec] = {
    1: {
        "title": "在真实PyTorch训练中定位延迟失稳和状态丢失",
        "parameters": {"rare_every": 2},
        "description": "回放同一事件流、优化器和检查点，追踪第一次可观测的轨迹分歧。",
        "minutes": 90,
    }
}


def check(name, passed, observed, expected):
    return {
        "name": name,
        "passed": bool(passed),
        "observed": observed,
        "expected": expected,
    }


def flatten(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def cumulative_risk_training(rare_every, repair):
    """Run SGD on the observed event prefix, retaining all valid tail observations."""
    dtype = torch.float64
    model = nn.Linear(2, 1, bias=False, dtype=dtype)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.0, 0.0]], dtype=dtype))
    base_lr = 0.15
    optimizer = torch.optim.SGD(model.parameters(), lr=base_lr)
    x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=dtype).repeat(16, 1)
    truth = torch.tensor([[0.4], [0.7]], dtype=dtype)
    trace = []
    crossing_hessian = None
    max_error = 0.0
    for step in range(1, 65):
        if step >= 13 and (step - 13) % rare_every == 0:
            sign = 1 if (len(x) - 32) % 2 == 0 else -1
            x = torch.cat((x, torch.tensor([[0.0, sign * 10.0]], dtype=dtype)))
        count = len(x) - 32
        lambdas = [32 / len(x), 100 * count / len(x)]
        largest = max(lambdas)
        if base_lr * largest > 2 and crossing_hessian is None:

            def loss_at(w):
                return 0.5 * ((x @ w - x @ truth[:, 0]) ** 2).mean()

            measured = torch.autograd.functional.hessian(
                loss_at, model.weight.detach()[0]
            )
            crossing_hessian = torch.linalg.eigvalsh(measured).max().item()
        eta = min(base_lr, 1.5 / largest) if repair else base_lr
        optimizer.param_groups[0]["lr"] = eta
        optimizer.zero_grad(set_to_none=True)
        residual = model(x) - x @ truth
        loss = 0.5 * residual.square().mean()
        loss.backward()
        before = model.weight[0, 1].item() - truth[1].item()
        gradient = model.weight.grad
        assert gradient is not None
        grad_norm = gradient.norm().item()
        optimizer.step()
        after = model.weight[0, 1].item() - truth[1].item()
        expected = (1 - eta * lambdas[1]) * before
        max_error = max(max_error, abs(after - expected) / max(1.0, abs(expected)))
        trace.append(
            {
                "step": step,
                "rare_count": count,
                "lambda_max": largest,
                "learning_rate": eta,
                "eta_lambda": eta * largest,
                "gradient_norm": grad_norm,
                "rare_coordinate_error": after,
                "pre_update_half_mse": loss.item(),
            }
        )
    return trace, crossing_hessian, max_error


class CheckpointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3, 8),
            nn.BatchNorm1d(8),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(8, 1),
        ).double()

    def forward(self, x):
        return self.network(x).squeeze(-1)


def training_objects():
    model = CheckpointNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.75)
    return model, optimizer, scheduler


def advance(model, optimizer, scheduler, stream, x, y, count):
    model.train()
    losses, params, batches, rates = [], [], [], []
    for _ in range(count):
        ids = torch.randint(len(x), (12,), generator=stream)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x[ids]) - y[ids]).square().mean()
        loss.backward()
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        params.append(flatten(model).clone())
        batches.append(ids.tolist())
    return losses, torch.stack(params), batches, rates


def checkpoint_replay(seed):
    # Make the standalone exercise reproduce the same initialization as the full notebook.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 59)
        return _checkpoint_replay(seed)


def _checkpoint_replay(seed):
    data = torch.Generator().manual_seed(seed + 29)
    x = torch.randn(72, 3, generator=data, dtype=torch.float64)
    y = x[:, 0].sin() + 0.4 * x[:, 1] * x[:, 2]
    batch_stream = torch.Generator().manual_seed(seed + 43)
    model, optimizer, scheduler = training_objects()
    advance(model, optimizer, scheduler, batch_stream, x, y, 9)
    snap = {
        "model": deepcopy(model.state_dict()),
        "optimizer": deepcopy(optimizer.state_dict()),
        "scheduler": deepcopy(scheduler.state_dict()),
        "dropout_rng": torch.get_rng_state().clone(),
        "batch_rng": batch_stream.get_state().clone(),
    }
    ref_loss, reference, ref_ids, ref_lr = advance(
        model, optimizer, scheduler, batch_stream, x, y, 8
    )
    ref_buffers = {
        name: value.detach().clone() for name, value in model.named_buffers()
    }
    result = {"reference_loss": ref_loss, "reference_lr": ref_lr}
    for name in ("complete", "missing_moments", "missing_dropout_rng"):
        new_model, opt, schedule = training_objects()
        new_model.load_state_dict(snap["model"])
        if name == "missing_moments":
            # Match current LR and scheduler clock, leaving only per-parameter optimizer state fresh.
            opt.param_groups[0]["lr"] = snap["optimizer"]["param_groups"][0]["lr"]
        else:
            opt.load_state_dict(deepcopy(snap["optimizer"]))
        schedule.load_state_dict(deepcopy(snap["scheduler"]))
        stream = torch.Generator()
        stream.set_state(snap["batch_rng"])
        torch.set_rng_state(snap["dropout_rng"])
        if name == "missing_dropout_rng":
            # Advance exactly one CPU draw to create a reproducible wrong dropout state.
            torch.rand(1)
        loss, path, ids, lr = advance(new_model, opt, schedule, stream, x, y, 8)
        buffer_error = max(
            float((buf - ref_buffers[n]).abs().max())
            for n, buf in new_model.named_buffers()
        )
        result[name] = {
            "max_weight_difference_by_step": (path - reference)
            .abs()
            .amax(dim=1)
            .tolist(),
            "max_loss_difference": float(np.max(np.abs(np.array(loss) - ref_loss))),
            "first_forward_loss_difference": abs(loss[0] - ref_loss[0]),
            "max_final_buffer_difference": buffer_error,
            "same_batches": ids == ref_ids,
            "same_learning_rates": lr == ref_lr,
        }
    return result


class TwoBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.rare = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))

    def forward(self, x, use_rare):
        score = self.main * x
        if use_rare:
            score = score + self.rare * x.square()
        return score


def branch_and_identity_forensics():
    x = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    y = -0.2 * x
    start = TwoBranches()
    warm_optimizer = torch.optim.AdamW(start.parameters(), lr=0.04, weight_decay=0.1)
    warm_optimizer.zero_grad(set_to_none=True)
    (start(x, True) - y).square().mean().backward()
    warm_optimizer.step()
    branch = {}
    for name in ("none", "zero"):
        model = TwoBranches()
        model.load_state_dict(start.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.04, weight_decay=0.1)
        optimizer.load_state_dict(deepcopy(warm_optimizer.state_dict()))
        before = model.rare.item()
        prior_step = int(optimizer.state[model.rare]["step"])
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x, False) - y).square().mean()
        loss.backward()
        # Explicitly materialize a zero gradient for this otherwise unused, warmed parameter.
        if name == "zero":
            model.rare.grad = torch.zeros_like(model.rare)
        optimizer.step()
        branch[name] = {
            "weight_change": model.rare.item() - before,
            "step_change": int(optimizer.state[model.rare]["step"]) - prior_step,
        }

    model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    registered = model.weight
    model.weight = nn.Parameter(registered.detach().clone())
    before = model.weight.item()
    optimizer.zero_grad(set_to_none=True)
    model(x[:, None]).square().mean().backward()
    gradient = model.weight.grad
    assert gradient is not None
    orphan_gradient = gradient.item()
    optimizer.step()
    after = model.weight.item()
    # Restore the original registered object. To assign a new value later use copy_ in place.
    with torch.no_grad():
        registered.copy_(model.weight)
    model.weight = registered
    optimizer.zero_grad(set_to_none=True)
    model(x[:, None]).square().mean().backward()
    optimizer.step()
    return {
        "branch": branch,
        "orphan_gradient": orphan_gradient,
        "orphan_weight_change": after - before,
        "repaired_weight_change": model.weight.item() - after,
        "optimizer_owns_repaired_parameter": optimizer.param_groups[0]["params"][0]
        is model.weight,
    }


def bf16_probe():
    # Ordinary CPU tensor arithmetic. The probe isolates storage/update rounding, not mixed-precision throughput.
    master = torch.tensor(1.0, dtype=torch.float32)
    stored = master.to(torch.bfloat16)
    for _ in range(128):
        stored.add_(0.001)
        master.add_(0.001)
    return {
        "bf16_repeated": stored.item(),
        "fp32_master": master.item(),
        "master_cast_once": master.to(torch.bfloat16).item(),
        "analytical": 1.128,
    }


def run(chapter=1, seed=0, out_dir=Path("results/X01"), overrides=None):
    if chapter != 1:
        raise ValueError("X01 has one entry (chapter=1)")
    p = REGISTRY[1]["parameters"].copy()
    if set(overrides or {}) - set(p):
        raise ValueError("unknown X01 parameter")
    p.update(overrides or {})
    every = p["rare_every"]
    if type(every) is not int or not 1 <= every <= 4:
        raise ValueError("rare_every must be an integer from 1 to 4")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            raw, measured, raw_error = cumulative_risk_training(every, False)
            stable, _, stable_error = cumulative_risk_training(every, True)
            replay = checkpoint_replay(seed)
            branch = branch_and_identity_forensics()
            precision = bf16_probe()
    finally:
        torch.set_num_threads(old_threads)
    first = next(row for row in raw if row["eta_lambda"] > 2)
    complete = replay["complete"]
    moments = replay["missing_moments"]
    dropout = replay["missing_dropout_rng"]
    no_grad, zero_grad = branch["branch"]["none"], branch["branch"]["zero"]
    checks = [
        check(
            "自动微分Hessian与失稳门槛处解析曲率",
            abs(measured - first["lambda_max"]) < 1e-10,
            measured,
            first["lambda_max"],
        ),
        check(
            "罕见坐标逐步乘子通过独立解析核验",
            max(raw_error, stable_error) < 1e-10,
            max(raw_error, stable_error),
            "< 1e-10 scaled discrepancy",
        ),
        check(
            "保留相同尾部的自适应步长控制稳定因子",
            max(row["eta_lambda"] for row in stable) <= 1.5 + 1e-12
            and raw[-1]["rare_count"] == stable[-1]["rare_count"],
            max(row["eta_lambda"] for row in stable),
            "<= 1.5",
        ),
        check(
            "共同数据及学习率下恢复完整训练轨迹",
            complete["same_batches"]
            and complete["same_learning_rates"]
            and max(complete["max_weight_difference_by_step"]) < 1e-12
            and complete["max_final_buffer_difference"] < 1e-12
            and complete["max_loss_difference"] < 1e-12,
            complete,
            "三种误差均低于1e-12",
        ),
        check(
            "只丢优化器历史就发生分歧",
            moments["same_batches"]
            and moments["same_learning_rates"]
            and moments["first_forward_loss_difference"] < 1e-12
            and moments["max_weight_difference_by_step"][0] > 1e-8,
            moments["max_weight_difference_by_step"][0],
            "> 1e-8",
        ),
        check(
            "只错开dropout随机流也发生分歧",
            dropout["same_batches"]
            and dropout["same_learning_rates"]
            and max(dropout["max_weight_difference_by_step"]) > 1e-8,
            max(dropout["max_weight_difference_by_step"]),
            "> 1e-8",
        ),
        check(
            "None跳过参数而零梯度提交一次AdamW步",
            no_grad["weight_change"] == 0
            and no_grad["step_change"] == 0
            and abs(zero_grad["weight_change"]) > 1e-8
            and zero_grad["step_change"] == 1,
            branch["branch"],
            "零梯度组步数加1且权重改变",
        ),
        check(
            "优化器登记的参数身份需保持一致",
            abs(branch["orphan_gradient"]) > 1e-8
            and branch["orphan_weight_change"] == 0
            and abs(branch["repaired_weight_change"]) > 1e-8
            and branch["optimizer_owns_repaired_parameter"],
            [
                branch["orphan_gradient"],
                branch["orphan_weight_change"],
                branch["repaired_weight_change"],
            ],
            "替换对象有梯度却不变，重新连接后参数改变",
        ),
        check(
            "CPU BF16储存舍入可被FP32主参数分离",
            precision["bf16_repeated"] == 1.0
            and abs(precision["fp32_master"] - 1.128) < 1e-5
            and precision["master_cast_once"] > 1.0,
            precision,
            "逐步BF16为1，FP32累计接近1.128，再投影大于1",
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for rows, name in [(raw, "fixed LR"), (stable, "capped LR")]:
        t = [r["step"] for r in rows]
        axes[0, 0].plot(t, [r["eta_lambda"] for r in rows], label=name)
        axes[0, 1].semilogy(
            t, [max(abs(r["rare_coordinate_error"]), 1e-16) for r in rows], label=name
        )
    axes[0, 0].axhline(2, color="black", ls=":", label="quadratic boundary")
    axes[0, 0].set(xlabel="update", ylabel="learning rate x largest eigenvalue")
    axes[0, 1].set(
        xlabel="update", ylabel="absolute rare-coordinate error (floor 1e-16)"
    )
    for name in ("complete", "missing_moments", "missing_dropout_rng"):
        axes[1, 0].plot(
            range(1, 9),
            replay[name]["max_weight_difference_by_step"],
            marker="o",
            label=name,
        )
    axes[1, 0].set(xlabel="updates since resume", ylabel="max parameter difference")
    changes = [
        no_grad["weight_change"],
        zero_grad["weight_change"],
        branch["orphan_weight_change"],
        branch["repaired_weight_change"],
    ]
    axes[1, 1].bar(["None", "zero", "new object", "repaired"], changes)
    axes[1, 1].set(ylabel="one-step parameter change")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(fontsize=8)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "forensics.png", dpi=140)
    plt.close(fig)
    return {
        "lab_id": "X01",
        "title": REGISTRY[1]["title"],
        "seed": seed,
        "parameters": p,
        "metrics": {
            "torch_version": str(torch.__version__),
            "device": "cpu",
            "fixed_training": raw,
            "repaired_training": stable,
            "first_unstable_update": first["step"],
            "replay": replay,
            "branch_identity": branch,
            "precision": precision,
        },
        "checks": checks,
        "artifacts": ["forensics.png"],
        "scope": "真实PyTorch CPU/autograd/SGD/AdamW训练，线性稳定界仅用于这项二次目标；BF16为CPU张量舍入。未实测GPU、混合精度加速、DDP或实盘。",
    }
