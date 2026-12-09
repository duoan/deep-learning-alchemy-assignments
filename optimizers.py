from collections.abc import Callable, Iterable
from typing import TypedDict, cast, overload

import torch
from torch import nn
from torch.optim import Optimizer

NORM_CLASS_NAME_FRAGMENTS = ("LayerNorm", "RMSNorm", "RmsNorm")
ADAMW_EPSILON = 1e-8
# Learning-rate ratio for the parameters Hyperball leaves to Adam (embeddings,
# norms, biases), taken from the course's AdamH implementation.
HYPERBALL_ADAM_LR_RATIO = 0.000656 / 0.00630
OPTIMIZER_NAMES = ("adamw", "sgd", "hyperball")


class ParameterGroup(TypedDict):
    params: list[nn.Parameter]
    weight_decay: float


def is_norm_module(module: nn.Module) -> bool:
    class_name = module.__class__.__name__
    return any(fragment in class_name for fragment in NORM_CLASS_NAME_FRAGMENTS)


def should_apply_weight_decay(module: nn.Module, parameter_name: str) -> bool:
    if isinstance(module, torch.nn.Embedding):
        return False
    if is_norm_module(module):
        return False
    if parameter_name.endswith("bias"):
        return False
    return True


def build_masked_weight_decay_parameter_groups(
    model: nn.Module, weight_decay: float
) -> list[ParameterGroup]:
    decayed_parameters = []
    non_decayed_parameters = []
    seen_parameter_ids = set()

    for module in model.modules():
        for parameter_name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            parameter_id = id(parameter)
            if parameter_id in seen_parameter_ids:
                continue
            seen_parameter_ids.add(parameter_id)

            if should_apply_weight_decay(module, parameter_name):
                decayed_parameters.append(parameter)
            else:
                non_decayed_parameters.append(parameter)

    parameter_groups: list[ParameterGroup] = []
    if decayed_parameters:
        parameter_groups.append(
            {"params": decayed_parameters, "weight_decay": weight_decay}
        )
    if non_decayed_parameters:
        parameter_groups.append({"params": non_decayed_parameters, "weight_decay": 0.0})

    return parameter_groups


class Hyperball(Optimizer):
    """Adam directions applied on a fixed-radius sphere for every Linear weight.

    Each matrix W takes the step W - lr * ||W|| / ||U|| * U, where U is the
    bias-corrected Adam direction, and is then rescaled back to its original
    Frobenius norm, so weight decay has nothing left to control. All other
    parameters use plain Adam at ``lr * HYPERBALL_ADAM_LR_RATIO``.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float | torch.Tensor,
        betas: tuple[float, float] = (0.9, 0.95),
    ) -> None:
        matrices = {
            id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)
        }
        trainable = [p for p in model.parameters() if p.requires_grad]
        groups = [
            {
                "params": [p for p in trainable if id(p) in matrices],
                "lr": lr,
                "hyperball": True,
            },
            {
                "params": [p for p in trainable if id(p) not in matrices],
                "lr": lr * HYPERBALL_ADAM_LR_RATIO,
                "hyperball": False,
            },
        ]
        super().__init__(groups, {"betas": betas, "eps": ADAMW_EPSILON})

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["mean"] = torch.zeros_like(p)
                    state["variance"] = torch.zeros_like(p)
                state["step"] += 1
                state["mean"].lerp_(p.grad, 1 - beta1)
                state["variance"].mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                mean = state["mean"] / (1 - beta1 ** state["step"])
                scale = (1 - beta2 ** state["step"]) ** 0.5
                direction = mean / (state["variance"].sqrt() / scale + group["eps"])
                if group["hyperball"]:
                    radius = p.norm()
                    step = group["lr"] * radius / direction.norm().clamp_min(1e-10)
                    candidate = p - step * direction
                    p.copy_(candidate * radius / candidate.norm().clamp_min(1e-10))
                else:
                    p.add_(direction, alpha=-group["lr"])
        return loss


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float | torch.Tensor,
    weight_decay: float,
    beta1: float,
    beta2: float,
) -> Optimizer:
    if optimizer_name not in OPTIMIZER_NAMES:
        raise ValueError(
            f"Unsupported optimizer {optimizer_name!r}; expected one of "
            f"{OPTIMIZER_NAMES}."
        )
    if optimizer_name == "hyperball":
        if weight_decay != 0:
            raise ValueError("Hyperball fixes weight norms; use weight decay 0.")
        return Hyperball(model, learning_rate, betas=(beta1, beta2))

    optimizer_parameters = build_masked_weight_decay_parameter_groups(
        model,
        weight_decay,
    )
    # PyTorch accepts plain parameter dictionaries and populates its own defaults.
    parameter_dicts = cast(Iterable[dict[str, object]], optimizer_parameters)
    if optimizer_name == "adamw":
        has_cuda_parameters = any(
            parameter.is_cuda
            for group in optimizer_parameters
            for parameter in group["params"]
        )
        return torch.optim.AdamW(
            parameter_dicts,
            lr=learning_rate,
            weight_decay=0.0,
            betas=(beta1, beta2),
            eps=ADAMW_EPSILON,
            fused=True if has_cuda_parameters else None,
        )

    if optimizer_name == "sgd":
        return torch.optim.SGD(
            parameter_dicts,
            lr=learning_rate,
            momentum=beta1,
            weight_decay=0.0,
        )

    raise ValueError(f"Unsupported optimizer {optimizer_name!r}.")
