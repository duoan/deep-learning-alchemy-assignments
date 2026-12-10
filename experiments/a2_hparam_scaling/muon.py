"""Single-device Muon for hidden matrices with AdamW for every other parameter.

Adapted from KellerJordan/Muon (commit f98f1cacc0263b04290753e32be8d498c1efc806,
https://github.com/KellerJordan/Muon), as vendored by the A2 starter code.
Copyright (c) 2024 Keller Jordan, MIT license. The update is Nesterov momentum,
five quintic Newton-Schulz steps in BF16, and the rectangular factor
sqrt(max(1, rows / columns)).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, overload

import torch
from torch import Tensor
from torch.optim import Optimizer

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def newton_schulz(update: Tensor, steps: int = 5) -> Tensor:
    """Approximately orthogonalize ``update`` (singular values pushed toward 1)."""
    if update.ndim != 2:
        raise ValueError("Muon orthogonalizes matrices only")
    a, b, c = NS_COEFFICIENTS
    x = update.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return (x.T if transposed else x).to(update.dtype)


def muon_direction(grad: Tensor, momentum: Tensor, beta: float) -> Tensor:
    """Nesterov momentum, orthogonalization and the rectangular-shape factor."""
    momentum.lerp_(grad, 1 - beta)
    direction = newton_schulz(grad.lerp(momentum, beta))
    return direction * max(1.0, direction.shape[0] / direction.shape[1]) ** 0.5


class MuonWithAuxAdam(Optimizer):
    """Muon for groups with ``use_muon=True``; AdamW for the rest.

    Every group carries its own ``lr`` and ``weight_decay`` (decoupled, scaled
    by the LR as in AdamW). AdamW groups also take ``betas`` and ``eps``.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "betas": betas,
            "eps": eps,
            "weight_decay": 0.0,
            "use_muon": False,
        }
        super().__init__(param_groups, defaults)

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
            lr, decay = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if group["use_muon"]:
                    if not state:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_direction(
                        p.grad, state["momentum"], group["momentum"]
                    )
                else:
                    beta1, beta2 = group["betas"]
                    if not state:
                        state["step"] = 0
                        state["mean"] = torch.zeros_like(p)
                        state["variance"] = torch.zeros_like(p)
                    state["step"] += 1
                    state["mean"].lerp_(p.grad, 1 - beta1)
                    state["variance"].lerp_(p.grad.square(), 1 - beta2)
                    mean = state["mean"] / (1 - beta1 ** state["step"])
                    variance = state["variance"] / (1 - beta2 ** state["step"])
                    update = mean / (variance.sqrt() + group["eps"])
                p.mul_(1 - lr * decay)
                p.add_(update, alpha=-lr)
        return loss
