"""Measure activation, weight, and gradient magnitude as root mean square."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import torch


@dataclass
class _ActivationSampling:
    enabled: bool = False


def is_sampling_activations(module: torch.nn.Module) -> bool:
    sampling = getattr(module, "_rms_activation_sampling", None)
    return sampling is not None and sampling.enabled


@contextmanager
def pause_activation_sampling(module: torch.nn.Module):
    """Exclude CUDA graph warmup forwards from the current step's sample."""
    sampling = getattr(module, "_rms_activation_sampling", None)
    enabled = sampling is not None and sampling.enabled
    if sampling is not None:
        sampling.enabled = False
    try:
        yield
    finally:
        if sampling is not None:
            sampling.enabled = enabled


class ModuleRMS:
    """Sample forward outputs and measure parameters and gradients before clipping.

    Global activation RMS pools leaf outputs by element count. Parameter-free
    leaves such as rotary embeddings are excluded. Global weight and gradient
    RMS count each parameter once, including tied weights.
    """

    def __init__(self, model: torch.nn.Module, every: int):
        self.model = model
        self.every = every
        self.handles: list[
            tuple[torch.nn.Module, torch.utils.hooks.RemovableHandle]
        ] = []
        self.samples: dict[str, list[tuple[torch.Tensor, int]]] = {}
        self.sampling = _ActivationSampling()

    def __enter__(self):
        for name, module in self.model.named_modules():
            is_leaf = not any(module.children())
            if is_leaf and next(module.parameters(recurse=False), None) is None:
                continue  # e.g. rotary embeddings

            def sample_output(
                module, inputs, output, name=name or "root", is_leaf=is_leaf
            ):
                if self.sampling.enabled and module.training:
                    outputs = output if isinstance(output, (tuple, list)) else (output,)
                    samples = self._record(f"rms/{name}/activation", outputs)
                    if is_leaf:
                        self.samples.setdefault("rms/global/activation", []).extend(
                            samples
                        )

            handle = module.register_forward_hook(sample_output)
            module._rms_activation_sampling = self.sampling
            self.handles.append((module, handle))
        return self

    def begin_step(self, step: int) -> None:
        self.sampling.enabled = step % self.every == 0

    def _record(self, key, tensors):
        samples = [
            (tensor.detach().float().square().sum(), tensor.numel())
            for tensor in tensors
            if isinstance(tensor, torch.Tensor) and tensor.numel()
        ]
        if samples:
            self.samples.setdefault(key, []).extend(samples)
        return samples

    def measure(self) -> dict[str, float]:
        if not self.sampling.enabled:
            return {}
        self.sampling.enabled = False

        for name, module in self.model.named_modules():
            params = list(module.parameters(recurse=False))
            prefix = f"rms/{name or 'root'}"
            self._record(f"{prefix}/parameter", params)
            self._record(f"{prefix}/gradient", [p.grad for p in params])

        params = list(self.model.parameters())
        self._record("rms/global/parameter", params)
        self._record("rms/global/gradient", [p.grad for p in params])
        stats = {
            f"logging/{key}": (
                cast(torch.Tensor, sum(s for s, n in samples))
                / sum(n for s, n in samples)
            )
            .sqrt()
            .item()
            for key, samples in self.samples.items()
        }
        self.samples.clear()
        return stats

    def __exit__(self, *exc):
        for module, handle in self.handles:
            handle.remove()
            del module._rms_activation_sampling
        self.handles.clear()
        self.samples.clear()
        self.sampling.enabled = False
