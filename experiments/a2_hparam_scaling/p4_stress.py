"""A2 P4.1 and Quiz 2 Q1: the five-step Transformer stress test.

A compact rewrite of the A2 starter's ``stress.py``: a pre-norm gated-SiLU
Transformer trained for five constant-LR Adam updates (no warmup, weight decay
or clipping) on the same five batches, with fixed-probe measurements after
every update. ``policy`` fills in what the starter leaves to students:

- width tests (FP32 throughout): ``kaiming`` (readout variance 1/n, every
  group at the base LR) or ``mup`` (readout variance 1/n0 and multiplier 1/m,
  hidden-matrix LR eta/m), with n0 = 512;
- depth tests (BF16 autocast, FP32 residual additions) at width n = n0 = 64:
  ``mup``, ``depth_mup`` or ``completep`` residual, LR and epsilon factors
  with r = L/2. ``tied=True`` applies one shared block at every depth (Q1).
"""

from __future__ import annotations

import json
import math
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from experiments.a2_hparam_scaling.p4_mup import (
    readout_movement_alignment,
    update_alignment,
)
from model_config import LMConfig
from modeling import LlamaRMSNorm, LlamaRotaryEmbedding, apply_rotary_pos_emb

Policy = Literal["kaiming", "mup", "depth_mup", "completep"]
RESULTS_DIR = "a2p4/stress"
BLOCK_MATRICES = ("q", "k", "v", "o", "gate", "up", "down")


@dataclass(frozen=True)
class StressConfig:
    width: int = 640
    depth: int = 2
    policy: Policy = "kaiming"
    learning_rate: float = 1e-3
    base_width: int = 512
    base_depth: int = 2
    tied: bool = False
    head_dim: int = 64
    vocab: int = 4096
    context: int = 1024
    batch: int = 64
    steps: int = 5
    microbatch: int = 8
    probe_sequences: int = 8
    checkpoint_blocks: int = 16
    seed: int = 42
    # "fp32" for width tests; "mp" (BF16 autocast, FP32 residual) for depth.
    precision: Literal["fp32", "mp"] = "fp32"

    @property
    def name(self) -> str:
        tied = "-tied" if self.tied else ""
        return (
            f"w{self.width}-d{self.depth}-{self.policy}{tied}"
            f"-lr{self.learning_rate:g}-s{self.seed}"
        )


class GatedSiLUBlock(nn.Module):
    residual_multiplier: float

    def __init__(self, c: StressConfig) -> None:
        super().__init__()
        self.head_dim = c.head_dim
        self.residual_multiplier = 1.0
        self.norm1 = LlamaRMSNorm(c.width, 1e-5)
        self.norm2 = LlamaRMSNorm(c.width, 1e-5)
        self.qnorm = LlamaRMSNorm(c.head_dim, 1e-5)
        self.knorm = LlamaRMSNorm(c.head_dim, 1e-5)
        self.q = nn.Linear(c.width, c.width, bias=False)
        self.k = nn.Linear(c.width, c.width, bias=False)
        self.v = nn.Linear(c.width, c.width, bias=False)
        self.o = nn.Linear(c.width, c.width, bias=False)
        inner = int(3.5 * c.width)
        self.gate = nn.Linear(c.width, inner, bias=False)
        self.up = nn.Linear(c.width, inner, bias=False)
        self.down = nn.Linear(inner, c.width, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        h = self.norm1(x)
        shape = (*x.shape[:2], x.shape[-1] // self.head_dim, self.head_dim)
        q, k, v = (p(h).view(shape).transpose(1, 2) for p in (self.q, self.k, self.v))
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        q, k = self.qnorm(q), self.knorm(k)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h.transpose(1, 2).contiguous().reshape(x.shape)
        x = x + self.residual_multiplier * self.o(h).float()
        h = self.norm2(x)
        h = self.down(F.silu(self.gate(h)) * self.up(h))
        return x + self.residual_multiplier * h.float()


class StressTransformer(nn.Module):
    def __init__(self, c: StressConfig) -> None:
        super().__init__()
        self.config = c
        self.output_multiplier = 1.0
        self.embed = nn.Embedding(c.vocab, c.width)
        blocks = [GatedSiLUBlock(c) for _ in range(1 if c.tied else c.depth)]
        self.blocks = nn.ModuleList(blocks * c.depth if c.tied else blocks)
        self.norm = LlamaRMSNorm(c.width, 1e-5)
        self.head = nn.Linear(c.width, c.vocab, bias=False)
        heads = c.width // c.head_dim
        rope = LMConfig(
            "stress", c.vocab, c.context, c.width, int(3.5 * c.width), c.depth,
            heads, heads, head_dim=c.head_dim,
        )  # fmt: skip
        self.rope = LlamaRotaryEmbedding(rope)

    def block_list(self) -> list[GatedSiLUBlock]:
        return [cast(GatedSiLUBlock, block) for block in self.blocks]

    def residual(self, tokens: Tensor) -> Tensor:
        """Final residual stream, the input to the final RMSNorm."""
        x = self.embed(tokens)
        positions = torch.arange(tokens.shape[1], device=x.device)[None, :]
        cos, sin = self.rope(x, positions)
        step = self.config.checkpoint_blocks
        for start in range(0, len(self.blocks), step):
            blocks = self.blocks[start : start + step]

            def segment(h: Tensor, blocks: nn.ModuleList = blocks) -> Tensor:
                for block in blocks:
                    h = block(h, cos, sin)
                return h

            if self.training and torch.is_grad_enabled():
                x = checkpoint(segment, x, use_reentrant=False)
            else:
                x = segment(x)
        return x

    def forward(self, tokens: Tensor) -> Tensor:
        return self.head(self.norm(self.residual(tokens)) * self.output_multiplier)


def depth_factors(policy: Policy, depth: int, base_depth: int) -> tuple[float, ...]:
    """Residual multiplier, block LR factor and block epsilon factor."""
    r = depth / base_depth
    if policy == "depth_mup":
        return r**-0.5, r**-0.5, r**-0.5
    if policy == "completep":
        return 1.0 / r, 1.0, 1.0 / r
    return 1.0, 1.0, 1.0


@torch.no_grad()
def initialize(model: StressTransformer) -> None:
    """Gaussian init: embedding 1, hidden 1/fan-in, readout 1/n or 1/n0, gains 1."""
    c = model.config
    m = c.width / c.base_width
    for name, p in model.named_parameters():
        if p.ndim == 1:
            p.fill_(1.0)
        elif name == "embed.weight":
            p.normal_(0.0, 1.0)
        elif name == "head.weight":
            fan = c.width if c.policy == "kaiming" else c.base_width
            p.normal_(0.0, fan**-0.5)
        else:
            p.normal_(0.0, p.shape[1] ** -0.5)
    model.output_multiplier = 1.0 / m if c.policy == "mup" else 1.0
    residual, _, _ = depth_factors(c.policy, c.depth, c.base_depth)
    for block in model.block_list():
        block.residual_multiplier = residual


def parameter_groups(model: StressTransformer) -> list[dict[str, Any]]:
    """Adam groups (params, lr, eps): one per parameter, listed once if shared."""
    c = model.config
    m = c.width / c.base_width
    _, block_lr, block_eps = depth_factors(c.policy, c.depth, c.base_depth)
    groups = []
    for name, p in model.named_parameters():  # Shared blocks are listed once.
        lr, eps = c.learning_rate, 1e-8
        if name.startswith("blocks."):
            lr, eps = lr * block_lr, eps * block_eps
            if name.split(".")[2] in BLOCK_MATRICES and c.policy == "mup":
                lr = lr / m
        groups.append({"params": [p], "lr": lr, "eps": eps})
    return groups


def _rms(x: Tensor) -> float:
    return x.double().square().mean().sqrt().item()


def causal_loss(logits: Tensor, tokens: Tensor) -> Tensor:
    flat = logits[:, :-1].float().reshape(-1, logits.shape[-1])
    return F.cross_entropy(flat, tokens[:, 1:].reshape(-1))


@contextmanager
def precision_scope(c: StressConfig, device: torch.device) -> Generator[None]:
    """FP32 math (no TF32, math attention) for width; BF16 autocast for depth."""
    with ExitStack() as stack:
        if c.precision == "fp32":
            matmul = torch.backends.cuda.matmul.allow_tf32
            cudnn = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            stack.callback(setattr, torch.backends.cuda.matmul, "allow_tf32", matmul)
            stack.callback(setattr, torch.backends.cudnn, "allow_tf32", cudnn)
            stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        else:
            stack.enter_context(
                torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False)
            )
        yield


class Probe:
    """Fixed-probe measurements before and after each update."""

    def __init__(self, model: StressTransformer, tokens: Tensor) -> None:
        self.model = model
        self.tokens = tokens
        depth = len(model.blocks)
        self.positions = [] if model.config.tied else sorted({0, depth // 2, depth - 1})
        names = [
            f"blocks.{i}.{part}" for i in self.positions for part in BLOCK_MATRICES
        ]
        modules = dict(model.named_modules())
        self.matrices = {name: modules[name] for name in [*names, "head"]}
        self.initial_features: Tensor | None = None
        self.initial_readout = model.head.weight.detach().float().clone()
        self.inputs: dict[str, Tensor] = {}
        self.before: dict[str, Tensor] = {}

    @torch.no_grad()
    def sample(self) -> dict[str, Any]:
        """Forward the probes, recording features, residuals and matrix inputs."""
        residual: dict[str, float] = {}
        handles = []
        for i in self.positions:

            def hook(_m: nn.Module, args: tuple[Tensor, ...], i: int = i) -> None:
                residual[f"block{i}"] = _rms(args[0])

            handles.append(
                self.model.block_list()[i].norm1.register_forward_pre_hook(hook)
            )
        for name, module in self.matrices.items():

            def capture(_m: nn.Module, args: tuple[Tensor, ...], name: str = name):
                self.inputs[name] = (
                    args[0].detach().float().reshape(-1, args[0].shape[-1])
                )

            handles.append(module.register_forward_pre_hook(capture))
        was_training = self.model.training
        self.model.eval()
        try:
            stream = self.model.residual(self.tokens)
            features = self.model.norm(stream).float()
            logits = self.model.head(features * self.model.output_multiplier)
        finally:
            for handle in handles:
                handle.remove()
            self.model.train(was_training)
        features = features.reshape(-1, features.shape[-1])
        if self.initial_features is None:
            self.initial_features = features.clone()
        movement = features - self.initial_features
        moved = _rms(movement) > 0
        return {
            "logit_rms": _rms(logits),
            "final_residual_rms": _rms(stream),
            "feature_rms": _rms(features),
            "feature_movement": _rms(movement),
            "omega_move": readout_movement_alignment(self.initial_readout, movement)
            if moved
            else None,
            "residual_rms": residual,
        }

    @torch.no_grad()
    def snapshot(self) -> None:
        self.before = {
            name: module.weight.detach().float().clone()
            for name, module in self.matrices.items()
            if isinstance(module, nn.Linear)
        }

    @torch.no_grad()
    def alignment(self) -> dict[str, float | None]:
        result = {}
        for name, old in self.before.items():
            module = self.matrices[name]
            assert isinstance(module, nn.Linear)
            delta = module.weight.detach().float() - old
            result[name] = update_alignment(delta, self.inputs[name])
        return result


def run(
    c: StressConfig, train_tokens: Tensor, val_tokens: Tensor, device: torch.device
) -> dict[str, Any]:
    """Five constant-LR Adam updates; a nonfinite loss stops the run as diverged."""
    torch.manual_seed(c.seed)
    with precision_scope(c, device):
        model = StressTransformer(c).to(device)
        initialize(model)
        optimizer = torch.optim.Adam(
            parameter_groups(model), betas=(0.9, 0.95), weight_decay=0.0, foreach=False
        )
        probe = Probe(model, val_tokens[: c.probe_sequences].to(device))

        @torch.no_grad()
        def evaluate() -> float:
            model.eval()
            total = 0.0
            for batch in val_tokens.split(c.microbatch):
                batch = batch.to(device)
                total += causal_loss(model(batch), batch).item() * len(batch)
            model.train()
            return total / len(val_tokens)

        history = [{"step": 0, "val_loss": evaluate(), **probe.sample()}]
        diverged = False
        for step in range(1, c.steps + 1):
            probe.snapshot()
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            batch = train_tokens[(step - 1) * c.batch : step * c.batch]
            for micro in batch.split(c.microbatch):
                micro = micro.to(device)
                loss = causal_loss(model(micro), micro) * (len(micro) / c.batch)
                loss.backward()
                total += loss.item()
            if not math.isfinite(total):
                diverged = True
                break
            optimizer.step()
            alignment = probe.alignment()
            row = {"step": step, "train_loss": total, "val_loss": evaluate()}
            history.append({**row, **probe.sample(), "alpha_upd": alignment})
            if not math.isfinite(row["val_loss"]):
                diverged = True
                break
    final = history[-1]["val_loss"] if not diverged else math.inf
    return {
        "config": asdict(c),
        "name": c.name,
        "precision": c.precision,
        "final_val_loss": final,
        "diverged": diverged,
        "history": history,
    }


def load_tokens(train_rows: int, val_rows: int) -> tuple[Tensor, Tensor]:
    """The seed-42 shuffled training prefix and the unshuffled validation head."""
    from data import dclm_train_dataset, dclm_val_dataset, load_token_dataset

    train = load_token_dataset(dclm_train_dataset(), role="train", data_seed=42)
    train = train.select(range(train_rows)).shuffle(42)
    val = load_token_dataset(dclm_val_dataset(), role="val", data_seed=42)
    rows = [train[0:train_rows]["input_ids"], val[0:val_rows]["input_ids"]]
    train_tokens, val_tokens = (torch.as_tensor(r.astype("int64")) for r in rows)
    return train_tokens, val_tokens


TOKENS_FILE = "a2p4/stress_tokens.pt"


def run_into(
    cells: list[StressConfig],
    out: Path,
    tokens: tuple[Tensor, Tensor],
    device: torch.device,
    commit: Any = None,
) -> list[str]:
    """Run cells in order, saving one JSON per cell and skipping finished ones."""
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for c in cells:
        path = out / f"{c.name}.json"
        if path.exists():
            continue
        try:
            result = run(c, *tokens, device)
        except torch.OutOfMemoryError as error:
            result = {"config": asdict(c), "name": c.name, "error": str(error)}
        path.write_text(json.dumps(result, allow_nan=True))
        if commit is not None:
            commit()
        print(c.name, result.get("final_val_loss"), flush=True)
        done.append(c.name)
        torch.cuda.empty_cache()
    return done


def run_cells(cells: list[StressConfig]) -> list[str]:
    """Modal worker: run cells on the volume's results directory."""
    from modal_utils import MODAL_DATA_DIR, user_volume

    out = Path(MODAL_DATA_DIR) / RESULTS_DIR
    tokens = load_tokens(5 * 64, 64)
    return run_into(cells, out, tokens, torch.device("cuda"), user_volume.commit)


def export_tokens() -> str:
    """Modal CPU worker: save the stress-test batches so cells can run anywhere."""
    from modal_utils import MODAL_DATA_DIR, user_volume

    path = Path(MODAL_DATA_DIR) / TOKENS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    train_tokens, val_tokens = load_tokens(5 * 64, 64)
    torch.save({"train": train_tokens, "val": val_tokens}, path)
    user_volume.commit()
    return str(path)


def run_local(cells: list[StressConfig], tokens_path: Path, out: Path) -> list[str]:
    """Run cells on the local GPU from exported tokens (see ``export_tokens``)."""
    saved = torch.load(tokens_path)
    tokens = (saved["train"], saved["val"])
    return run_into(cells, out, tokens, torch.device("cuda"))


def launch_export() -> None:
    """Run ``export_tokens`` on a Modal CPU container and wait for it."""
    from modal_utils import MODAL_ENVIRONMENT, VOLUME_MOUNTS, app, build_image

    remote = app.function(
        image=build_image(), volumes=VOLUME_MOUNTS, cpu=8, memory=65536, timeout=3600
    )(export_tokens)
    with app.run(environment_name=MODAL_ENVIRONMENT):
        print(remote.remote())


def launch(batches: list[list[StressConfig]], *, dry_run: bool = False) -> None:
    """Spawn one Modal call per batch of cells."""
    for cells in batches:
        print(len(cells), "cells:", cells[0].name, "...", cells[-1].name)
    if dry_run:
        return
    import modal

    from modal_utils import MODAL_ENVIRONMENT, VOLUME_MOUNTS, app, build_image

    remote = app.function(
        image=build_image(),
        volumes=VOLUME_MOUNTS,
        gpu="H100",
        cpu=8,
        memory=65536,
        timeout=6 * 3600,
    )(run_cells)
    with (
        modal.enable_output(),
        app.run(environment_name=MODAL_ENVIRONMENT, detach=True),
    ):
        for cells in batches:
            call = remote.spawn(cells)
            print("Modal call:", call.object_id, len(cells), "cells", flush=True)
