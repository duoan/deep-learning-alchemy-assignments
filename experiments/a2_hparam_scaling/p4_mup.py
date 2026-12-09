"""A2 P4.2: width and depth parametrizations of the course model over 153.6M tokens.

``ScaledLM`` is the course d8 architecture at any width and depth with one of
three width rules and three depth rules (handout P4.1/P4.2 tables):

- width ``baseline``: the course default (embedding G/n, readout G/sqrt(n),
  readout multiplier 1, every group at the base LR);
- width ``mup``: embedding G/n0, readout G/sqrt(n0), readout multiplier 1/m,
  hidden-matrix LR eta/m, with m = n/n0;
- width ``almost_mup`` (Quiz 2 Q5): muP's embedding and hidden LR, but the
  baseline readout initialization and multiplier;
- depth ``none``, ``depth_mup`` (residual branches times r^-1/2, block LR and
  Adam epsilon times r^-1/2) or ``completep`` (branches times r^-1, epsilon
  times r^-1), with r = L/L0.

The Modal worker ``run`` trains one config through the shared trainer with the
matching optimizer (AdamW parameter groups, Hyperball, or Muon) and records
fixed-probe diagnostics: logit RMS, final-feature movement, the readout's
alignment with the feature change, and per-matrix update alignment.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from model_config import LMConfig
from modeling import (
    AutoregressiveLM,
    LlamaDecoderLayer,
    RotaryPositionEmbeddings,
    initialize_model,
)
from optimizers import ADAMW_EPSILON
from optimizers import build_optimizer as build_shared_optimizer
from train import TrainConfig

WidthRule = Literal["baseline", "mup", "almost_mup"]
DepthRule = Literal["none", "depth_mup", "completep"]
OptimizerChoice = Literal["adamw", "hyperball", "muon"]
WIDTH_RULES: tuple[WidthRule, ...] = ("baseline", "mup", "almost_mup")
DEPTH_RULES: tuple[DepthRule, ...] = ("none", "depth_mup", "completep")
BASE_WIDTH = 512
BASE_DEPTH = 8
TOKENS_153M = 150_000  # 153.6M tokens at 1024 tokens per sequence.
RESULTS_DIR = "a2p4"  # Directory on the run volume for summaries and metrics.
PROBE_SEQUENCES = 8
PROBE_STEPS = (1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
BLOCK_MATRICES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
BLOCK_MATRICES += ("down_proj",)


def width_config(width: int, depth: int = BASE_DEPTH) -> LMConfig:
    """The course model at hidden width ``width``: width/64 heads, FFN 3.5x."""
    if width % 64:
        raise ValueError("width must be a multiple of the head dimension 64")
    return LMConfig(
        name=f"w{width}d{depth}",
        vocab_size=4096,
        context_length=1024,
        hidden_size=width,
        intermediate_size=int(3.5 * width),
        num_hidden_layers=depth,
        num_attention_heads=width // 64,
        num_key_value_heads=width // 64,
        head_dim=64,
    )


def depth_scales(rule: DepthRule, depth: int, base_depth: int) -> tuple[float, ...]:
    """Residual multiplier c_L, block LR factor and block epsilon factor."""
    r = depth / base_depth
    if rule == "none":
        return 1.0, 1.0, 1.0
    if rule == "depth_mup":
        return r**-0.5, r**-0.5, r**-0.5
    if rule == "completep":
        return 1.0 / r, 1.0, 1.0 / r
    raise ValueError(f"unknown depth rule {rule!r}")


class ScaledDecoderLayer(LlamaDecoderLayer):
    """A course decoder layer whose two branches are scaled by c_L."""

    def __init__(
        self,
        config: LMConfig,
        layer_idx: int,
        qk_norm: bool,
        dropout: float,
        residual_multiplier: float,
    ) -> None:
        super().__init__(config, layer_idx, qk_norm=qk_norm, dropout=dropout)
        self.residual_multiplier = residual_multiplier

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: RotaryPositionEmbeddings,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        c = self.residual_multiplier
        branch = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states + c * branch
        branch = self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states + c * branch


class ScaledLM(AutoregressiveLM):
    """Course LM with a width rule and a depth rule fixed at construction."""

    def __init__(
        self,
        config: LMConfig,
        dtype: torch.dtype = torch.float32,
        qk_norm: bool = True,
        tie_word_embeddings: bool = False,
        dropout: float = 0.0,
        *,
        width_rule: WidthRule = "baseline",
        depth_rule: DepthRule = "none",
        base_width: int = BASE_WIDTH,
        base_depth: int = BASE_DEPTH,
    ) -> None:
        if width_rule not in WIDTH_RULES or depth_rule not in DEPTH_RULES:
            raise ValueError(f"unknown rules {width_rule!r}, {depth_rule!r}")
        if tie_word_embeddings:
            raise ValueError("the P4 prescriptions assume an untied readout")
        super().__init__(config, dtype=dtype, qk_norm=qk_norm, dropout=dropout)
        self.width_rule: WidthRule = width_rule
        self.depth_rule: DepthRule = depth_rule
        self.width_ratio = config.hidden_size / base_width
        residual, self.block_lr_scale, self.block_eps_scale = depth_scales(
            depth_rule, config.num_hidden_layers, base_depth
        )
        self.model.layers = nn.ModuleList(
            ScaledDecoderLayer(config, i, qk_norm, dropout, residual)
            for i in range(config.num_hidden_layers)
        )
        self.output_multiplier = 1 / self.width_ratio if width_rule == "mup" else 1.0
        self.hidden_lr_scale = 1.0 if width_rule == "baseline" else 1 / self.width_ratio
        self.to(dtype=dtype)

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        if input_ids is None:
            raise ValueError("input_ids must be provided.")
        features = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        if self.output_multiplier != 1.0:
            features = features * self.output_multiplier
        return self.lm_head(features)

    @torch.no_grad()
    def initialize_parameters(self) -> None:
        """Course initialization, then rescale the shared draw G per width rule."""
        initialize_model(self)
        m = self.width_ratio
        if self.width_rule in ("mup", "almost_mup"):
            self.get_input_embeddings().weight.mul_(m)  # G/n -> G/n0
        if self.width_rule == "mup":
            self.get_output_embeddings().weight.mul_(math.sqrt(m))  # -> G/sqrt(n0)


def parameter_kind(name: str) -> str:
    """'hidden', 'block_norm', 'embedding', 'readout' or 'final_norm'."""
    if name.startswith("model.layers."):
        return "hidden" if name.split(".")[-2] in BLOCK_MATRICES else "block_norm"
    if name.startswith("model.embed_tokens"):
        return "embedding"
    if name.startswith("lm_head"):
        return "readout"
    if name.startswith("model.norm"):
        return "final_norm"
    raise ValueError(f"unclassified parameter {name}")


def adamw_groups(
    model: ScaledLM, learning_rate: float, weight_decay: float
) -> list[dict[str, Any]]:
    """One AdamW group per parameter kind with its LR, epsilon and decay."""
    lr = {
        "hidden": model.hidden_lr_scale * model.block_lr_scale,
        "block_norm": model.block_lr_scale,
    }
    eps = {"hidden": model.block_eps_scale, "block_norm": model.block_eps_scale}
    decayed = {"hidden", "readout"}
    grouped: dict[str, list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        grouped.setdefault(parameter_kind(name), []).append(parameter)
    return [
        {
            "params": params,
            "kind": kind,
            "lr": learning_rate * lr.get(kind, 1.0),
            "eps": ADAMW_EPSILON * eps.get(kind, 1.0),
            "weight_decay": weight_decay if kind in decayed else 0.0,
        }
        for kind, params in grouped.items()
    ]


def build_p4_optimizer(
    model: nn.Module,
    choice: OptimizerChoice,
    learning_rate: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    muon_adam_lr: float = 0.003,
) -> Optimizer:
    """AdamW with per-kind groups, the shared Hyperball, or Muon + AdamW."""
    if choice == "hyperball":
        return build_shared_optimizer(
            model, "hyperball", learning_rate, weight_decay, beta1, beta2
        )
    if not isinstance(model, ScaledLM):
        raise TypeError("P4 AdamW/Muon groups need a ScaledLM")
    groups = adamw_groups(model, learning_rate, weight_decay)
    if choice == "adamw":
        fused = any(p.is_cuda for p in model.parameters())
        return torch.optim.AdamW(
            groups, lr=learning_rate, betas=(beta1, beta2), fused=fused or None
        )
    if choice == "muon":
        from experiments.a2_hparam_scaling.muon import MuonWithAuxAdam

        for group in groups:
            # Muon's normalized step already has width-independent spectral
            # norm, so hidden matrices keep the base Muon LR.
            group["use_muon"] = group["kind"] == "hidden"
            if group["use_muon"]:
                group["lr"] = learning_rate * model.block_lr_scale
            else:
                group["lr"] = muon_adam_lr
                group["betas"] = (beta1, beta2)
        return MuonWithAuxAdam(groups, lr=learning_rate)
    raise ValueError(f"unknown optimizer {choice!r}")


# --------------------------------------------------------------------------
# Fixed-probe diagnostics
# --------------------------------------------------------------------------


def _rms(x: Tensor) -> float:
    return x.double().square().mean().sqrt().item()


def log_ratio(
    action: Tensor, matrix: Tensor, inputs: Tensor, base: int
) -> float | None:
    """log_base of ||A u||_rms / (||A||_rms ||u||_rms), pooled over probe rows."""
    denominator = _rms(matrix) * _rms(inputs)
    numerator = _rms(action)
    if denominator == 0 or numerator == 0:
        return None
    return math.log(numerator / denominator, base)


def update_alignment(delta: Tensor, inputs: Tensor) -> float | None:
    """alpha_upd = log_k R(dA, u) with k the fan-in; ``inputs`` is [rows, k]."""
    delta = delta.float()
    return log_ratio(inputs @ delta.T, delta, inputs, delta.shape[1])


def readout_movement_alignment(initial: Tensor, movement: Tensor) -> float | None:
    """omega_move = log_n S(V0, h_t - h_0) for a readout V0 of shape [q, n]."""
    initial = initial.float()
    return log_ratio(movement @ initial.T, initial, movement, initial.shape[1])


class TrainingProbe:
    """Measure fixed-input diagnostics around selected optimizer updates.

    Measurements run on an eager copy of the model so the compiled training
    module never sees probe hooks. ``steps`` are 1-based update counts.
    """

    def __init__(
        self,
        model: ScaledLM | AutoregressiveLM,
        tokens: Tensor,
        steps: Iterable[int],
        last_step: int,
    ) -> None:
        self.model = model
        self.copy = copy.deepcopy(model).float().eval()
        self.tokens = tokens
        self.steps = set(steps) | {last_step}
        self.records: list[dict[str, Any]] = []
        self.count = 0
        self.disabled = False
        layers = len(model.model.layers)
        self.positions = sorted({0, layers // 2, layers - 1})
        self.tracked = {
            f"model.layers.{i}.{part}": None
            for i in self.positions
            for part in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
        } | {"lm_head": None}
        self.before: dict[str, Tensor] = {}
        self.inputs: dict[str, Tensor] = {}
        self.initial_features, self.initial_readout = self._features()
        self.records.append(self._state_record(0))

    def _sync(self) -> None:
        with torch.no_grad():
            for target, source in zip(
                self.copy.parameters(), self.model.parameters(), strict=True
            ):
                target.copy_(source.float())

    @torch.no_grad()
    def _features(self, capture: bool = False) -> tuple[Tensor, Tensor]:
        self._sync()
        handles = []
        modules = dict(self.copy.named_modules())
        if capture:
            for name in self.tracked:
                if name == "lm_head":
                    continue  # Its input is the final feature, captured below.

                def hook(_module: nn.Module, args: tuple[Tensor], name: str = name):
                    self.inputs[name] = args[0].detach().reshape(-1, args[0].shape[-1])

                handles.append(modules[name].register_forward_pre_hook(hook))
        try:
            features = self.copy.model(self.tokens)
        finally:
            for handle in handles:
                handle.remove()
        features = features.reshape(-1, features.shape[-1])
        if capture:
            self.inputs["lm_head"] = features
        readout = self.copy.get_output_embeddings().weight.detach().clone()
        return features, readout

    @torch.no_grad()
    def _state_record(self, step: int) -> dict[str, Any]:
        features, readout = self._features()
        multiplier = float(getattr(self.copy, "output_multiplier", 1.0))
        logits = (features * multiplier) @ readout.T
        movement = features - self.initial_features
        return {
            "step": step,
            "logit_rms": _rms(logits),
            "feature_rms": _rms(features),
            "feature_movement": _rms(movement),
            "omega_move": readout_movement_alignment(self.initial_readout, movement)
            if step > 0
            else None,
        }

    def _resumed(self, optimizer: Optimizer) -> bool:
        for state in optimizer.state.values():
            step = state.get("step")
            if step is not None:
                return float(step) > 0
        return False

    def before_step(self, optimizer: Optimizer) -> None:
        if self.count == 0 and self._resumed(optimizer):
            self.disabled = True  # A resumed run lost its initial references.
        self.count += 1
        if self.disabled or self.count not in self.steps:
            return
        self._features(capture=True)
        modules = dict(self.model.named_modules())
        self.before = {
            name: cast(nn.Linear, modules[name]).weight.detach().float().clone()
            for name in self.tracked
        }

    @torch.no_grad()
    def after_step(self) -> None:
        if self.disabled or self.count not in self.steps:
            return
        modules = dict(self.model.named_modules())
        alignment = {}
        for name, old in self.before.items():
            new = cast(nn.Linear, modules[name]).weight.detach().float()
            alignment[name] = update_alignment(new - old, self.inputs[name])
        record = self._state_record(self.count)
        record["alpha_upd"] = alignment
        self.records.append(record)
        self.before, self.inputs = {}, {}


# --------------------------------------------------------------------------
# Configs, the Modal worker and the launcher
# --------------------------------------------------------------------------


def p4_config(
    width: int,
    learning_rate: float,
    *,
    width_rule: WidthRule = "baseline",
    depth: int = BASE_DEPTH,
    depth_rule: DepthRule = "none",
    optimizer: OptimizerChoice = "adamw",
    weight_decay: float = 0.1,
    tag: str = "",
) -> TrainConfig:
    """A 153.6M-token run of the course model under one prescription."""
    rule = width_rule if depth_rule == "none" else f"{width_rule}-{depth_rule}"
    name = f"a2p4-w{width}-d{depth}-{rule}-{optimizer}-lr{learning_rate:g}"
    if weight_decay != 0.1:
        name += f"-wd{weight_decay:g}"
    if tag:
        name += f"-{tag}"
    return TrainConfig(
        model_config=width_config(width, depth),
        model_builder="experiments.a2_hparam_scaling.p4_mup:ScaledLM",
        model_builder_kwargs={"width_rule": width_rule, "depth_rule": depth_rule},
        optimizer_name="hyperball" if optimizer == "hyperball" else "adamw",
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_train_sequences=TOKENS_153M,
        run_name=name,
        module_rms_every=None,
    )


def optimizer_choice(config: TrainConfig) -> OptimizerChoice:
    """Muon runs are marked in the run name; the trainer validates AdamW."""
    if config.optimizer_name == "hyperball":
        return "hyperball"
    return "muon" if "-muon-" in (config.run_name or "") else "adamw"


def read_metric_file(path: Path) -> list[dict[str, Any]]:
    """Validation records (step, val_loss) from a trainer metrics JSONL file."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        metrics = record.get("metrics") or {}
        if record.get("kind", "metric") == "metric" and "val_loss" in metrics:
            rows.append({"step": record.get("step"), "val_loss": metrics["val_loss"]})
    return rows


def run(config: TrainConfig) -> dict[str, Any]:
    """Modal worker: train one P4 config and write its summary JSON."""
    from data import load_token_dataset
    from modal_utils import MODAL_DATA_DIR, MODAL_MODEL_DIR, user_volume
    from train import train

    out = Path(MODAL_DATA_DIR) / RESULTS_DIR
    summary_path = out / "runs" / f"{config.run_name}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    metrics_path = out / "metrics" / f"{config.run_name}.jsonl"
    metrics_path.unlink(missing_ok=True)
    val = load_token_dataset(config.val_dataset, role="val", data_seed=config.data_seed)
    tokens = torch.as_tensor(val[0:PROBE_SEQUENCES]["input_ids"].astype("int64"))
    choice = optimizer_choice(config)
    probes: list[TrainingProbe] = []

    def build(
        model: nn.Module,
        name: str,
        lr: float | Tensor,
        wd: float,
        beta1: float,
        beta2: float,
    ) -> Optimizer:
        del name
        optimizer = build_p4_optimizer(model, choice, float(lr), wd, beta1, beta2)
        steps = -(-config.num_train_sequences // config.batch_size)
        device = next(model.parameters()).device
        probe = TrainingProbe(
            cast(ScaledLM, model), tokens.to(device), PROBE_STEPS, steps
        )
        optimizer.register_step_pre_hook(lambda opt, *_: probe.before_step(opt))
        optimizer.register_step_post_hook(lambda *_: probe.after_step())
        probes.append(probe)
        return optimizer

    try:
        train(
            replace(config, model_dir=str(MODAL_MODEL_DIR)),
            optimizer_builder=build,
            metrics_output=metrics_path,
        )
        curve = read_metric_file(metrics_path) if metrics_path.exists() else []
        last_step = -(-config.num_train_sequences // config.batch_size) - 1
        if not curve or curve[-1]["step"] != last_step:
            # A preempted container returns early; raise so Modal retries it.
            raise RuntimeError(f"{config.run_name} stopped before step {last_step}")
        summary = {
            "run_name": config.run_name,
            "width": config.model_config.hidden_size if config.model_config else None,
            "depth": config.model_config.num_hidden_layers
            if config.model_config
            else None,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "optimizer": choice,
            **config.model_builder_kwargs,
            "final_val_loss": curve[-1]["val_loss"] if curve else None,
            "val_curve": curve,
            "probe_disabled": probes[-1].disabled if probes else None,
            "probes": probes[-1].records if probes else [],
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, allow_nan=True))
        return summary
    finally:
        user_volume.commit()


def launch(
    configs: list[TrainConfig], gpu: str = "H100", *, dry_run: bool = False
) -> list[str]:
    """Spawn one detached Modal call per config and return the call IDs."""
    for config in configs:
        print(config.run_name)
    if dry_run:
        return []
    import modal

    from modal_utils import MODAL_ENVIRONMENT, VOLUME_MOUNTS, app, build_image

    remote = app.function(
        image=build_image(),
        volumes=VOLUME_MOUNTS,
        gpu=gpu,
        cpu=8,
        memory=65536,
        timeout=6 * 3600,
        retries=modal.Retries(initial_delay=0.0, max_retries=3),
    )(run)
    calls = []
    with (
        modal.enable_output(),
        app.run(environment_name=MODAL_ENVIRONMENT, detach=True),
    ):
        for config in configs:
            call = remote.spawn(config)
            print("Modal call:", call.object_id, config.run_name, flush=True)
            calls.append(call.object_id)
    return calls


def launch_from_cli(configs: list[TrainConfig]) -> None:
    """Shared ``main`` for the P4 launchers: ``--dry-run`` only prints names."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    launch(configs, dry_run=args.dry_run)
