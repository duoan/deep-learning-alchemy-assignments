from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.nn import functional as F
from trainxray.operators import OperatorCapture
from trainxray.pytorch import training_profiler
from trainxray.semantics import TrainingTimeline

from checkpointing import (
    TrainingCheckpointer,
    is_fsdp_module,
    normalize_checkpoint_steps,
    restore_rng_state,
    set_training_state_dicts,
)
from compile_cache import CompileCache
from data import (
    DEFAULT_DATA_SEED,
    TokenDatasetConfig,
    dclm_train_dataset,
    dclm_val_dataset,
    load_token_dataset,
)
from lr_schedules import build_scheduler, set_scheduler_to_completed_steps
from metrics.diagnostics.hessian_sharpness import (
    HessianSharpness,
    SharpnessConfig,
    heldout_rows,
)
from metrics.diagnostics.module_rms import ModuleRMS
from metrics.tracker import (
    TRACKIO_PROJECT,
    MetricsBackend,
    format_metrics_group,
    start_metric_tracker,
)
from model_config import (
    LMConfig,
    model_dtype_for_precision,
    resolve_model_config,
    validate_precision,
)
from model_io import load_model, load_model_config, resolve_model_builder
from modeling import AutoregressiveLM, initialize_model
from optimizers import OPTIMIZER_NAMES, build_optimizer
from utils import (
    COMPILE_CACHE_DIR,
    MODEL_DIR,
    WANDB_ENTITY,
    WANDB_PROJECT,
    autocast_context,
    configure_deterministic_training,
    create_batches,
    format_token_count,
    parameter_count,
    precision_config,
    seed_everything,
)

if TYPE_CHECKING:
    from torch.optim.lr_scheduler import LRScheduler

    from checkpointing import EMAState, TrainingCheckpoint
    from data import PreprocessedTokenDataset
    from model_io import LanguageModel

# PyTorch exposes these C functions at runtime but omits their re-exports in its types.
_foreach_copy_ = cast(
    Callable[[Sequence[torch.Tensor], Sequence[torch.Tensor]], None],
    getattr(torch, "_foreach_copy_"),
)
_foreach_lerp_ = cast(
    Callable[[Sequence[torch.Tensor], Sequence[torch.Tensor], float], None],
    getattr(torch, "_foreach_lerp_"),
)
OptimizerBuilder = Callable[
    [torch.nn.Module, str, float, float, float, float], torch.optim.Optimizer
]
FSDPMode = Literal["none", "zero2", "zero3"]


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "d8"
    model_config: LMConfig | None = None
    model_builder: str | None = None
    model_builder_kwargs: dict[str, Any] = field(default_factory=dict)
    embedding_init_scale: float = 1.0
    run_name_suffix: str | None = None
    # Optional display name and prefix for the checkpoint directory.
    run_name: str | None = None
    init_checkpoint_path: str | Path | None = None
    learning_rate: float = 3e-3
    num_epochs: float = 1.0
    batch_size: int = 64
    num_micro_batches: int = 1
    num_evals: int = 100
    warmup_percent: float = 0.01
    weight_decay: float = 0.1
    grad_norm: float | None = 1.0
    fail_on_nonfinite: bool = False
    dropout: float = 0.0
    qk_norm: bool = True
    tie_word_embeddings: bool = False
    deterministic: bool = False
    perturb_one_token: bool = False
    wandb_tags: tuple[str, ...] = field(default_factory=tuple)
    wandb_online: bool | None = None
    force_run: bool = False
    data_seed: int | None = DEFAULT_DATA_SEED
    model_seed: int | None = 42
    train_dataset: TokenDatasetConfig = field(default_factory=dclm_train_dataset)
    val_dataset: TokenDatasetConfig = field(default_factory=dclm_val_dataset)
    optimizer_name: str = "adamw"
    beta1: float = 0.9
    beta2: float = 0.95
    save_model: bool = True
    lr_schedule: str = "linear"
    # Absolute warmup length in updates; overrides warmup_percent when set.
    warmup_steps: int | None = None
    # Floor of the "sgdrT" schedule, as a fraction of learning_rate.
    min_lr_ratio: float = 0.0
    # (start, bottom, end, scale) as fractions of training: the LR multiplier
    # falls linearly from 1 to scale over [start, bottom], then returns to 1 by end.
    lr_dip: tuple[float, float, float, float] | None = None
    # Evaluation-only exponential moving averages of the parameters.
    ema_decays: tuple[float, ...] = field(default_factory=tuple)
    # Seeded permutation of the training micro-batch order.
    batch_order_seed: int | None = None
    # Use the source's checkpoint directory name to resume with optimizer state.
    fork_from_run: str | None = None
    fork_from_step: int | None = None
    # Stop after this many updates; the schedule still uses the full run length.
    stop_at_step: int | None = None
    precision: str = "mp"
    num_train_sequences: int = 600_000
    resume_from_checkpoint: bool = True
    latest_checkpoint_frequency: int | None = 1000
    keep_checkpoint_steps: tuple[int, ...] = field(default_factory=tuple)
    torch_compile_mode: str | None = "reduce-overhead"
    # Optional torch.profiler capture of actual training steps.
    profile: bool = False
    profile_wait_steps: int = 1
    profile_warmup_steps: int = 1
    profile_active_steps: int = 3
    profile_detailed: bool = False
    profile_with_stack: bool = False
    # Optional external CUPTI capture for local CUDA launches.
    # None enables CUPTI automatically on local CUDA runs within cupti_max_steps
    # (and keeps it disabled on remote Modal runs). Set True/False to force on/off.
    cupti_profile: bool | None = None
    cupti_mode: Literal["flight", "full"] = "flight"
    cupti_layers: bool = True
    cupti_cpu_rate: float = 10.0
    cupti_operators: bool = False
    cupti_provenance: bool = False
    cupti_output_dir: str | Path | None = None
    cupti_max_steps: int | None = 500
    model_dir: str | Path = MODEL_DIR
    wandb_entity: str = WANDB_ENTITY
    wandb_project: str = WANDB_PROJECT
    # Record activation, parameter, and gradient RMS every N optimizer steps.
    module_rms_every: int | None = 100
    sharpness: SharpnessConfig | None = None
    # None selects Trackio unless a legacy wandb_online setting was supplied.
    metrics_backend: MetricsBackend | None = None
    metrics_project: str | None = None
    metrics_tags: tuple[str, ...] = ()
    metrics_group: str | None = None
    # Distributed FSDP2 sharding strategy ("zero2" = reshard_after_forward=False,
    # "zero3" = reshard_after_forward=True, "none" = disabled).
    fsdp: FSDPMode = "zero2"

    @property
    def resolved_metrics_backend(self) -> MetricsBackend:
        if self.metrics_backend is not None:
            return self.metrics_backend
        if self.wandb_online is not None:
            return "wandb" if self.wandb_online else "none"
        return "trackio"

    @property
    def resolved_metrics_project(self) -> str:
        if self.metrics_project is not None:
            return self.metrics_project
        if self.resolved_metrics_backend == "wandb":
            return self.wandb_project
        return TRACKIO_PROJECT

    @property
    def resolved_metrics_group(self) -> str:
        return format_metrics_group(self.metrics_group)


def training_model_name(config: TrainConfig) -> str:
    if config.init_checkpoint_path is not None:
        return load_model_config(config.init_checkpoint_path).name
    if config.model_config is not None:
        return config.model_config.name
    return config.model_name


def format_duration(seconds: float) -> str:
    seconds = int(max(0.0, seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def dataset_run_tags(config: TrainConfig) -> list[str]:
    if (
        config.train_dataset == dclm_train_dataset()
        and config.val_dataset == dclm_val_dataset()
    ):
        return []

    train_tag = config.train_dataset.tag
    val_tag = config.val_dataset.tag
    if train_tag == val_tag:
        return [train_tag]
    return [f"train-{train_tag}", f"val-{val_tag}"]


def configured_train_tokens(config: TrainConfig) -> int:
    return config.num_train_sequences * config.train_dataset.context_length


def training_run_name(config: TrainConfig) -> str:
    if config.run_name is not None:
        if not isinstance(config.run_name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", config.run_name
        ):
            raise ValueError(
                "run_name must be a nonempty filename using letters, numbers, '.', '_' or '-'."
            )
        return config.run_name
    num_epochs = float(config.num_epochs)
    train_tokens = configured_train_tokens(config)
    run_name = f"model-{training_model_name(config)}-lr{config.learning_rate}"
    if config.batch_size != TrainConfig.batch_size:
        run_name += f"-bs{config.batch_size}"
    if num_epochs != TrainConfig.num_epochs:
        run_name += f"-epochs{num_epochs}"
    run_name += f"-tok{format_token_count(train_tokens)}"
    if config.weight_decay != TrainConfig.weight_decay:
        run_name += f"-wd{config.weight_decay}"
    if config.embedding_init_scale != TrainConfig.embedding_init_scale:
        run_name += f"-emb{config.embedding_init_scale:g}"
    if config.warmup_percent != TrainConfig.warmup_percent:
        run_name += f"-warmup{config.warmup_percent}"
    if config.grad_norm != TrainConfig.grad_norm:
        if config.grad_norm is None:
            run_name += "-nogradclip"
        else:
            run_name += f"-gn{config.grad_norm}"
    if config.dropout != TrainConfig.dropout:
        run_name += f"-dropout{config.dropout}"
    if config.qk_norm != TrainConfig.qk_norm:
        run_name += "-noqknorm"
    if config.tie_word_embeddings != TrainConfig.tie_word_embeddings:
        run_name += "-tiedemb"
    if config.deterministic != TrainConfig.deterministic:
        run_name += "-deterministic"
    if config.perturb_one_token != TrainConfig.perturb_one_token:
        run_name += "-perturb1tok"
    if config.data_seed != TrainConfig.data_seed:
        if config.data_seed is None:
            run_name += "-dsnone"
        else:
            run_name += f"-ds{config.data_seed}"
    if config.model_seed != TrainConfig.model_seed:
        if config.model_seed is None:
            run_name += "-msnone"
        else:
            run_name += f"-ms{config.model_seed}"
    if config.beta1 != TrainConfig.beta1:
        run_name += f"-b1{config.beta1}"
    if config.beta2 != TrainConfig.beta2:
        run_name += f"-b{config.beta2}"
    for dataset_tag in dataset_run_tags(config):
        run_name += f"-{dataset_tag}"
    if config.optimizer_name != TrainConfig.optimizer_name:
        run_name += f"-{config.optimizer_name}"
    if config.lr_schedule != TrainConfig.lr_schedule:
        run_name += f"-{config.lr_schedule}"
    if config.precision != TrainConfig.precision:
        run_name += f"-{config.precision}"
    if config.warmup_steps is not None:
        run_name += f"-warmupsteps{config.warmup_steps}"
    if config.min_lr_ratio != TrainConfig.min_lr_ratio:
        run_name += f"-minlr{config.min_lr_ratio:g}"
    if config.lr_dip is not None:
        start, bottom, end, scale = config.lr_dip
        run_name += f"-dip{start:g}-{bottom:g}-{end:g}x{scale:g}"
    if config.ema_decays:
        run_name += "-ema" + "-".join(f"{decay:g}" for decay in config.ema_decays)
    if config.batch_order_seed is not None:
        run_name += f"-order{config.batch_order_seed}"
    if config.fork_from_run is not None:
        source = hashlib.sha1(config.fork_from_run.encode()).hexdigest()[:6]
        run_name += f"-fork{config.fork_from_step}-{source}"
    if config.stop_at_step is not None:
        run_name += f"-stop{config.stop_at_step}"
    if config.run_name_suffix is not None:
        run_name += f"-{config.run_name_suffix}"
    return run_name


def training_checkpoint_name(config: TrainConfig) -> str:
    """Return the directory name for a training config's native checkpoints."""
    identity = asdict(config)
    # Relocation, forced execution, and metric grouping still refer to the same trained model.
    del (
        identity["model_dir"],
        identity["force_run"],
        identity["metrics_group"],
        identity["fsdp"],
    )
    serialized = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), default=os.fspath
    )
    digest = hashlib.sha256(serialized.encode()).hexdigest()[:16]
    return f"{training_run_name(config)}-{digest}"


def build_model(config: TrainConfig, device: str | torch.device) -> LanguageModel:
    if config.init_checkpoint_path is not None:
        print(f"Loading initial model from {config.init_checkpoint_path}")
        return load_model(
            config.init_checkpoint_path,
            device=device,
            precision=config.precision,
            qk_norm=config.qk_norm,
            tie_word_embeddings=config.tie_word_embeddings,
            dropout=config.dropout,
        )

    dtype = model_dtype_for_precision(config.precision)
    model_config = resolve_model_config(
        model_name=config.model_name,
        model_config=config.model_config,
    )
    print(f"Initializing native {model_config.name} model")
    seed_everything(config.model_seed)
    builder = resolve_model_builder(config.model_builder)
    if builder is None:
        model = AutoregressiveLM(
            model_config,
            dtype=dtype,
            qk_norm=config.qk_norm,
            tie_word_embeddings=config.tie_word_embeddings,
            dropout=config.dropout,
        )
    else:
        print(f"Using custom model builder {config.model_builder}")
        model = builder(
            model_config,
            dtype=dtype,
            qk_norm=config.qk_norm,
            tie_word_embeddings=config.tie_word_embeddings,
            dropout=config.dropout,
            **config.model_builder_kwargs,
        )
    seed_everything(config.model_seed)
    initializer = getattr(model, "initialize_parameters", None)
    if initializer is None:
        initialize_model(model)
    else:
        initializer()
    post_initialize = getattr(model, "post_initialize", None)
    if post_initialize is not None:
        post_initialize()
    if config.embedding_init_scale != 1.0:
        with torch.no_grad():
            model.get_input_embeddings().weight.mul_(config.embedding_init_scale)
    return model.to(device=device, dtype=dtype)


def causal_lm_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Mean next-token negative log-likelihood for causal language modeling."""
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = input_ids[..., 1:].contiguous()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    target_log_probs = log_probs.gather(
        dim=-1,
        index=shift_labels.unsqueeze(-1),
    ).squeeze(-1)
    return -target_log_probs.mean()


class CausalLMTrainingLoss(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_ids=input_ids)
        loss = causal_lm_loss(logits, input_ids)
        auxiliary_loss = getattr(self.model, "auxiliary_loss", None)
        if auxiliary_loss is not None:
            loss = loss + auxiliary_loss()
        return loss

    if TYPE_CHECKING:

        def __call__(self, input_ids: torch.Tensor) -> torch.Tensor: ...


class _EvaluationConfig(Protocol):
    @property
    def precision(self) -> str: ...


def evaluate(
    model: torch.nn.Module,
    val_batches: Iterable[torch.Tensor],
    config: _EvaluationConfig,
    device: str | torch.device,
) -> torch.Tensor:
    is_distributed = dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_distributed else 0
    world_size = dist.get_world_size() if is_distributed else 1
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids in val_batches:
            if is_distributed and input_ids.shape[0] >= world_size:
                local_input_ids = torch.tensor_split(input_ids, world_size, dim=0)[rank]
                local_input_ids = local_input_ids.to(device)
                with autocast_context(config.precision, device=device):
                    logits = model(input_ids=local_input_ids)
                    loss = causal_lm_loss(logits, local_input_ids)
                    num_next_tokens = local_input_ids[..., 1:].numel()
                    total_nll += loss.item() * num_next_tokens
                    total_tokens += num_next_tokens
            else:
                local_input_ids = input_ids.to(device)
                with autocast_context(config.precision, device=device):
                    logits = model(input_ids=local_input_ids)
                    loss = causal_lm_loss(logits, local_input_ids)
                    num_next_tokens = local_input_ids[..., 1:].numel()
                    if not is_distributed or rank == 0:
                        total_nll += loss.item() * num_next_tokens
                        total_tokens += num_next_tokens
    if is_distributed:
        totals = torch.tensor(
            [total_nll, float(total_tokens)], dtype=torch.float64, device=device
        )
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        total_nll = float(totals[0].item())
        total_tokens = int(totals[1].item())
    if was_training:
        model.train()
    if total_tokens == 0:
        raise ValueError("Cannot evaluate loss on an empty batch iterator.")
    return torch.tensor(total_nll / total_tokens)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_a3_fields(config: TrainConfig) -> None:
    if config.warmup_steps is not None and (
        not _is_int(config.warmup_steps) or config.warmup_steps < 0
    ):
        raise ValueError(
            f"warmup_steps must be a nonnegative int, got {config.warmup_steps!r}."
        )
    if not 0.0 <= config.min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {config.min_lr_ratio}.")
    if config.min_lr_ratio and not config.lr_schedule.startswith("sgdr"):
        raise ValueError("min_lr_ratio is only used by the sgdr schedule.")
    if config.lr_dip is not None:
        if len(config.lr_dip) != 4:
            raise ValueError("lr_dip must be (start, bottom, end, scale).")
        start, bottom, end, scale = config.lr_dip
        if not 0.0 <= start <= bottom <= end <= 1.0 or start == end or scale < 0:
            raise ValueError(
                "lr_dip needs 0 <= start <= bottom <= end <= 1, start < end, "
                f"and scale >= 0; got {config.lr_dip}."
            )
    if not isinstance(config.ema_decays, tuple):
        raise TypeError("ema_decays must be a tuple.")
    if len(set(config.ema_decays)) != len(config.ema_decays) or not all(
        0.0 < decay < 1.0 for decay in config.ema_decays
    ):
        raise ValueError(
            f"ema_decays must be distinct values in (0, 1), got {config.ema_decays}."
        )
    if config.batch_order_seed is not None and not _is_int(config.batch_order_seed):
        raise TypeError("batch_order_seed must be an int or None.")
    if (config.fork_from_run is None) != (config.fork_from_step is None):
        raise ValueError("Set fork_from_run and fork_from_step together.")
    if config.fork_from_step is not None and (
        not _is_int(config.fork_from_step) or config.fork_from_step <= 0
    ):
        raise ValueError(
            "fork_from_step must be a positive int; for step 0, start a fresh run."
        )
    if config.stop_at_step is not None:
        if not _is_int(config.stop_at_step) or config.stop_at_step <= 0:
            raise ValueError("stop_at_step must be a positive int.")
        if (
            config.fork_from_step is not None
            and config.stop_at_step <= config.fork_from_step
        ):
            raise ValueError("stop_at_step must come after fork_from_step.")
        late = [
            step for step in config.keep_checkpoint_steps if step > config.stop_at_step
        ]
        if late:
            raise ValueError(
                f"keep_checkpoint_steps after stop_at_step are never saved: {late}"
            )


class _IndexableBatches(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, idx: int, /) -> torch.Tensor: ...


class PermutedBatches:
    """Training batches in a fixed seeded order; micro-batches are permuted."""

    def __init__(self, batches: _IndexableBatches, seed: int) -> None:
        self.batches = batches
        generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(len(batches), generator=generator).tolist()

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.batches[self.order[idx]]


def fork_checkpoint_path(config: TrainConfig) -> Path:
    run_name = cast(str, config.fork_from_run)
    return Path(config.model_dir) / run_name / f"step_{config.fork_from_step}.pt"


def restore_fork(
    config: TrainConfig,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
) -> tuple[int, TrainingCheckpoint | None]:
    """Load model and optimizer state from another run, keeping this config's hyperparameters."""
    is_main = not dist.is_initialized() or dist.get_rank() == 0
    path = fork_checkpoint_path(config)
    checkpoint: TrainingCheckpoint | None = None
    if is_main:
        if not path.is_file():
            raise FileNotFoundError(
                f"Fork checkpoint {path} does not exist. Train {config.fork_from_run!r} "
                f"with keep_checkpoint_steps including {config.fork_from_step} first."
            )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if is_fsdp_module(model):
        meta_list: list[dict[str, object] | None] = [
            None
            if checkpoint is None
            else {
                "completed_steps": int(checkpoint["completed_steps"]),
                "rng_state": checkpoint.get("rng_state"),
            }
        ]
        dist.broadcast_object_list(meta_list, src=0)
        meta = meta_list[0]
        assert meta is not None
        completed_steps = int(cast(int, meta["completed_steps"]))
        rng_state = meta["rng_state"]
    else:
        assert checkpoint is not None
        completed_steps = int(checkpoint["completed_steps"])
        rng_state = checkpoint.get("rng_state")
    assert completed_steps == config.fork_from_step
    hyperparameters = [
        {key: value for key, value in group.items() if key != "params"}
        for group in optimizer.param_groups
    ]
    set_training_state_dicts(
        model,
        optimizer,
        checkpoint["model_state"] if checkpoint is not None else {},
        checkpoint["optimizer_state"] if checkpoint is not None else {},
    )
    for group, values in zip(optimizer.param_groups, hyperparameters):
        group.update(values)
    set_scheduler_to_completed_steps(scheduler, completed_steps)
    restore_rng_state(cast("Any", rng_state))
    if is_main:
        print(f"Forked from {path} at completed step {completed_steps}")
    return completed_steps, checkpoint


class ParameterEMA:
    """FP32 parameter averages, used only for evaluation."""

    def __init__(
        self,
        params: Sequence[torch.Tensor],
        decays: tuple[float, ...],
        state: EMAState | None = None,
    ) -> None:
        self.params = params
        self.decays = decays
        device = params[0].device
        if state is None:
            self.averages = {
                decay: [p.detach().float().clone() for p in params] for decay in decays
            }
        else:
            self.averages = {
                decay: [value.to(device) for value in state[f"{decay:g}"]]
                for decay in decays
            }

    @torch.no_grad()
    def update(self) -> None:
        current = [p.detach().float() for p in self.params]
        for decay, values in self.averages.items():
            _foreach_lerp_(values, current, 1.0 - decay)

    def state_dict(self) -> EMAState:
        return {f"{decay:g}": values for decay, values in self.averages.items()}

    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        batches: Iterable[torch.Tensor],
        config: _EvaluationConfig,
        device: str | torch.device,
    ) -> dict[float, float]:
        original = [p.detach().clone() for p in self.params]
        losses = {}
        try:
            for decay, values in self.averages.items():
                _foreach_copy_(self.params, values)
                losses[decay] = evaluate(model, batches, config, device).item()
        finally:
            _foreach_copy_(self.params, original)
        return losses


# Compile modes that capture CUDA graphs, and the same mode without them.
_WITHOUT_CUDA_GRAPHS = {
    "reduce-overhead": "default",
    "max-autotune": "max-autotune-no-cudagraphs",
}


def micro_batch_compile_mode(mode: str | None, num_micro_batches: int) -> str | None:
    """Return the compile mode to use with gradient accumulation.

    A CUDA graph replay reuses its output buffers, so the next micro-batch
    would overwrite gradients that autograd has not yet accumulated. With more
    than one micro-batch, compile the same way without CUDA graphs.
    """
    if num_micro_batches == 1 or mode is None:
        return mode
    return _WITHOUT_CUDA_GRAPHS.get(mode, mode)


def checked_train_config(config: TrainConfig) -> TrainConfig:
    if not isinstance(config, TrainConfig):
        raise TypeError(f"config must be a TrainConfig, got {type(config).__name__}.")
    validate_precision(config.precision)
    if config.fsdp not in ("none", "zero2", "zero3"):
        raise ValueError(
            f"fsdp must be 'none', 'zero2', or 'zero3', got {config.fsdp!r}."
        )
    if config.resolved_metrics_backend not in ("trackio", "wandb", "none"):
        raise ValueError("metrics_backend must be 'trackio', 'wandb', or 'none'.")
    if config.metrics_project is not None and not config.metrics_project.strip():
        raise ValueError("metrics_project must be a nonempty project name.")
    if config.profile:
        for name, minimum in (
            ("profile_wait_steps", 0),
            ("profile_warmup_steps", 0),
            ("profile_active_steps", 1),
        ):
            value = getattr(config, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
    if config.cupti_mode not in ("flight", "full"):
        raise ValueError(
            f"cupti_mode must be 'flight' or 'full', got {config.cupti_mode!r}."
        )
    if config.cupti_profile is True and config.profile:
        raise ValueError(
            "cupti_profile=True cannot be combined with profile=True (torch.profiler)."
        )
    if config.cupti_max_steps is not None and (
        not isinstance(config.cupti_max_steps, int)
        or isinstance(config.cupti_max_steps, bool)
        or config.cupti_max_steps < 1
    ):
        raise ValueError("cupti_max_steps must be positive or None.")
    if config.optimizer_name not in OPTIMIZER_NAMES:
        raise ValueError(
            f"optimizer_name must be one of {OPTIMIZER_NAMES}, "
            f"got {config.optimizer_name!r}."
        )
    if config.optimizer_name == "hyperball" and config.weight_decay != 0:
        raise ValueError("Hyperball fixes weight norms; use weight decay 0.")
    for beta_name, beta_value in [("beta1", config.beta1), ("beta2", config.beta2)]:
        if beta_value < 0.0 or beta_value >= 1.0:
            raise ValueError(f"{beta_name} must be in [0, 1), got {beta_value}.")
    if not isinstance(config.qk_norm, bool):
        raise TypeError(f"qk_norm must be bool, got {type(config.qk_norm).__name__}.")
    if not isinstance(config.tie_word_embeddings, bool):
        raise TypeError(
            "tie_word_embeddings must be bool, got "
            f"{type(config.tie_word_embeddings).__name__}."
        )
    if not isinstance(config.dropout, (int, float)) or isinstance(config.dropout, bool):
        raise TypeError(f"dropout must be a float, got {config.dropout!r}.")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {config.dropout}.")
    if not isinstance(config.deterministic, bool):
        raise TypeError(
            f"deterministic must be bool, got {type(config.deterministic).__name__}."
        )
    if not isinstance(config.perturb_one_token, bool):
        raise TypeError(
            "perturb_one_token must be bool, got "
            f"{type(config.perturb_one_token).__name__}."
        )
    if config.deterministic and config.model_seed is None:
        raise ValueError("deterministic=True requires model_seed to be set.")
    if config.model_builder_kwargs is None:
        raise TypeError("model_builder_kwargs must be a dict, got None.")
    if not isinstance(config.model_builder_kwargs, dict):
        raise TypeError(
            "model_builder_kwargs must be a dict, got "
            f"{type(config.model_builder_kwargs).__name__}."
        )
    if not config.embedding_init_scale > 0:
        raise ValueError(
            f"embedding_init_scale must be positive, got {config.embedding_init_scale!r}."
        )
    resolve_model_builder(config.model_builder)
    if config.module_rms_every is not None and (
        type(config.module_rms_every) is not int or config.module_rms_every < 1
    ):
        raise ValueError("module_rms_every must be a positive integer or None.")
    if config.sharpness is not None:
        if not isinstance(config.sharpness, SharpnessConfig):
            raise TypeError("sharpness must be a SharpnessConfig or None.")
        if config.sharpness.probe == "batch" and config.num_micro_batches != 1:
            raise ValueError("A batch sharpness probe requires num_micro_batches=1.")
    if config.batch_size % config.num_micro_batches != 0:
        raise ValueError(
            f"batch_size={config.batch_size} must be divisible by "
            f"num_micro_batches={config.num_micro_batches}."
        )
    if config.num_evals <= 0:
        raise ValueError(f"num_evals must be positive, got {config.num_evals}.")
    if not isinstance(config.num_train_sequences, int) or isinstance(
        config.num_train_sequences,
        bool,
    ):
        raise TypeError(
            "num_train_sequences must be a positive integer, got "
            f"{config.num_train_sequences!r}."
        )
    if config.num_train_sequences <= 0:
        raise ValueError(
            f"num_train_sequences must be positive, got {config.num_train_sequences}."
        )
    normalize_checkpoint_steps(config.keep_checkpoint_steps)
    validate_a3_fields(config)
    if not isinstance(config.train_dataset, TokenDatasetConfig):
        raise TypeError(
            f"train_dataset must be a TokenDatasetConfig, got "
            f"{type(config.train_dataset).__name__}."
        )
    if not isinstance(config.val_dataset, TokenDatasetConfig):
        raise TypeError(
            f"val_dataset must be a TokenDatasetConfig, got "
            f"{type(config.val_dataset).__name__}."
        )
    return config


def load_train_and_val_datasets(
    config: TrainConfig,
) -> tuple[PreprocessedTokenDataset, dict[str, PreprocessedTokenDataset]]:
    train_dataset = load_token_dataset(
        config.train_dataset,
        role="train",
        data_seed=config.data_seed,
    )
    val_dataset = load_token_dataset(
        config.val_dataset,
        role="val",
        data_seed=config.data_seed,
    )
    return train_dataset, {"val": val_dataset}


def select_train_sequences(
    train_dataset: PreprocessedTokenDataset, config: TrainConfig
) -> PreprocessedTokenDataset:
    available_train_sequences = len(train_dataset)
    if available_train_sequences <= 0:
        raise ValueError("Cannot train on an empty dataset.")

    num_train_sequences = config.num_train_sequences
    if num_train_sequences <= 0 or num_train_sequences > available_train_sequences:
        raise ValueError(
            f"num_train_sequences={num_train_sequences} is invalid for "
            f"dataset of length {available_train_sequences}."
        )
    return train_dataset.select(range(num_train_sequences))


def _setup_distributed(cleanup: ExitStack) -> tuple[int, int, int, bool]:
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size, world_size > 1
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if env_world_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(
                backend="nccl", device_id=torch.device("cuda", local_rank)
            )
        else:
            dist.init_process_group(backend="gloo")
        cleanup.callback(dist.destroy_process_group)
        return dist.get_rank(), local_rank, dist.get_world_size(), True
    return 0, 0, 1, False


def apply_fsdp(
    model: torch.nn.Module,
    *,
    mode: FSDPMode,
    precision: str,
    device: str | torch.device,
    world_size: int,
) -> None:
    """Shard transformer blocks and the root model with FSDP2 fully_shard."""
    reshard_after_forward = mode == "zero3"
    dev_type = "cuda" if torch.device(device).type == "cuda" else "cpu"
    mesh = init_device_mesh(dev_type, (world_size,))
    mp_policy = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if (precision == "mp" and dev_type == "cuda")
        else MixedPrecisionPolicy()
    )
    inner_model = getattr(model, "model", None)
    layers = getattr(inner_model, "layers", None)
    if isinstance(layers, torch.nn.ModuleList):
        for layer in layers:
            fully_shard(
                layer,
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                mp_policy=mp_policy,
            )
    fully_shard(
        model,
        mesh=mesh,
        reshard_after_forward=reshard_after_forward,
        mp_policy=mp_policy,
    )


def train(
    config: TrainConfig,
    *,
    optimizer_builder: OptimizerBuilder | None = None,
    metrics_output: Path | None = None,
    raise_on_interrupt: bool = False,
    torch_compile: bool = True,
) -> LanguageModel:
    """Train a config; torch_compile=False keeps the run eager.

    Whether to compile is an execution choice, not part of the run's identity,
    so it is an argument here rather than a TrainConfig field.
    """
    with ExitStack() as cleanup:
        return _train(
            config,
            optimizer_builder,
            metrics_output,
            cleanup,
            raise_on_interrupt,
            torch_compile,
        )


def _train(
    config: TrainConfig,
    optimizer_builder: OptimizerBuilder | None,
    metrics_output: Path | None,
    cleanup: ExitStack,
    raise_on_interrupt: bool,
    torch_compile: bool,
) -> LanguageModel:
    train_start_time = time.perf_counter()
    config = checked_train_config(config)
    configure_deterministic_training(config.deterministic)
    rank, local_rank, world_size, is_distributed = _setup_distributed(cleanup)
    is_main = rank == 0
    fsdp_enabled = is_distributed and config.fsdp != "none"
    if world_size > 1 and config.fsdp == "none":
        raise ValueError("Multi-rank training requires fsdp='zero2' or 'zero3'.")
    if config.batch_size % (config.num_micro_batches * world_size) != 0:
        raise ValueError(
            f"batch_size={config.batch_size} must be divisible by "
            f"num_micro_batches * world_size ({config.num_micro_batches * world_size})."
        )
    diagnostics_enabled = config.resolved_metrics_backend != "none"
    tracking_enabled = is_main and diagnostics_enabled

    train_dataset, val_dataset = load_train_and_val_datasets(config)
    train_dataset = select_train_sequences(train_dataset, config)
    if config.data_seed is not None:
        train_dataset = train_dataset.shuffle(seed=config.data_seed)
    if config.perturb_one_token:
        first_input_ids = train_dataset[0]["input_ids"]
        assert int(first_input_ids[100]) != 17
        first_input_ids[100] = 17
    effective_train_sequences = len(train_dataset)
    seq_len = len(train_dataset[0]["input_ids"])
    train_tokens = effective_train_sequences * seq_len
    if is_main:
        print(
            f"Training on {effective_train_sequences:,} sequences "
            f"({train_tokens:,} tokens)."
        )
    run_name = training_run_name(config)
    model_save_path = Path(config.model_dir) / training_checkpoint_name(config)

    checkpointer = TrainingCheckpointer(
        run_dir=model_save_path,
        run_name=run_name,
        save_model=config.save_model,
        resume_from_checkpoint=config.resume_from_checkpoint,
        latest_checkpoint_frequency=config.latest_checkpoint_frequency,
        keep_checkpoint_steps=config.keep_checkpoint_steps,
        is_main=is_main,
    )

    num_cuda_devices = torch.cuda.device_count()
    operator_diagnostics = os.environ.get("TRAINXRAY_OPERATORS") == "1"
    compiler_provenance = os.environ.get("TRAINXRAY_PROVENANCE") == "1"
    if operator_diagnostics and compiler_provenance:
        raise ValueError(
            "Choose eager operator diagnostics or compiled provenance separately."
        )
    if (operator_diagnostics or compiler_provenance) and config.profile:
        raise ValueError(
            "External diagnostics require profile=False (profiling.model --external)."
        )
    torch_compile_enabled = (
        torch_compile
        and num_cuda_devices > 0
        and not fsdp_enabled
        and not operator_diagnostics
    )
    if operator_diagnostics and is_main:
        print(
            "Deep operator diagnostics: eager execution; torch.compile disabled for exact operator attribution."
        )
    torch_compile_mode = (
        micro_batch_compile_mode(config.torch_compile_mode, config.num_micro_batches)
        if torch_compile_enabled
        else None
    )
    if num_cuda_devices > 0:
        device = f"cuda:{local_rank}" if is_distributed else "cuda:0"
    else:
        device = "cpu"

    completed_model = checkpointer.load_completed_model_if_available(
        device=device,
        precision=config.precision,
        force_run=config.force_run,
    )
    if completed_model is not None:
        checkpointer.close()
        return completed_model

    if is_main:
        print(f"Found {num_cuda_devices} CUDA devices; using {device}")
    base_model = build_model(config, device=device)
    base_model.train()
    if fsdp_enabled:
        if is_main:
            print(
                f"Using FSDP2 ({config.fsdp}, reshard_after_forward="
                f"{config.fsdp == 'zero3'}) across {world_size} ranks"
            )
        apply_fsdp(
            base_model,
            mode=config.fsdp,
            precision=config.precision,
            device=device,
            world_size=world_size,
        )
    model: torch.nn.Module = base_model

    if optimizer_builder is None:
        optimizer_builder = build_optimizer
    optimizer = optimizer_builder(
        base_model,
        config.optimizer_name,
        config.learning_rate,
        config.weight_decay,
        config.beta1,
        config.beta2,
    )

    micro_batch_size = config.batch_size // config.num_micro_batches
    train_batches: _IndexableBatches = create_batches(train_dataset, micro_batch_size)
    if config.batch_order_seed is not None:
        train_batches = PermutedBatches(train_batches, config.batch_order_seed)

    val_batches = {
        split: create_batches(val_dataset[split], micro_batch_size)
        for split in val_dataset.keys()
    }
    steps_per_epoch = len(train_batches) // config.num_micro_batches
    total_steps = int(config.num_epochs * steps_per_epoch)
    keep_checkpoint_steps = normalize_checkpoint_steps(config.keep_checkpoint_steps)
    out_of_range_steps = [step for step in keep_checkpoint_steps if step > total_steps]
    if out_of_range_steps:
        raise ValueError(
            "keep_checkpoint_steps cannot exceed total_steps="
            f"{total_steps}: {out_of_range_steps}"
        )
    end_step = total_steps
    if config.stop_at_step is not None:
        end_step = min(total_steps, config.stop_at_step)
    if config.fork_from_step is not None and config.fork_from_step >= end_step:
        raise ValueError(f"fork_from_step must be below the final step {end_step}.")
    if config.warmup_steps is not None:
        warmup_steps = config.warmup_steps
    else:
        warmup_steps = int(total_steps * config.warmup_percent)
    eval_steps = (total_steps // config.num_evals) + 1

    scheduler = build_scheduler(
        optimizer,
        lr_schedule=config.lr_schedule,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=config.min_lr_ratio,
        lr_dip=config.lr_dip,
    )
    run_config: dict[str, object] = {
        **asdict(config),
        "model_name": base_model.config.name,
        "model_config": base_model.config.to_dict(),
        "batch_size": config.batch_size,
        "num_epochs": float(config.num_epochs),
        "optim_lr": config.learning_rate,
        "total_steps": total_steps,
        "end_step": end_step,
        "warmup_steps_applied": warmup_steps,
        "num_train_sequences": effective_train_sequences,
        "train_tokens": train_tokens,
        "parameter_count": parameter_count(base_model),
        "run_name": run_name,
        "qk_norm": config.qk_norm,
        "tie_word_embeddings": config.tie_word_embeddings,
        "deterministic": config.deterministic,
        "torch_compile": torch_compile_enabled,
        "torch_compile_mode": torch_compile_mode,
        "fsdp": config.fsdp if fsdp_enabled else "none",
        "world_size": world_size,
        "checkpointing": checkpointer.mode,
        **precision_config(config.precision),
    }
    run_config["model_dir"] = str(run_config["model_dir"])
    if run_config["init_checkpoint_path"] is not None:
        run_config["init_checkpoint_path"] = str(run_config["init_checkpoint_path"])
    run_config["wandb_tags"] = list(config.wandb_tags)
    run_config["metrics_backend"] = config.resolved_metrics_backend
    run_config["metrics_project"] = config.resolved_metrics_project
    run_config["metrics_tags"] = list(config.metrics_tags or config.wandb_tags)
    run_config["metrics_group"] = config.resolved_metrics_group
    checkpointer.set_metadata(run_config)

    start_step = checkpointer.restore_if_available(
        base_model,
        optimizer,
        scheduler,
        total_steps,
    )
    resumed = start_step > 0
    source_checkpoint = checkpointer.latest_checkpoint if resumed else None
    if not resumed and config.fork_from_run is not None:
        start_step, source_checkpoint = restore_fork(
            config, base_model, optimizer, scheduler
        )

    ema = None
    if config.ema_decays:
        ema_state = None
        if source_checkpoint is not None:
            ema_state = source_checkpoint.get("ema_state")
            if ema_state is not None and not all(
                f"{decay:g}" in ema_state for decay in config.ema_decays
            ):
                ema_state = None
            if ema_state is None and resumed:
                raise ValueError(
                    "Cannot resume: the checkpoint has no matching EMA state."
                )
        ema = ParameterEMA(list(base_model.parameters()), config.ema_decays, ema_state)

    training_loss = CausalLMTrainingLoss(model)
    compile_cache = None
    if torch_compile_enabled:
        assert not fsdp_enabled
        compile_cache = CompileCache(
            COMPILE_CACHE_DIR,
            dict(
                model_config=base_model.config.to_dict(),
                model_builder=config.model_builder,
                model_builder_kwargs=config.model_builder_kwargs,
                precision=config.precision,
                dropout=config.dropout,
                micro_batch_shape=list(train_batches[0].shape),
                mode=torch_compile_mode,
                provenance=compiler_provenance,
            ),
        )
        if is_main:
            print(
                f"Compiling training loss with torch.compile(mode={torch_compile_mode!r})"
            )
        if compiler_provenance:
            from trainxray.compiler import compile_with_provenance

            training_loss = compile_with_provenance(training_loss, torch_compile_mode)
        else:
            training_loss = torch.compile(training_loss, mode=torch_compile_mode)

    tracker_config = (
        config
        if is_main
        else replace(config, metrics_backend="none", wandb_online=None)
    )
    tracker = start_metric_tracker(
        tracker_config,
        name=run_name,
        metadata=run_config,
        output=metrics_output if is_main else None,
        checkpointer=checkpointer,
        cleanup=cleanup,
    )

    last_completed_step = start_step
    completed_training = start_step >= end_step
    interrupted = False
    first_step_seconds = None

    try:
        rms_context = (
            ModuleRMS(base_model, config.module_rms_every)
            if diagnostics_enabled and config.module_rms_every is not None
            else nullcontext()
        )
        sharpness = (
            HessianSharpness(
                config.sharpness, base_model, optimizer, lambda: heldout_rows(config)
            )
            if tracking_enabled and config.sharpness is not None
            else None
        )
        training_loop_start_time = time.perf_counter()
        profiler_context = (
            training_profiler(
                model_save_path,
                device,
                wait=config.profile_wait_steps,
                warmup=config.profile_warmup_steps,
                active=config.profile_active_steps,
                detailed=config.profile_detailed,
                with_stack=config.profile_with_stack,
            )
            if config.profile
            else nullcontext()
        )
        with (
            checkpointer.capture_interrupts() as interrupt_state,
            profiler_context as profiler,
            TrainingTimeline(device) as timeline,
            OperatorCapture(base_model, device) as operator_capture,
            rms_context as module_rms,
        ):
            for step in range(start_step, end_step):
                timeline.begin_step(step)
                step_start_time = time.perf_counter()
                if module_rms is not None:
                    module_rms.begin_step(step)
                current_loss_tensor = None
                input_ids = None
                for micro_batch in range(config.num_micro_batches):
                    batch_idx = (step * config.num_micro_batches + micro_batch) % len(
                        train_batches
                    )
                    timeline.phase("data_to_device")
                    batch = train_batches[batch_idx]
                    local_batch = (
                        torch.tensor_split(batch, world_size, dim=0)[rank]
                        if world_size > 1
                        else batch
                    )
                    input_ids = local_batch.to(device, non_blocking=True)
                    if (
                        isinstance(base_model, FSDPModule)
                        and config.num_micro_batches > 1
                    ):
                        base_model.set_requires_gradient_sync(
                            micro_batch == config.num_micro_batches - 1
                        )
                    if torch_compile_enabled and hasattr(
                        torch.compiler,
                        "cudagraph_mark_step_begin",
                    ):
                        torch.compiler.cudagraph_mark_step_begin()
                    timeline.phase("forward_loss")
                    with autocast_context(config.precision, device=device):
                        loss = training_loss(input_ids)
                    timeline.phase("loss_accumulation")
                    loss = loss / config.num_micro_batches
                    detached_loss = loss.detach().clone()
                    if current_loss_tensor is None:
                        current_loss_tensor = detached_loss
                    else:
                        current_loss_tensor = current_loss_tensor + detached_loss
                    timeline.phase("backward")
                    loss.backward()

                timeline.phase("gradient_processing")
                assert input_ids is not None and current_loss_tensor is not None
                diagnostics = module_rms.measure() if module_rms is not None else {}
                if sharpness is not None:
                    diagnostics.update(
                        sharpness.measure(step, input_ids, current_loss_tensor)
                    )

                if config.grad_norm is not None or config.fail_on_nonfinite:
                    torch.nn.utils.clip_grad_norm_(
                        base_model.parameters(),
                        max_norm=config.grad_norm
                        if config.grad_norm is not None
                        else float("inf"),
                        error_if_nonfinite=config.fail_on_nonfinite,
                    )

                timeline.phase("optimizer")
                checkpointer.wait_for_pending_copy()
                optimizer.step()
                scheduler.step()
                if ema is not None:
                    ema.update()
                # Save after the first update, and at the end for any
                # recompiles (MoE capacities change as routing settles).
                if compile_cache is not None and step in (start_step, end_step - 1):
                    compile_cache.save()

                timeline.phase("logging_eval_checkpoint")
                completed_steps = step + 1
                last_completed_step = completed_steps
                completed_training = completed_steps >= end_step

                is_eval_step = (step + 1) % eval_steps == 0 or step == end_step - 1
                if is_distributed:
                    dist.all_reduce(current_loss_tensor, op=dist.ReduceOp.AVG)
                current_loss = None
                if tracking_enabled or (is_main and is_eval_step):
                    current_loss = current_loss_tensor.item()

                if tracking_enabled:
                    tracker.log(
                        {
                            "train_loss": current_loss,
                            "learning_rate": scheduler.get_last_lr()[0],
                            "step": step,
                            "progress": completed_steps / total_steps,
                            **diagnostics,
                        },
                        step=step,
                        event="train",
                    )

                optimizer.zero_grad()

                if is_eval_step:
                    stats = {}
                    elapsed_seconds = time.perf_counter() - training_loop_start_time
                    steps_this_run = completed_steps - start_step
                    steps_per_second = steps_this_run / max(elapsed_seconds, 1e-12)
                    eta_seconds = (end_step - completed_steps) / max(
                        steps_per_second,
                        1e-12,
                    )
                    print_str = (
                        f"Step {step + 1}/{end_step}, "
                        f"Progress: {(step + 1) / end_step:.2%}, "
                        f"Loss: {0.0 if current_loss is None else current_loss:.6f}, "
                        f"Elapsed: {format_duration(elapsed_seconds)}, "
                        f"ETA: {format_duration(eta_seconds)}"
                    )
                    for split in val_dataset.keys():
                        val_loss = evaluate(
                            model,
                            val_batches[split],
                            config=config,
                            device=device,
                        )
                        stats[f"{split}_loss"] = val_loss.item()
                        print_str += f", {split} Loss: {val_loss.item():.6f}"
                        if ema is not None:
                            ema_losses = ema.evaluate(
                                model, val_batches[split], config=config, device=device
                            )
                            for decay, ema_loss in ema_losses.items():
                                stats[f"{split}_ema{decay:g}_loss"] = ema_loss
                                print_str += f", {split} EMA{decay:g}: {ema_loss:.6f}"
                    if is_main:
                        print(print_str)
                    tracker.log(stats, step=step, event="eval")

                stop_requested = interrupt_state.stop_requested
                if is_distributed:
                    stop_flag = torch.tensor(
                        1 if stop_requested else 0, dtype=torch.int64, device=device
                    )
                    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                    stop_requested = bool(stop_flag.item())
                    interrupt_state.stop_requested = stop_requested

                checkpoint_saved = checkpointer.maybe_save_training_checkpoint(
                    completed_steps=completed_steps,
                    total_steps=end_step,
                    model=base_model,
                    optimizer=optimizer,
                    metrics_run=tracker.checkpoint_state,
                    force=stop_requested,
                    extra_state=None
                    if ema is None
                    else {"ema_state": ema.state_dict()},
                )
                if first_step_seconds is None:
                    first_step_seconds = time.perf_counter() - step_start_time
                timeline.end_step()
                operator_capture.step()
                if profiler is not None:
                    profiler.step()

                if stop_requested:
                    interrupted = True
                    if is_main:
                        checkpointer.report_interrupted(
                            interrupt_state,
                            completed_steps=completed_steps,
                            total_steps=end_step,
                            checkpoint_saved=checkpoint_saved,
                        )
                    break
    finally:
        checkpointer.close()

    checkpointer.save_final_model(
        base_model,
        completed_training=completed_training,
        last_completed_step=last_completed_step,
        total_steps=end_step,
    )

    train_end_time = time.perf_counter()
    first_step_seconds = 0.0 if first_step_seconds is None else first_step_seconds
    training_seconds = train_end_time - training_loop_start_time
    timing_stats = {
        "timing/startup_seconds": training_loop_start_time - train_start_time,
        "timing/first_step_seconds": first_step_seconds,
        "timing/training_seconds": training_seconds,
        "timing/steady_training_seconds": max(
            0.0,
            training_seconds - first_step_seconds,
        ),
        "timing/total_seconds": train_end_time - train_start_time,
        "timing/completed_steps": last_completed_step - start_step,
    }
    if is_main:
        print(
            "Timing summary: "
            f"startup={timing_stats['timing/startup_seconds']:.2f}s, "
            f"first_step={timing_stats['timing/first_step_seconds']:.2f}s, "
            f"training={timing_stats['timing/training_seconds']:.2f}s, "
            f"total={timing_stats['timing/total_seconds']:.2f}s"
        )
    tracker.finish(
        timing_stats,
        step=max(last_completed_step - 1, 0),
        interrupted=interrupted,
    )

    if interrupted and raise_on_interrupt:
        raise KeyboardInterrupt
    return base_model
