"""Profile synthetic training steps using the project's existing model and SDPA.

Run from the repository root: python -m profiling.benchmark --help
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from trainxray.tracking import (
    add_metrics_cli_args,
    options_from_args,
    publish_benchmark,
)

from metrics.tracker import PROFILE_TRACKIO_PROJECT
from model_config import MODEL_CONFIGS, VALID_PRECISIONS
from optimizers import build_optimizer
from train import CausalLMTrainingLoss, TrainConfig, build_model
from utils import REPO_ROOT, WANDB_ENTITY, autocast_context


def profile_training(
    config: TrainConfig,
    output_dir: Path,
    *,
    device: str = "cuda",
    sequence_length: int = 1024,
    warmup_steps: int = 3,
    measure_steps: int = 10,
    profile_steps: int = 3,
    compile_model: bool = False,
    detailed: bool = False,
) -> dict[str, Any]:
    """Export profiling artifacts; never load data or start W&B/checkpointing.

    The latency measurement runs before, and outside, profiler collection.
    Each step includes one batch, backward, gradient clipping, and an update.
    """
    for name, value in (
        ("batch_size", config.batch_size),
        ("warmup_steps", warmup_steps),
        ("measure_steps", measure_steps),
        ("profile_steps", profile_steps),
    ):
        if value < 1:
            raise ValueError(f"{name} must be positive.")
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2 for next-token loss.")
    if config.num_micro_batches != 1:
        raise ValueError("num_micro_batches must be 1 for this profiling entry point.")
    target = torch.device(device)
    if target.type not in ("cuda", "cpu"):
        raise ValueError("device must be cpu or cuda.")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu for a smoke test.")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    model = build_model(config, device=target)
    model.train()
    if sequence_length > model.config.max_position_embeddings:
        raise ValueError("sequence_length must fit max_position_embeddings.")
    optimizer = build_optimizer(
        model,
        config.optimizer_name,
        config.learning_rate,
        config.weight_decay,
        config.beta1,
        config.beta2,
    )
    training_loss = CausalLMTrainingLoss(model)
    if compile_model:
        training_loss = torch.compile(training_loss, mode=config.torch_compile_mode)
    tokens = torch.randint(
        model.config.vocab_size,
        (config.batch_size, sequence_length),
        device=target,
    )

    def step() -> torch.Tensor:
        if compile_model and target.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        optimizer.zero_grad(set_to_none=True)
        with record_function("train/forward_loss"):
            with autocast_context(config.precision, device=target):
                loss = training_loss(tokens)
        with record_function("train/backward"):
            loss.backward()
        if config.grad_norm is not None:
            with record_function("train/clip_grad_norm"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm)
        with record_function("train/optimizer_step"):
            optimizer.step()
        return loss.detach()

    def synchronize() -> None:
        if target.type == "cuda":
            torch.cuda.synchronize(target)

    for _ in range(warmup_steps):
        step()
    synchronize()
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)
    start = time.perf_counter()
    for _ in range(measure_steps):
        last_loss = step()
    synchronize()
    elapsed = time.perf_counter() - start
    peak_allocated = (
        torch.cuda.max_memory_allocated(target) if target.type == "cuda" else None
    )
    peak_reserved = (
        torch.cuda.max_memory_reserved(target) if target.type == "cuda" else None
    )
    loss_value = float(last_loss)
    if not torch.isfinite(torch.tensor(loss_value)):
        raise FloatingPointError("Profiling produced a nonfinite training loss.")

    output_dir.mkdir(parents=True, exist_ok=False)
    activities = [ProfilerActivity.CPU]
    if target.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(
        activities=activities,
        record_shapes=detailed,
        profile_memory=detailed,
    ) as profiler:
        for _ in range(profile_steps):
            with record_function("train/step"):
                step()
            profiler.step()
        synchronize()
    profiler.export_chrome_trace(str(output_dir / "trace.json"))
    averages = profiler.key_averages(group_by_input_shape=detailed)
    tables = "CPU operators (self time)\n" + averages.table(
        sort_by="self_cpu_time_total",
        row_limit=40,
    )
    if target.type == "cuda":
        tables += "\nCUDA operators (self time)\n" + averages.table(
            sort_by="self_device_time_total",
            row_limit=40,
        )
    (output_dir / "operators.txt").write_text(tables)

    summary: dict[str, Any] = {
        "device": str(target),
        "gpu": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
        "compute_capability": list(torch.cuda.get_device_capability(target))
        if target.type == "cuda"
        else None,
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "cuda_version": torch.version.cuda,
        "model": model.config.to_dict(),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "batch_size": config.batch_size,
        "sequence_length": sequence_length,
        "precision": config.precision,
        "compiled": compile_model,
        "profile_detailed": detailed,
        "compile_mode": config.torch_compile_mode if compile_model else None,
        "optimizer": config.optimizer_name,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "grad_norm": config.grad_norm,
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "profile_steps": profile_steps,
        "mean_step_ms": 1000 * elapsed / measure_steps,
        "tokens_per_second": config.batch_size
        * sequence_length
        * measure_steps
        / elapsed,
        "last_loss": loss_value,
        "cuda_peak_allocated_bytes": peak_allocated,
        "cuda_peak_reserved_bytes": peak_reserved,
        "timing_scope": "Warmed-up synthetic training steps, outside profiler collection",
        "excluded": [
            "data loading",
            "evaluation",
            "W&B",
            "checkpoint I/O",
            "LR scheduling",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="d8")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--precision", choices=sorted(VALID_PRECISIONS), default="mp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=10)
    parser.add_argument("--profile-steps", type=int, default=3)
    parser.add_argument("--compile", action="store_true", dest="compile_model")
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Collect tensor shapes and memory events (higher overhead)",
    )
    parser.add_argument("--output", type=Path)
    add_metrics_cli_args(
        parser,
        default_backend="trackio",
        default_project=PROFILE_TRACKIO_PROJECT,
        default_wandb_entity=WANDB_ENTITY,
    )
    args = parser.parse_args()
    output = args.output or Path("results/profiling") / datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")
    config = TrainConfig(
        model_name=args.model,
        batch_size=args.batch_size,
        precision=args.precision,
        wandb_online=False,
        save_model=False,
        module_rms_every=None,
    )
    try:
        summary = profile_training(
            config,
            output,
            device=args.device,
            sequence_length=args.sequence_length,
            warmup_steps=args.warmup,
            measure_steps=args.measure_steps,
            profile_steps=args.profile_steps,
            compile_model=args.compile_model,
            detailed=args.detailed,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Mean step: {summary['mean_step_ms']:.3f} ms")
    print(f"Throughput: {summary['tokens_per_second']:,.0f} tokens/s")
    print(f"Artifacts: {output.resolve()}")
    metrics_options = options_from_args(args)
    if metrics_options.backend != "none":
        if metrics_options.backend == "trackio":
            os.environ.setdefault("TRACKIO_DIR", str(REPO_ROOT / "cache" / "trackio"))
        try:
            run_id = publish_benchmark(output, metrics_options)
            print(
                f"Metrics published ({metrics_options.backend}): "
                f"project={metrics_options.project} run_id={run_id}"
            )
        except Exception as exc:
            print(
                f"Warning: failed to publish benchmark metrics ({metrics_options.backend}): {exc}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
