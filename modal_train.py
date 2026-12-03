from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, Literal, TypedDict
from uuid import uuid4

import modal

from metrics.backends.trackio import import_metrics
from metrics.tracker import format_metrics_group
from modal_utils import (
    DEFAULT_WANDB_SECRET_NAME,
    MODAL_DATA_DIR,
    MODAL_ENVIRONMENT,
    MODAL_MODEL_DIR,
    MODAL_SHARED_DATASETS_DIR,
    MODAL_USER_DATASETS_DIR,
    VOLUME_MOUNTS,
    VOLUME_NAME,
    app,
    build_image,
    secrets,
    timestamped_modal_app_name,
    user_volume,
)

if TYPE_CHECKING:
    from train import TrainConfig


DEFAULT_MODAL_GPU = "H100"
METRICS_VOLUME_DIR = PurePosixPath("/metrics")


class _ModalTrainingJobFields(TypedDict):
    job_index: int
    modal_call_id: str | None
    modal_app_name: str | None
    run_name_suffix: str | None
    gpu: str
    environment: str
    detached: bool
    max_parallel_runs: int


class ModalTrainingJob(_ModalTrainingJobFields, total=False):
    run_name: str | None
    metrics_group: str | None
    skipped: Literal[True]


class _ModalTrainingResult(TypedDict):
    gpu: str
    environment: str
    elapsed_seconds: float
    default_data_dir: str
    user_data_dir: str
    model_dir: str


def _metrics_volume_path(call_id: str) -> PurePosixPath:
    if not re.fullmatch(r"fc-[A-Za-z0-9]+", call_id):
        raise ValueError(f"Invalid Modal function call ID: {call_id!r}.")
    return METRICS_VOLUME_DIR / call_id


def modal_metrics_output(config: TrainConfig) -> Path | None:
    if config.resolved_metrics_backend != "trackio":
        return None
    call_id = modal.current_function_call_id()
    if call_id is None:
        raise RuntimeError("Metric export requires a Modal function call ID.")
    # Every retry writes its own file. Trackio deduplicates repeated metric IDs.
    directory = _metrics_volume_path(call_id).relative_to("/")
    return Path(MODAL_DATA_DIR, directory, f"{uuid4().hex}.jsonl")


def sync_modal_metrics(
    call_id: str, *, environment_name: str = MODAL_ENVIRONMENT
) -> int:
    """Import persisted metrics for a finished call, including detached runs."""
    remote_dir = _metrics_volume_path(call_id)
    volume = modal.Volume.from_name(VOLUME_NAME, environment_name=environment_name)
    try:
        entries = volume.listdir(str(remote_dir))
    except FileNotFoundError:
        entries = []
    count = 0
    for entry in sorted(entries, key=lambda entry: entry.path):
        if not entry.path.endswith(".jsonl"):
            continue
        with TemporaryFile() as fragment:
            for chunk in volume.read_file(entry.path):
                fragment.write(chunk)
            fragment.seek(0)
            count += import_metrics(fragment)
    if count:
        print(f"Trackio metrics for {call_id}: {count:,} records processed.")
    else:
        print(f"No Trackio metrics found for {call_id} in {environment_name!r}.")
    return count


def wait_for_modal_metrics(call_id: str, *, environment_name: str) -> None:
    modal.FunctionCall.from_id(call_id).get()
    sync_modal_metrics(call_id, environment_name=environment_name)


def _print_launched_training_jobs(jobs: Sequence[ModalTrainingJob]) -> None:
    launched_jobs = [job for job in jobs if not job.get("skipped")]
    if launched_jobs:
        first_job = launched_jobs[0]
        print(
            f"Launched {len(launched_jobs)} Modal training job(s) "
            f"app={first_job['modal_app_name']!r} "
            f"environment={first_job['environment']!r} gpu={first_job['gpu']!r} "
            f"detached={first_job['detached']} "
            f"max_parallel_runs={first_job['max_parallel_runs']}."
        )
    else:
        print("No Modal training jobs launched; all requested models already exist.")
    for job in jobs:
        if job.get("skipped"):
            print(
                f"  job {job['job_index']}: skipped existing model {job['run_name']!r}"
            )
            continue
        suffix = job["run_name_suffix"]
        if suffix is None:
            suffix = "(none)"
        group = job.get("metrics_group")
        group_part = f" group={group!r}" if group else ""
        print(
            f"  job {job['job_index']}: call_id={job['modal_call_id']} "
            f"run_name_suffix={suffix!r}{group_part}",
            flush=True,
        )


def _model_volume_path(checkpoint_name: str) -> str:
    relative_model_dir = PurePosixPath(MODAL_MODEL_DIR).relative_to(
        PurePosixPath(MODAL_DATA_DIR)
    )
    return str(PurePosixPath("/") / relative_model_dir / checkpoint_name)


def _completed_model_exists(config: "TrainConfig") -> tuple[bool, str | None]:
    if config.force_run or not config.save_model:
        return False, None

    from model_io import CONFIG_FILENAME, WEIGHTS_FILENAME
    from train import checked_train_config, training_checkpoint_name, training_run_name

    try:
        config = checked_train_config(config)
        run_name = training_run_name(config)
        checkpoint_name = training_checkpoint_name(config)
        entries = user_volume.listdir(_model_volume_path(checkpoint_name))
    except Exception as exc:
        print(f"Could not preflight completed model check locally: {exc}")
        return False, None

    filenames = {PurePosixPath(entry.path).name for entry in entries}
    return {CONFIG_FILENAME, WEIGHTS_FILENAME}.issubset(filenames), run_name


@app.function(
    image=build_image(),
    volumes=VOLUME_MOUNTS,
    secrets=secrets(),
    gpu=DEFAULT_MODAL_GPU,
    max_containers=1,
    retries=modal.Retries(initial_delay=0.0, max_retries=10),
    timeout=24 * 60 * 60,
)
def _run_training(
    config: "TrainConfig",
    requested_gpu: str,
    requested_environment: str,
) -> _ModalTrainingResult:
    from train import TrainConfig, train

    if not isinstance(config, TrainConfig):
        raise TypeError(f"config must be a TrainConfig, got {type(config).__name__}.")

    config = replace(config, model_dir=str(MODAL_MODEL_DIR))
    if config.resolved_metrics_backend == "wandb" and not os.environ.get(
        "WANDB_API_KEY"
    ):
        raise RuntimeError(
            "This Modal TrainConfig selects W&B, but WANDB_API_KEY is "
            "not set in the container. Create a Modal secret containing "
            f"WANDB_API_KEY named `{DEFAULT_WANDB_SECRET_NAME}`. For example: "
            f"`uv run modal secret create --force {DEFAULT_WANDB_SECRET_NAME} "
            "WANDB_API_KEY=YOUR_WANDB_API_KEY`."
        )
    try:
        start_time = time.perf_counter()
        train(config, metrics_output=modal_metrics_output(config))
        elapsed_seconds = time.perf_counter() - start_time
        return {
            "gpu": requested_gpu,
            "environment": requested_environment,
            "elapsed_seconds": elapsed_seconds,
            "default_data_dir": str(MODAL_SHARED_DATASETS_DIR),
            "user_data_dir": str(MODAL_USER_DATASETS_DIR),
            "model_dir": str(MODAL_MODEL_DIR),
        }
    finally:
        user_volume.commit()


def _estimated_optimizer_steps(config: "TrainConfig") -> int:
    if config.stop_at_step is not None:
        return config.stop_at_step
    return max(1, config.num_train_sequences // max(1, config.batch_size))


def _should_run_local_cupti(config: "TrainConfig") -> bool:
    import torch

    if config.cupti_profile is False or config.profile:
        return False
    steps = _estimated_optimizer_steps(config)
    if config.cupti_profile is True:
        if (
            config.cupti_mode == "full"
            and config.cupti_max_steps is not None
            and steps > config.cupti_max_steps
        ):
            print(
                f"Warning: forcing continuous full CUPTI capture for ~{steps} steps "
                f"(exceeds cupti_max_steps={config.cupti_max_steps}); raw trace files "
                "may grow large.",
                file=sys.stderr,
            )
        return True
    if torch.cuda.device_count() < 1:
        return False
    if (
        config.cupti_mode == "full"
        and config.cupti_max_steps is not None
        and steps > config.cupti_max_steps
    ):
        print(
            f"Skipping auto full CUPTI capture for ~{steps} steps "
            f"(exceeds cupti_max_steps={config.cupti_max_steps}). Set "
            "cupti_mode='flight', stop_at_step<=cupti_max_steps, or "
            "cupti_profile=True to force.",
            file=sys.stderr,
        )
        return False
    return True


def _run_local_training_with_cupti(
    config: "TrainConfig",
    *,
    job_index: int,
    total_jobs: int,
) -> None:
    from metrics.tracker import PROFILE_TRACKIO_PROJECT
    from profile.cupti import capture
    from profile.tracking import ProfileMetricsOptions
    from train import checked_train_config, training_run_name
    from utils import REPO_ROOT

    checked = checked_train_config(config)
    run_name = training_run_name(checked)
    if checked.cupti_output_dir is not None:
        base_dir = Path(checked.cupti_output_dir)
        output_dir = (
            base_dir / f"{job_index:02d}-{run_name}" if total_jobs > 1 else base_dir
        )
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = (
            REPO_ROOT / "results" / "profiling" / "cupti" / f"{run_name}-{stamp}"
        )

    metrics_options = ProfileMetricsOptions(
        backend=checked.resolved_metrics_backend,
        project=PROFILE_TRACKIO_PROJECT,
        name=run_name,
        group="cupti",
        tags=checked.metrics_tags or checked.wandb_tags,
        wandb_entity=checked.wandb_entity,
    )
    child_config = replace(checked, profile=False)
    with tempfile.TemporaryDirectory(prefix="cupti-train-") as tmpdir:
        config_path = Path(tmpdir) / "config.pkl"
        config_path.write_bytes(pickle.dumps(child_config))
        returncode = capture(
            [sys.executable, "-m", "profile.cupti_train", str(config_path)],
            output_dir,
            layers=checked.cupti_layers,
            cpu_rate=checked.cupti_cpu_rate,
            operators=checked.cupti_operators,
            provenance=checked.cupti_provenance,
            metrics=metrics_options,
            mode=checked.cupti_mode,
        )
    if returncode in (130, 143, -2, -15):
        raise KeyboardInterrupt
    summary_path = output_dir / "summary.json"
    if returncode in (3, 4) and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("workload_returncode") == 0:
            print(
                f"Warning: training completed, but CUPTI capture reported status "
                f"{returncode} (inspect {summary_path}).",
                file=sys.stderr,
            )
            return
    if returncode != 0:
        raise RuntimeError(
            f"Local CUPTI training job failed with exit code {returncode} "
            f"(capture: {output_dir})."
        )


def _estimated_optimizer_steps(config: "TrainConfig") -> int:
    if config.stop_at_step is not None:
        return config.stop_at_step
    return max(1, config.num_train_sequences // max(1, config.batch_size))


def _should_run_local_cupti(config: "TrainConfig") -> bool:
    import torch

    if config.cupti_profile is False or config.profile:
        return False
    steps = _estimated_optimizer_steps(config)
    if config.cupti_profile is True:
        if (
            config.cupti_mode == "full"
            and config.cupti_max_steps is not None
            and steps > config.cupti_max_steps
        ):
            print(
                f"Warning: forcing continuous full CUPTI capture for ~{steps} steps "
                f"(exceeds cupti_max_steps={config.cupti_max_steps}); raw trace files "
                "may grow large.",
                file=sys.stderr,
            )
        return True
    if torch.cuda.device_count() < 1:
        return False
    if (
        config.cupti_mode == "full"
        and config.cupti_max_steps is not None
        and steps > config.cupti_max_steps
    ):
        print(
            f"Skipping auto full CUPTI capture for ~{steps} steps "
            f"(exceeds cupti_max_steps={config.cupti_max_steps}). Set "
            "cupti_mode='flight', stop_at_step<=cupti_max_steps, or "
            "cupti_profile=True to force.",
            file=sys.stderr,
        )
        return False
    return True


def _run_local_training_with_cupti(
    config: "TrainConfig",
    *,
    job_index: int,
    total_jobs: int,
) -> None:
    from metrics.tracker import PROFILE_TRACKIO_PROJECT
    from profile.cupti import capture
    from profile.tracking import ProfileMetricsOptions
    from train import checked_train_config, training_run_name
    from utils import REPO_ROOT

    checked = checked_train_config(config)
    run_name = training_run_name(checked)
    if checked.cupti_output_dir is not None:
        base_dir = Path(checked.cupti_output_dir)
        output_dir = (
            base_dir / f"{job_index:02d}-{run_name}" if total_jobs > 1 else base_dir
        )
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = (
            REPO_ROOT / "results" / "profiling" / "cupti" / f"{run_name}-{stamp}"
        )

    metrics_options = ProfileMetricsOptions(
        backend=checked.resolved_metrics_backend,
        project=PROFILE_TRACKIO_PROJECT,
        name=run_name,
        group="cupti",
        tags=checked.metrics_tags or checked.wandb_tags,
        wandb_entity=checked.wandb_entity,
    )
    child_config = replace(checked, profile=False)
    with tempfile.TemporaryDirectory(prefix="cupti-train-") as tmpdir:
        config_path = Path(tmpdir) / "config.pkl"
        config_path.write_bytes(pickle.dumps(child_config))
        returncode = capture(
            [sys.executable, "-m", "profile.cupti_train", str(config_path)],
            output_dir,
            layers=checked.cupti_layers,
            cpu_rate=checked.cupti_cpu_rate,
            operators=checked.cupti_operators,
            provenance=checked.cupti_provenance,
            metrics=metrics_options,
            mode=checked.cupti_mode,
        )
    if returncode in (130, 143, -2, -15):
        raise KeyboardInterrupt
    summary_path = output_dir / "summary.json"
    if returncode in (3, 4) and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("workload_returncode") == 0:
            print(
                f"Warning: training completed, but CUPTI capture reported status "
                f"{returncode} (inspect {summary_path}).",
                file=sys.stderr,
            )
            return
    if returncode != 0:
        raise RuntimeError(
            f"Local CUPTI training job failed with exit code {returncode} "
            f"(capture: {output_dir})."
        )


def _normalize_launch_configs(
    configs: Sequence["TrainConfig"] | Mapping[str, Sequence["TrainConfig"]],
    *,
    group: str | None = None,
    run_env: Literal["local", "modal"],
) -> list["TrainConfig"]:
    """Flatten grouped or flat launch configs and prefix metrics_group with run_env."""
    normalized: list[TrainConfig] = []
    if isinstance(configs, Mapping):
        if group is not None:
            raise ValueError(
                "Pass either a mapping of group -> configs or group=..., not both."
            )
        for group_name, group_configs in configs.items():
            if not isinstance(group_name, str) or not group_name.strip():
                raise ValueError(
                    f"Experiment group name must be a non-empty string, got {group_name!r}."
                )
            if not isinstance(group_configs, Sequence) or isinstance(
                group_configs, (str, bytes)
            ):
                raise TypeError(
                    f"Group {group_name!r} must map to a sequence of TrainConfig."
                )
            for cfg in group_configs:
                base_group = (
                    cfg.metrics_group if cfg.metrics_group is not None else group_name
                )
                normalized.append(
                    replace(
                        cfg,
                        metrics_group=format_metrics_group(base_group, env=run_env),
                    )
                )
    elif isinstance(configs, Sequence) and not isinstance(configs, (str, bytes)):
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError(
                f"Experiment group name must be a non-empty string, got {group!r}."
            )
        for cfg in configs:
            base_group = cfg.metrics_group if cfg.metrics_group is not None else group
            normalized.append(
                replace(
                    cfg,
                    metrics_group=format_metrics_group(base_group, env=run_env),
                )
            )
    else:
        raise TypeError(
            "launch_training_jobs expects a sequence of TrainConfig or a mapping of group -> configs."
        )

    if not normalized:
        raise ValueError("launch_training_jobs requires at least one TrainConfig.")
    return normalized


def launch_training_jobs(
    configs: Sequence["TrainConfig"] | Mapping[str, Sequence["TrainConfig"]],
    *,
    group: str | None = None,
    gpu: str = DEFAULT_MODAL_GPU,
    environment_name: str = MODAL_ENVIRONMENT,
    max_parallel_runs: int | None = None,
    wait_for_metrics: bool = True,
    local: bool = False,
) -> list[ModalTrainingJob]:
    """Submit Modal jobs or run the configs synchronously on local CUDA.

    The returned list contains Modal job records and is empty for local runs.
    """
    normalized_configs = _normalize_launch_configs(
        configs,
        group=group,
        run_env="local" if local else "modal",
    )
    if local:
        import torch

        from train import train

        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU detected for local training.")
        for job_index, config in enumerate(normalized_configs, start=1):
            new_config = replace(config, **{"batch_size": 32})
            print(
                f"Running local training job {job_index}/{len(normalized_configs)}.",
                flush=True,
            )
            if _should_run_local_cupti(new_config):
                _run_local_training_with_cupti(
                    new_config,
                    job_index=job_index,
                    total_jobs=len(normalized_configs),
                )
            else:
                train(new_config, raise_on_interrupt=True)
        return []

    if max_parallel_runs is None:
        max_parallel_runs = len(normalized_configs)
    if max_parallel_runs < 1:
        raise ValueError(
            f"max_parallel_runs must be positive, got {max_parallel_runs}."
        )

    jobs: list[ModalTrainingJob] = []
    pending_configs = []
    for job_index, config in enumerate(normalized_configs):
        exists, run_name = _completed_model_exists(config)
        if exists:
            jobs.append(
                {
                    "job_index": job_index,
                    "modal_call_id": None,
                    "modal_app_name": None,
                    "run_name": run_name,
                    "run_name_suffix": config.run_name_suffix,
                    "metrics_group": config.metrics_group,
                    "gpu": gpu,
                    "environment": environment_name,
                    "detached": False,
                    "max_parallel_runs": max_parallel_runs,
                    "skipped": True,
                }
            )
        else:
            pending_configs.append((job_index, config))

    if not pending_configs:
        _print_launched_training_jobs(jobs)
        return jobs

    modal_app_name = timestamped_modal_app_name()
    metrics_calls = []
    with modal.enable_output():
        with app.run(
            name=modal_app_name,
            detach=True,
            environment_name=environment_name,
        ):
            remote_training = _run_training.with_options(
                gpu=gpu,
                env={
                    "DL_ALCHEMY_MODAL_ENVIRONMENT": environment_name,
                    "MODAL_ENVIRONMENT": environment_name,
                },
                secrets=secrets(
                    include_wandb=any(
                        config.resolved_metrics_backend == "wandb"
                        for _, config in pending_configs
                    )
                ),
                max_containers=max_parallel_runs,
            )

            for job_index, config in pending_configs:
                call = remote_training.spawn(
                    config,
                    requested_gpu=gpu,
                    requested_environment=environment_name,
                )
                if config.resolved_metrics_backend == "trackio":
                    metrics_calls.append(call.object_id)
                jobs.append(
                    {
                        "job_index": job_index,
                        "modal_call_id": call.object_id,
                        "modal_app_name": modal_app_name,
                        "run_name_suffix": config.run_name_suffix,
                        "metrics_group": config.metrics_group,
                        "gpu": gpu,
                        "environment": environment_name,
                        "detached": True,
                        "max_parallel_runs": max_parallel_runs,
                    }
                )
            jobs.sort(key=lambda job: job["job_index"])
            _print_launched_training_jobs(jobs)
            if wait_for_metrics:
                first_error = None
                for call_id in metrics_calls:
                    try:
                        wait_for_modal_metrics(
                            call_id, environment_name=environment_name
                        )
                    except Exception as exc:
                        print(f"Could not finish metrics sync for {call_id}: {exc}")
                        if first_error is None:
                            first_error = exc
                if first_error is not None:
                    raise first_error
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge completed Modal runs into local Trackio."
    )
    parser.add_argument("call_ids", nargs="+", metavar="CALL_ID")
    parser.add_argument("--environment", default=MODAL_ENVIRONMENT)
    args = parser.parse_args()
    for call_id in args.call_ids:
        sync_modal_metrics(call_id, environment_name=args.environment)
