"""Publish lightweight CUPTI and benchmark profile summaries to Trackio or W&B."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from metrics.tracker import (
    PROFILE_TRACKIO_PROJECT,
    MetricsBackend,
    open_metric_tracker,
)
from utils import WANDB_ENTITY

TOP_TABLE_LIMIT = 50
BENCHMARK_TABLE_LIMIT = 30
_OPERATOR_ROW_RE = re.compile(
    r"^\s*(.+?)\s{2,}([\d.]+%)\s+([\d.]+\S*)\s+([\d.]+%)\s+([\d.]+\S*)\s+.*?\s+(\d+)\s*(?:\[.*\])?\s*$"
)


@dataclass(frozen=True)
class ProfileMetricsOptions:
    backend: MetricsBackend = "none"
    project: str = PROFILE_TRACKIO_PROJECT
    name: str | None = None
    group: str | None = None
    tags: tuple[str, ...] = ()
    wandb_entity: str = WANDB_ENTITY


def add_metrics_cli_args(
    parser: argparse.ArgumentParser,
    *,
    default_backend: MetricsBackend = "trackio",
) -> None:
    """Register shared --metrics-* CLI options on a profile parser."""
    parser.add_argument(
        "--metrics-backend",
        choices=("none", "trackio", "wandb"),
        default=default_backend,
        help=f"Metrics backend for profile summaries (default: {default_backend})",
    )
    parser.add_argument(
        "--metrics-project",
        default=PROFILE_TRACKIO_PROJECT,
        help=f"Metrics project name (default: {PROFILE_TRACKIO_PROJECT})",
    )
    parser.add_argument(
        "--metrics-name",
        default=None,
        help="Run name in the metrics backend (default: output directory name)",
    )
    parser.add_argument(
        "--metrics-group",
        default=None,
        help="Optional run group in the metrics backend",
    )
    parser.add_argument(
        "--metrics-tag",
        action="append",
        default=[],
        dest="metrics_tags",
        help="Tag to attach to the metrics run (repeatable)",
    )
    parser.add_argument(
        "--wandb-entity",
        default=WANDB_ENTITY,
        help=f"W&B entity when --metrics-backend=wandb (default: {WANDB_ENTITY})",
    )


def options_from_args(args: argparse.Namespace) -> ProfileMetricsOptions:
    """Build ProfileMetricsOptions from parsed argparse arguments."""
    return ProfileMetricsOptions(
        backend=args.metrics_backend,
        project=args.metrics_project,
        name=args.metrics_name,
        group=args.metrics_group,
        tags=tuple(args.metrics_tags or ()),
        wandb_entity=args.wandb_entity,
    )


def _deterministic_run_id(backend: MetricsBackend, directory: Path) -> str | None:
    if backend != "trackio":
        return None
    return hashlib.sha256(str(directory.resolve()).encode("utf-8")).hexdigest()[:32]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _preferred_step_diagnostics(
    diagnostics: dict[str, Any],
) -> tuple[str | None, dict[str, Any] | None]:
    """Return the first GPU (or fallback CPU) step-level diagnostics block."""
    gpu_match: tuple[str, dict[str, Any]] | None = None
    cpu_match: tuple[str, dict[str, Any]] | None = None
    for key, value in diagnostics.items():
        if not isinstance(value, dict) or not key.endswith(" steps"):
            continue
        if "GPU stream boundaries" in key and gpu_match is None:
            gpu_match = (key, value)
        elif "CPU submission" in key and cpu_match is None:
            cpu_match = (key, value)
    return gpu_match or cpu_match or (None, None)


def _collect_step_series(
    layers: dict[str, Any],
    outlier_steps: set[int],
) -> list[tuple[int, dict[str, float | int]]]:
    intervals = layers.get("semantic_intervals")
    if not isinstance(intervals, list) or not intervals:
        return []

    has_gpu_timing = any(
        isinstance(item, dict) and item.get("timing") == "GPU stream boundaries"
        for item in intervals
    )
    preferred_timing = "GPU stream boundaries" if has_gpu_timing else "CPU submission"

    by_step: dict[int, dict[str, float | int]] = {}
    for item in intervals:
        if not isinstance(item, dict) or item.get("timing") != preferred_timing:
            continue
        step_val = item.get("step")
        if not isinstance(step_val, int):
            continue
        row = by_step.setdefault(step_val, {})
        kind = item.get("kind")
        duration = item.get("duration_ms")
        if kind == "step":
            if isinstance(duration, (int, float)):
                row["step/duration_ms"] = float(duration)
            busy = item.get("device_busy_ms")
            if isinstance(busy, (int, float)):
                row["step/gpu_busy_ms"] = float(busy)
                if isinstance(duration, (int, float)) and duration > 0:
                    row["step/gpu_busy_pct"] = 100.0 * float(busy) / float(duration)
        elif kind == "phase":
            phase_name = str(item.get("name") or "unknown")
            if isinstance(duration, (int, float)):
                key = f"step/phase/{phase_name}_ms"
                row[key] = float(row.get(key, 0.0)) + float(duration)

    series: list[tuple[int, dict[str, float | int]]] = []
    for step_num in sorted(by_step):
        metrics = by_step[step_num]
        metrics["step/is_straggler"] = 1 if step_num in outlier_steps else 0
        series.append((step_num, metrics))
    return series


def _cupti_config(
    resolved_dir: Path,
    summary: dict[str, Any],
    capture_meta: dict[str, Any] | None,
    options: ProfileMetricsOptions,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "source": "cupti",
        "capture_dir": str(resolved_dir),
        "summary_json": str(resolved_dir / "summary.json"),
        "valid_complete": bool(summary.get("valid_complete", False)),
        "analysis_complete": bool(summary.get("analysis_complete", True)),
        "capture_state": summary.get("capture_state"),
        "metrics_tags": list(options.tags),
    }
    for filename, key in (
        ("timeline.html", "timeline_html"),
        ("trace.pftrace.gz", "perfetto_trace"),
    ):
        candidate = resolved_dir / filename
        if candidate.is_file():
            config[key] = str(candidate)
    if capture_meta:
        for key in (
            "command",
            "layers",
            "operators",
            "provenance",
            "cpu_rate",
            "buffer_mb",
            "buffers",
            "flush_ms",
            "returncode",
        ):
            if key in capture_meta:
                config[key] = capture_meta[key]
    return config


def _cupti_summary_scalars(
    summary: dict[str, Any],
    capture_meta: dict[str, Any] | None,
    step_diag: dict[str, Any] | None,
) -> dict[str, float | int]:
    scalars: dict[str, float | int] = {
        "profile/valid_complete": int(bool(summary.get("valid_complete", False))),
        "profile/analysis_complete": int(bool(summary.get("analysis_complete", True))),
        "profile/event_count": int(summary.get("event_count") or 0),
    }
    if capture_meta and isinstance(
        capture_meta.get("workload_wall_seconds"), (int, float)
    ):
        scalars["profile/workload_wall_s"] = float(
            capture_meta["workload_wall_seconds"]
        )

    gpu_devices = summary.get("gpu_devices") or []
    if gpu_devices:
        busy_ms = sum(float(d.get("busy_ms") or 0.0) for d in gpu_devices)
        span_ms = max(float(d.get("activity_span_ms") or 0.0) for d in gpu_devices)
        gaps = sorted(
            float(g["duration_ms"])
            for d in gpu_devices
            for g in (d.get("gaps") or [])
            if isinstance(g, dict) and isinstance(g.get("duration_ms"), (int, float))
        )
        scalars["profile/gpu_busy_ms"] = busy_ms
        scalars["profile/gpu_span_ms"] = span_ms
        if span_ms > 0:
            scalars["profile/gpu_busy_pct"] = 100.0 * busy_ms / span_ms
        scalars["profile/gpu_gap_count"] = len(gaps)
        scalars["profile/gpu_gap_total_ms"] = sum(gaps)
        if gaps:
            scalars["profile/gpu_gap_p50_ms"] = _percentile(gaps, 50.0)
            scalars["profile/gpu_gap_p99_ms"] = _percentile(gaps, 99.0)
            scalars["profile/gpu_gap_max_ms"] = gaps[-1]

    native_status = summary.get("native_status") or []
    kernel_count = 0
    memcpy_count = 0
    memset_count = 0
    sync_count = 0
    dropped = 0
    starvation = 0
    parse_errors = 0
    for entry in native_status:
        status = entry.get("status") if isinstance(entry, dict) else None
        if not isinstance(status, dict):
            continue
        counts = status.get("counts") or {}
        kernel_count += int(counts.get("kernel") or 0)
        memcpy_count += int(counts.get("memcpy") or 0)
        memset_count += int(counts.get("memset") or 0)
        sync_count += int(counts.get("synchronization") or 0)
        dropped += int(status.get("dropped_records") or 0)
        starvation += int(status.get("buffer_starvation") or 0)
        parse_errors += int(status.get("parse_errors") or 0)
    scalars["profile/kernel_count"] = kernel_count
    scalars["profile/memcpy_count"] = memcpy_count
    scalars["profile/memset_count"] = memset_count
    scalars["profile/sync_count"] = sync_count
    scalars["profile/dropped_records"] = dropped
    scalars["profile/buffer_starvation"] = starvation
    scalars["profile/parse_errors"] = parse_errors

    sync_stats = summary.get("synchronization_stats") or []
    sync_only = [
        s
        for s in sync_stats
        if isinstance(s, dict) and s.get("kind") == "synchronization"
    ]
    sync_source = (
        sync_only if sync_only else [s for s in sync_stats if isinstance(s, dict)]
    )
    if sync_source:
        scalars["profile/sync_wait_ms"] = sum(
            float(s.get("without_gpu_overlap_ms") or s.get("wait_ms") or 0.0)
            for s in sync_source
        )

    if step_diag:
        if isinstance(step_diag.get("median_ms"), (int, float)):
            scalars["profile/step_median_ms"] = float(step_diag["median_ms"])
        if isinstance(step_diag.get("mad_ms"), (int, float)):
            scalars["profile/step_mad_ms"] = float(step_diag["mad_ms"])
        outliers = step_diag.get("outliers") or []
        scalars["profile/step_outlier_count"] = len(outliers)

    attribution = summary.get("attribution")
    if isinstance(attribution, dict):
        coverage = attribution.get("coverage")
        if isinstance(coverage, dict):
            frac = coverage.get("matched_kernel_fraction")
            if isinstance(frac, (int, float)):
                scalars["profile/attribution_coverage_pct"] = 100.0 * float(frac)
            if isinstance(coverage.get("matched_kernel_count"), int):
                scalars["profile/matched_kernel_count"] = coverage[
                    "matched_kernel_count"
                ]
            if isinstance(coverage.get("unmatched_kernel_count"), int):
                scalars["profile/unmatched_kernel_count"] = coverage[
                    "unmatched_kernel_count"
                ]

    return scalars


def _publish_cupti_tables(
    tracker: Any,
    summary: dict[str, Any],
    step_diag: dict[str, Any] | None,
    *,
    step: int,
) -> None:
    kernel_stats = summary.get("kernel_stats") or []
    if kernel_stats:
        top_kernels = sorted(
            (k for k in kernel_stats if isinstance(k, dict)),
            key=lambda k: float(k.get("total_ms") or 0.0),
            reverse=True,
        )[:TOP_TABLE_LIMIT]
        tracker.log_table(
            "profile/top_kernels",
            ["name", "device", "stream", "count", "total_ms", "p50_ms", "p99_ms"],
            [
                [
                    str(k.get("name") or ""),
                    k.get("device"),
                    k.get("stream"),
                    int(k.get("count") or 0),
                    round(float(k.get("total_ms") or 0.0), 4),
                    round(float(k.get("p50_ms") or 0.0), 4),
                    round(float(k.get("p99_ms") or 0.0), 4),
                ]
                for k in top_kernels
            ],
            step=step,
            event="table_top_kernels",
        )

    attribution = summary.get("attribution")
    if isinstance(attribution, dict):
        op_stats = attribution.get("operator_stats") or []
        if op_stats:
            top_ops = sorted(
                (o for o in op_stats if isinstance(o, dict)),
                key=lambda o: float(o.get("gpu_busy_ms") or o.get("cpu_ms") or 0.0),
                reverse=True,
            )[:TOP_TABLE_LIMIT]
            tracker.log_table(
                "profile/top_operators",
                [
                    "name",
                    "module_path",
                    "count",
                    "cpu_ms",
                    "gpu_busy_ms",
                    "kernel_count",
                ],
                [
                    [
                        str(o.get("name") or ""),
                        str(o.get("module_path") or ""),
                        int(o.get("count") or 0),
                        round(float(o.get("cpu_ms") or 0.0), 4),
                        round(float(o.get("gpu_busy_ms") or 0.0), 4),
                        int(o.get("kernel_count") or 0),
                    ]
                    for o in top_ops
                ],
                step=step,
                event="table_top_operators",
            )

        mod_stats = attribution.get("module_stats") or []
        if mod_stats:
            top_mods = sorted(
                (m for m in mod_stats if isinstance(m, dict)),
                key=lambda m: float(m.get("gpu_busy_ms") or m.get("cpu_ms") or 0.0),
                reverse=True,
            )[:TOP_TABLE_LIMIT]
            tracker.log_table(
                "profile/top_modules",
                ["module_path", "module_type", "gpu_busy_ms", "cpu_ms", "kernel_count"],
                [
                    [
                        str(m.get("module_path") or ""),
                        str(m.get("module_type") or ""),
                        round(float(m.get("gpu_busy_ms") or 0.0), 4),
                        round(float(m.get("cpu_ms") or 0.0), 4),
                        int(m.get("kernel_count") or 0),
                    ]
                    for m in top_mods
                ],
                step=step,
                event="table_top_modules",
            )

    outliers = (step_diag or {}).get("outliers") or []
    if outliers and step_diag is not None:
        median_ms = float(step_diag.get("median_ms") or 0.0)
        threshold_ms = float(step_diag.get("threshold_ms") or 0.0)
        tracker.log_table(
            "profile/straggler_steps",
            ["step", "timing", "duration_ms", "median_ms", "threshold_ms"],
            [
                [
                    o.get("step"),
                    str(o.get("timing") or ""),
                    round(float(o.get("duration_ms") or 0.0), 4),
                    round(median_ms, 4),
                    round(threshold_ms, 4),
                ]
                for o in outliers[:TOP_TABLE_LIMIT]
                if isinstance(o, dict)
            ],
            step=step,
            event="table_straggler_steps",
        )


def _emit_cupti_alerts(
    tracker: Any,
    summary: dict[str, Any],
    scalars: dict[str, float | int],
    step_diag: dict[str, Any] | None,
    *,
    final_step: int,
) -> None:
    if not summary.get("valid_complete", False):
        issues = summary.get("health_issues") or []
        issue_text = (
            "; ".join(str(i) for i in issues[:5]) or "See summary.json health_issues"
        )
        tracker.alert(
            title="CUPTI capture incomplete/invalid",
            text=issue_text,
            level="error",
            step=final_step,
            alert_id="invalid_capture",
        )

    dropped = int(scalars.get("profile/dropped_records", 0))
    starvation = int(scalars.get("profile/buffer_starvation", 0))
    if dropped > 0 or starvation > 0:
        tracker.alert(
            title="CUPTI collector drops/starvation",
            text=f"dropped_records={dropped}, buffer_starvation={starvation}",
            level="warn",
            step=final_step,
            alert_id="collector_drops",
        )

    if not summary.get("analysis_complete", True):
        tracker.alert(
            title="CUPTI detailed analysis incomplete",
            text="Check attribution/compiler_provenance health_issues in summary.json.",
            level="warn",
            step=final_step,
            alert_id="analysis_incomplete",
        )

    outliers = (step_diag or {}).get("outliers") or []
    steady_outliers = [
        o for o in outliers if isinstance(o, dict) and o.get("step") != 0
    ]
    if steady_outliers:
        preview = ", ".join(
            f"step {o.get('step')} ({float(o.get('duration_ms') or 0.0):.2f} ms)"
            for o in steady_outliers[:5]
        )
        tracker.alert(
            title="Steady-state step stragglers detected",
            text=f"{len(steady_outliers)} non-step-0 outlier(s): {preview}",
            level="warn",
            step=final_step,
            alert_id="straggler_steps",
        )


def publish_cupti_capture(
    capture_dir: Path,
    options: ProfileMetricsOptions,
) -> str | None:
    """Publish one CUPTI capture directory's lightweight summary to the metrics backend."""
    if options.backend == "none":
        return None
    resolved = capture_dir.resolve()
    summary_path = resolved / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"CUPTI summary.json not found: {summary_path}")
    summary = _read_json(summary_path)
    capture_path = resolved / "capture.json"
    capture_meta = _read_json(capture_path) if capture_path.is_file() else None

    raw_layers = summary.get("layers")
    layers: dict[str, Any] = raw_layers if isinstance(raw_layers, dict) else {}
    raw_diag = layers.get("iteration_phase_diagnostics")
    diagnostics: dict[str, Any] = raw_diag if isinstance(raw_diag, dict) else {}
    _, step_diag = _preferred_step_diagnostics(diagnostics)
    outlier_steps = {
        int(o["step"])
        for o in ((step_diag or {}).get("outliers") or [])
        if isinstance(o, dict) and isinstance(o.get("step"), int)
    }
    step_series = _collect_step_series(layers, outlier_steps)
    final_step = step_series[-1][0] if step_series else 0

    run_name = options.name or resolved.name
    group = options.group if options.group is not None else "cupti"
    config = _cupti_config(resolved, summary, capture_meta, options)
    scalars = _cupti_summary_scalars(summary, capture_meta, step_diag)

    tracker = open_metric_tracker(
        backend=options.backend,
        project=options.project,
        name=run_name,
        metadata=config,
        tags=options.tags,
        group=group,
        wandb_entity=options.wandb_entity,
        run_id=_deterministic_run_id(options.backend, resolved),
    )
    try:
        for step_num, step_metrics in step_series:
            tracker.log(step_metrics, step=step_num, event="profile_step")
        _publish_cupti_tables(tracker, summary, step_diag, step=final_step)
        _emit_cupti_alerts(tracker, summary, scalars, step_diag, final_step=final_step)
        tracker.finish(
            scalars,
            step=final_step,
            interrupted=not bool(summary.get("valid_complete", False)),
        )
        return tracker.run_id
    finally:
        tracker.close()


def _parse_operators_txt(path: Path) -> list[list[Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cuda_idx = next(
        (i for i, line in enumerate(lines) if line.startswith("CUDA operators")),
        None,
    )
    section = lines[cuda_idx:] if cuda_idx is not None else lines
    rows: list[list[Any]] = []
    for line in section:
        if not line.strip() or line.startswith("-") or "Self CPU" in line:
            continue
        match = _OPERATOR_ROW_RE.match(line)
        if not match:
            continue
        name, self_pct, self_time, total_pct, total_time, calls = match.groups()
        rows.append(
            [
                name.strip(),
                self_pct,
                self_time,
                total_pct,
                total_time,
                int(calls),
            ]
        )
        if len(rows) >= BENCHMARK_TABLE_LIMIT:
            break
    return rows


def publish_benchmark(
    output_dir: Path,
    options: ProfileMetricsOptions,
) -> str | None:
    """Publish a profile.benchmark output directory's summary to the metrics backend."""
    if options.backend == "none":
        return None
    resolved = output_dir.resolve()
    summary_path = resolved / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Benchmark summary.json not found: {summary_path}")
    summary = _read_json(summary_path)

    model_info = summary.get("model")
    model_name = (
        model_info.get("name") if isinstance(model_info, dict) else str(model_info)
    )
    config: dict[str, Any] = {
        "source": "benchmark",
        "output_dir": str(resolved),
        "summary_json": str(summary_path),
        "model_name": model_name,
        "model": model_info,
        "parameter_count": summary.get("parameter_count"),
        "batch_size": summary.get("batch_size"),
        "sequence_length": summary.get("sequence_length"),
        "precision": summary.get("precision"),
        "compiled": summary.get("compiled"),
        "compile_mode": summary.get("compile_mode"),
        "device": summary.get("device"),
        "gpu": summary.get("gpu"),
        "torch_version": summary.get("torch_version"),
        "cuda_version": summary.get("cuda_version"),
        "optimizer": summary.get("optimizer"),
        "metrics_tags": list(options.tags),
    }
    for filename, key in (
        ("trace.json", "trace_json"),
        ("operators.txt", "operators_txt"),
    ):
        candidate = resolved / filename
        if candidate.is_file():
            config[key] = str(candidate)

    scalars: dict[str, float | int] = {}
    for src_key, dst_key in (
        ("mean_step_ms", "benchmark/mean_step_ms"),
        ("tokens_per_second", "benchmark/tokens_per_second"),
        ("last_loss", "benchmark/last_loss"),
    ):
        value = summary.get(src_key)
        if isinstance(value, (int, float)):
            scalars[dst_key] = float(value)

    alloc_bytes = summary.get("cuda_peak_allocated_bytes")
    if isinstance(alloc_bytes, (int, float)):
        scalars["benchmark/cuda_peak_allocated_gib"] = float(alloc_bytes) / (1024**3)
    res_bytes = summary.get("cuda_peak_reserved_bytes")
    if isinstance(res_bytes, (int, float)):
        scalars["benchmark/cuda_peak_reserved_gib"] = float(res_bytes) / (1024**3)

    run_name = options.name or resolved.name
    group = options.group if options.group is not None else "benchmark"
    tracker = open_metric_tracker(
        backend=options.backend,
        project=options.project,
        name=run_name,
        metadata=config,
        tags=options.tags,
        group=group,
        wandb_entity=options.wandb_entity,
        run_id=_deterministic_run_id(options.backend, resolved),
    )
    try:
        op_rows = _parse_operators_txt(resolved / "operators.txt")
        if op_rows:
            tracker.log_table(
                "benchmark/top_operators",
                [
                    "name",
                    "self_cpu_pct",
                    "self_cpu",
                    "cpu_total_pct",
                    "cpu_total",
                    "calls",
                ],
                op_rows,
                step=0,
                event="table_benchmark_operators",
            )
        tracker.finish(scalars, step=0, interrupted=False)
        return tracker.run_id
    finally:
        tracker.close()


def publish_profile_dir(
    directory: Path,
    options: ProfileMetricsOptions,
) -> str | None:
    """Auto-detect a CUPTI capture or benchmark directory and publish it."""
    summary_path = directory.resolve() / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.json not found in {directory}")
    summary = _read_json(summary_path)
    if "valid_complete" in summary or "capture_state" in summary:
        return publish_cupti_capture(directory, options)
    if "mean_step_ms" in summary or "tokens_per_second" in summary:
        return publish_benchmark(directory, options)
    raise ValueError(
        f"Unrecognized profile summary format in {summary_path}; "
        "expected CUPTI capture or benchmark summary.json."
    )
