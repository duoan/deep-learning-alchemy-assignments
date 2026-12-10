"""Fetch training-run metrics from the Modal volume and compact them for the book.

Raw per-step JSONL logs are large (several MB per run), so the book only keeps
small CSV summaries under ``book/rundata/``. Figure scripts read those CSVs and
never need Modal or W&B access.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = REPO_ROOT / "cache" / "book_runs"

# Defaults mirror train.TrainConfig; run names only encode non-default values.
NAME_DEFAULTS: dict[str, Any] = {
    "batch_size": 64,
    "weight_decay": 0.1,
    "warmup_percent": 0.01,
    "lr_schedule": "linear",
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_norm": 1.0,
    "dropout": 0.0,
    "model_seed": 42,
    "data_seed": None,
    "deterministic": False,
    "perturb_one_token": False,
    "num_epochs": 1.0,
}

SUMMARY_COLUMNS = [
    "run_id",
    "run_name",
    "depth",
    "learning_rate",
    "batch_size",
    "weight_decay",
    "warmup_percent",
    "lr_schedule",
    "beta1",
    "beta2",
    "grad_norm",
    "dropout",
    "model_seed",
    "data_seed",
    "deterministic",
    "perturb_one_token",
    "train_tokens",
    "final_val_loss",
    "min_val_loss",
    "diverged",
    "finished",
    "steps_completed",
    "late_jitter",
    "extra",
]

_TOKEN_RULES: list[tuple[re.Pattern[str], str, Any]] = [
    (re.compile(r"bs(\d+)"), "batch_size", int),
    (re.compile(r"epochs([\d.]+)"), "num_epochs", float),
    (re.compile(r"wd([\d.]+(?:e-?\d+)?)"), "weight_decay", float),
    (re.compile(r"warmup([\d.]+)"), "warmup_percent", float),
    (re.compile(r"gn([\d.]+)"), "grad_norm", float),
    (re.compile(r"dropout([\d.]+)"), "dropout", float),
    (re.compile(r"ds(\d+)"), "data_seed", int),
    (re.compile(r"ms(\d+)"), "model_seed", int),
    # "b1<x>" encodes beta1 and must be tried before the bare "b<x>" for beta2.
    (re.compile(r"b1(0\.\d+)"), "beta1", float),
    (re.compile(r"b(0\.\d+)"), "beta2", float),
    (re.compile(r"(constant|cos|cosine|wsd[\d.]*|sgdrT[\w.]*)"), "lr_schedule", str),
]
_FLAG_TOKENS = {
    "nogradclip": ("grad_norm", None),
    "deterministic": ("deterministic", True),
    "perturb1tok": ("perturb_one_token", True),
    "dsnone": ("data_seed", None),
}
_NAME_HEAD = re.compile(
    r"^model-d(?P<depth>\d+)-lr(?P<lr>[\d.]+(?:e-?\d+)?)(?P<rest>.*)$"
)
_TOKENS = re.compile(r"^(?:-(?P<pre>.*?))?-tok(?P<tok>\d+[KMB]?)(?P<post>.*)$")


def _parse_token_count(text: str) -> int:
    scale = {"K": 10**3, "M": 10**6, "B": 10**9}
    if text[-1] in scale:
        return int(float(text[:-1]) * scale[text[-1]])
    return int(text)


def parse_run_name(run_name: str) -> dict[str, Any]:
    """Recover the training config encoded in a run name."""
    config: dict[str, Any] = dict(NAME_DEFAULTS)
    config.update(depth=None, learning_rate=None, train_tokens=None, extra="")
    head = _NAME_HEAD.match(run_name)
    if head is None:
        config["extra"] = run_name
        return config
    config["depth"] = int(head["depth"])
    config["learning_rate"] = float(head["lr"])
    tokens_match = _TOKENS.match(head["rest"])
    tokens: list[str] = []
    if tokens_match is None:
        tokens = [t for t in head["rest"].split("-") if t]
    else:
        config["train_tokens"] = _parse_token_count(tokens_match["tok"])
        tokens = [t for t in (tokens_match["pre"] or "").split("-") if t]
        tokens += [t for t in tokens_match["post"].split("-") if t]
    extra: list[str] = []
    for token in tokens:
        if token in _FLAG_TOKENS:
            key, value = _FLAG_TOKENS[token]
            config[key] = value
            continue
        for pattern, key, cast in _TOKEN_RULES:
            match = pattern.fullmatch(token)
            if match is not None:
                config[key] = cast(match[1])
                break
        else:
            extra.append(token)
    config["extra"] = "-".join(extra)
    return config


def read_metric_records(paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    """Group metric records by run id, merging all records that share a step.

    Files are read in the given order; for a repeated (step, key) pair the later
    value wins, which is how a resumed run overwrites its pre-preemption steps.
    A log copied while its run is still writing can end in a partial line padded
    with NUL bytes; that unwritten tail is ignored, but a bad line followed by
    more records is an error.
    """
    merged: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for path in paths:
        lines = [
            line.strip().strip("\x00")
            for line in Path(path).read_text(errors="replace").splitlines()
        ]
        lines = [line for line in lines if line]
        for index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1:
                    break
                raise
            if record.get("kind", "metric") != "metric":
                continue
            metrics = record.get("metrics") or {}
            step = record.get("step", metrics.get("step"))
            if step is None:
                continue
            row = merged[record["run_id"]].setdefault(
                int(step), {"run_name": record.get("run")}
            )
            row.update(metrics)
            row["step"] = int(step)
    return {
        run_id: [steps[step] for step in sorted(steps)]
        for run_id, steps in merged.items()
    }


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def late_jitter(train_losses: list[float], tail: int = 2000, window: int = 51) -> float:
    """Quiz 1 jitter: population SD of loss minus its centered running mean.

    Only the final ``tail`` steps count; steps whose centered window is cut
    off by the end of the run are skipped. Runs shorter than ``tail`` steps
    have no jitter (NaN).
    """
    if len(train_losses) < tail:
        return math.nan
    series = pd.Series(train_losses, dtype=float)
    smooth = series.rolling(window, center=True, min_periods=window).mean()
    residual = (series - smooth).iloc[-tail:].dropna()
    return float(residual.std(ddof=0))


def summarize_run(
    run_id: str, records: list[dict[str, Any]], metadata: dict[str, Any] | None
) -> dict[str, Any]:
    """One summary row per run; diverged runs are kept, never dropped."""
    run_name = next((r["run_name"] for r in records if r.get("run_name")), run_id)
    summary: dict[str, Any] = {"run_id": run_id, "run_name": run_name}
    summary.update(parse_run_name(run_name))
    if metadata is not None:
        for key in SUMMARY_COLUMNS:
            if key in metadata:
                summary[key] = metadata[key]
        model_config = metadata.get("model_config") or {}
        if "num_hidden_layers" in model_config:
            summary["depth"] = model_config["num_hidden_layers"]
    val = [r["val_loss"] for r in records if "val_loss" in r]
    train = [r["train_loss"] for r in records if "train_loss" in r]
    diverged = any(not _finite(v) for v in val + train)
    finite_val = [v for v in val if _finite(v)]
    summary["final_val_loss"] = val[-1] if val and _finite(val[-1]) else math.nan
    summary["min_val_loss"] = min(finite_val) if finite_val else math.nan
    summary["diverged"] = diverged
    summary["finished"] = any("timing/finished" in r for r in records)
    summary["steps_completed"] = max((r["step"] for r in records), default=-1) + 1
    summary["late_jitter"] = late_jitter(train) if not diverged else math.nan
    return {key: summary.get(key) for key in SUMMARY_COLUMNS}


def curve_frame(records: list[dict[str, Any]], train_every: int = 10) -> pd.DataFrame:
    """Loss curve with train loss thinned to every ``train_every`` steps."""
    rows = []
    for record in records:
        step = record["step"]
        has_val = "val_loss" in record
        keep_train = "train_loss" in record and step % train_every == 0
        if not (has_val or keep_train):
            continue
        rows.append(
            {
                "step": step,
                "train_loss": record["train_loss"] if keep_train else math.nan,
                "val_loss": record.get("val_loss", math.nan),
                "learning_rate": record.get("learning_rate", math.nan),
            }
        )
    return pd.DataFrame(
        rows, columns=pd.Index(["step", "train_loss", "val_loss", "learning_rate"])
    )


def rms_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Long-format per-module RMS statistics from ``logging/rms/<module>/<kind>``."""
    rows = []
    for record in records:
        for key, value in record.items():
            if not key.startswith("logging/rms/"):
                continue
            module, _, kind = key[len("logging/rms/") :].rpartition("/")
            rows.append(
                {"step": record["step"], "module": module, "kind": kind, "rms": value}
            )
    return pd.DataFrame(rows, columns=pd.Index(["step", "module", "kind", "rms"]))


_BLOCK_LEVEL = re.compile(
    r"global|model\.embed_tokens|lm_head"
    r"|model\.layers\.\d+(\.(mlp|self_attn))?"
    # Gradients are logged per weight; keep the two that write to the residual.
    r"|model\.layers\.\d+\.(self_attn\.o_proj|mlp\.down_proj)"
)


def compact_rms(frame: pd.DataFrame, every: int = 500) -> pd.DataFrame:
    """Keep block-level modules and one snapshot every ``every`` steps (plus the last)."""
    last = frame["step"].max()
    steps = (frame["step"] % every == 0) | (frame["step"] == last)
    modules = frame["module"].map(lambda m: _BLOCK_LEVEL.fullmatch(m) is not None)
    return frame[steps & modules].reset_index(drop=True)


def _modal(*args: str) -> str:
    command = [sys.executable, "-m", "modal", "volume", *args]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed:\n{done.stderr}")
    return done.stdout


def _list_dir(volume: str, path: str) -> list[dict[str, str]]:
    return json.loads(_modal("ls", "--json", volume, path))


def _is_fresh(local: Path, entry: dict[str, str]) -> bool:
    """True when ``local`` was downloaded after the remote file's last write.

    Modal reports modification times only to the minute, in local time, so a
    copy counts as fresh only if it is at least a minute newer than that stamp.
    """
    if not local.exists():
        return False
    stamp = entry.get("created_modified")
    if stamp is None:
        return True
    modified = datetime.strptime(stamp.rsplit(" ", 1)[0], "%Y-%m-%d %H:%M")
    return local.stat().st_mtime >= modified.timestamp() + 60


def sync_volume(volume: str, cache: Path) -> None:
    """Mirror metrics JSONL and checkpoint metadata, skipping fresh cached files."""
    wanted: list[dict[str, str]] = []
    for folder in _list_dir(volume, "/metrics"):
        wanted += _list_dir(volume, f"/{folder['filename']}")
    for folder in _list_dir(volume, "/ckpts"):
        # Unfinished or diverged runs leave checkpoints without metadata.json.
        wanted += [
            entry
            for entry in _list_dir(volume, f"/{folder['filename']}")
            if entry["filename"].endswith("/metadata.json")
        ]
    failures = []
    for entry in wanted:
        remote = entry["filename"]
        local = cache / remote
        if _is_fresh(local, entry):
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            _modal("get", volume, f"/{remote}", str(local), "--force")
        except RuntimeError as error:
            failures.append(remote)
            print(f"failed to fetch {remote}: {error}", file=sys.stderr)
    if failures:
        raise SystemExit(f"{len(failures)} files failed to download")


def _metadata_by_name(cache: Path) -> dict[str, dict[str, Any]]:
    """Map run names to metadata, only where the name is unambiguous."""
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted((cache / "ckpts").glob("*/metadata.json")):
        metadata = json.loads(path.read_text())
        by_name[metadata.get("run_name", path.parent.name)].append(metadata)
    return {name: items[0] for name, items in by_name.items() if len(items) == 1}


def write_rundata(cache: Path, out: Path) -> pd.DataFrame:
    grouped = read_metric_records(sorted((cache / "metrics").glob("*/*.jsonl")))
    metadata = _metadata_by_name(cache)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    (out / "rms").mkdir(parents=True, exist_ok=True)
    summaries = []
    for run_id, records in grouped.items():
        run_name = next((r["run_name"] for r in records if r.get("run_name")), run_id)
        summaries.append(summarize_run(run_id, records, metadata.get(run_name)))
        curve_frame(records).to_csv(out / "curves" / f"{run_id}.csv", index=False)
        rms = compact_rms(rms_frame(records))
        rms["rms"] = rms["rms"].astype(float).map(lambda v: float(f"{v:.5g}"))
        rms.to_csv(out / "rms" / f"{run_id}.csv", index=False)
    table = pd.DataFrame(summaries, columns=pd.Index(SUMMARY_COLUMNS)).sort_values(
        ["run_name", "run_id"]
    )
    table.to_csv(out / "runs.csv", index=False)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="sync from Modal, then write CSV summaries")
    fetch.add_argument("--volume", default="volume-dl_alchemy")
    fetch.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--offline", action="store_true", help="skip the Modal sync")
    args = parser.parse_args(argv)
    if not args.offline:
        sync_volume(args.volume, args.cache)
    table = write_rundata(args.cache, args.out)
    print(f"wrote {len(table)} runs to {args.out / 'runs.csv'}")


if __name__ == "__main__":
    main()
