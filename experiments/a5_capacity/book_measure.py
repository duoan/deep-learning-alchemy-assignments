"""Checkpoint measurements for the companion book's A5 runs (chapter 9).

Runs on a Modal GPU with the user volume mounted, loads the trained
checkpoints by run name, and returns one JSON document:

* ``energy``: gradient energy outside the head's column space (P2), on the
  first eight validation sequences at full context.
* ``routers``: per-layer router statistics (P3), using the course protocol
  (first eight validation sequences, first 128 positions) and a larger sample.
* ``passes``: full-validation NLL of each looped checkpoint evaluated with
  1 to 2R core passes (P4(a)/(c)).
* ``signals``: activation RMS, gradient RMS and relative update per block
  application (P4(b)) for the looped models and the dense d8 reference.
* ``switch``: the before/after losses that the switching runs saved (P4(e)).

Usage::

    uv run python -m experiments.a5_capacity.book_measure --out cache/a5_capacity/measure.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# The A1 default d8 run doubles as the dense reference for every problem.
DENSE = "model-d8-lr0.003-tok614M-994802c5c719d17b"
RANKS = [f"a5-softmax-r{r}-d8-w512-lr0.003" for r in (32, 64, 128, 256)]
MOE = [
    f"a5-moe-{name}-d8-w512-lr0.003"
    for name in ("random", "frozen", "learned", "full", "balanced")
]
LOOPS = [
    f"a5-loop-{name}-d8-w512-lr0.003" for name in ("r2", "r3", "r6", "norm-recall")
]
SWITCH = [f"a5-{name}-d8-w512-lr0.003" for name in ("loop-to-unique", "loop-reset")]


def _checkpoint(name: str) -> Path | None:
    from modal_utils import MODAL_MODEL_DIR

    # MODAL_MODEL_DIR is a PurePosixPath; inside the container it is local.
    root = Path(MODAL_MODEL_DIR)
    if (root / name / "model.pt").exists():
        return root / name
    found = sorted(root.glob(f"{name}-*/model.pt"))
    return found[-1].parent if found else None


def _load(name: str):
    from model_io import load_model

    path = _checkpoint(name)
    if path is None:
        print("Missing checkpoint:", name, flush=True)
        return None
    try:
        return load_model(path, device="cuda").eval()
    except Exception as error:  # noqa: BLE001 - report and keep measuring others
        print("Could not load", name, repr(error), flush=True)
        return None


def _validation():
    import torch

    from data import dclm_val_dataset, load_token_dataset

    val = load_token_dataset(dclm_val_dataset(), role="val", data_seed=42)
    return torch.as_tensor(val[: len(val)]["input_ids"].astype("int64"), device="cuda")


def full_nll(model, tokens, batch: int = 20) -> float:
    """Mean next-token NLL over all validation sequences, in bf16 autocast."""
    import torch

    from train import causal_lm_loss

    total, count = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(tokens), batch):
            chunk = tokens[start : start + batch]
            total += float(causal_lm_loss(model(chunk), chunk)) * len(chunk)
            count += len(chunk)
    return total / count


def measure(groups: list[str]) -> dict[str, Any]:
    import torch

    from .diagnostics import measure_model, signal_profile

    torch.manual_seed(0)
    tokens = _validation()
    out: dict[str, Any] = {}
    if "energy" in groups:
        out["energy"] = {}
        for name in [DENSE, *RANKS]:
            model = _load(name)
            if model is not None:
                result = measure_model(model, tokens[:8])
                out["energy"][name] = dict(
                    nll=result["nll"], **result.get("gradient_energy", {})
                )
    if "routers" in groups:
        out["routers"] = {}
        for name in MOE:
            model = _load(name)
            if model is None:
                continue
            small = measure_model(model, tokens[:8, :128])
            large = measure_model(model, tokens[:32])
            out["routers"][name] = dict(
                course=small.get("router_layers"),
                large=large.get("router_layers"),
                nll_large=large["nll"],
            )
    if "passes" in groups or "signals" in groups:
        out["passes"], out["signals"] = {}, {}
        dense = _load(DENSE)
        if dense is not None:
            out["signals"][DENSE] = signal_profile(dense, tokens[:2, :128])
            out["passes"][DENSE] = {"8": full_nll(dense, tokens)}
        for name in LOOPS + ["a5-loop-reset-d8-w512-lr0.003"]:
            model = _load(name)
            if model is None:
                continue
            try:
                out["signals"][name] = signal_profile(model, tokens[:2, :128])
                values = {}
                for passes in range(1, 2 * model.passes + 1):
                    model.eval_passes = passes
                    values[str(passes)] = full_nll(model, tokens)
                    print(name, passes, values[str(passes)], flush=True)
                model.eval_passes = None
                out["passes"][name] = values
            except Exception as error:  # noqa: BLE001 - keep the other models
                print("Loop measurement failed:", name, repr(error), flush=True)
    if "switch" in groups:
        out["switch"] = {}
        for name in SWITCH:
            path = _checkpoint(name)
            metrics = None if path is None else path / "switch_metrics.json"
            if metrics is not None and metrics.exists():
                out["switch"][name] = json.loads(metrics.read_text())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        action="append",
        choices=["energy", "routers", "passes", "signals", "switch"],
    )
    parser.add_argument("--out", default="cache/a5_capacity/measure.json")
    args = parser.parse_args()
    groups = args.group or ["energy", "routers", "passes", "signals", "switch"]

    import modal

    from modal_utils import MODAL_ENVIRONMENT, VOLUME_MOUNTS, app, build_image

    remote = app.function(
        image=build_image(),
        volumes=VOLUME_MOUNTS,
        gpu="H100",
        cpu=8,
        memory=65536,
        timeout=3600,
    )(measure)
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        result = remote.remote(groups)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(out.read_text()) if out.exists() else {}
    previous.update(result)
    out.write_text(json.dumps(previous, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
