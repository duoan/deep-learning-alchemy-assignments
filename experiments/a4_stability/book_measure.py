"""Checkpoint diagnostics for the book's A4 runs (chapters 7 and 8).

    uv run python -m experiments.a4_stability.book_measure [--cpu] OUT_DIR [RUN ...]

For every run this rebuilds the seed-42 initialization and loads the step-100
and final checkpoints from our Modal volume, then measures on the same held-out
validation sequences:

* the release's depth/time profile (diagnostics.profile) on 4 sequences;
* per-position gradient RMS at the token embeddings, for the last-token and
  full-sequence losses, so transformers and RNNs share one time axis;
* GRU write/reset gate statistics, when the model has learned gates;
* cosine similarity of the readout input between positions at fixed lags;
* for the final checkpoint, the paired context-removal curve on 128 targets.

Each run's measurements are written as one JSON file under OUT_DIR.
"""

import re
import sys
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from .diagnostics import context_loss, profile, save
from .p4_recurrent_updates import Gate

PROFILE_SEQUENCES = 4
CONTEXT_SEQUENCES = 128
CONTEXT_KEEPS = (1, 4, 16, 64, 256)
GATE_BINS = 20
# The probes are small FP32 passes, so any of these GPUs will do; Modal takes
# the first one available.
GPUS = ["H100", "A100-80GB", "L40S", "A10G"]
# CPU containers avoid the shared GPU queue when training jobs hold every slot.
CPU_CORES = 16


def rms_per_position(x):
    """RMS over batch and features at each position of a (batch, time, d) tensor."""
    return x.detach().double().square().mean((0, 2)).sqrt().tolist()


def embedding_gradients(model, tokens):
    """Per-position gradient RMS at the embedding output for both losses."""
    training = model.training
    model.eval()
    captured = []

    def keep(module, args, output):
        output.retain_grad()
        captured.append(output)

    handle = model.get_input_embeddings().register_forward_hook(keep)
    result = {}
    try:
        with torch.enable_grad(), torch.autocast(tokens.device.type, enabled=False):
            for objective in ("full", "last"):
                captured.clear()
                model.zero_grad(set_to_none=True)
                logits = model(tokens[:, :-1])
                if objective == "last":
                    loss = F.cross_entropy(logits[:, -1].float(), tokens[:, -1])
                else:
                    loss = F.cross_entropy(
                        logits.flatten(0, 1).float(), tokens[:, 1:].flatten()
                    )
                loss.backward()
                result[objective] = rms_per_position(captured[-1].grad)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(training)
    return result


@torch.no_grad()
def readout_lag_cosine(model, tokens, lags=(1, 4, 16, 64)):
    """Mean cosine between head inputs at positions t and t - lag."""
    captured = []

    def keep(module, args):
        captured.append(args[0].detach().float())

    training = model.training
    model.eval()
    handle = model.get_output_embeddings().register_forward_pre_hook(keep)
    try:
        model(tokens[:, :-1])
    finally:
        handle.remove()
        model.train(training)
    h = captured[-1]
    return {
        str(lag): F.cosine_similarity(h[:, lag:], h[:, :-lag], dim=-1).mean().item()
        for lag in lags
        if lag < h.shape[1]
    }


def gate_statistics(model, tokens):
    """Summaries of every learned GRU gate output, per recurrent layer."""
    from .p2_rnn_depth import Recurrent

    sequences = [m for m in model.modules() if isinstance(m, Recurrent)]
    gates = []
    for layer, sequence in enumerate(sequences):
        for kind in ("update", "reset"):
            gate = getattr(sequence.cell, kind, None)
            if isinstance(gate, Gate):
                gates.append((layer, kind, gate))
    if not gates:
        return {}
    values = {(layer, kind): [] for layer, kind, _ in gates}
    handles = []
    for layer, kind, gate in gates:

        def record(module, args, output, key=(layer, kind)):
            values[key].append(output.detach().float().cpu())

        handles.append(gate.register_forward_hook(record))
    flags = [m.record_states for m in sequences]
    training = model.training
    model.eval()
    try:
        # Recording states forces the eager per-step path, so the hooks fire;
        # it retains state gradients, so autograd must stay on.
        for m in sequences:
            m.record_states = True
        with torch.enable_grad():
            model(tokens[:, :-1])
    finally:
        for handle in handles:
            handle.remove()
        for m, flag in zip(sequences, flags):
            m.record_states, m.states = flag, []
        model.train(training)
    result = {}
    for (layer, kind), chunks in values.items():
        z = torch.stack(chunks, 1)  # (batch, time, width)
        histogram = torch.histc(z, bins=GATE_BINS, min=0.0, max=1.0)
        result[f"{kind}{layer + 1}"] = dict(
            mean=z.mean().item(),
            std=z.std().item(),
            # Spread across inputs at a fixed channel and position.
            std_across_inputs=z.std(0).mean().item(),
            outside_01_09=((z < 0.1) | (z > 0.9)).float().mean().item(),
            histogram=(histogram / histogram.sum()).tolist(),
        )
    return result


def context_curve(model, tokens, keeps=CONTEXT_KEEPS):
    """Mean and standard error of the paired loss increase for each kept length."""
    full = context_loss(model, tokens, keep=tokens.shape[1] - 1)
    curve = {}
    for keep in keeps:
        increase = context_loss(model, tokens, keep) - full
        curve[str(keep)] = dict(
            mean=increase.mean().item(),
            sem=(increase.std() / increase.numel() ** 0.5).item(),
        )
    return dict(full_loss=full.mean().item(), increase=curve)


def mix_weights(model):
    """Learned per-source weights of every LearnedMix router, by module name."""
    from .p3_attention_residuals import LearnedMix

    return {
        name: module.weight.detach().float().cpu().tolist()
        for name, module in model.named_modules()
        if isinstance(module, LearnedMix)
    }


def measure_model(model, profile_tokens, context_tokens=None):
    stats = profile(model, profile_tokens)
    stats["mix_weights"] = mix_weights(model)
    stats["readout_lag_cosine"] = readout_lag_cosine(model, profile_tokens)
    stats["embedding_gradient"] = embedding_gradients(model, profile_tokens)
    stats["gates"] = gate_statistics(model, profile_tokens)
    if context_tokens is not None:
        stats["context"] = context_curve(model, context_tokens)
    return stats


def parse_run_name(run):
    match = re.fullmatch(r"a4-(.+)-lr([0-9.e-]+)", run)
    if match is None:
        raise ValueError(f"Not an A4 run name: {run}")
    return match.group(1), float(match.group(2))


def find_run_dir(root, run):
    candidates = [
        path
        for path in sorted(Path(root).glob(f"{run}-*"))
        if path.is_dir() and re.fullmatch(re.escape(run) + r"-[0-9a-f]+", path.name)
    ]
    if len(candidates) > 1:
        # A relaunch after a failed attempt leaves a partial dir; keep the
        # attempt that saved a final model.
        from model_io import is_native_model_dir

        candidates = [path for path in candidates if is_native_model_dir(path)]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one checkpoint dir for {run}: {candidates}")
    return candidates[0]


def measure_run(run, root, device="cuda"):
    from data import dclm_val_dataset, load_token_dataset
    from model_io import is_native_model_dir, load_model
    from train import build_model

    from .sweeps import config

    validation = load_token_dataset(dclm_val_dataset(), role="val", data_seed=42)
    rows = validation[:CONTEXT_SEQUENCES]["input_ids"].astype("int64")
    context_tokens = torch.tensor(rows, device=device)
    profile_tokens = context_tokens[:PROFILE_SEQUENCES]
    name, lr = parse_run_name(run)
    run_dir = find_run_dir(root, run)
    result = dict(run=run, variant=name, learning_rate=lr, stages={})

    init = build_model(replace(config(name, lr), precision="fp32"), device=device)
    result["stages"]["init"] = measure_model(init, profile_tokens)
    del init
    early_path = run_dir / "step_100.pt"
    if early_path.is_file():
        early = load_model(early_path, device=device, precision="fp32")
        result["stages"]["early"] = measure_model(early, profile_tokens)
        del early
    if is_native_model_dir(run_dir):
        final = load_model(run_dir, device=device, precision="fp32")
        result["stages"]["final"] = measure_model(final, profile_tokens, context_tokens)
    torch.cuda.empty_cache()
    return result


def remote_measure(run):
    from modal_utils import MODAL_MODEL_DIR

    return measure_run(run, MODAL_MODEL_DIR)


def remote_measure_cpu(run):
    from modal_utils import MODAL_MODEL_DIR

    torch.set_num_threads(CPU_CORES)
    return measure_run(run, MODAL_MODEL_DIR, device="cpu")


def main(out_dir, runs, cpu=False):
    import modal

    from modal_utils import MODAL_ENVIRONMENT, VOLUME_MOUNTS, app, build_image

    image = build_image()
    timeout = 3 * 3600
    if cpu:
        probe = app.function(
            image=image,
            volumes=VOLUME_MOUNTS,
            timeout=timeout,
            cpu=CPU_CORES,
            memory=32768,
        )(remote_measure_cpu)
    else:
        probe = app.function(
            image=image, volumes=VOLUME_MOUNTS, timeout=timeout, gpu=GPUS
        )(remote_measure)
    out = Path(out_dir)
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        for result in probe.map(runs, return_exceptions=True, order_outputs=False):
            if isinstance(result, BaseException):
                print(f"failed: {result!r}")
                continue
            save(out / f"{result['run']}.json", result)
            print("saved", result["run"])


if __name__ == "__main__":
    from .book_runs import RUNS
    from .sweeps import VARIANTS, run_name

    args = sys.argv[1:]
    cpu = "--cpu" in args
    args = [a for a in args if a != "--cpu"]
    names = args[1:] or [
        run_name(name, VARIANTS[name].center if lr is None else lr) for name, lr in RUNS
    ]
    main(args[0], names, cpu=cpu)
