"""Small single-GPU A6 loop. Local and Modal runs call exactly this function."""

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch.nn import functional as F

from compile_cache import CompileCache
from optimizers import build_masked_weight_decay_parameter_groups

from . import models, optimizers
from .common import VOCAB, data


def autocast(device):
    device = torch.device(device)
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


def nll(logits, ids):
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)
    )


@torch.no_grad()
def evaluate(model, rows, batch=8, device="cuda", predictions=None):
    model.eval()
    losses = []
    for start in range(0, len(rows), batch):
        ids = torch.as_tensor(
            np.array(rows[start : start + batch]), dtype=torch.long, device=device
        )
        with autocast(device):
            logits = model(ids).float()
        chunk = (
            F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                ids[:, 1:].reshape(-1),
                reduction="none",
            )
            .reshape(len(ids), -1)
            .mean(1)
        )
        if not torch.isfinite(chunk).all():
            raise FloatingPointError("Nonfinite validation loss")
        losses.extend(chunk.cpu().tolist())
        if predictions is not None:
            predictions[start : start + len(ids)] = logits[:, :-1].cpu().numpy()
    return float(np.mean(losses))


def train(config, *, root=None, output=None, device="cuda"):
    c = config
    if (
        c.schedule not in ("linear", "constant")
        or c.epochs < 1
        or c.batch < 1
        or c.micro_batch < 1
    ):
        raise ValueError(
            "Use linear/constant schedules, positive epochs and batch sizes."
        )
    train_rows, val = data(c, root)
    torch.set_num_threads(4)
    model = models.build(c, root).to(device)
    compiled = c.compile and torch.device(device).type == "cuda"
    # Training goes through the compiled module; evaluation, probes and saving
    # use the plain module, which shares the same parameters.
    forward = cast(torch.nn.Module, torch.compile(model)) if compiled else model
    compile_cache = None
    if compiled:
        from utils import COMPILE_CACHE_DIR

        compile_cache = CompileCache(
            COMPILE_CACHE_DIR,
            dict(
                experiment="a6",
                architecture=c.architecture,
                depth=c.depth,
                width=c.width,
                context=c.context,
                attention_dropout=c.attention_dropout,
                initialization=c.initialization,
                micro_batch=min(c.micro_batch, c.batch),
            ),
        )
    optimizer = optimizers.build(model, c)
    rates = [g["lr"] for g in optimizer.param_groups]
    decay = build_masked_weight_decay_parameter_groups(model, c.wd)[0]["params"]
    initial = (
        {id(p): p.detach().clone() for p in decay}
        if c.adaptation == "toward_initialization"
        else {}
    )
    order = np.random.default_rng(c.data_seed).permutation(len(train_rows))
    per_epoch = math.ceil(len(train_rows) / c.batch)
    total = per_epoch * c.epochs
    warmup = min(math.ceil(4800 / c.batch), total - 1)
    if output is None:
        from utils import MODEL_DIR

        output = Path(MODEL_DIR) / "a6" / c.name
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "model.pt").exists():
        raise FileExistsError("Choose a new run name/output directory.")
    history = []
    started = time.perf_counter()
    for step in range(total):
        # Native schedule semantics: step0 LR0, common 4,800-sequence warmup.
        if warmup and step < warmup:
            multiplier = step / warmup
        elif c.schedule == "constant":
            multiplier = 1.0
        else:
            multiplier = max(0.0, (total - step) / (total - warmup))
        for g, rate in zip(optimizer.param_groups, rates):
            g["lr"] = rate * multiplier
        start = (step % per_epoch) * c.batch
        rows = train_rows[order[start : start + c.batch]]
        model.train()

        def backward():
            for offset in range(0, len(rows), c.micro_batch):
                ids = torch.as_tensor(
                    np.array(rows[offset : offset + c.micro_batch]),
                    dtype=torch.long,
                    device=device,
                )
                with autocast(device):
                    logits = forward(ids)
                    loss = nll(logits, ids)
                    auxiliary_loss = getattr(model, "auxiliary_loss", None)
                    if callable(auxiliary_loss):
                        loss = loss + cast(Callable[[], torch.Tensor], auxiliary_loss)()
                    loss = loss * len(ids) / len(rows)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()

        optimizer.zero_grad(set_to_none=True)
        rng = (
            torch.cuda.get_rng_state()
            if str(device).startswith("cuda")
            else torch.get_rng_state()
        )
        backward()
        if c.optimizer == "sam":
            ps = [p for p in model.parameters() if p.grad is not None]
            gradients = [p.grad for p in ps]
            assert all(g is not None for g in gradients)
            norm = torch.stack(
                [g.float().norm() for g in gradients if g is not None]
            ).norm()
            saved = [p.detach().clone() for p in ps]
            with torch.no_grad():
                for p, gradient in zip(ps, gradients):
                    assert gradient is not None
                    p.add_(gradient, alpha=float(c.rho / (norm + 1e-12)))
            optimizer.zero_grad(set_to_none=True)
            if str(device).startswith("cuda"):
                torch.cuda.set_rng_state(rng)
            else:
                torch.set_rng_state(rng)
            try:
                backward()
            finally:
                with torch.no_grad():
                    for p, value in zip(ps, saved):
                        p.copy_(value)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if initial:
            with torch.no_grad():
                for p in decay:
                    p.add_(
                        p - initial[id(p)],
                        alpha=-optimizer.param_groups[0]["lr"] * c.wd,
                    )
        optimizer.step()
        finish_step = getattr(model, "finish_step", None)
        if callable(finish_step):
            finish_step()
        # Save after the first update, and at the end for any recompiles.
        if compile_cache is not None and step in (0, total - 1):
            compile_cache.save()
        if (step + 1) % max(1, total // 16) == 0 or step + 1 == total:
            point = dict(
                step=step + 1,
                epochs=(step + 1) / per_epoch,
                validation_nll=evaluate(model, val, device=device),
                seconds=round(time.perf_counter() - started, 1),
            )
            history.append(point)
            (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(point, flush=True)
    from .p3_optimization import directional_sharpness

    summary = dict(
        config=asdict(c),
        validation_nll=history[-1]["validation_nll"],
        compiled=compiled,
        seconds=round(time.perf_counter() - started, 1),
        sharpness=directional_sharpness(model, train_rows[:4]),
    )
    if c.save_logits:
        logits = np.zeros((len(val), val.shape[1] - 1, len(VOCAB)), dtype=np.float16)
        summary["logit_validation_nll"] = evaluate(
            model, val, device=device, predictions=logits
        )
        np.save(output / "validation_logits.npy", logits)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    torch.save(
        dict(model=model.cpu().state_dict(), config=asdict(c)), output / "model.pt"
    )
    (output / "config.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    return history


def run(config):
    from modal_utils import MODAL_MODEL_DIR, user_volume

    try:
        return train(config, output=Path(MODAL_MODEL_DIR) / "a6" / config.name)
    finally:
        user_volume.commit()


def launch(config, gpu="H100"):
    import modal

    from modal_utils import MODAL_ENVIRONMENT, VOLUME_MOUNTS, app, build_image

    remote = app.function(
        image=build_image(),
        volumes=VOLUME_MOUNTS,
        gpu=gpu,
        cpu=4,
        memory=32768,
        timeout=24 * 3600,
    )(run)
    with (
        modal.enable_output(),
        app.run(environment_name=MODAL_ENVIRONMENT, detach=True),
    ):
        call = remote.spawn(config)
        print("Modal call:", call.object_id)
        return call.object_id
