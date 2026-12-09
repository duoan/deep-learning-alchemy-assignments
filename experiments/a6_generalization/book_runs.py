"""Core-subset A6 runs for the companion book (chapters 10 and 11).

Each group is a list of configurations that support one problem's key
conclusion. Launching a group spawns one detached Modal H100 call per config;
results land in the user volume under ``ckpts/a6/<name>``.

    uv run python -m experiments.a6_generalization.book_runs list
    uv run python -m experiments.a6_generalization.book_runs launch p2_hyperball
    uv run python -m experiments.a6_generalization.book_runs local p4_small \
        --out DIR --root A6_REFERENCE_ROOT
    uv run python -m experiments.a6_generalization.book_runs fetch --out DIR

All runs use one 64-sequence microbatch per update instead of eight
accumulated microbatches of 8. The update is the same up to floating-point
summation order, and the larger microbatch is several times faster.
"""

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path

from .common import Config

MICRO = 64
BASE = Config(micro_batch=MICRO)

INITS = ("random", "related", "dclm", "noise")
# Candidate fine-tuning LRs per start. The course's answer slides (quiz 6,
# pages 19-20) put the best LRs near 1e-5 for related DNA, 1e-4 to 1e-3 for
# DCLM, 1e-3 for noise, and 1e-3 to 1e-2 for scratch, so each start gets the
# two candidates that bracket that region.
FT_LRS = {
    "random": (3e-3, 1e-2),
    "related": (1e-5, 1e-4),
    "dclm": (1e-4, 1e-3),
    "noise": (1e-3, 3e-3),
}
# LR used on the full 30k pool (quiz 6 answer page 20, 16 passes).
FT_LR_30K = {"random": 1e-3, "related": 1e-5, "dclm": 1e-3, "noise": 1e-3}


def ft(init: str, ntrain: int, epochs: int, lr: float, **extra) -> Config:
    tag = "-".join(f"{k}{v}" for k, v in extra.items())
    name = f"ft-{init}-n{ntrain}-e{epochs}-lr{lr:g}" + (f"-{tag}" if tag else "")
    return replace(
        BASE,
        name=name,
        initialization=init,
        ntrain=ntrain,
        epochs=epochs,
        lr=lr,
        **extra,
    )


def groups() -> dict[str, list[Config]]:
    adapt_modes = ("toward_initialization", "frozen_head")
    return {
        "p2_hyperball": [
            replace(
                BASE, name=f"hyperball-lr{lr:g}", optimizer="hyperball", lr=lr, wd=0.0
            )
            for lr in (0.003, 0.005, 0.01)
        ],
        "p2_dropout": [
            replace(
                BASE,
                name=f"attention-p{p:g}-s{seed}",
                attention_dropout=p,
                seed=seed,
                save_logits=True,
            )
            for p, seed in ((0.05, 42), (0.15, 42), (0.25, 42), (0.05, 43), (0.05, 44))
        ],
        "p4_small": [
            ft(init, n, 16, lr)
            for init in INITS
            for n in (1000, 3000, 10000)
            for lr in FT_LRS[init]
        ],
        "p4_full": [ft(init, 30000, 16, FT_LR_30K[init]) for init in INITS],
        "p4_few": [
            ft(init, 30, 16, 1e-5 if init == "related" else 3e-3) for init in INITS
        ],
        "p4_passes": [
            ft(init, 30000, e, FT_LR_30K[init]) for init in INITS for e in (1, 4)
        ]
        + [ft("random", 30000, e, 3e-3) for e in (1, 4)],
        "p4_adapt": [ft("related", 3000, 16, lr, wd=0.0) for lr in (1e-5, 1e-4)]
        + [
            ft("related", 3000, 16, lr, adaptation=mode)
            for mode in adapt_modes
            for lr in (1e-5, 1e-4)
        ]
        + [
            ft("related", 3000, 16, lr, adaptation="frozen_body") for lr in (1e-3, 1e-2)
        ],
        "p1_moe": [
            replace(BASE, name=f"moe-lr{lr:g}", architecture="moe", lr=lr)
            for lr in (0.001, 0.003, 0.01)
        ],
        "p1_loop": [
            replace(BASE, name=f"loop-lr{lr:g}", architecture="loop", lr=lr)
            for lr in (0.001, 0.003, 0.01)
        ],
        "p3_sam": [replace(BASE, name="sam-lr0.003-rho0.05", optimizer="sam")],
    }


def launch(configs: list[Config], gpu: str = "H100") -> None:
    import modal

    from modal_utils import MODAL_ENVIRONMENT, VOLUME_MOUNTS, app, build_image

    from .training import run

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
        for config in configs:
            call = remote.spawn(config)
            print(config.name, call.object_id, flush=True)


def run_local(configs: list[Config], out: Path, root: Path) -> None:
    """Train configs one after another on the local GPU, skipping finished ones."""
    from .training import train

    for config in configs:
        target = out / config.name
        if (target / "summary.json").is_file():
            continue
        if (target / "model.pt").exists():
            (target / "model.pt").unlink()
        print("local:", config.name, flush=True)
        # A 16 GB consumer GPU fits microbatches of 16 sequences; the update is
        # the same as with one 64-sequence microbatch.
        train(replace(config, micro_batch=16), root=root, output=target)
        (target / "model.pt").unlink()


def fetch(out: Path, volume: str = "volume-dl_alchemy") -> list[str]:
    """Download every finished run's small JSON files; skip unfinished runs."""
    names = [c.name for configs in groups().values() for c in configs]
    done = []
    for name in names:
        target = out / name
        if (target / "summary.json").is_file():
            done.append(name)
            continue
        target.mkdir(parents=True, exist_ok=True)
        for file in ("summary.json", "history.json"):
            result = subprocess.run(
                [
                    "uv",
                    "run",
                    "python",
                    "-m",
                    "modal",
                    "volume",
                    "get",
                    "--force",
                    volume,
                    f"/ckpts/a6/{name}/{file}",
                    str(target / file),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                break
        if (target / "summary.json").is_file():
            done.append(name)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "launch", "local", "fetch"))
    parser.add_argument("groups", nargs="*", help="group keys or run names")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--root", type=Path, help="local A6 reference root")
    args = parser.parse_args()
    table = groups()
    by_name = {c.name: c for configs in table.values() for c in configs}

    def select(keys: list[str]) -> list[Config]:
        """Expand group keys; any other key must be a single run name."""
        return [c for key in keys for c in table.get(key, None) or [by_name[key]]]

    if args.command == "list":
        for key, configs in table.items():
            print(key, [c.name for c in configs])
    elif args.command == "launch":
        launch(select(args.groups))
    elif args.command == "local":
        if args.out is None or args.root is None:
            parser.error("local needs --out and --root")
        run_local(select(args.groups), args.out, args.root)
    else:
        if args.out is None:
            parser.error("fetch needs --out")
        done = fetch(args.out)
        print(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
