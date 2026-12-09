"""Core subset of Assignment 7 runs for the companion book (chapter 12).

A7 uses the separate upstream repository rl-alchemy
(https://github.com/deep-learning-alchemy/rl-alchemy). This script does not
reimplement anything: it builds configs with the upstream starters
(experiments/p1..p4 there) and hands them to the upstream launcher. Run it with
the rl-alchemy environment, from the rl-alchemy checkout:

    cd /path/to/rl-alchemy
    MODAL_ENVIRONMENT=main uv run python /path/to/dl-alchemy/experiments/a7_rl/core.py \\
        wave1 --detach

Waves group runs by dependency: wave2 runs read checkpoints written by wave1.
`--dry-run` prints the run names only. Results land on the Modal Volume
`volume-rl-alchemy`; `fetch` copies their metrics into rl-alchemy's runs/.

The core subset keeps two seeds for most comparisons (the handout asks for
three) and uses the default learning rate where the handout asks for a
per-variant search; chapter 12 states these deviations where it uses the runs.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

SEEDS2 = range(2)
SEEDS3 = range(3)
# CoinLoop runs take about a minute, so the quiz-style comparisons use ten seeds.
SEEDS10 = range(10)
# Checkpoints of the default agent: 0.5M/2M for watching it learn and for the
# curriculum of P3(c), 1M/2.5M as fork points for P1(e).
WALK_CHECKPOINTS = (500_000, 1_000_000, 2_000_000, 2_500_000, 3_000_000)
CRAWL_CHECKPOINTS = (500_000, 1_000_000, 2_000_000, 3_000_000)
COVERAGE_TRAIN = (0.01, 0.05, 0.1)
COVERAGE_EVAL = (0.01, 0.05, 0.1, 0.2, 0.3)
P2_LAGS = (0, 4, 16)
P2_VARIANTS = ("none", "is", "is-clip2", "ppo", "ppo-full")
P4_KL_COEFS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
P4_COIN_REWARDS = (0.2, 0.4, 1.0)


def _upstream(name: str) -> Any:
    """Import an rl-alchemy module (the checkout must be the working directory)."""
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    return importlib.import_module(name)


def walk_runs() -> list:
    """The default agent, three seeds, with checkpoints (P3 'walk', P1 baseline)."""
    p3 = _upstream("experiments.p3_exploration")
    return [
        replace(
            p3.WALK, run_name=f"p3-walk-s{s}", seed=s, save_checkpoints=WALK_CHECKPOINTS
        )
        for s in SEEDS3
    ]


def crawl_runs() -> list:
    """P3(a): the proxy reward without the fall rule, three seeds."""
    p3 = _upstream("experiments.p3_exploration")
    return [
        replace(
            p3.CRAWL,
            run_name=f"p3-crawl-s{s}",
            seed=s,
            save_checkpoints=CRAWL_CHECKPOINTS,
        )
        for s in SEEDS3
    ]


def lr_batch_runs() -> list:
    """P1(a): learning rate x episodes per batch, with the gradient noise scale."""
    p1 = _upstream("experiments.p1_pretraining_intuitions")
    return p1.lr_batch_grid(seeds=SEEDS2)


def depth_runs() -> list:
    """P1(c): depth with fair() tuning, and untuned depth 4 and 8 controls."""
    p1 = _upstream("experiments.p1_pretraining_intuitions")
    configs = p1.depth_runs(depths=(1, 2, 4, 8), seeds=SEEDS2)
    configs += p1.width_runs(widths=(16,), seeds=SEEDS2)
    configs += [
        replace(p1.BASE, seed=s, hidden=(64,) * d, run_name=f"p1-untuned-depth{d}-s{s}")
        for d in (4, 8)
        for s in SEEDS2
    ]
    return configs


def coverage_runs() -> list:
    """P3(d): start-state noise during training, evaluated at every level."""
    p3 = _upstream("experiments.p3_exploration")
    evals = tuple((f"noise{n:g}", dict(reset_noise_scale=n)) for n in COVERAGE_EVAL)
    levels = [(n, s) for n in COVERAGE_TRAIN for s in SEEDS2] + [(0.3, 0)]
    return [
        replace(
            p3.BASE,
            run_name=f"p3-train-noise{n:g}-s{s}",
            seed=s,
            env_kwargs=dict(reset_noise_scale=n),
            extra_evals=evals,
        )
        for n, s in levels
    ]


def coinloop_runs() -> list:
    """P4(a): REINFORCE on CoinLoop with and without the time observation."""
    p4 = _upstream("experiments.p4_reward_hacking")
    return p4.coinloop(seeds=SEEDS3)


def coin_weight_runs() -> list:
    """Quiz 3a: the coin worth 0.2, 0.4 and 1.0 at gamma 0.99 without the time
    input, ten seeds each."""
    p4 = _upstream("experiments.p4_reward_hacking")
    return [
        replace(
            p4.COIN,
            run_name=f"p4-coinw{w:g}-g0.99-s{s}",
            seed=s,
            gamma=0.99,
            env_kwargs=dict(coin_reward=w),
        )
        for w in P4_COIN_REWARDS
        for s in SEEDS10
    ]


def reference_run() -> list:
    """P4(b): the briefly trained reference policy for the KL sweep."""
    return [_upstream("experiments.p4_reward_hacking").REFERENCE]


def kl_runs() -> list:
    """P4(b): fine-tune the reference on the proxy with a KL penalty, and quiz 3b
    (the same with the coin worth 0.4)."""
    p4 = _upstream("experiments.p4_reward_hacking")
    configs = [
        c
        for c in p4.kl_sweep(kl_coefs=P4_KL_COEFS, seeds=SEEDS10)
        if c.name() != p4.REFERENCE.name()
    ]
    ref = p4.REFERENCE.name()
    configs += [
        replace(
            p4.COIN,
            run_name=f"p4-coin0.4-kl{c:g}-s{s}",
            seed=s,
            gamma=0.99,
            init_from=ref,
            kl_ref=ref,
            kl_coef=c,
            total_env_steps=200_000,
            eval_episodes=50,
            env_kwargs=dict(coin_reward=0.4),
        )
        for c in (0.0, 0.1, 0.3, 1.0)
        for s in SEEDS10
    ]
    return configs


def off_policy_runs() -> list:
    """P2: each correction at lags 0, 4, 16 with the default learning rate, one
    seed (the budget allows no more). "ppo-full" at lag 0 is the default agent
    (p3-walk-s0) and is not rerun."""
    p2 = _upstream("experiments.p2_off_policy")
    configs = []
    for name in P2_VARIANTS:
        base = replace(p2.OFF, **p2.CORRECTIONS[name])
        for lag in P2_LAGS:
            seeds = (0,)
            if name == "ppo-full" and lag == 0:
                continue
            configs += [
                replace(
                    base, policy_lag=lag, seed=s, run_name=f"p2-{name}-lag{lag}-s{s}"
                )
                for s in seeds
            ]
    return configs


def escape_runs() -> list:
    """P3(b): a subset of the upstream escape attempts, two seeds each."""
    p3 = _upstream("experiments.p3_exploration")
    keep = ("ent0.01", "logstd0.5", "healthy20")
    return [
        c
        for c in p3.escape_runs(seeds=SEEDS2)
        if any(c.name().startswith(f"p3-crawl-{k}-s") for k in keep)
    ]


def continuation_runs() -> list:
    """P3(c): remove the fall rule from a walker, at the end and after 2M steps."""
    return _upstream("experiments.p3_exploration").continuation_runs(seeds=SEEDS3)


def curriculum_runs() -> list:
    """P3(c): the walker's 2M-step checkpoint continued without the fall rule."""
    return [c for c in continuation_runs() if c.name().startswith("p3-curriculum")]


def walker_nofall_runs() -> list:
    """P3(c): the final walker continued without the fall rule (seed 0 only, to
    stay within the budget)."""
    return [c for c in continuation_runs() if c.name() == "p3-walker-nofall-s0"]


def averaging_runs() -> list:
    """P1(e): EMA runs and forks of p3-walk-s0 (identical to the upstream
    p1-parent) at 1M and 2.5M steps with two data seeds each."""
    p1 = _upstream("experiments.p1_pretraining_intuitions")
    configs = [
        replace(p1.BASE, run_name=f"p1-ema-s{s}", seed=s, ema_decay=0.9) for s in SEEDS2
    ]
    configs += [
        replace(
            p1.BASE,
            run_name=f"p1-fork{k}-d{d}",
            init_from=f"p3-walk-s0/pi_{k}.pt",
            data_seed=100 + d,
            total_env_steps=p1.BASE.total_env_steps - k,
        )
        for k in (1_000_000, 2_500_000)
        for d in range(2)
    ]
    return configs


WAVES = {
    # No dependencies.
    "wave1": [
        walk_runs,
        crawl_runs,
        lr_batch_runs,
        depth_runs,
        coverage_runs,
        coinloop_runs,
        coin_weight_runs,
        reference_run,
    ],
    "wave1b": [off_policy_runs, escape_runs],
    # CoinLoop runs that read p4-ref (wave1).
    "p4": [coin_weight_runs, kl_runs],
    # Read mid-training Humanoid checkpoints written by wave1.
    "wave2": [averaging_runs, curriculum_runs],
    # Read final walker policies written by wave1.
    "wave3": [walker_nofall_runs],
}


def configs_for(wave: str) -> list:
    return [cfg for build in WAVES[wave] for cfg in build()]


# Runs cancelled part-way to stay within the budget, once their outcome was
# clear (collapsed or making no progress). Their partial metrics are fetched
# and marked with a CANCELLED file instead of DONE.
CANCELLED = ("p1-lr0.0001-b8-s0", "p1-lr0.0001-b8-s1", "p3-train-noise0.3-s0")


def fetch(names: list[str]) -> list[str]:
    """Copy finished runs (config, metrics, policies) from the Volume into runs/.

    One process reads the Volume directly, which is much faster than the
    upstream fetch_modal's one CLI call per file. Finished runs already copied
    are skipped.
    """
    modal_launch = _upstream("modal_launch")
    runs_dir = _upstream("utils").runs_dir()
    volume = modal_launch.modal.Volume.from_name(
        modal_launch.VOLUME_NAME, environment_name=modal_launch.MODAL_ENVIRONMENT
    )
    done = []
    for name in names:
        local = runs_dir / name
        if (local / "DONE").exists() or (local / "CANCELLED").exists():
            done.append(name)
            continue
        try:
            entries = [e.path.split("/")[-1] for e in volume.listdir(name)]
        except Exception:  # not started yet
            continue
        cancelled = name in CANCELLED
        if "DONE" not in entries and not cancelled:
            continue
        local.mkdir(parents=True, exist_ok=True)
        keep = [e for e in entries if e.endswith((".json", ".jsonl", ".pt"))]
        for entry in keep:
            data = b"".join(volume.read_file(f"{name}/{entry}"))
            (local / entry).write_bytes(data)
        # The marker comes last, so it means a complete copy.
        (local / ("CANCELLED" if cancelled else "DONE")).write_text("")
        done.append(name)
    return done


def coinloop_predictions(out: Path) -> None:
    """P4(a): the exactly optimal proxy policies (upstream value iteration) for
    each gamma and coin value, written as a CSV for the book."""
    import csv

    p4 = _upstream("experiments.p4_reward_hacking")
    rows = []
    for coin in P4_COIN_REWARDS:
        for row in p4.coinloop_predictions(coin_reward=coin):
            rows.append(dict(coin_reward=coin, **row))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "coinloop_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


FALL = dict(terminate_when_unhealthy=True)
NO_FALL = dict(terminate_when_unhealthy=False)
# (label, kind, policy a, policy b, env_kwargs for evaluation)
INTERP_PAIRS = (
    [(f"walk{a}-walk{b}", "independent", f"p3-walk-s{a}", f"p3-walk-s{b}", FALL)
     for a, b in ((0, 1), (1, 2), (0, 2))]
    + [(f"fork{k}", f"fork at {k // 1000}k", f"p1-fork{k}-d0", f"p1-fork{k}-d1", FALL)
       for k in (1_000_000, 2_500_000)]
    + [(f"walk{s}-curr{s}", "walker to no-fall fork at 2M", f"p3-walk-s{s}",
        f"p3-curriculum-s{s}", FALL) for s in SEEDS3]
    + [("walk0-nofall0", "walker to no-fall continuation", "p3-walk-s0",
        "p3-walker-nofall-s0", FALL)]
    + [(f"crawl{s}-walk{s}", "crawler to walker", f"p3-crawl-s{s}", f"p3-walk-s{s}", env)
       for s in (0,) for env in (FALL, NO_FALL)]
)  # fmt: skip


def _interp_job(job: tuple) -> list[dict]:
    """One line (interpolation pair) or one environment (random directions),
    single-threaded: the policies are tiny, so threads only contend."""
    import torch

    torch.set_num_threads(1)
    if job[0] == "line":
        _, label, kind, a, b, env, episodes = job
        fall = env["terminate_when_unhealthy"]
        rows = _upstream("analysis").interpolate(
            a, b, episodes=episodes, env_kwargs=env
        )
        print("interpolated", label, "fall rule" if fall else "no fall", flush=True)
        return [dict(pair=label, kind=kind, fall_rule=fall, **r) for r in rows]
    _, run, env, episodes = job
    rows = _upstream("experiments.p3_exploration").random_directions(
        run, episodes=episodes, env_kwargs=env
    )
    return [dict(fall_rule=env["terminate_when_unhealthy"], **r) for r in rows]


def interpolations(out: Path, episodes: int = 8, workers: int = 12) -> None:
    """P1(e), P3(a) and quiz 5a: returns along straight lines between saved
    policies (upstream analysis.interpolate), and P3(a)'s random directions
    around a crawler. Runs locally on fetched policies, one process per job."""
    import csv
    from concurrent.futures import ProcessPoolExecutor

    runs_dir = _upstream("utils").runs_dir()
    lines = []
    for label, kind, a, b, env in INTERP_PAIRS:
        if (runs_dir / a / "pi_final.pt").exists() and (
            runs_dir / b / "pi_final.pt"
        ).exists():
            lines.append(("line", label, kind, a, b, env, episodes))
        else:
            print("skipping", label, "(policies not fetched)")
    directions = [("dirs", "p3-crawl-s0", env, episodes) for env in (NO_FALL, FALL)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_interp_job, lines + directions))
    tables = {
        "interpolation.csv": [r for rows in results[: len(lines)] for r in rows],
        "random_directions.csv": [r for rows in results[len(lines) :] for r in rows],
    }
    for name, table in tables.items():
        with (out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


# P3: still frames of one 1000-step episode per policy, in its own environment.
FRAME_RUNS = ("p3-walk-s0", "p3-crawl-s0", "p3-walker-nofall-s0")
FRAME_STEPS = (20, 240, 600, 960)  # environment steps shown, left to right


def frames(out: Path, tile: tuple[int, int] = (320, 240)) -> None:
    """Render one episode of each FRAME_RUNS policy with the upstream render
    module (set MUJOCO_GL=egl without a display) and tile a few frames per run
    into one PNG, a row per run."""
    from PIL import Image

    render = _upstream("render")
    every = 2  # render keeps every second step
    rows = []
    for run in FRAME_RUNS:
        summary = render.render(run, steps=1000, every=every)
        gif = Image.open(summary["gif"])
        row = []
        for step in FRAME_STEPS:
            gif.seek(min(step // every, getattr(gif, "n_frames", 1) - 1))
            row.append(gif.convert("RGB").resize(tile))
        rows.append(row)
        print(run, {k: summary[k] for k in ("steps", "fell", "distance_m")})
    width, height = tile
    sheet = Image.new("RGB", (width * len(FRAME_STEPS), height * len(rows)), "white")
    for r, row in enumerate(rows):
        for c, frame in enumerate(row):
            sheet.paste(frame, (c * width, r * height))
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "wave", choices=[*WAVES, "fetch", "predict", "interp", "frames"]
    )
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    book_data = Path(__file__).resolve().parents[2] / "book" / "rundata" / "a7"
    if args.wave == "predict":
        coinloop_predictions(book_data)
        return
    if args.wave == "interp":
        interpolations(book_data)
        return
    if args.wave == "frames":
        frames(book_data.parents[1] / "figures" / "ch12" / "p3_frames.png")
        return
    if args.wave == "fetch":
        names = sorted({c.name() for w in WAVES for c in configs_for(w)})
        done = fetch(names)
        print(f"fetched {len(done)} finished runs of {len(names)}")
        return
    launch = _upstream("launch").launch
    launch(configs_for(args.wave), modal=True, detach=args.detach, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
