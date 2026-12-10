"""Summarize A6 references and our runs into small files for the book.

Everything the chapter 10 and 11 figures read is written to
``book/rundata/a6``:

    uv run python -m experiments.a6_generalization.book_data refs
    uv run python -m experiments.a6_generalization.book_data runs --runs DIR
    uv run python -m experiments.a6_generalization.book_data probes \\
        --runs DIR --root A6_REFERENCE_ROOT

``refs`` only reads the JSON bundles tracked in ``references/``. ``runs``
reads the ``summary.json``/``history.json`` pairs that ``book_runs fetch`` and
``book_runs local`` produce. ``probes`` needs a GPU and the released arrays:
it measures the pretrained checkpoints before fine-tuning, the sharpness of
the supplied baseline, and ensembles of our dropout members.
"""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

from .analysis import chunk_bootstrap, power_law, predict

REFERENCES = Path(__file__).with_name("references")
OUT = Path(__file__).resolve().parents[2] / "book" / "rundata" / "a6"


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def write_json(name: str, data: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1) + "\n")


def load(name: str) -> dict:
    return json.loads((REFERENCES / f"{name}.json").read_text())


def steps_per_epoch(batch: int, ntrain: int = 30000) -> int:
    return math.ceil(ntrain / batch)


def history_rows(run: dict, label: dict) -> list[dict]:
    per_epoch = steps_per_epoch(run.get("batch", 64), run.get("ntrain", 30000))
    rows = []
    for h in run["history"]:
        epoch = h["epochs"] if "epochs" in h else h["step"] / per_epoch
        rows.append(dict(label, epoch=epoch, validation_nll=h["validation_nll"]))
    return rows


def references() -> None:
    wd = load("wd_tuning")
    write_csv(
        "ref_wd_tuning_history.csv",
        [row for r in wd["runs"] for row in history_rows(r, {"wd": r["wd"]})],
    )

    epochs = load("epoch_scaling")
    write_csv(
        "ref_epoch_scaling.csv",
        [
            dict(
                epochs=r["epochs"],
                lr=r["lr"],
                wd=r["wd"],
                validation_nll=r["validation_nll"],
            )
            for r in epochs["runs"]
        ],
    )
    write_csv(
        "ref_epoch_scaling_history.csv",
        [row for r in epochs["runs"] for row in history_rows(r, {"run": r["epochs"]})],
    )

    params = load("parameter_scaling")["runs"]
    write_csv(
        "ref_parameter_scaling.csv",
        [
            dict(
                depth=r["depth"],
                width=r["width"],
                parameters=r["parameters"],
                lr=r["lr"],
                wd=r["wd"],
                epochs=r["epochs"],
                training_flops=float(r["training_flops"]),
                validation_nll=r["validation_nll"],
            )
            for r in params
        ],
    )
    x = np.array([r["parameters"] for r in params], dtype=float)
    y = np.array([r["validation_nll"] for r in params])
    fits = {"all": power_law(x, y)}
    for drop in range(len(x)):
        keep = np.arange(len(x)) != drop
        try:
            fits[f"without_d{params[drop]['depth']}"] = power_law(x[keep], y[keep])
        except ValueError:
            fits[f"without_d{params[drop]['depth']}"] = None
    write_json("ref_parameter_fit.json", fits)

    grid = load("lr_wd_runs")
    write_csv(
        "ref_lr_wd_grid.csv",
        [
            dict(lr=r["lr"], wd=r["wd"], validation_nll=r["validation_nll"])
            for r in sorted(grid["runs"], key=lambda r: (r["lr"], r["wd"]))
        ],
    )

    schedules = load("schedules")["runs"]
    write_csv(
        "ref_schedules.csv",
        [
            dict(
                schedule=s,
                epochs=r["epochs"],
                lr=r["lr"],
                wd=r["wd"],
                validation_nll=r["validation_nll"],
            )
            for s, runs in schedules.items()
            for r in runs
        ],
    )
    write_csv(
        "ref_schedules_history.csv",
        [
            row
            for s, runs in schedules.items()
            for r in runs
            for row in history_rows(r, {"schedule": s, "epochs": r["epochs"]})
        ],
    )

    batch = load("batch_scaling")
    rows = []
    for r in batch["runs"]:
        sharp = r.get("sharpness") or {}
        row = dict(
            batch=r["batch"],
            lr=r["lr"],
            wd=r["wd"],
            validation_nll=r["validation_nll"],
        )
        for radius, probe in sharp.get("directional", {}).items():
            row[f"sharpness_{radius}"] = probe["max_loss_increase"]
        if sharp:
            row["train_probe_loss"] = sharp["base"]
            row["parameter_norm"] = sharp["parameter_norm"]
        rows.append(row)
    write_csv("ref_batch_scaling.csv", rows)
    write_csv(
        "ref_batch_history.csv",
        [row for r in batch["runs"] for row in history_rows(r, {"batch": r["batch"]})],
    )

    with np.load(REFERENCES / "ensemble_chunks.npz") as arrays:
        chunks = arrays["e32_p0"]
    write_json("ref_ensemble_fit.json", ensemble_summary(chunks))


def ensemble_summary(chunks: np.ndarray, repeats: int = 1000) -> dict:
    """Mean loss per K, paired chunk-bootstrap bands and fit sensitivity."""
    k = np.arange(1, len(chunks) + 1, dtype=float)
    mean = chunks.mean(-1)
    boot = chunk_bootstrap(chunks, repeats=repeats)
    fits = {}
    for name, keep in (("K1-5", k >= 1), ("K2-5", k >= 2), ("K1-4", k <= 4)):
        fit = power_law(k[keep], mean[keep])
        floors = []
        for b in range(0, repeats, 10):
            try:
                floors.append(power_law(k[keep], boot[keep, b])["offset"])
            except ValueError:
                continue
        fits[name] = dict(
            fit,
            floor_p05=float(np.percentile(floors, 5)),
            floor_p95=float(np.percentile(floors, 95)),
            predicted_k10=float(predict(fit, 10.0)),
        )
    return dict(
        k=k.tolist(),
        mean=mean.tolist(),
        p05=np.percentile(boot, 5, axis=-1).tolist(),
        p95=np.percentile(boot, 95, axis=-1).tolist(),
        gain_vs_k1_p05=np.percentile(boot[0] - boot, 5, axis=-1).tolist(),
        fits=fits,
    )


def runs(directory: Path) -> None:
    rows, histories = [], []
    for summary_path in sorted(directory.glob("*/summary.json")):
        summary = json.loads(summary_path.read_text())
        config = summary["config"]
        history = json.loads((summary_path.parent / "history.json").read_text())
        row = dict(
            name=config["name"],
            architecture=config["architecture"],
            optimizer=config["optimizer"],
            initialization=config["initialization"],
            adaptation=config["adaptation"],
            attention_dropout=config["attention_dropout"],
            seed=config["seed"],
            lr=config["lr"],
            wd=config["wd"],
            epochs=config["epochs"],
            ntrain=config["ntrain"],
            validation_nll=summary["validation_nll"],
            min_validation_nll=min(h["validation_nll"] for h in history),
            seconds=summary["seconds"],
            sharpness_0p05=summary["sharpness"]["max_loss_increase"],
            train_probe_loss=summary["sharpness"]["base_loss"],
        )
        rows.append(row)
        histories.extend(
            dict(
                name=config["name"],
                step=h["step"],
                epoch=h["epochs"],
                validation_nll=h["validation_nll"],
            )
            for h in history
        )
    write_csv("runs.csv", rows)
    write_csv("runs_history.csv", histories)
    print(f"{len(rows)} runs summarized")


def probes(directory: Path, root: Path) -> None:
    import torch

    from .common import VOCAB, Config, data
    from .models import build
    from .p3_optimization import directional_sharpness
    from .training import evaluate

    device = "cuda"
    train_rows, val = data(Config(), root)
    result = {}
    for init in ("related", "noise"):
        model = build(Config(initialization=init), root).to(device)
        result[f"zero_shot_{init}"] = evaluate(model, val, device=device)
    model = build(Config(), root)
    state = torch.load(
        root / "checkpoints/baseline_d8_e32_s42.pt",
        map_location="cpu",
        weights_only=False,
    )["model"]
    model.load_state_dict(state)
    model = model.to(device)
    result["baseline_sharpness"] = directional_sharpness(model, train_rows[:4])
    result["baseline_validation_nll"] = evaluate(model, val, device=device)
    write_json("probes.json", result)

    # Ensembles of the dropout members against the supplied no-dropout members
    # with the same seeds; probabilities are averaged before the log.
    bank = load("ensemble_bank")["groups"]["e32_p0"]
    plain = {m["seed"]: root / m["validation_logits"] for m in bank}
    labels = torch.as_tensor(np.asarray(val[:, 1:]), dtype=torch.long, device=device)
    rows = []
    for method, paths in (
        ("no dropout", [plain[s] for s in (42, 43, 44)]),
        (
            "attention dropout 0.05",
            [
                directory / f"attention-p0.05-s{s}" / "validation_logits.npy"
                for s in (42, 43, 44)
            ],
        ),
    ):
        # Use whichever members exist; dropout members may still be training.
        paths = [p for p in paths if p.is_file()]
        if not paths:
            continue
        logs = [
            torch.log_softmax(
                torch.as_tensor(np.load(p).astype(np.float32), device=device), -1
            )
            for p in paths
        ]
        assert logs[0].shape[-1] == len(VOCAB)
        for k in range(1, len(logs) + 1):
            losses = []
            for subset in itertools.combinations(range(len(logs)), k):
                members = torch.stack([logs[i] for i in subset])
                mixed = torch.logsumexp(members, 0) - math.log(k)
                losses.append(float(-mixed.gather(-1, labels[..., None]).mean()))
            rows.append(dict(method=method, k=k, validation_nll=float(np.mean(losses))))
    write_csv("ensemble_dropout.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("refs", "runs", "probes"))
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.command == "refs":
        references()
    elif args.command == "runs":
        runs(args.runs)
    else:
        probes(args.runs, args.root)


if __name__ == "__main__":
    main()
