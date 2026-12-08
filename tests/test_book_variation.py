import numpy as np
import pandas as pd

from book.figures.ch02_variation import (
    fit_scaling_law,
    ladder_params,
    recipe_of,
    seed_group,
)


def _row(**overrides: object) -> pd.Series:
    row: dict = {
        "run_name": "model-d8-lr0.003-tok614M",
        "depth": 8,
        "learning_rate": 0.003,
        "batch_size": 64,
        "weight_decay": 0.1,
        "warmup_percent": 0.01,
        "lr_schedule": "linear",
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_norm": 1.0,
        "dropout": 0.0,
        "model_seed": 42,
        "data_seed": 42,
        "deterministic": False,
        "perturb_one_token": False,
        "extra": None,
    }
    row.update(overrides)
    return pd.Series(row)


def test_scaling_law_fit_reports_slope() -> None:
    params = np.array([ladder_params(depth) for depth in range(4, 10)])
    loss = 1.5 * (params / 1e6) ** -0.38 + 2.5
    a, b, c = fit_scaling_law(params, loss)
    assert abs(b - 0.38) < 1e-6
    assert abs(a - 1.5) < 1e-5
    assert abs(c - 2.5) < 1e-5


def test_ladder_params_match_course_d16() -> None:
    # Quiz 1 Q7 states d16 has 251.7M parameters.
    assert round(ladder_params(16) / 1e6, 1) == 251.7


def test_recipe_of_recognizes_the_four_p2_recipes() -> None:
    assert recipe_of(_row()) == "base"
    assert recipe_of(_row(lr_schedule="constant")) == "constant"
    assert recipe_of(_row(dropout=0.2)) == "dropout0.2"
    assert recipe_of(_row(learning_rate=0.03)) == "lr0.03"
    assert recipe_of(_row(weight_decay=0.3)) is None
    assert recipe_of(_row(model_seed=1)) is None
    # Runs without metadata only record non-default seeds in their names.
    assert recipe_of(_row(data_seed=float("nan"))) == "base"


def test_seed_group_separates_sources() -> None:
    assert seed_group(_row(deterministic=True, model_seed=1)) == "init"
    assert seed_group(_row(deterministic=True, data_seed=2)) == "data"
    nondet = _row(run_name="model-d8-lr0.003-tok614M-nondet-rep1")
    assert seed_group(nondet) == "hardware"
    assert seed_group(_row(model_seed=3, data_seed=3)) == "all"
    reference = _row(
        run_name="model-d8-lr0.003-tok614M-deterministic-deterministic-reference-1",
        deterministic=True,
    )
    assert seed_group(reference) == "control"
    assert seed_group(_row()) is None
    assert seed_group(_row(deterministic=True, perturb_one_token=True)) is None


def test_recipe_of_ignores_runs_from_other_experiments() -> None:
    # P3 reruns keep every default but carry a run-name suffix.
    rerun = _row(run_name="model-d8-lr0.003-tok614M-nondet-rep1", extra="nondet-rep1")
    assert recipe_of(rerun) is None
    assert recipe_of(_row(extra="noqknorm")) is None


def test_seed_group_requires_the_base_d8_recipe() -> None:
    assert seed_group(_row(model_seed=1, data_seed=1, learning_rate=0.03)) is None
    assert seed_group(_row(model_seed=1, data_seed=1, depth=6)) is None
    assert seed_group(_row(model_seed=1, data_seed=1, dropout=0.2)) is None


def test_scaling_fit_uses_only_the_recipe_runs(tmp_path) -> None:
    from book.figures.ch02_variation import RECIPES, plot_scaling_law

    rows = []
    for name, (lr, schedule, dropout) in RECIPES.items():
        for depth in range(4, 10):
            loss = 1.5 * (ladder_params(depth) / 1e6) ** -0.3 + 2.5 + dropout
            rows.append(
                _row(
                    run_name=f"d{depth}-{name}",
                    depth=depth,
                    learning_rate=lr,
                    lr_schedule=schedule,
                    dropout=dropout,
                    final_val_loss=loss,
                )
            )
    clean = pd.DataFrame(rows)
    leaked = _row(
        run_name="model-d8-lr0.003-tok614M-nondet-rep1",
        extra="nondet-rep1",
        final_val_loss=9.0,
    )
    plot_scaling_law(clean, tmp_path)
    expected = pd.read_csv(tmp_path / "scaling_fits.csv")
    plot_scaling_law(pd.concat([clean, leaked.to_frame().T]), tmp_path)
    actual = pd.read_csv(tmp_path / "scaling_fits.csv")
    assert np.allclose(actual["pred_d16"], expected["pred_d16"])
