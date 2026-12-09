"""Tests for the A2 P4 parametrizations, Muon and the five-step stress test."""

import math
from dataclasses import replace
from typing import Any

import pytest
import torch

from experiments.a2_hparam_scaling.muon import MuonWithAuxAdam, newton_schulz
from experiments.a2_hparam_scaling.p4_mup import (
    ScaledLM,
    TrainingProbe,
    WidthRule,
    adamw_groups,
    build_p4_optimizer,
    optimizer_choice,
    p4_config,
    readout_movement_alignment,
    update_alignment,
    width_config,
)
from experiments.a2_hparam_scaling.p4_stress import (
    StressConfig,
    StressTransformer,
    initialize,
    parameter_groups,
    run,
)


def _model(width: int, width_rule: WidthRule = "baseline", **kwargs: Any) -> ScaledLM:
    torch.manual_seed(0)
    config = replace(width_config(width, kwargs.pop("depth", 2)), context_length=16)
    model = ScaledLM(config, width_rule=width_rule, **kwargs)
    torch.manual_seed(0)
    model.initialize_parameters()
    return model


def test_alignment_extremes():
    torch.manual_seed(0)
    n = 256
    x = torch.randn(64, n)
    # A rank-one gradient built from one input is fully aligned with it.
    delta = torch.randn(32, 1) @ x[:1]
    assert update_alignment(delta, x[:1]) == pytest.approx(1.0, abs=1e-6)
    # An independent Gaussian update has R close to sqrt(n).
    alpha = update_alignment(torch.randn(32, n), x)
    assert alpha == pytest.approx(0.5, abs=0.05)
    assert readout_movement_alignment(torch.randn(100, n), x) == pytest.approx(
        0.5, abs=0.05
    )


def test_mup_rescales_the_shared_draw():
    base, mup = _model(1024), _model(1024, "mup")
    m = 1024 / 512
    embed = base.get_input_embeddings().weight
    torch.testing.assert_close(mup.get_input_embeddings().weight, embed * m)
    readout = base.get_output_embeddings().weight
    torch.testing.assert_close(
        mup.get_output_embeddings().weight, readout * math.sqrt(m)
    )
    assert mup.output_multiplier == pytest.approx(1 / m)
    assert base.output_multiplier == 1.0
    almost = _model(1024, "almost_mup")
    torch.testing.assert_close(almost.get_output_embeddings().weight, readout)
    assert almost.output_multiplier == 1.0


def test_adamw_groups_follow_the_tables():
    model = _model(1024, "mup", depth=4, depth_rule="depth_mup", base_depth=2)
    groups = {g["kind"]: g for g in adamw_groups(model, 0.01, 0.1)}
    r = 4 / 2
    assert groups["hidden"]["lr"] == pytest.approx(0.01 / 2 * r**-0.5)
    assert groups["block_norm"]["lr"] == pytest.approx(0.01 * r**-0.5)
    assert groups["hidden"]["eps"] == pytest.approx(1e-8 * r**-0.5)
    for kind in ("embedding", "readout", "final_norm"):
        assert groups[kind]["lr"] == 0.01 and groups[kind]["eps"] == 1e-8
    assert groups["readout"]["weight_decay"] == 0.1
    assert groups["embedding"]["weight_decay"] == 0.0
    assert groups["block_norm"]["weight_decay"] == 0.0
    covered = sum(len(g["params"]) for g in groups.values())
    assert covered == len(list(model.parameters()))
    layer = model.model.layers[0]
    assert layer.residual_multiplier == pytest.approx(r**-0.5)


def test_completep_scales_residuals_not_lr():
    model = _model(512, depth=8, depth_rule="completep", base_depth=2)
    groups = {g["kind"]: g for g in adamw_groups(model, 0.01, 0.1)}
    assert groups["hidden"]["lr"] == 0.01
    assert groups["hidden"]["eps"] == pytest.approx(1e-8 / 4)
    assert model.model.layers[0].residual_multiplier == pytest.approx(0.25)


def test_scaled_lm_matches_the_course_model_at_the_base_width():
    from modeling import AutoregressiveLM, initialize_model

    config = replace(width_config(512, 2), context_length=16)
    torch.manual_seed(0)
    course = AutoregressiveLM(config)
    torch.manual_seed(0)
    initialize_model(course)
    ours = _model(512, "mup")
    tokens = torch.randint(0, 4096, (2, 16))
    torch.testing.assert_close(ours(tokens), course(tokens))


def test_newton_schulz_flattens_the_spectrum():
    torch.manual_seed(0)
    g = torch.randn(64, 32) @ torch.diag(torch.logspace(-2, 0, 32))
    s = torch.linalg.svdvals(newton_schulz(g).float())
    assert s.min() > 0.5 and s.max() < 1.3


def test_muon_optimizer_steps_and_routes_groups():
    model = _model(128, "mup")
    optimizer = build_p4_optimizer(model, "muon", 0.02, 0.1, 0.9, 0.95)
    assert isinstance(optimizer, MuonWithAuxAdam)
    kinds = {g["kind"]: g["use_muon"] for g in optimizer.param_groups}
    assert kinds["hidden"] and not kinds["readout"]
    tokens = torch.randint(0, 4096, (2, 16))
    before = [p.detach().clone() for p in model.parameters()]
    model(tokens).float().logsumexp(-1).mean().backward()
    optimizer.step()
    assert all(
        not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True)
    )


def test_training_probe_records_alignment():
    model = _model(128, "mup")
    optimizer = build_p4_optimizer(model, "adamw", 0.01, 0.1, 0.9, 0.95)
    tokens = torch.randint(0, 4096, (2, 16))
    probe = TrainingProbe(model, tokens, steps=[1, 2], last_step=3)
    optimizer.register_step_pre_hook(lambda opt, *_: probe.before_step(opt))
    optimizer.register_step_post_hook(lambda *_: probe.after_step())
    for _ in range(3):
        optimizer.zero_grad()
        model(tokens).float().logsumexp(-1).mean().backward()
        optimizer.step()
    assert [r["step"] for r in probe.records] == [0, 1, 2, 3]
    alpha = probe.records[1]["alpha_upd"]
    assert set(alpha) >= {"lm_head", "model.layers.0.mlp.down_proj"}
    assert all(a is None or 0 < a < 1.2 for a in alpha.values())
    assert probe.records[2]["feature_movement"] > 0


def test_p4_config_names_and_optimizer_choice():
    config = p4_config(256, 0.003, width_rule="mup", optimizer="muon")
    assert config.run_name == "a2p4-w256-d8-mup-muon-lr0.003"
    assert optimizer_choice(config) == "muon"
    hyperball = p4_config(256, 0.01, optimizer="hyperball", weight_decay=0.0)
    assert optimizer_choice(hyperball) == "hyperball"
    assert hyperball.optimizer_name == "hyperball"


def _stress(**kwargs: Any) -> StressConfig:
    base = StressConfig(
        width=128, depth=2, vocab=64, context=16, batch=4, microbatch=2,
        probe_sequences=2,
    )  # fmt: skip
    return replace(base, **kwargs)


def test_stress_policies():
    c = _stress(policy="mup", width=1024)
    torch.manual_seed(0)
    model = StressTransformer(c)
    initialize(model)
    assert model.output_multiplier == pytest.approx(0.5)
    lrs = {
        g["params"][0].shape: g["lr"] for g in parameter_groups(model)
    }  # Hidden matrices at eta/m.
    assert lrs[(1024, 1024)] == pytest.approx(c.learning_rate / 2)
    assert model.head.weight.std().item() == pytest.approx(512**-0.5, rel=0.05)
    depth = _stress(width=64, depth=8, policy="completep", base_width=64)
    model = StressTransformer(depth)
    initialize(model)
    assert model.blocks[3].residual_multiplier == pytest.approx(0.25)
    groups = parameter_groups(model)
    block_eps = {g["eps"] for g in groups if g["lr"] == depth.learning_rate}
    assert block_eps == {1e-8, 1e-8 / 4}


def test_shared_block_stress_model_lists_one_block():
    c = _stress(width=64, depth=6, tied=True, policy="mup", base_width=64)
    model = StressTransformer(c)
    independent = StressTransformer(replace(c, tied=False))
    assert len(list(model.parameters())) < len(list(independent.parameters()))
    assert model.blocks[0] is model.blocks[5]


def test_stress_run_on_cpu():
    c = _stress(learning_rate=3e-3)
    # Counting sequences: each next token is predictable from the current one.
    starts = torch.randint(0, 64, (24, 1))
    tokens = (starts + torch.arange(16)) % 64
    train, val = tokens[:20], tokens[20:]
    result = run(c, train, val, torch.device("cpu"))
    history = result["history"]
    assert [row["step"] for row in history] == list(range(6))
    assert history[-1]["val_loss"] < history[0]["val_loss"]
    assert history[1]["alpha_upd"]["head"] is not None
    assert history[0]["omega_move"] is None and history[1]["omega_move"] is not None


def test_vertex_fit_uses_the_best_point_and_its_neighbors():
    from experiments.a2_hparam_scaling.p4_analysis import vertex_fit

    lrs = [0.001, 0.002, 0.004, 0.008, 0.016]
    losses = [3.0 + (math.log(lr) - math.log(0.003)) ** 2 for lr in lrs]
    losses[-1] = math.inf  # A diverged run never becomes the optimum.
    fit = vertex_fit(lrs, losses)
    assert fit.lr == pytest.approx(0.003)
    assert fit.loss == pytest.approx(3.0)
    assert not fit.edge
    edge = vertex_fit(lrs[:3], [3.3, 3.2, 3.1])
    assert edge.edge and edge.lr == pytest.approx(0.004)


def test_power_law_recovers_the_exponent():
    from experiments.a2_hparam_scaling.p4_analysis import power_law

    widths = [128, 256, 512]
    coefficient, exponent = power_law(widths, [0.5 * w**-0.9 for w in widths])
    assert exponent == pytest.approx(-0.9)
    assert coefficient == pytest.approx(0.5)


def test_penalty_is_measured_loss_minus_fitted_minimum():
    from experiments.a2_hparam_scaling.p4_analysis import penalty

    lrs = [0.001, 0.002, 0.004, 0.008]
    losses = [3.0 + (math.log(lr) - math.log(0.003)) ** 2 for lr in lrs]
    assert penalty(lrs, losses, 0.008) == pytest.approx(losses[3] - 3.0)
    assert penalty(lrs, losses, 0.0021) == pytest.approx(losses[1] - 3.0)


def test_stress_residual_table_reads_block_positions(tmp_path):
    import json

    from experiments.a2_hparam_scaling.p4_analysis import stress_residuals

    cell = {
        "name": "cell",
        "config": {
            "width": 64,
            "depth": 100,
            "policy": "mup",
            "tied": False,
            "learning_rate": 0.01,
        },
        "history": [{"step": 0, "residual_rms": {"block0": 1.0, "block99": 3.0}}],
    }
    (tmp_path / "local_stress").mkdir()
    (tmp_path / "local_stress" / "cell.json").write_text(json.dumps(cell))
    table = stress_residuals(tmp_path)
    assert table["relative_depth"].tolist() == [0.01, 1.0]
    assert table["source"].unique().tolist() == ["local"]


def test_run_into_skips_finished_cells(tmp_path):
    from experiments.a2_hparam_scaling.p4_stress import run_into

    c = _stress(learning_rate=3e-3)
    (tmp_path / f"{c.name}.json").write_text("{}")
    zeros = torch.zeros(4, 16, dtype=torch.long)
    assert run_into([c], tmp_path, (zeros, zeros[:2]), torch.device("cpu")) == []


def test_run_tables_average_hidden_alignment(tmp_path):
    import json

    from experiments.a2_hparam_scaling.p4_analysis import run_tables

    alpha = {"model.layers.0.mlp.up_proj": 0.6, "q": 0.8, "lm_head": 0.9}
    probes = [
        {"step": 0, "logit_rms": 1.0, "omega_move": None},
        {"step": 1, "logit_rms": 1.1, "omega_move": 0.5, "alpha_upd": alpha},
    ]
    run = {
        "run_name": "r",
        "width": 128,
        "depth": 8,
        "optimizer": "adamw",
        "learning_rate": 0.003,
        "final_val_loss": 3.5,
        "val_curve": [],
        "probes": probes,
    }
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "r.json").write_text(json.dumps(run))
    runs, table = run_tables(tmp_path)
    assert runs["final_val_loss"].tolist() == [3.5]
    assert table["alpha_hidden"].tolist()[1] == pytest.approx(0.7)
    assert table["alpha_readout"].tolist()[1] == pytest.approx(0.9)
    assert math.isnan(table["alpha_hidden"].tolist()[0])


def test_stress_alignment_is_averaged_per_matrix_type(tmp_path):
    import json

    from experiments.a2_hparam_scaling.p4_analysis import stress_tables

    config = {"width": 64, "depth": 2, "policy": "mup", "tied": False,
              "learning_rate": 0.01}  # fmt: skip
    record = {"step": 1, "val_loss": 8.0, "logit_rms": 1.0, "final_residual_rms": 1.0,
              "feature_movement": 0.1, "omega_move": 0.5,
              "alpha_upd": {"blocks.0.q": 0.6, "blocks.1.q": 0.8, "head": 0.9}}  # fmt: skip
    cell = {"name": "c", "config": config, "final_val_loss": 7.0,
            "history": [{**record, "step": 0, "alpha_upd": None}, record]}  # fmt: skip
    (tmp_path / "local_stress").mkdir()
    (tmp_path / "local_stress" / "c.json").write_text(json.dumps(cell))
    _, alignment = stress_tables(tmp_path)
    by_type = alignment.set_index("matrix_type")["alpha_upd"]
    assert by_type["q"] == pytest.approx(0.7)
    assert by_type["head"] == pytest.approx(0.9)
