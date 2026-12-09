import pytest
import torch

from lr_schedules import build_scheduler
from model_config import LMConfig
from modeling import AutoregressiveLM, initialize_model
from optimizers import HYPERBALL_ADAM_LR_RATIO, Hyperball, build_optimizer
from train import TrainConfig, checked_train_config, training_run_name


def _tiny_model() -> AutoregressiveLM:
    torch.manual_seed(0)
    config = LMConfig(
        name="tiny",
        vocab_size=11,
        context_length=6,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
    )
    model = AutoregressiveLM(config)
    initialize_model(model)
    return model


def _backward(model: AutoregressiveLM) -> None:
    ids = torch.randint(0, 11, (2, 6))
    logits = model(ids)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids.flatten()).backward()


def test_hyperball_keeps_matrix_norms_and_adam_updates_the_rest() -> None:
    model = _tiny_model()
    matrices = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]
    radii = [p.norm().item() for p in matrices]
    embedding = model.model.embed_tokens.weight.detach().clone()
    _backward(model)
    optimizer = build_optimizer(model, "hyperball", 0.03, 0.0, 0.9, 0.95)
    assert isinstance(optimizer, Hyperball)
    optimizer.step()
    assert [p.norm().item() for p in matrices] == pytest.approx(radii, rel=2e-6)
    assert not torch.equal(embedding, model.model.embed_tokens.weight)


def test_hyperball_groups_scale_together_under_the_schedule() -> None:
    model = _tiny_model()
    optimizer = build_optimizer(model, "hyperball", 0.03, 0.0, 0.9, 0.95)
    scheduler = build_scheduler(
        optimizer, lr_schedule="linear", warmup_steps=0, total_steps=10
    )
    for _ in range(5):
        optimizer.step()
        scheduler.step()
    matrix, other = (group["lr"] for group in optimizer.param_groups)
    assert matrix == pytest.approx(0.015)
    assert other == pytest.approx(0.015 * HYPERBALL_ADAM_LR_RATIO)


def test_hyperball_rejects_weight_decay() -> None:
    with pytest.raises(ValueError, match="weight decay"):
        build_optimizer(_tiny_model(), "hyperball", 0.03, 0.1, 0.9, 0.95)
    with pytest.raises(ValueError, match="weight decay"):
        checked_train_config(TrainConfig(optimizer_name="hyperball"))


def test_hyperball_is_a_valid_run_config() -> None:
    config = TrainConfig(optimizer_name="hyperball", weight_decay=0.0)
    assert checked_train_config(config).optimizer_name == "hyperball"
    assert "-hyperball" in training_run_name(config)
