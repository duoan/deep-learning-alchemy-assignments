"""CPU checks for the book's A4 checkpoint diagnostics."""

import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import TypeVar, cast

import pytest
import torch

from experiments.a4_stability import book_measure
from experiments.a4_stability import p1_transformer_depth as p1
from experiments.a4_stability import p2_rnn_depth as p2
from experiments.a4_stability import p4_recurrent_updates as p4
from experiments.a4_stability.common import training_config
from model_config import LMConfig
from train import build_model

TINY = LMConfig("tiny", 32, 8, 16, 32, 2, 2, 2, head_dim=8)
ModelT = TypeVar("ModelT", bound=torch.nn.Module)


def build(cls: type[ModelT]) -> ModelT:
    cfg = training_config(
        cls, problem=4, model_config=TINY, precision="fp32", torch_compile_mode=None
    )
    with redirect_stdout(io.StringIO()):
        return cast(ModelT, build_model(cfg, device="cpu"))


def test_embedding_gradients_are_causal_for_the_last_token():
    torch.manual_seed(0)
    tokens = torch.randint(0, TINY.vocab_size, (2, 9))
    for cls in (p1.Transformer, p2.ModernRNN, p4.GRU):
        model = build(cls)
        grads = book_measure.embedding_gradients(model, tokens)
        assert len(grads["last"]) == len(grads["full"]) == 8
        assert all(g > 0 for g in grads["full"])
        # The final position always influences the last-token loss.
        assert grads["last"][-1] > 0


def test_embedding_gradients_match_autograd():
    torch.manual_seed(0)
    tokens = torch.randint(0, TINY.vocab_size, (2, 9))
    model = build(p2.ModernRNN)
    grads = book_measure.embedding_gradients(model, tokens)
    embedded = model.embedding(tokens[:, :-1]).detach().requires_grad_(True)
    logits = model.lm_head(model.output_norm(model.run_depth(embedded)))
    loss = torch.nn.functional.cross_entropy(logits[:, -1], tokens[:, -1])
    loss.backward()
    assert embedded.grad is not None
    expected = embedded.grad.square().mean((0, 2)).sqrt()
    torch.testing.assert_close(
        torch.tensor(grads["last"], dtype=expected.dtype), expected
    )


def test_gate_statistics_cover_learned_gates_only():
    tokens = torch.randint(0, TINY.vocab_size, (2, 9))
    stats = book_measure.gate_statistics(build(p4.GRU), tokens)
    assert set(stats) == {"update1", "reset1", "update2", "reset2"}
    for entry in stats.values():
        assert 0 < entry["mean"] < 1
        assert 0 <= entry["outside_01_09"] <= 1
        assert sum(entry["histogram"]) == pytest.approx(1.0)
    fixed = book_measure.gate_statistics(build(p4.FixedWrite025GRU), tokens)
    assert set(fixed) == {"reset1", "reset2"}
    assert book_measure.gate_statistics(build(p2.ModernRNN), tokens) == {}


def test_context_curve_is_zero_when_all_context_is_kept():
    tokens = torch.randint(0, TINY.vocab_size, (3, 9))
    model = build(p1.Transformer)
    curve = book_measure.context_curve(model, tokens, keeps=(2, 8))
    assert curve["increase"]["8"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert set(curve["increase"]) == {"2", "8"}


def test_readout_lag_cosine_uses_the_head_input():
    torch.manual_seed(0)
    tokens = torch.randint(0, TINY.vocab_size, (2, 9))
    for cls in (p1.Transformer, p2.ModernRNN):
        model = build(cls)
        cosine = book_measure.readout_lag_cosine(model, tokens, lags=(1, 4, 16))
        assert set(cosine) == {"1", "4"}
        assert all(-1.0 <= value <= 1.0 for value in cosine.values())
    model = build(p2.ModernRNN)
    with torch.no_grad():
        h = model.output_norm(model.run_depth(model.embedding(tokens[:, :-1])))
    expected = torch.nn.functional.cosine_similarity(h[:, 1:], h[:, :-1], dim=-1)
    cosine = book_measure.readout_lag_cosine(model, tokens, lags=(1,))
    assert cosine["1"] == pytest.approx(expected.mean().item(), rel=1e-5)


def test_run_names_and_dirs(tmp_path: Path):
    assert book_measure.parse_run_name("a4-rnn-no-residual-lr0.001") == (
        "rnn-no-residual",
        0.001,
    )
    (tmp_path / "a4-d8-lr0.003-0123abcd").mkdir()
    (tmp_path / "a4-d8-lr0.0035-0123abcd").mkdir()
    found = book_measure.find_run_dir(tmp_path, "a4-d8-lr0.003")
    assert found.name == "a4-d8-lr0.003-0123abcd"
    with pytest.raises(FileNotFoundError):
        book_measure.find_run_dir(tmp_path, "a4-rnn-lr0.001")


def test_run_dir_prefers_the_single_finished_attempt(tmp_path: Path):
    from model_io import model_config_path, model_weights_path

    (tmp_path / "a4-d8-lr0.003-aaaa").mkdir()
    finished = tmp_path / "a4-d8-lr0.003-bbbb"
    finished.mkdir()
    model_config_path(finished).write_text("{}")
    model_weights_path(finished).write_bytes(b"")
    assert book_measure.find_run_dir(tmp_path, "a4-d8-lr0.003") == finished
    (tmp_path / "a4-rnn-lr0.001-aaaa").mkdir()
    (tmp_path / "a4-rnn-lr0.001-bbbb").mkdir()
    with pytest.raises(FileNotFoundError):
        book_measure.find_run_dir(tmp_path, "a4-rnn-lr0.001")
