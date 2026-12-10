"""Checks for the residual and recurrent variants added for the book's A4 runs."""

import io
from contextlib import redirect_stdout
from typing import TypeVar, cast

import torch
from torch.nn import functional as F

from experiments.a4_stability import book_runs, sweeps
from experiments.a4_stability import p1_transformer_depth as p1
from experiments.a4_stability import p3_attention_residuals as p3
from experiments.a4_stability import p4_recurrent_updates as p4
from experiments.a4_stability.common import training_config
from model_config import LMConfig
from train import build_model

TINY = LMConfig("tiny", 32, 8, 16, 32, 2, 2, 2, head_dim=8)
ModelT = TypeVar("ModelT", bound=torch.nn.Module)


def build(cls: type[ModelT]) -> ModelT:
    cfg = training_config(
        cls, problem=3, model_config=TINY, precision="fp32", torch_compile_mode=None
    )
    with redirect_stdout(io.StringIO()):
        return cast(ModelT, build_model(cfg, device="cpu"))


def test_learned_depth_starts_as_the_additive_baseline():
    tokens = torch.arange(16).reshape(2, 8)
    for learned, baseline in (
        (p3.LearnedTransformer, p1.Transformer),
        (p3.LearnedRNN, p3.MODELS["rnn_baseline"]),
    ):
        model, reference = build(learned), build(baseline)
        # Same branch parameters; only the routers are extra.
        reference.load_state_dict(
            {k: v for k, v in model.state_dict().items() if "routers" not in k}
        )
        torch.testing.assert_close(model(tokens), reference(tokens))


def test_learned_mix_weights_scale_each_source():
    mix = p3.LearnedMix(4)
    with torch.no_grad():
        mix.weight[:3] = torch.tensor([2.0, -1.0, 0.5])
    sources = [torch.full((2, 4), v) for v in (1.0, 3.0, 4.0)]
    torch.testing.assert_close(mix(sources), torch.full((2, 4), 2.0 - 3.0 + 2.0))


def test_block_skip_keeps_only_the_whole_block_skip():
    model = build(p3.BlockSkipTransformer)
    x = torch.randn(2, 8, 16)
    context = dict(
        position_embeddings=model.model.rotary_emb(x, torch.arange(8)[None]),
    )
    expected = x
    with torch.no_grad():
        for layer in model.model.layers:
            block = cast(p1.TransformerBlock, layer)
            attention, mlp = block.attention, block.mlp
            update = attention.operation(attention.norm(expected), **context)
            expected = expected + mlp.operation(mlp.norm(update), **context)
        torch.testing.assert_close(model.run_depth(x, **context), expected)


def test_fixed_write_and_no_reset_equations():
    x, h = torch.randn(2, 16), torch.randn(2, 16)
    fixed = p4.FixedWrite025Cell(TINY)
    r = torch.sigmoid(fixed.reset.input(x) + fixed.reset.hidden(h))
    candidate = torch.tanh(
        fixed.input(x) + F.linear(r * h, fixed.hidden.weight, fixed.hidden.bias)
    )
    torch.testing.assert_close(
        fixed.step(fixed.project(x), h), 0.75 * h + 0.25 * candidate
    )
    noreset = p4.NoResetCell(TINY)
    z = torch.sigmoid(noreset.update.input(x) + noreset.update.hidden(h))
    candidate = torch.tanh(noreset.input(x) + noreset.hidden(h))
    torch.testing.assert_close(
        noreset.step(noreset.project(x), h), (1 - z) * h + z * candidate
    )


def test_keep_gru_starts_with_a_mostly_closed_write_gate():
    model = build(p4.KeepGRU)
    cells = [m for m in model.modules() if isinstance(m, p4.KeepGRUCell)]
    assert len(cells) == TINY.num_hidden_layers
    for cell in cells:
        update = cell.update
        assert isinstance(update, p4.Gate)
        torch.testing.assert_close(
            update.input.bias, torch.full_like(update.input.bias, -1.0)
        )


def test_time_residual_cells():
    x, h = torch.randn(2, 16), torch.randn(2, 16)
    plain = p4.TimeResidualCell(TINY)
    tanh = torch.tanh(plain.input(x) + plain.hidden(h))
    torch.testing.assert_close(plain.step(plain.project(x), h), h + tanh)
    normed = p4.NormalizedTimeResidualCell(TINY)
    out = normed.step(normed.project(x), h)
    rms = out.square().mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=0)


def test_book_runs_are_unique_known_variants():
    assert all(name in sweeps.VARIANTS for name, _ in book_runs.RUNS)
    names = [
        sweeps.run_name(name, sweeps.VARIANTS[name].center if lr is None else lr)
        for name, lr in book_runs.RUNS
    ]
    assert len(names) == len(set(names))
