"""Problem 4: edit the temporal update, keeping the modern RNN's depth stack.

    uv run python -m experiments.a4_stability.p4_recurrent_updates

z is the fraction of NEW information, following the handout. Reset is applied
BEFORE the candidate's recurrent projection; torch.nn.GRU uses a different form.
"""

import torch
from torch import nn

from .p2_rnn_depth import ModernRNN, TanhCell


class Gate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input = nn.Linear(config.hidden_size, config.hidden_size)
        self.hidden = nn.Linear(config.hidden_size, config.hidden_size)

    def project(self, x):
        return self.input(x)

    def forward(self, projected, h):
        return (projected + self.hidden(h)).sigmoid()


class GRUCell(TanhCell):
    def __init__(self, config):
        super().__init__(config)
        self.reset = self.make_reset(config)
        self.update = self.make_update(config)

    def make_reset(self, config):
        return Gate(config)

    def make_update(self, config):
        return Gate(config)

    def project(self, x):
        return self.input(x), self.reset.project(x), self.update.project(x)

    def step(self, projected, h):
        candidate_input, reset_input, update_input = projected
        r, z = self.reset(reset_input, h), self.update(update_input, h)
        candidate = torch.tanh(candidate_input + self.hidden(r * h))
        return self.combine(h, candidate, z)

    def combine(self, h, candidate, z):
        return (1 - z) * h + z * candidate


class GRU(ModernRNN):
    cell_type = GRUCell


class ConstantGate(nn.Module):
    """A gate that ignores its inputs and returns a fixed value."""

    def __init__(self, value=1.0):
        super().__init__()
        self.value = value

    def project(self, x):
        return x[..., :1]

    def forward(self, projected, h):
        return self.value


class FixedWriteCell(GRUCell):
    """Learned reset gate and candidate; a constant write gate z (quiz Q6b)."""

    write = 0.5

    def make_update(self, config):
        return ConstantGate(self.write)


class FixedWrite025Cell(FixedWriteCell):
    write = 0.25


class NoResetCell(GRUCell):
    """Ablation: r = 1, so the whole old state enters the candidate."""

    def make_reset(self, config):
        return ConstantGate(1.0)


class KeepGRUCell(GRUCell):
    """Proposal: start the write gate mostly closed, z = sigmoid(-1) ~ 0.27.

    This is the GRU form of the LSTM forget-gate bias of 1 (Jozefowicz et al.
    2015): at initialization each step keeps ~73% of the old state, so the
    gradient across time starts long-lived instead of being learned from scratch.
    """

    write_bias = -1.0


class TimeResidualCell(TanhCell):
    """h' = h + tanh(Wx + Uh + b): a residual connection across time (quiz Q6a)."""

    def step(self, projected, h):
        return h + super().step(projected, h)


class NormalizedTimeResidualCell(TimeResidualCell):
    """The time residual followed by an RMS normalization of the new state."""

    def step(self, projected, h):
        y = super().step(projected, h)
        scale = (y.float().square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        return y * scale.to(y.dtype)


class FixedWrite025GRU(GRU):
    cell_type = FixedWrite025Cell


class FixedWrite05GRU(GRU):
    cell_type = FixedWriteCell


class NoResetGRU(GRU):
    cell_type = NoResetCell


class KeepGRU(GRU):
    cell_type = KeepGRUCell

    def initialize_parameters(self):
        super().initialize_parameters()
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, KeepGRUCell):
                    update = module.update
                    assert isinstance(update, Gate)
                    update.input.bias.fill_(KeepGRUCell.write_bias)


class TimeResidualRNN(ModernRNN):
    cell_type = TimeResidualCell


class NormalizedTimeResidualRNN(ModernRNN):
    cell_type = NormalizedTimeResidualCell


# Carry only h across time; every variant keeps the modern depth stack.
MODELS = dict(
    gru=GRU,
    tanh=ModernRNN,
    gru_fixed025=FixedWrite025GRU,
    gru_fixed05=FixedWrite05GRU,
    gru_noreset=NoResetGRU,
    gru_keep=KeepGRU,
    rnn_time_residual=TimeResidualRNN,
    rnn_norm_time_residual=NormalizedTimeResidualRNN,
)


if __name__ == "__main__":
    from .sweeps import launch_one

    launch_one("gru")  # Edit the variant and LR here.
