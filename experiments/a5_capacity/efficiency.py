"""Dense-equivalent compute, following the A5 handout's yardstick.

A reference ladder of dense models gives a curve L(C) = L_inf + A (C / C0)^-alpha
in estimated training FLOPs C, with C0 the d8 cost. Its inverse turns any loss
into the compute a dense model would need to reach it, and the ratio of that to
a method's actual cost is the method's efficiency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


@dataclass(frozen=True)
class ReferenceFit:
    l_inf: float
    a: float
    alpha: float
    c0: float

    def predict(self, flops):
        return self.l_inf + self.a * (np.asarray(flops, float) / self.c0) ** -self.alpha


def fit_reference(flops, loss, *, c0: float) -> ReferenceFit:
    """Least-squares fit of L_inf + A (C/C0)^-alpha to a dense ladder."""
    x = np.asarray(flops, float) / c0
    y = np.asarray(loss, float)

    def model(x, l_inf, a, alpha):
        return l_inf + a * x**-alpha

    start = (float(y.min()) - 0.5, 0.5, 0.3)
    (l_inf, a, alpha), _ = curve_fit(model, x, y, p0=start, maxfev=20000)
    return ReferenceFit(float(l_inf), float(a), float(alpha), c0)


def dense_equivalent(loss: float, fit: ReferenceFit) -> float:
    """C_eq(L) = C0 (A / (L - L_inf))^(1/alpha); infinite below the asymptote."""
    gap = loss - fit.l_inf
    if gap <= 0:
        return np.inf
    return fit.c0 * (fit.a / gap) ** (1 / fit.alpha)


def efficiency(loss: float, flops: float, fit: ReferenceFit) -> float:
    """Dense-equivalent cost divided by the method's actual estimated cost."""
    return dense_equivalent(loss, fit) / flops


def effective_rank(loss: float, ranks, losses) -> float:
    """Softmax-ladder rank whose loss matches ``loss``, interpolating in log rank.

    ``losses`` must decrease as ``ranks`` increase. Losses below the best rung
    map to infinity and losses above the worst rung map to zero.
    """
    r = np.log2(np.asarray(ranks, float))
    y = np.asarray(losses, float)
    if loss < y.min():
        return np.inf
    if loss > y.max():
        return 0.0
    # np.interp needs increasing x, so interpolate on the reversed ladder.
    return float(2 ** np.interp(loss, y[::-1], r[::-1]))
