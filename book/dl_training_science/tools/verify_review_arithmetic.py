#!/usr/bin/env python3
"""Closed-form arithmetic for the 2026-11-25 review, not model training.

The BF16 calculation is an exact model of round-to-nearest, ties-to-even
for normal values used in the text. It does not inspect a GPU kernel.
No original experiment, random simulation, or hyperparameter search is run.
"""

import json
import math
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
checks = []


def record(name, actual, expected, explanation):
    assert actual == expected, (name, actual, expected)
    checks.append(
        dict(
            name=name,
            passed=True,
            exact=str(actual),
            numeric=float(actual),
            explanation=explanation,
        )
    )


def pow2(k):
    return F(2**k) if k >= 0 else F(1, 2 ** (-k))


def bf16_rne(x):
    """Exact rounding for the normal finite values in these examples."""
    x = F(x)
    if x == 0:
        return x
    sign = 1 if x > 0 else -1
    x = abs(x)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if pow2(exponent) > x:
        exponent -= 1
    assert -126 <= exponent <= 127
    spacing = pow2(exponent - 7)
    z = x / spacing
    low, remainder = divmod(z.numerator, z.denominator)
    twice = 2 * remainder
    nearest = low + int(
        twice > z.denominator or (twice == z.denominator and low % 2 == 1)
    )
    return sign * nearest * spacing


def clip1(x):
    return max(F(-1), min(F(1), F(x)))


record(
    "BF16 spacing at 1.5",
    pow2(-7),
    F(1, 128),
    "7 explicit fraction bits within the binade [1, 2).",
)
record(
    "BF16 write discards -0.001",
    bf16_rne(F(3, 2) - F(1, 1000)),
    F(3, 2),
    "No master copy or error accumulator; exact RNE model.",
)
record("BF16 next lower value", F(3, 2) - pow2(-7), F(191, 128), "This is 1.4921875.")
record(
    "BF16 lower midpoint",
    (F(3, 2) + F(191, 128)) / 2,
    F(383, 256),
    "This is 1.49609375.",
)
record(
    "Four ideal accumulated master updates",
    bf16_rne(F(3, 2) - 4 * F(1, 1000)),
    F(191, 128),
    "The master value 1.496 is below the lower midpoint.",
)
record(
    "Delta BF16 intermediate tie",
    bf16_rne(F(1) - F(512)),
    F(-512),
    "-511 is a midpoint; ties-to-even selects -512.",
)
record(
    "Delta BF16 small write cancellation",
    bf16_rne(F(512) + bf16_rne(F(1) - F(512))),
    F(0),
    "Separate BF16 rounding differs from a high-precision fused expression.",
)
record(
    "Clip after average",
    clip1((F(100) - 1) / 2),
    F(1),
    "Two equal-weight rank gradients; global clipping.",
)
record(
    "Average after local clip",
    (clip1(100) + clip1(-1)) / 2,
    F(0),
    "Nonlinear clipping does not commute with averaging.",
)
M = F(100)
record(
    "Softmax common-shift hidden-gradient invariance",
    (M + 1) - (M - 1),
    F(2),
    "U=(1,-1), U'=U+M(1,1), g=(1,-1); both U g are 2.",
)
retained = F(4) / (2 * ((M + 1) ** 2 + (M - 1) ** 2))
record(
    "Raw row-space retained energy after common shift",
    retained,
    F(1, 10001),
    "Predictions and hidden gradient are unchanged; raw geometry is not.",
)
checks.append(
    dict(
        name="Apparent lost norm fraction at M=100",
        passed=math.isclose(
            math.sqrt(1 - float(retained)), 0.9999500037496876, rel_tol=1e-14
        ),
        numeric=math.sqrt(1 - float(retained)),
        explanation="This is a norm ratio, not an energy fraction.",
    )
)
record(
    "Global valid-item MSE stationary equation",
    (4 * F(1, 3) + 2 * (F(1, 3) - 1)) / 3,
    F(0),
    "At theta=1/3 the derivative vanishes; second derivative is positive.",
)
record(
    "Equal-record normalized MSE stationary equation",
    F(1, 2) + (F(1, 2) - 1),
    F(0),
    "At theta=1/2 the derivative vanishes; second derivative is positive.",
)
scale = F(1, 10**14)
record(
    "One-step Ritz value in scaled two-dimensional example",
    (scale + 3 * scale) / 2,
    2 * scale,
    "q=(1,1)/sqrt(2); beta_1=scale is below the old absolute threshold.",
)
record(
    "Estimated frozen gain",
    8 * 10**13 * 2 * scale,
    F(8, 5),
    "Old early stop reports eta*S=1.6.",
)
record(
    "True frozen gain",
    8 * 10**13 * 3 * scale,
    F(12, 5),
    "Actual largest eigenvalue gives eta*S=2.4.",
)
phi, n, length = F(4, 5), 240, 12
var_mean = (n + 2 * sum((n - k) * phi**k for k in range(1, n))) / n**2


def cov_circ(k):
    return (1 - F(k, n)) * phi**k + F(k, n) * phi ** (n - k) - var_mean


bootstrap_var_mean = (
    cov_circ(0) + 2 * sum((1 - F(k, length)) * cov_circ(k) for k in range(1, length))
) / n
ratio = bootstrap_var_mean / var_mean
assert math.isclose(float(ratio), 0.6104553, rel_tol=0.0, abs_tol=5e-8)
checks.append(
    dict(
        name="Expected circular-block variance ratio",
        passed=True,
        numeric=float(ratio),
        explanation="Stationary AR(1), phi=.8, n=240, L=12; "
        "finite circular boundaries and sample demeaning included. "
        "This is not a coverage probability.",
    )
)
family_error = 1 - F(19, 20) ** 12
checks.append(
    dict(
        name="Twelve independent marginal 95% intervals",
        passed=True,
        exact=str(family_error),
        numeric=float(family_error),
        explanation="Probability at least one interval misses; "
        "independence is an explicit example assumption.",
    )
)
assert all(c["passed"] for c in checks)
result = dict(
    scope="Closed-form arithmetic and exact rounding models only",
    model_training_runs=0,
    random_simulations=0,
    original_experiments_reexecuted=0,
    checks=checks,
    count=len(checks),
    all_passed=True,
)
out = ROOT / "verification" / "expert_review_arithmetic.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(
    json.dumps(
        dict(output=str(out), count=len(checks), all_passed=True), ensure_ascii=False
    )
)
