#!/usr/bin/env python3
"""Deterministic calculations for the cross-volume exercises.

These are explicitly defined teaching models, not measurements of a real
network, market, or clinical system. Only Python's standard library is used.
"""

import json
import math
from pathlib import Path


def risk(h, variance, batch, eta, steps, x0=1.0):
    a = 1.0 - eta * h
    return (
        0.5
        * h
        * (
            a ** (2 * steps) * x0 * x0
            + eta * eta * variance / batch * sum(a ** (2 * k) for k in range(steps))
        )
    )


def tracking(alpha, drift_variance=0.01, observation_variance=1.0):
    return ((1 - alpha) ** 2 * drift_variance + alpha**2 * observation_variance) / (
        1 - (1 - alpha) ** 2
    )


def main():
    result = {
        "evidence_type": "Deterministic calculations for independently derived teaching examples"
    }
    result["bilinear_coordinates"] = [
        dict(
            scale=a,
            u=a,
            v=1 / a,
            output=1.0,
            top_hessian_eigenvalue=a * a + 1 / (a * a),
        )
        for a in [0.1, 1.0, 10.0, 100.0]
    ]
    mean_u = (2 + 0.5) / 2
    mean_v = (0.5 + 2) / 2
    result["parameter_vs_prediction_average"] = {
        "endpoint_outputs": [1.0, 1.0],
        "mean_parameter_output": mean_u * mean_v,
        "mean_parameter_half_mse": 0.5 * (mean_u * mean_v - 1) ** 2,
        "prediction_ensemble_half_mse": 0.0,
    }
    result["timing_evidence"] = (
        "Assumed costs supplied in the exercise, not a hardware benchmark"
    )
    result["batch_comparison"] = [
        dict(
            name="A",
            batch=16,
            eta=0.1,
            steps=100,
            elements=1600,
            seconds_per_step=0.02,
            wall_seconds=2.0,
            risk=risk(1, 4, 16, 0.1, 100),
        ),
        dict(
            name="B_linear_lr",
            batch=64,
            eta=0.4,
            steps=25,
            elements=1600,
            seconds_per_step=0.045,
            wall_seconds=1.125,
            risk=risk(1, 4, 64, 0.4, 25),
        ),
        dict(
            name="B_adjusted_lr",
            batch=64,
            eta=0.2,
            steps=25,
            elements=1600,
            seconds_per_step=0.045,
            wall_seconds=1.125,
            risk=risk(1, 4, 64, 0.2, 25),
        ),
    ]
    q, r = 0.01, 1.0
    optimal = 2 * q / (q + math.sqrt(q * q + 4 * q * r))
    result["drifting_mean"] = {
        "drift_variance": q,
        "observation_variance": r,
        "optimal_constant_gain": optimal,
        "tracking_mse": [
            dict(alpha=a, mse=tracking(a)) for a in [0.01, optimal, 0.1, 1.0]
        ],
        "next_step_prediction_mse": tracking(optimal) + q,
    }
    phi2 = 0.5 * (1 + math.erf(2 / math.sqrt(2)))
    result["selection"] = {
        "assumption": "M independent normal development errors, all true risks equal; threshold minus two standard errors",
        "probability_of_at_least_one_spurious_two_se_gain": {
            str(m): 1 - phi2**m for m in [1, 5, 50]
        },
    }
    assert abs(optimal**2 * r + optimal * q - q) < 1e-15
    assert abs(tracking(optimal) - optimal * r) < 1e-15
    assert (
        result["parameter_vs_prediction_average"]["mean_parameter_half_mse"]
        == 0.158203125
    )
    destination = Path(__file__).with_name("integrated_results.json")
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
