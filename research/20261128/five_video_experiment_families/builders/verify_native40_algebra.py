#!/usr/bin/env python3
"""Reproduce small-dimensional CPU algebra checks for native40 predictors.

This is a mathematical fixture, not a GPU adapter or model acceptance test.
It checks the formulas frozen in contracts/NATIVE40_PREDICTORS.md using
float64 vectors, tiny matrices, and a fixed NumPy RNG seed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.linalg import expm


SEED = 251128
TOLERANCE = 1e-10
MINIMUM_DENOMINATOR = 1e-12
SVD_RELATIVE_CUTOFF = 1e-4


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generator_factors(q, times):
    """Fit L = A @ B to three adjacent finite-difference observations."""
    time_differences = np.diff(times)
    if np.any(np.abs(time_differences) < MINIMUM_DENOMINATOR):
        raise ValueError("Invalid native model-time differences")
    derivatives = np.diff(q, axis=1) / time_differences[None, :]
    left, singular_values, right_t = np.linalg.svd(q[:, :-1], full_matrices=False)
    keep = singular_values > SVD_RELATIVE_CUTOFF * singular_values[0]
    keep[3:] = False
    a = (derivatives @ right_t[keep].T) / singular_values[keep]
    b = left[:, keep].T
    return a, b


def generator_action(a, b, current_q, delta_time):
    """Use a <= 6 x 6 block exponential without inverting the small core."""
    rank = a.shape[1]
    if rank == 0:
        return current_q.copy()
    block = np.zeros((2 * rank, 2 * rank), dtype=np.float64)
    block[:rank, :rank] = delta_time * (b @ a)
    block[:rank, rank:] = delta_time * np.eye(rank)
    phi_action = expm(block)[:rank, rank:]
    return current_q + a @ phi_action @ (b @ current_q)


def multisecant_increment(input_secants, output_secants, input_delta, max_rank=2):
    left, singular_values, right_t = np.linalg.svd(input_secants, full_matrices=False)
    keep = singular_values > SVD_RELATIVE_CUTOFF * singular_values[0]
    keep[max_rank:] = False
    if not np.any(keep):
        return np.zeros(output_secants.shape[0], dtype=np.float64)
    coefficients = right_t[keep].T @ ((left[:, keep].T @ input_delta) / singular_values[keep])
    return output_secants @ coefficients


def scalar_prediction(inputs, outputs, times, next_input, next_time):
    span = float(np.max(np.abs(times - times[-1])))
    if span < MINIMUM_DENOMINATOR:
        return outputs[-1].copy()
    normalized_times = (times - times[-1]) / span
    u_next = (next_time - times[-1]) / span
    design = np.stack([np.ones(4), normalized_times, normalized_times**2], axis=1)
    singular_values = np.linalg.svd(design, compute_uv=False)
    if np.count_nonzero(singular_values > 1e-12 * singular_values[0]) < 3:
        return outputs[-1].copy()
    weights = np.array([0.0, u_next, u_next**2]) @ np.linalg.pinv(design, rcond=1e-12)
    direction = weights @ outputs
    direction_norm = float(np.linalg.norm(direction))
    input_denominator = float(np.linalg.norm(inputs[-1] - inputs[-2]))
    if min(direction_norm, input_denominator) < MINIMUM_DENOMINATOR:
        return outputs[-1].copy()
    gain = np.linalg.norm(outputs[-1] - outputs[-2]) / input_denominator
    magnitude = gain * np.linalg.norm(next_input - inputs[-1])
    return outputs[-1] + magnitude * direction / direction_norm


def check_record(name, error, **details):
    value = float(error)
    return {
        "name": name,
        "status": "PASS" if np.isfinite(value) and value <= TOLERANCE else "FAIL",
        "max_absolute_error": value,
        "absolute_tolerance": TOLERANCE,
        **details,
    }


def run_checks():
    rng = np.random.default_rng(SEED)
    times = np.array([0.999, 0.989, 0.972, 0.937], dtype=np.float64)
    checks = []

    # Check the low-rank exponential identity against an independent dense expm
    # of exactly the same fitted generator, not against an unfitted ODE truth.
    q = rng.normal(size=(9, 4))
    q[-1] = 1.0
    a, b = generator_factors(q, times)
    prediction = generator_action(a, b, q[:, -1], -0.031)
    dense_reference = expm(-0.031 * (a @ b)) @ q[:, -1]
    exponential_error = np.max(np.abs(prediction - dense_reference))
    affine_error = abs(prediction[-1] - 1.0)
    checks.append(check_record(
        "low_rank_exponential_action_matches_same_fitted_dense_generator",
        max(exponential_error, affine_error),
        action_max_absolute_error=float(exponential_error),
        affine_coordinate=float(prediction[-1]),
        effective_generator_rank=int(a.shape[1]),
        vector_dimension=9,
    ))

    # A quadratic observed at four irregular real times has a known direction.
    u = (times - times[-1]) / np.max(np.abs(times - times[-1]))
    coefficients = rng.normal(size=(3, 8))
    design = np.stack([np.ones(4), u, u * u], axis=1)
    outputs = design @ coefficients
    fitted = np.linalg.lstsq(design, outputs, rcond=1e-12)[0]
    next_u = -0.5
    evaluation = np.array([0.0, next_u, next_u**2])
    direction = evaluation @ fitted
    known_direction = evaluation @ coefficients
    checks.append(check_record(
        "four_point_quadratic_OLS_recovers_known_temporal_direction",
        np.max(np.abs(direction - known_direction)),
        observations=4,
        coefficients_per_output=3,
        output_dimension=8,
        fitting_semantics="equal-weight OLS; direction p(next_time)-p(anchor_time)",
    ))

    # A known linear response is exact for increments in the observed rank2 span.
    input_secants = rng.normal(size=(10, 2)) @ rng.normal(size=(2, 3))
    linear_map = rng.normal(size=(7, 10))
    output_secants = linear_map @ input_secants
    input_delta = input_secants @ rng.normal(size=3)
    predicted_delta = multisecant_increment(input_secants, output_secants, input_delta, max_rank=2)
    checks.append(check_record(
        "rank2_multisecant_recovers_linear_response_in_observed_span",
        np.max(np.abs(predicted_delta - linear_map @ input_delta)),
        input_dimension=10,
        output_dimension=7,
        secant_columns=3,
        effective_input_rank=2,
    ))

    # With constant native outputs, all four core formulas reduce to hold.
    dimension = 8
    constant_output = rng.normal(size=dimension)
    output_history = np.repeat(constant_output[None, :], 4, axis=0)
    input_history = rng.normal(size=(4, dimension + 1))
    input_history[:, -1] = times
    next_input = rng.normal(size=dimension + 1)
    next_time = 0.906
    next_input[-1] = next_time
    constant_q = np.vstack([output_history.T / np.sqrt(dimension), np.ones(4)])
    ca, cb = generator_factors(constant_q, times)
    constant_generator = generator_action(ca, cb, constant_q[:, -1], next_time - times[-1])
    constant_secants = (input_history[:3] - input_history[-1]).T
    zero_output_secants = (output_history[:3] - output_history[-1]).T
    predictions = {
        "hold": output_history[-1],
        "velocity_generator_reference": constant_generator[:-1] * np.sqrt(dimension),
        "scalar_input_response_control": scalar_prediction(
            input_history, output_history, times, next_input, next_time
        ),
        "input_multisecant_rank2": output_history[-1] + multisecant_increment(
            constant_secants, zero_output_secants, next_input - input_history[-1], max_rank=2
        ),
    }
    per_predictor_errors = {
        name: float(np.max(np.abs(value - constant_output)))
        for name, value in predictions.items()
    }
    checks.append(check_record(
        "constant_output_reduces_all_four_core_predictors_to_hold",
        max(per_predictor_errors.values()),
        per_predictor_max_absolute_error=per_predictor_errors,
        output_dimension=dimension,
    ))
    return checks


def main():
    suite_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=suite_root / "NATIVE40_ALGEBRA_ACCEPTANCE.json")
    args = parser.parse_args()
    checks = run_checks()
    passed = all(check["status"] == "PASS" for check in checks)
    report = {
        "schema": "FFNDS_NATIVE40_ALGEBRA_ACCEPTANCE_V1",
        "status": "PASS_CPU_ALGEBRA_ONLY" if passed else "FAIL_CPU_ALGEBRA",
        "scope": "small-dimensional float64 synthetic algebra; no model or GPU adapter loaded",
        "seed": SEED,
        "vector_dtype": "float64",
        "small_matrix_dtype": "float64",
        "implementation": "builders/verify_native40_algebra.py",
        "implementation_sha256": sha256(__file__),
        "predictor_contract": "contracts/NATIVE40_PREDICTORS.md",
        "predictor_contract_sha256": sha256(suite_root / "contracts/NATIVE40_PREDICTORS.md"),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "reproduce": "python builders/verify_native40_algebra.py",
        "checks": checks,
        "new_GPU_jobs": 0,
        "actual_model_acceptance": False,
        "actual_runtime_adapter_acceptance": False,
        "quality_or_speed_claim": False,
        "notes": [
            "Reference formulas only; float32 storage, native cast, CFG, and UniPC integration still require adapter acceptance.",
            "Generator test compares the same finite-difference fitted L; it does not claim exact recovery of a continuous ODE generator.",
            "Numerical last digits can depend on library/BLAS builds; the recorded tolerance defines algebra acceptance.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({
        "status": report["status"],
        "report": str(args.out),
        "checks": len(checks),
        "max_absolute_error": max(check["max_absolute_error"] for check in checks),
        "new_GPU_jobs": 0,
    }))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
