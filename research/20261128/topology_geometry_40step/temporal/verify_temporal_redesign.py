#!/usr/bin/env python3
"""Portable CPU witnesses for the round24 temporal redesign.

These are synthetic mathematical checks, not measurements of Wan quality, GPU
latency, or approximation error. Only the final memory ledger uses real tensor
geometry, conditionally inherited from the source-bound original40 contract.
Run: python verify_temporal_redesign.py --out TEMPORAL_CERTIFICATES.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def norm(x):
    return float(np.linalg.norm(x))


def temporal_observability():
    f = np.diag([0.98, 0.95, 0.92, 0.90])
    h0 = np.eye(4)[:2]
    h1 = np.eye(4)[2:]
    fixed = np.vstack([h0, h0 @ f])
    rotating = np.vstack([h0, h1 @ f])
    theta0 = np.array([0.7, -1.2, 0.3, 2.0])
    labels = rotating @ theta0
    recovered = np.linalg.lstsq(rotating, labels, rcond=None)[0]
    # A new process innovation at the second time is invisible to H1.
    innovation = np.array([0.5, 0.0, 0.0, 0.0])
    theta1 = f @ theta0
    innovation_label_difference = h1 @ (theta1 + innovation) - h1 @ theta1
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    one_sensor = np.array([[1.0, 0.0]])
    mixing_observability = np.vstack([one_sensor, one_sensor @ rotation])
    assert np.linalg.matrix_rank(fixed) == 2
    assert np.linalg.matrix_rank(rotating) == 4
    assert norm(recovered - theta0) < 1e-12
    assert norm(innovation_label_difference) < 1e-12
    assert np.linalg.matrix_rank(mixing_observability) == 2
    return {
        "fixed_sensor_rank": int(np.linalg.matrix_rank(fixed)),
        "rotating_sensor_rank": int(np.linalg.matrix_rank(rotating)),
        "rotating_gramian_eigenvalues": np.linalg.eigvalsh(rotating.T @ rotating).tolist(),
        "rotating_reconstruction_error": norm(recovered - theta0),
        "fixed_sensor_known_mixing_rank": int(np.linalg.matrix_rank(mixing_observability)),
        "unknown_new_innovation_norm": norm(innovation),
        "unknown_new_innovation_label_difference": norm(innovation_label_difference),
        "interpretation": "Known dynamics and rotating observations recover an initial state; arbitrary unobserved innovations remain unidentified."
    }


def multisecant_affine(rng):
    q, output_dim, rank = 13, 12, 3
    jac = rng.normal(size=(output_dim, q))
    directions = np.eye(q)[:, :rank] @ np.diag([0.2, 0.3, 0.4])
    responses = jac @ directions
    pinv = np.linalg.pinv(directions)
    delta = directions @ np.array([0.4, -0.2, 0.6])
    prediction = responses @ pinv @ delta
    inspan_error = norm(jac @ delta - prediction)
    offspan = np.eye(q)[:, 7] * 0.17
    full_delta = delta + offspan
    actual_error = jac @ full_delta - responses @ pinv @ full_delta
    offspan_identity_error = norm(actual_error - jac @ offspan)
    # Same output history and noise value, different current latent input.
    perturbation = np.eye(q)[:, 0] * 0.06
    plus, minus = jac @ (delta + perturbation), jac @ (delta - perturbation)
    input_driven_plus = responses @ pinv @ (delta + perturbation)
    input_driven_minus = responses @ pinv @ (delta - perturbation)
    equal_norm_input_a = 0.1 * np.eye(q)[:, 0]
    equal_norm_input_b = 0.1 * np.eye(q)[:, 1]
    equal_norm_output_a = jac @ equal_norm_input_a
    equal_norm_output_b = jac @ equal_norm_input_b
    assert inspan_error < 1e-12
    assert offspan_identity_error < 1e-12
    assert norm(plus - input_driven_plus) < 1e-12
    assert norm(minus - input_driven_minus) < 1e-12
    assert abs(norm(equal_norm_input_a) - norm(equal_norm_input_b)) < 1e-12
    assert norm(equal_norm_output_a - responses @ pinv @ equal_norm_input_a) < 1e-12
    assert norm(equal_norm_output_b - responses @ pinv @ equal_norm_input_b) < 1e-12
    return {
        "input_dim": q, "output_dim": output_dim, "rank": rank,
        "affine_inspan_error": inspan_error,
        "offspan_prediction_error": norm(actual_error),
        "offspan_error_identity_residual": offspan_identity_error,
        "same_history_time_different_input_output_distance": norm(plus - minus),
        "any_single_history_only_prediction_max_error_lower_bound": norm(plus - minus) / 2.0,
        "input_driven_plus_error": norm(plus - input_driven_plus),
        "input_driven_minus_error": norm(minus - input_driven_minus),
        "same_input_magnitude_different_direction": {
            "input_magnitude_a": norm(equal_norm_input_a),
            "input_magnitude_b": norm(equal_norm_input_b),
            "output_separation": norm(equal_norm_output_a - equal_norm_output_b),
            "magnitude_only_current_input_predictor_max_error_lower_bound": norm(equal_norm_output_a - equal_norm_output_b) / 2.0,
            "scope": "Formula-level fixed-history witness for scalar input-magnitude modulation of a temporal output direction, as in RFC Eq16; not an empirical RFC comparison."
        },
        "interpretation": "A same-history witness distinguishes access to current latent input; it is not an empirical comparison with D3-Cache."
    }


def nonlinear_bound(rng):
    q, output_dim, rank = 7, 5, 3
    jac = rng.normal(size=(output_dim, q))
    b = rng.normal(size=output_dim)
    def function(x):
        return jac @ x + 0.5 * float(x @ x) * b
    directions = np.eye(q)[:, :rank] @ np.diag([0.12, 0.08, 0.10])
    responses = np.column_stack([function(directions[:, j]) for j in range(rank)])
    delta = directions @ np.array([0.3, -0.7, 0.5]) + 0.05 * np.eye(q)[:, 4]
    coefficients = np.linalg.pinv(directions) @ delta
    perpendicular = delta - directions @ coefficients
    secant_error = responses - jac @ directions
    taylor_remainder = function(delta) - jac @ delta
    actual_error = function(delta) - responses @ coefficients
    reconstructed_error = jac @ perpendicular - secant_error @ coefficients + taylor_remainder
    m = norm(b)  # Exact global Lipschitz constant of the Jacobian in spectral norm.
    jnorm = float(np.linalg.norm(jac, 2))
    offspan_term = jnorm * norm(perpendicular)
    secant_term = 0.5 * m * sum(abs(float(coefficients[j])) * norm(directions[:, j]) ** 2 for j in range(rank))
    remainder_term = 0.5 * m * norm(delta) ** 2
    bound = offspan_term + secant_term + remainder_term
    assert norm(actual_error - reconstructed_error) < 1e-12
    assert norm(actual_error) <= bound + 1e-12
    return {
        "actual_prediction_error": norm(actual_error),
        "proved_upper_bound": bound,
        "offspan_bound_term": offspan_term,
        "secant_curvature_bound_term": secant_term,
        "current_taylor_bound_term": remainder_term,
        "error_decomposition_residual": norm(actual_error - reconstructed_error),
        "jacobian_lipschitz_constant": m,
        "interpretation": "For this fully specified synthetic nonlinear map, the bound uses known constants. Real-model online heuristics do not automatically certify these constants."
    }


def dmd_multisecant_overlap():
    # Both predictors can be the same operator on a closed linear Euler path.
    a = np.diag([-0.2, -1.0, -2.0])
    h = 0.2
    z = [np.array([0.9, -0.7, 1.2])]
    for _ in range(6):
        z.append(z[-1] + h * (a @ z[-1]))
    v = [a @ current for current in z]
    previous = np.column_stack(v[:5])
    following = np.column_stack(v[1:6])
    dmd_map = following @ np.linalg.pinv(previous)
    dmd_prediction = dmd_map @ v[5]
    directions = np.column_stack([z[j] - z[5] for j in [2, 3, 4]])
    responses = np.column_stack([v[j] - v[5] for j in [2, 3, 4]])
    secant_prediction = v[5] + responses @ np.linalg.pinv(directions) @ (z[6] - z[5])
    dmd_error = norm(dmd_prediction - v[6])
    secant_error = norm(secant_prediction - v[6])
    assert np.linalg.matrix_rank(previous) == 3
    assert np.linalg.matrix_rank(directions) == 3
    assert dmd_error < 1e-10 and secant_error < 1e-10
    return {
        "model": "Autonomous affine flow with zero bias; fixed-step Euler",
        "velocity_transition_identity": "v[s+1]=(I+h*A)*v[s]",
        "dmd_map_error": norm(dmd_map - (np.eye(3) + h * a)),
        "dmd_prediction_error": dmd_error,
        "input_multisecant_prediction_error": secant_error,
        "predictor_difference": norm(dmd_prediction - secant_prediction),
        "interpretation": "Current-input and velocity-history models can be algebraically equivalent on the actual path; an off-trajectory information witness alone does not establish practical or novelty advantage."
    }


def multistep_history(rng):
    # AB2 is a compact synthetic witness, not the native original40 UniPC solver.
    d, steps, h = 3, 9, 0.1
    a = np.array([[-0.5, 0.1, 0.0], [0.0, -0.3, 0.2], [0.0, 0.0, -0.2]])
    transition = np.block([[np.eye(d) + 1.5 * h * a, -0.5 * h * np.eye(d)], [a, np.zeros((d, d))]])
    injection = np.vstack([1.5 * h * np.eye(d), np.eye(d)])
    initial_z = rng.normal(size=d)
    exact = np.concatenate([initial_z, a @ initial_z])
    approximate = exact.copy()
    analytic_error = np.zeros(2 * d)
    injected = np.array([0.1, -0.07, 0.02])
    records = []
    first_injected_state = None
    first_exact_state = None
    for step in range(steps):
        epsilon = injected if step == 1 else np.zeros(d)
        exact = transition @ exact
        approximate = transition @ approximate + injection @ epsilon
        analytic_error = transition @ analytic_error + injection @ epsilon
        records.append({"step": step, "local_model_error": norm(epsilon), "latent_error": norm(approximate[:d] - exact[:d]), "history_error": norm(approximate[d:] - exact[d:])})
        if step == 1:
            first_injected_state = approximate.copy()
            first_exact_state = exact.copy()
    error_identity = norm(approximate - exact - analytic_error)
    restored_latent_only = first_injected_state.copy()
    restored_latent_only[:d] = first_exact_state[:d]
    next_after_incomplete_restore = transition @ restored_latent_only
    next_after_complete_restore = transition @ first_exact_state
    restore_difference = norm(next_after_incomplete_restore[:d] - next_after_complete_restore[:d])
    assert error_identity < 1e-12
    assert records[2]["local_model_error"] == 0.0 and records[2]["latent_error"] > 0.0
    assert restore_difference > 0.0
    return {
        "solver": "Synthetic autonomous AB2, explicit augmented-history linearization",
        "propagation_identity_error": error_identity,
        "latent_only_restore_next_latent_error": restore_difference,
        "records": records,
        "interpretation": "A current exact evaluation does not erase earlier state/history errors; a rollback must restore the complete solver state."
    }


def endpoint_blindness():
    t = np.linspace(0.0, 1.0, 100001)
    residual = np.sin(np.pi * t)
    numeric_integral = float(np.sum((residual[:-1] + residual[1:]) * np.diff(t) * 0.5))
    exact_integral = 2.0 / np.pi
    assert abs(numeric_integral - exact_integral) < 1e-9
    return {
        "left_endpoint_residual": float(residual[0]),
        "right_endpoint_residual": float(residual[-1]),
        "integrated_error": numeric_integral,
        "exact_integrated_error": float(exact_integral),
        "interpretation": "Endpoint prediction agreement alone cannot certify all skipped intermediate errors."
    }


def conditional_memory_ledger():
    shape = [16, 21, 58, 104]
    d = int(np.prod(shape))
    rows = []
    for rank in [2, 3, 4, 8, 16, 32]:
        # S:(D+1,r), Y:(D,r); anchors:(D+1)+(D), Gram factor:r*r, coefficients:r.
        elements = (2 * d + 1) * rank + 2 * d + 1 + rank * rank + rank
        byte_count = 4 * elements
        rows.append({"rank": rank, "fp32_persistent_bytes": byte_count, "fp32_persistent_GiB": byte_count / 2**30, "prediction_dominant_FLOPs": 4 * d * rank})
    return {
        "scope": "Conditional tensor-size ledger; no measured allocation or wall time. Assumes one fixed CFG-combined output, not separate branch caches.",
        "latent_shape": shape, "latent_elements": d,
        "one_guided_flow_fp32_MiB": 4 * d / 2**20,
        "guidance_scale": 3.5,
        "mean_difference_coordinates_guided_difference_weight": 3.0,
        "rows": rows,
        "excluded": ["model weights", "native full-step activations", "solver history", "QR/SVD temporary buffers", "decomposition build/update cost", "persistent duplicate snapshots if rollback enabled"]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("TEMPORAL_CERTIFICATES.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(20261128)
    result = {
        "status": "PASS_SYNTHETIC_MATHEMATICAL_CERTIFICATES",
        "seed": 20261128,
        "numpy_version": np.__version__,
        "real_model_execution": False, "GPU_jobs": 0, "latency_measurements": 0,
        "observability": temporal_observability(),
        "affine_multisecant": multisecant_affine(rng),
        "nonlinear_multisecant": nonlinear_bound(rng),
        "dmd_multisecant_overlap": dmd_multisecant_overlap(),
        "multistep_history": multistep_history(rng),
        "endpoint_blindness": endpoint_blindness(),
        "conditional_memory": conditional_memory_ledger(),
        "remaining_real_model_questions": ["input-response subspace coverage on native40 trajectories", "response nonlinear curvature and conditioning", "quality and full-call reduction at equal budget", "actual UniPC history binding and prediction conversion", "GPU end-to-end timings and peak allocations", "full novelty audit against latest D3-Cache and PoSTCache"]
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "out": str(args.out), "synthetic_checks": 6, "real_model_execution": False, "memory_rows": result["conditional_memory"]["rows"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
