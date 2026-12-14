#!/usr/bin/env python3
"""Small float64 oracles for functional sparse-attention analysis.

These are synthetic algebra checks, not measurements of MiniMax-H3.
Run: python h3_functional_sparse_oracle.py
The only dependency is NumPy. A failed identity raises AssertionError.
"""

from __future__ import annotations

import json
import math

import numpy as np


SEED = 20261214
FD_STEP = 1e-6
TOLERANCE = 1e-8


def probabilities(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=-1, keepdims=True)


def logsumexp(logits: np.ndarray) -> float:
    maximum = float(np.max(logits))
    return maximum + math.log(float(np.exp(logits - maximum).sum()))


def attention(q: np.ndarray, keys: np.ndarray, values: np.ndarray):
    logits = keys @ q / math.sqrt(keys.shape[1])
    p = probabilities(logits)
    return p @ values, p, logits


def symmetric_keys_oracle() -> dict:
    """Matching Z and o at one query does not match their response."""
    a, b = 2.0, 3.0
    keys = np.array([[-a], [a]], dtype=np.float64)
    values = np.array([[-b], [b]], dtype=np.float64)
    q0 = np.array([0.0], dtype=np.float64)
    dense_output, _, logits = attention(q0, keys, values)
    pooled_key = keys.mean(axis=0, keepdims=True)
    pooled_value = values.mean(axis=0, keepdims=True)
    dense_partition = float(np.exp(logits).sum())
    # A merged representative needs its original multiplicity.
    pooled_partition = len(keys) * math.exp((pooled_key @ q0).item())
    pooled_output = pooled_value[0]
    dense_plus = attention(q0 + FD_STEP, keys, values)[0]
    dense_minus = attention(q0 - FD_STEP, keys, values)[0]
    dense_derivative = (dense_plus - dense_minus) / (2.0 * FD_STEP)
    pooled_derivative = np.zeros_like(pooled_output)
    assert dense_partition == pooled_partition
    assert np.array_equal(dense_output, pooled_output)
    assert abs(float(dense_derivative[0]) - a * b) < TOLERANCE
    assert abs(float(dense_derivative[0] - pooled_derivative[0])) > 1.0
    return {
        "passed": True,
        "query": q0.tolist(),
        "dense_partition": dense_partition,
        "pooled_partition_with_multiplicity": pooled_partition,
        "dense_output": dense_output.tolist(),
        "pooled_output": pooled_output.tolist(),
        "dense_query_derivative_analytic": a * b,
        "dense_query_derivative_finite_difference": dense_derivative.tolist(),
        "pooled_query_derivative": pooled_derivative.tolist(),
    }


def covariance_response_oracle(rng: np.random.Generator) -> dict:
    """d o / d q = Cov_p(v, k) / sqrt(d), using post-RoPE keys."""
    keys = rng.normal(size=(9, 5)).astype(np.float64)
    values = rng.normal(size=(9, 4)).astype(np.float64)
    q = rng.normal(size=5).astype(np.float64)
    output, p, _ = attention(q, keys, values)
    mean_key = p @ keys
    analytic = (
        values.T @ (p[:, None] * keys) - np.outer(output, mean_key)
    ) / math.sqrt(keys.shape[1])
    finite_difference = np.empty_like(analytic)
    for index in range(len(q)):
        direction = np.zeros_like(q)
        direction[index] = FD_STEP
        finite_difference[:, index] = (
            attention(q + direction, keys, values)[0]
            - attention(q - direction, keys, values)[0]
        ) / (2.0 * FD_STEP)
    error = float(np.max(np.abs(analytic - finite_difference)))
    assert error < TOLERANCE
    return {
        "passed": True,
        "jacobian_shape_value_by_query": list(analytic.shape),
        "maximum_absolute_error": error,
        "analytic_jacobian": analytic.tolist(),
        "finite_difference_jacobian": finite_difference.tolist(),
    }


def pooling_partition_oracle(rng: np.random.Generator) -> dict:
    """For centered logits |a_j| <= rho, 0 <= log E exp(a) <= rho^2/2."""
    # Four exact quarter-turn phases of one two-dimensional RoPE pair.
    keys = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    q = np.array([4.0 * math.sqrt(2.0), 0.0])
    logits = keys @ q / math.sqrt(2.0)
    centered = logits - logits.mean()
    rho = float(np.max(np.abs(centered)))
    pooled_log_partition = math.log(len(keys)) + float(logits.mean())
    exact_log_partition = logsumexp(logits)
    jensen_gap = exact_log_partition - pooled_log_partition
    assert 0.0 <= jensen_gap <= rho * rho / 2.0
    maximum_bound_violation = 0.0
    samples = 128
    for _ in range(samples):
        a = rng.normal(size=int(rng.integers(2, 65)))
        a -= a.mean()
        a *= float(rng.uniform(0.0, 4.0)) / float(np.max(np.abs(a)))
        sample_rho = float(np.max(np.abs(a)))
        gap = logsumexp(a) - math.log(len(a))
        violation = max(-gap, gap - sample_rho * sample_rho / 2.0, 0.0)
        maximum_bound_violation = max(maximum_bound_violation, violation)
    assert maximum_bound_violation < TOLERANCE
    return {
        "passed": True,
        "four_phase_example": {
            "logits": logits.tolist(),
            "mean_post_rope_key": keys.mean(axis=0).tolist(),
            "exact_partition": math.exp(exact_log_partition),
            "pooled_partition": math.exp(pooled_log_partition),
            "jensen_gap": jensen_gap,
            "rho": rho,
            "jensen_gap_upper_bound": rho * rho / 2.0,
        },
        "random_centered_logit_cases": samples,
        "maximum_bound_violation": maximum_bound_violation,
    }


def tile_gate_oracle(rng: np.random.Generator) -> dict:
    """An additive logit gate beta on a block has derivative alpha*(mu-o)."""
    logits = rng.normal(size=11).astype(np.float64)
    values = rng.normal(size=(11, 4)).astype(np.float64)
    membership = np.zeros(len(logits), dtype=np.float64)
    membership[[2, 3, 4, 8]] = 1.0
    p = probabilities(logits)
    output = p @ values
    alpha = float(p @ membership)
    block_mean = (p * membership) @ values / alpha
    analytic = alpha * (block_mean - output)
    plus = probabilities(logits + FD_STEP * membership) @ values
    minus = probabilities(logits - FD_STEP * membership) @ values
    finite_difference = (plus - minus) / (2.0 * FD_STEP)
    error = float(np.max(np.abs(analytic - finite_difference)))
    assert error < TOLERANCE
    return {
        "passed": True,
        "block_attention_mass_alpha": alpha,
        "analytic_logit_gate_derivative": analytic.tolist(),
        "finite_difference_logit_gate_derivative": finite_difference.tolist(),
        "maximum_absolute_error": error,
    }


def two_layer_dependency_oracle() -> dict:
    """A VV-only mask affects a dense small-modality row in the next layer.

    This toy uses shared identity Q/K/V projections and an attention residual.
    It omits FFNs, normalization, RoPE, and all architecture-specific weights.
    Token 0 is the small modality; tokens 1, 2, 3 are the video modality.
    """
    hidden = np.array(
        [[0.2, -0.4], [1.0, 0.3], [-0.5, 1.1], [0.4, -0.9]],
        dtype=np.float64,
    )
    sparse_mask = np.ones((4, 4), dtype=bool)
    sparse_mask[1:, 1:] = np.eye(3, dtype=bool)

    def layer(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        logits = x @ x.T / math.sqrt(x.shape[1])
        if mask is not None:
            logits = np.where(mask, logits, -np.inf)
        return x + probabilities(logits) @ x

    dense_first = layer(hidden)
    sparse_first = layer(hidden, sparse_mask)
    dense_second = layer(dense_first)
    sparse_second = layer(sparse_first, sparse_mask)
    first_small_error = float(np.linalg.norm(dense_first[0] - sparse_first[0]))
    first_video_error = float(np.linalg.norm(dense_first[1:] - sparse_first[1:]))
    second_small_error = float(np.linalg.norm(dense_second[0] - sparse_second[0]))
    # The allowed key set of row 0 is dense in both sparse layers.
    assert sparse_mask[0].all()
    assert sparse_mask[:, 0].all()
    assert first_small_error == 0.0
    assert first_video_error > 1e-8
    assert second_small_error > 1e-8
    return {
        "passed": True,
        "small_modality_query_row_dense_in_both_layers": True,
        "all_video_queries_keep_small_modality_key": True,
        "layer_1_small_modality_output_difference_norm": first_small_error,
        "layer_1_video_output_difference_norm": first_video_error,
        "layer_2_small_modality_output_difference_norm": second_small_error,
        "layer_2_dense_small_modality_output": dense_second[0].tolist(),
        "layer_2_sparse_small_modality_output": sparse_second[0].tolist(),
    }


def mixed_gate_condition_oracle() -> dict:
    """A zero current gate derivative can hide a lost condition response.

    A block has mass epsilon and value b + (c / epsilon) * u; all other
    values equal b. The logits do not depend on the condition c. Gate g
    multiplies the block's unnormalized mass, so g=0 deletes the block.
    This is a multiplicative mass gate, not the additive logit gate above.
    """
    epsilon = 0.05
    b, u = 0.0, 1.0
    step = 1e-4

    def output(gate: float, condition: float) -> float:
        other_mass = 1.0 - epsilon
        gated_block_mass = gate * epsilon
        block_value = b + condition * u / epsilon
        return (
            other_mass * b + gated_block_mass * block_value
        ) / (other_mass + gated_block_mass)

    dense_base = output(1.0, 0.0)
    deleted_base = output(0.0, 0.0)
    gate_response = (output(1.0 + step, 0.0) - output(1.0 - step, 0.0)) / (
        2.0 * step
    )
    dense_condition_response = (output(1.0, step) - output(1.0, -step)) / (
        2.0 * step
    )
    deleted_condition_response = (output(0.0, step) - output(0.0, -step)) / (
        2.0 * step
    )
    # Central difference in both variables; b=0 avoids large baseline
    # subtractions, and the function is exactly linear in condition c.
    mixed_finite_difference = (
        output(1.0 + step, step)
        - output(1.0 + step, -step)
        - output(1.0 - step, step)
        + output(1.0 - step, -step)
    ) / (4.0 * step * step)
    mixed_analytic = (1.0 - epsilon) * u
    mixed_error = abs(mixed_finite_difference - mixed_analytic)
    assert dense_base == deleted_base == 0.0
    assert gate_response == 0.0
    assert abs(dense_condition_response - u) < TOLERANCE
    assert deleted_condition_response == 0.0
    assert mixed_error < TOLERANCE
    return {
        "passed": True,
        "block_mass_epsilon": epsilon,
        "base_value_b": b,
        "condition_direction_u": u,
        "finite_difference_step": step,
        "dense_output_at_condition_zero": dense_base,
        "deleted_block_output_at_condition_zero": deleted_base,
        "current_output_deletion_error": abs(dense_base - deleted_base),
        "multiplicative_gate_derivative_at_condition_zero": gate_response,
        "dense_condition_derivative": dense_condition_response,
        "deleted_block_condition_derivative": deleted_condition_response,
        "mixed_condition_gate_derivative_analytic": mixed_analytic,
        "mixed_condition_gate_derivative_finite_difference": mixed_finite_difference,
        "mixed_derivative_maximum_absolute_error": mixed_error,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    report = {
        "scope": "Synthetic float64 algebra checks; no H3 performance claim or training.",
        "seed": SEED,
        "dtype": "float64",
        "finite_difference_step": FD_STEP,
        "absolute_error_tolerance": TOLERANCE,
        "symmetric_keys_same_base_different_response": symmetric_keys_oracle(),
        "covariance_value_key_query_response": covariance_response_oracle(rng),
        "centroid_pooling_log_partition_bound": pooling_partition_oracle(rng),
        "tile_logit_gate_response": tile_gate_oracle(rng),
        "two_layer_cross_modal_dependency": two_layer_dependency_oracle(),
        "mixed_gate_condition_sensitivity": mixed_gate_condition_oracle(),
    }
    report["all_passed"] = all(
        result["passed"] for result in report.values() if isinstance(result, dict)
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
