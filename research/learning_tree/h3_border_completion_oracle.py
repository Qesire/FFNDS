#!/usr/bin/env python3
"""Synthetic float64 oracles for a joint-attention border completion proposal.

This file does not use MiniMax-H3 weights or measure model quality/speed.
The random fixture applies an explicit three-axis rotary transform before
constructing logits. Its 16-dimensional toy head is not H3's RoPE layout.

Run: python h3_border_completion_oracle.py
Dependency: NumPy.
"""

from __future__ import annotations

import json
import math

import numpy as np


SEED = 20261214
TOL = 2e-11


def weights(q, k):
    return np.exp(q @ k.T / math.sqrt(q.shape[1]))


def normalize(w):
    return w / w.sum(axis=1, keepdims=True)


def rope(content, positions):
    """Three independent axes, two complex pairs per axis, four pass-through dims."""
    result = content.copy()
    for axis in range(3):
        for frequency_index, frequency in enumerate((1.0, 0.13)):
            channel = 4 * axis + 2 * frequency_index
            angle = positions[:, axis] * frequency
            c, s = np.cos(angle), np.sin(angle)
            x, y = content[:, channel], content[:, channel + 1]
            result[:, channel] = c * x - s * y
            result[:, channel + 1] = s * x + c * y
    return result


def random_fixture(rng):
    # Two context rows, two audio rows with different stereo coordinates,
    # and six video rows. These positions are synthetic, not a model fixture.
    positions = np.array([
        [0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0, 1],
        [2, 1, 1], [2, 1, 2], [4, 1, 1], [4, 1, 2],
        [6, 2, 1], [6, 2, 2],
    ], dtype=np.float64)
    raw_q = rng.normal(size=(10, 16))
    raw_k = rng.normal(size=(10, 16))
    raw_q /= np.sqrt(np.mean(raw_q * raw_q, axis=1, keepdims=True))
    raw_k /= np.sqrt(np.mean(raw_k * raw_k, axis=1, keepdims=True))
    q, k = rope(raw_q, positions), rope(raw_k, positions)
    values = rng.normal(size=(10, 5))
    m = 4
    blocks = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    qv, kv, qs, ks = q[m:], k[m:], q[:m], k[:m]
    query_anchors = np.argmin(
        np.sum((qv[:, None] - qs[None, :]) ** 2, axis=2), axis=1
    )
    key_anchors = np.array([
        int(np.argmin(np.sum((ks - kv[block].mean(axis=0)) ** 2, axis=1)))
        for block in blocks
    ])
    return q, k, values, m, blocks, query_anchors, key_anchors


def complete(q, k, values, m, blocks, query_anchors, key_anchors, selected):
    """Positive VV base, exact block replacement, one shared denominator.

    Independently compute the same result by grouped anchor partition/value
    statistics plus selected-block corrections. Query anchors and key anchors
    are actual protected small-modality rows, with separate Q and K roles.
    """
    n = len(q) - m
    d = q.shape[1]
    dense = weights(q, k)
    baseline = np.empty((n, n), dtype=np.float64)
    residual = np.empty_like(baseline)
    z_ab = np.empty((m, len(blocks)), dtype=np.float64)
    u_ab = np.empty((m, len(blocks), values.shape[1]), dtype=np.float64)
    for a in range(m):
        for block_index, block in enumerate(blocks):
            w = dense[a, m + block]
            z_ab[a, block_index] = w.sum()
            u_ab[a, block_index] = w @ values[m + block]
    z_aggregate = dense[m:, :m].sum(axis=1)
    u_aggregate = dense[m:, :m] @ values[:m]
    for i in range(n):
        a = query_anchors[i]
        # Aggregate geometric blocks by their protected key anchor. The
        # block-level stats are retained for sparse exact replacement.
        for b in np.unique(key_anchors):
            group = np.flatnonzero(key_anchors == b)
            alpha = dense[m + i, b] / dense[a, b]
            z_aggregate[i] += alpha * z_ab[a, group].sum()
            u_aggregate[i] += alpha * u_ab[a, group].sum(axis=0)
        for block_index, block in enumerate(blocks):
            b = key_anchors[block_index]
            alpha = dense[m + i, b] / dense[a, b]
            baseline[i, block] = alpha * dense[a, m + block]
            residual[i, block] = (
                (q[m + i] - q[a]) @ (k[m + block] - k[b]).T
            ) / math.sqrt(d)
            if selected[i, block_index]:
                exact = dense[m + i, m + block]
                z_aggregate[i] += exact.sum() - alpha * z_ab[a, block_index]
                u_aggregate[i] += (
                    exact @ values[m + block] - alpha * u_ab[a, block_index]
                )
    approximate = dense.copy()
    approximate[m:, m:] = baseline
    for i in range(n):
        for block_index, block in enumerate(blocks):
            if selected[i, block_index]:
                approximate[m + i, m + block] = dense[m + i, m + block]
    return {
        "dense": dense,
        "baseline_vv": baseline,
        "residual_logits_vv": residual,
        "approximate": approximate,
        "z_aggregate": z_aggregate,
        "u_aggregate": u_aggregate,
        "dense_output": normalize(dense) @ values,
        "approximate_output": normalize(approximate) @ values,
    }


def cross_ratio_and_replacement(rng):
    q, k, values, m, blocks, qa, ka = random_fixture(rng)
    selected = rng.random((len(q) - m, len(blocks))) < 0.4
    result = complete(q, k, values, m, blocks, qa, ka, selected)
    dense, approximate = result["dense"], result["approximate"]
    identity_error = float(np.max(np.abs(
        np.log(dense[m:, m:]) - np.log(result["baseline_vv"])
        - result["residual_logits_vv"]
    )))
    z_error = float(np.max(np.abs(
        approximate[m:].sum(axis=1) - result["z_aggregate"]
    )))
    u_error = float(np.max(np.abs(
        approximate[m:] @ values - result["u_aggregate"]
    )))
    aggregate_output = result["u_aggregate"] / result["z_aggregate"][:, None]
    output_error = float(np.max(np.abs(
        aggregate_output - result["approximate_output"][m:]
    )))
    border_error = max(
        float(np.max(np.abs(approximate[:m] - dense[:m]))),
        float(np.max(np.abs(approximate[m:, :m] - dense[m:, :m]))),
    )
    small_output_error = float(np.max(np.abs(
        result["dense_output"][:m] - result["approximate_output"][:m]
    )))
    assert max(identity_error, z_error, u_error, output_error, border_error) < TOL
    assert small_output_error < TOL
    assert np.min(approximate) > 0
    all_selected = np.ones_like(selected)
    exact = complete(q, k, values, m, blocks, qa, ka, all_selected)
    all_replaced_error = float(np.max(np.abs(
        exact["approximate_output"] - exact["dense_output"]
    )))
    assert all_replaced_error < TOL
    return {
        "passed": True,
        "query_anchor_indices_in_protected_rows": qa.tolist(),
        "key_anchor_per_geometry_block": ka.tolist(),
        "cross_ratio_log_identity_max_error": identity_error,
        "grouped_partition_max_error": z_error,
        "grouped_numerator_max_error": u_error,
        "grouped_output_max_error": output_error,
        "known_unnormalized_border_max_error": border_error,
        "same_input_small_modality_output_max_error": small_output_error,
        "minimum_approximate_kernel_entry": float(np.min(approximate)),
        "all_blocks_replaced_dense_output_max_error": all_replaced_error,
    }


def zero_residual_exactness(rng):
    q, k, values, m, blocks, qa, ka = random_fixture(rng)
    # These are legal post-RoPE vectors: every orthogonal R has an inverse.
    # This is a constructed identity condition, not a claim about H3 data.
    qa[:] = 0
    q[m:] = q[0]
    selected = np.zeros((len(q) - m, len(blocks)), dtype=bool)
    result = complete(q, k, values, m, blocks, qa, ka, selected)
    residual_max = float(np.max(np.abs(result["residual_logits_vv"])))
    output_max = float(np.max(np.abs(
        result["dense_output"] - result["approximate_output"]
    )))
    assert residual_max == 0
    assert output_max < TOL
    return {"passed": True, "maximum_residual": residual_max,
            "no_refinement_dense_output_max_error": output_max}


def bounded_residual(rng):
    q, k, values, m, blocks, qa, ka = random_fixture(rng)
    qa[:] = 0
    q[m:] = q[0] + 0.02 * rng.normal(size=q[m:].shape)
    selected = np.zeros((len(q) - m, len(blocks)), dtype=bool)
    selected[::2, 1] = True
    result = complete(q, k, values, m, blocks, qa, ka, selected)
    dense, approximate = result["dense"], result["approximate"]
    delta = np.log(approximate[m:]) - np.log(dense[m:])
    eps = np.max(np.abs(delta), axis=1)
    log_z_change = np.abs(
        np.log(approximate[m:].sum(axis=1)) - np.log(dense[m:].sum(axis=1))
    )
    p, phat = normalize(dense)[m:], normalize(approximate)[m:]
    l1 = np.sum(np.abs(phat - p), axis=1)
    l1_bound = 2.0 * np.tanh(eps / 2.0)
    value_radius = float(np.max(np.linalg.norm(values, axis=1)))
    output_errors = np.linalg.norm(
        result["approximate_output"][m:] - result["dense_output"][m:], axis=1
    )
    output_bounds = value_radius * l1_bound
    cross_probability_log_error = np.max(np.abs(np.log(phat[:, :m] / p[:, :m])), axis=1)
    assert np.all(log_z_change <= eps + TOL)
    assert np.all(l1 <= l1_bound + TOL)
    assert np.all(output_errors <= output_bounds + TOL)
    assert np.all(cross_probability_log_error <= eps + TOL)

    # Independently obtain each block's residual from the ratio of the
    # explicitly constructed kernels, rather than reusing the bilinear r.
    # The norm-product bound is then computed directly from post-RoPE Q/K.
    n = len(q) - m
    block_epsilon = np.zeros((n, len(blocks)))
    block_norm_bound = np.zeros_like(block_epsilon)
    partition_risk = np.zeros(n)
    centered_numerator_risk = np.zeros(n)
    for i in range(n):
        for block_index, block in enumerate(blocks):
            base_block = result["baseline_vv"][i, block]
            exact_block = dense[m + i, m + block]
            block_epsilon[i, block_index] = np.max(np.abs(
                np.log(exact_block / base_block)
            ))
            query_difference = q[m + i] - q[qa[i]]
            key_differences = k[m + block] - k[ka[block_index]]
            block_norm_bound[i, block_index] = (
                np.linalg.norm(query_difference)
                * np.max(np.linalg.norm(key_differences, axis=1))
                / math.sqrt(q.shape[1])
            )
            if not selected[i, block_index]:
                block_risk = base_block.sum() * np.expm1(
                    block_epsilon[i, block_index]
                )
                partition_risk[i] += block_risk
                centered_value_radius = np.max(np.linalg.norm(
                    values[m + block] - result["approximate_output"][m + i],
                    axis=1,
                ))
                centered_numerator_risk[i] += block_risk * centered_value_radius

    z = dense[m:].sum(axis=1)
    zhat = approximate[m:].sum(axis=1)
    partition_error = np.abs(z - zhat)
    relative_partition_risk = partition_risk / zhat
    protected_relative_probability_error = np.max(
        np.abs(phat[:, :m] / p[:, :m] - 1.0), axis=1
    )
    eligible = relative_partition_risk < 1.0
    assert np.any(eligible)
    weighted_output_bounds = centered_numerator_risk[eligible] / (
        zhat[eligible] - partition_risk[eligible]
    )
    assert np.all(block_epsilon <= block_norm_bound + TOL)
    assert np.all(partition_error <= partition_risk + TOL)
    assert np.all(
        protected_relative_probability_error[eligible]
        <= relative_partition_risk[eligible] + TOL
    )
    assert np.all(output_errors[eligible] <= weighted_output_bounds + TOL)
    return {
        "passed": True,
        "maximum_unselected_logit_residual_epsilon": float(eps.max()),
        "maximum_log_partition_error": float(log_z_change.max()),
        "maximum_cross_modal_log_probability_error": float(cross_probability_log_error.max()),
        "maximum_probability_l1_error": float(l1.max()),
        "maximum_output_error": float(output_errors.max()),
        "minimum_output_bound_slack": float(np.min(output_bounds - output_errors)),
        "bound": "L1 <= 2*tanh(epsilon/2); output norm <= max_j||v_j||*L1_bound",
        "block_weighted_bound_checks": {
            "scope": "Synthetic post-RoPE fixture; all block epsilons measured from explicit kernel ratios.",
            "actual_epsilon_per_query_block": block_epsilon.tolist(),
            "norm_product_bound_per_query_block": block_norm_bound.tolist(),
            "minimum_norm_product_bound_slack": float(np.min(block_norm_bound - block_epsilon)),
            "partition_risk_R_per_query": partition_risk.tolist(),
            "partition_error_per_query": partition_error.tolist(),
            "minimum_partition_bound_slack": float(np.min(partition_risk - partition_error)),
            "relative_risk_R_over_Zhat_per_query": relative_partition_risk.tolist(),
            "protected_relative_probability_error_per_query": protected_relative_probability_error.tolist(),
            "minimum_protected_probability_bound_slack": float(np.min(
                relative_partition_risk[eligible] - protected_relative_probability_error[eligible]
            )),
            "queries_with_R_less_than_Zhat": int(np.count_nonzero(eligible)),
            "centered_weighted_output_bound_per_eligible_query": weighted_output_bounds.tolist(),
            "output_error_per_eligible_query": output_errors[eligible].tolist(),
            "minimum_weighted_output_bound_slack": float(np.min(
                weighted_output_bounds - output_errors[eligible]
            )),
            "all_passed": True,
        },
    }


def mass_vs_residual_and_bridge():
    # One protected small-modality row and four video rows, in two equal
    # two-token blocks. Head scaling is included in the chosen keys.
    q = np.array([[1.0, 0.0]] + [[1.0, 1.0]] * 4)
    k = np.array([[0.0, 0.0], [4.0 * math.sqrt(2), 0.0],
                  [4.0 * math.sqrt(2), 0.0], [0.0, math.sqrt(2)],
                  [0.0, math.sqrt(2)]])
    values = np.array([[0.0], [0.0], [0.0], [20.0], [20.0]])
    m = 1
    blocks = [np.array([0, 1]), np.array([2, 3])]
    qa, ka = np.zeros(4, dtype=int), np.zeros(2, dtype=int)
    none = complete(q, k, values, m, blocks, qa, ka, np.zeros((4, 2), bool))
    selected_high = np.tile([True, False], (4, 1))
    selected_low = np.tile([False, True], (4, 1))
    high = complete(q, k, values, m, blocks, qa, ka, selected_high)
    low = complete(q, k, values, m, blocks, qa, ka, selected_low)
    p = normalize(none["dense"])
    block_masses = [float(p[1, m + block].sum()) for block in blocks]
    dense_output = float(none["dense_output"][1, 0])
    base_output = float(none["approximate_output"][1, 0])
    high_output = float(high["approximate_output"][1, 0])
    low_output = float(low["approximate_output"][1, 0])
    assert block_masses[0] > 0.9 and block_masses[1] < 0.05
    assert abs(high_output - base_output) < TOL
    assert abs(low_output - dense_output) < TOL
    assert abs(base_output - dense_output) > 0.1
    # Both versions of the naive bridge are distinguished from the original.
    raw_bridge = p[m:, :m] @ p[:m, m:]
    conditional_bridge = normalize(none["dense"][m:, :m]) @ normalize(none["dense"][:m, m:])
    true_conditional_vv = normalize(none["dense"][m:, m:])
    conditional_difference = float(np.max(np.abs(conditional_bridge - true_conditional_vv)))
    exact_video_mass = p[m:, m:].sum(axis=1)
    # Even granting the bridge its oracle-correct modal mass leaves wrong
    # within-video content, isolating the issue from denominator calibration.
    bridge_output_with_exact_mass = (
        p[m:, :m] @ values[:m]
        + exact_video_mass[:, None] * (conditional_bridge @ values[m:])
    )
    bridge_error = float(np.max(np.abs(
        bridge_output_with_exact_mass - none["dense_output"][m:]
    )))
    assert conditional_difference > 1e-4
    assert bridge_error > 0.1
    return {
        "passed": True,
        "equal_block_size": 2,
        "exact_blocks_per_query_in_each_comparison": 1,
        "dense_attention_mass_high_and_low_blocks": block_masses,
        "residual_high_block": float(np.max(np.abs(none["residual_logits_vv"][:, :2]))),
        "residual_low_block": float(np.max(np.abs(none["residual_logits_vv"][:, 2:]))),
        "dense_output": dense_output,
        "base_output": base_output,
        "refine_high_mass_block_output": high_output,
        "refine_low_mass_residual_block_output": low_output,
        "raw_PVS_PSV_row_mass": float(raw_bridge[0].sum()),
        "original_PVV_row_mass": float(p[1, m:].sum()),
        "conditional_bridge_vs_original_max_entry_error": conditional_difference,
        "conditional_bridge_output_error_even_with_exact_modal_mass": bridge_error,
    }


def border_blind_direction():
    # Equal vector norms, equal protected rows/columns, different VV logit.
    # Single-stream sharing of projections does not force private video
    # directions to be determined by the protected modal border.
    c, s = 0.6, 0.8
    q = np.array([[2.0, 0.0, 0.0, 0.0], [2*c, 2*s, 0.0, 0.0]])
    k1 = np.array([[2.0, 0.0, 0.0, 0.0], [2*c, 2*s, 0.0, 0.0]])
    k2 = np.array([[2.0, 0.0, 0.0, 0.0], [2*c, -2*s, 0.0, 0.0]])
    w1, w2 = weights(q, k1), weights(q, k2)
    border_error = max(float(np.max(np.abs(w1[0] - w2[0]))),
                       float(np.max(np.abs(w1[:, 0] - w2[:, 0]))))
    vv_gap = float(abs(w1[1, 1] - w2[1, 1]))
    assert border_error == 0
    assert vv_gap > 1
    return {"passed": True, "protected_border_max_difference": border_error,
            "first_vv_weight": float(w1[1, 1]), "second_vv_weight": float(w2[1, 1]),
            "vv_weight_difference": vv_gap,
            "interpretation": "Modal-border equality alone does not identify the VV kernel."}


def main():
    rng = np.random.default_rng(SEED)
    report = {
        "scope": "Synthetic algebra only; no H3 weights, training, generation, or GPU timing.",
        "seed": SEED,
        "dtype": "float64",
        "tolerance": TOL,
        "post_rope_cross_ratio_and_exact_replacement": cross_ratio_and_replacement(rng),
        "zero_residual_exactness": zero_residual_exactness(rng),
        "bounded_residual_and_shared_denominator": bounded_residual(rng),
        "mass_vs_residual_and_non_equivalent_bridge": mass_vs_residual_and_bridge(),
        "modal_border_blind_direction": border_blind_direction(),
    }
    report["all_passed"] = all(v["passed"] for v in report.values() if isinstance(v, dict))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
