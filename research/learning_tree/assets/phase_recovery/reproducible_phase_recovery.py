#!/usr/bin/env python3
"""Independent CPU witnesses for RoPE-aware block readout recovery.

Run with NumPy and SciPy on Python 3. The output is phase-recovery-results.json beside
this file, unless --output is supplied. No model weights, GPU, tokenizer,
production attention kernel, or H3/Wan runtime are loaded.

Except in the full-attention permutation witness, keys below already absorb
the attention scale: a logit is q @ k. Real-valued features are in the
original post-RoPE coordinate system. A block summary is used only to evaluate
its partition Z(q) and value numerator U(q); it does not redefine model token
positions, reindex RoPE, or insert surrogate tokens into a Transformer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


SEED = 20261215
ATOL = 2e-11


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    return value


def block_stats(q, keys, values, multiplicities=None):
    """Independent, stable dense readout; values has shape [N, Dv]."""
    logits = keys @ q
    if multiplicities is not None:
        assert np.all(multiplicities > 0)
        logits = logits + np.log(multiplicities)
    shift = float(np.max(logits))
    shifted_weights = np.exp(logits - shift)
    denominator = float(np.sum(shifted_weights))
    alpha = shifted_weights / denominator
    output = alpha @ values
    log_z = shift + math.log(denominator)
    z = math.exp(log_z)
    return {
        "logZ": log_z,
        "Z": z,
        "U": z * output,
        "o": output,
        "alpha": alpha,
    }


def compact(stats):
    return {k: stats[k] for k in ("logZ", "Z", "U", "o")}


def full_attention(queries, keys, values):
    logits = queries @ keys.T / math.sqrt(keys.shape[1])
    logits = logits - np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    return weights @ values


def rope(real_features, positions, frequencies):
    """One 2-D rotation per coordinate/frequency pair; row vectors as storage."""
    assert real_features.shape[1] == 2 * len(frequencies)
    assert positions.shape[1] == len(frequencies)
    theta = positions * frequencies[None, :]
    pairs = real_features.reshape(len(real_features), len(frequencies), 2)
    c, s = np.cos(theta), np.sin(theta)
    out = np.empty_like(pairs)
    out[..., 0] = c * pairs[..., 0] - s * pairs[..., 1]
    out[..., 1] = s * pairs[..., 0] + c * pairs[..., 1]
    return out.reshape(real_features.shape)


def anchor_summary(q0, keys, values):
    """Central moments under the exact attention distribution at q0.

    The p=1 summary needs mean_value and value_key_cross, as well as logZ0/mu.
    The p=2 summary additionally needs key_cov and value_key_second.
    Dense Dv x D x D storage is intentional here to expose its true cost.
    """
    dense = block_stats(q0, keys, values)
    alpha = dense["alpha"]
    mu = alpha @ keys
    centered = keys - mu
    return {
        "q0": q0.copy(),
        "logZ0": dense["logZ"],
        "mu": mu,
        "mean_value": dense["o"],
        "key_cov": np.einsum("n,nd,ne->de", alpha, centered, centered),
        "value_key_cross": np.einsum("n,nv,nd->vd", alpha, values, centered),
        "value_key_second": np.einsum(
            "n,nv,nd,ne->vde", alpha, values, centered, centered
        ),
        "radius": float(np.max(np.linalg.norm(centered, axis=1))),
        "max_value_norm": float(np.max(np.linalg.norm(values, axis=1))),
    }


def anchor_predict(summary, q, order):
    """Evaluate from stored moments only; no original token access."""
    assert order in (1, 2)
    delta = q - summary["q0"]
    denominator = 1.0  # E_alpha[delta @ (k-mu)] = 0.
    numerator = summary["mean_value"] + summary["value_key_cross"] @ delta
    if order == 2:
        denominator += 0.5 * float(delta @ summary["key_cov"] @ delta)
        numerator = numerator + 0.5 * np.einsum(
            "vde,d,e->v", summary["value_key_second"], delta, delta
        )
    assert denominator > 0
    log_prefactor = summary["logZ0"] + float(delta @ summary["mu"])
    prefactor = math.exp(log_prefactor)
    return {
        "logZ": log_prefactor + math.log(denominator),
        "Z": prefactor * denominator,
        "U": prefactor * numerator,
        "o": numerator / denominator,
    }


def merge_blocks(blocks):
    """Stable log-partition/readout merge, equivalent to sum(U) / sum(Z)."""
    logs = np.array([item["logZ"] for item in blocks])
    shift = float(np.max(logs))
    relative_z = np.exp(logs - shift)
    mass = relative_z / np.sum(relative_z)
    output = sum(w * b["o"] for w, b in zip(mass, blocks))
    log_z = shift + math.log(float(np.sum(relative_z)))
    z = math.exp(log_z)
    return {"logZ": log_z, "Z": z, "U": z * output, "o": output}


def witness_permutation(rng):
    positions = np.array(list(np.ndindex(2, 2, 2)), dtype=np.float64)
    n, d, dv = len(positions), 6, 3
    q = rng.normal(size=(n, d))
    k = rng.normal(size=(n, d))
    v = rng.normal(size=(n, dv))
    frequencies = np.array([1.7, 0.91, 0.33])
    permutation = np.array([6, 1, 7, 2, 0, 4, 3, 5])
    inverse = np.argsort(permutation)
    reference = full_attention(rope(q, positions, frequencies), rope(k, positions, frequencies), v)
    correct = full_attention(
        rope(q[permutation], positions[permutation], frequencies),
        rope(k[permutation], positions[permutation], frequencies), v[permutation]
    )[inverse]
    renumbered = full_attention(
        rope(q[permutation], positions, frequencies),
        rope(k[permutation], positions, frequencies), v[permutation]
    )[inverse]
    good_error = float(np.max(np.abs(reference - correct)))
    bad_error = float(np.max(np.abs(reference - renumbered)))
    assert good_error < ATOL
    assert bad_error > 0.05
    return {
        "id": "original_positions_follow_the_permutation",
        "shape": {"tokens": n, "qk_dim": d, "value_dim": dv},
        "permutation": permutation,
        "correct_permutation_max_abs_output_error": good_error,
        "reassigned_raster_positions_max_abs_output_error": bad_error,
        "scope": "Synthetic 3-axis RoPE; no H3 frequency schedule or model activation is used.",
        "consequence": "A storage permutation is lossless when original coordinates move with their rows. Reassigning coordinates changes logits and readout.",
        "passed": True,
    }


def witness_joint_phase_content():
    positions = np.arange(4, dtype=np.float64)
    frequency = math.pi / 2
    center = float(np.mean(positions))
    phase = np.exp(1j * frequency * positions)
    content = np.exp(-1j * frequency * positions)
    rotated = phase * content
    transported = np.exp(1j * frequency * center) * content
    restored_rows = np.exp(1j * frequency * (positions-center)) * transported
    joint_local_moment = np.mean(np.exp(1j * frequency * (positions-center)) * content)
    recovered_mean = np.exp(1j * frequency * center) * joint_local_moment
    dense_mean = np.mean(rotated)
    naive_center = np.exp(1j * frequency * center) * np.mean(content)
    factorized = np.exp(1j * frequency * center) * np.mean(
        np.exp(1j * frequency * (positions-center))
    ) * np.mean(content)
    query = np.array([0.7, -0.4])
    q_dot = lambda z: float(query @ np.array([z.real, z.imag]))
    joint_error = abs(recovered_mean-dense_mean)
    assert np.max(np.abs(restored_rows-rotated)) < ATOL
    assert joint_error < ATOL
    assert abs(naive_center-dense_mean) > 0.99
    assert abs(factorized-dense_mean) > 0.99
    pair = lambda z: [float(z.real), float(z.imag)]
    return {
        "id": "transport_and_joint_phase_content_moment",
        "positions": positions,
        "frequency": frequency,
        "anchor_position": center,
        "content_complex_as_real_imag": [pair(z) for z in content],
        "post_rope_keys_as_real_imag": [pair(z) for z in rotated],
        "per_token_transport_roundtrip_max_abs_error": float(np.max(np.abs(restored_rows-rotated))),
        "joint_local_moment": pair(joint_local_moment),
        "dense_post_rope_first_moment": pair(dense_mean),
        "joint_moment_recovery": pair(recovered_mean),
        "joint_moment_max_abs_error": float(joint_error),
        "content_mean_then_center_rotation": pair(naive_center),
        "geometry_mean_times_content_mean": pair(factorized),
        "content_phase_covariance_magnitude": float(abs(np.mean(phase*content)-np.mean(phase)*np.mean(content))),
        "dense_sum_of_logits": len(positions)*q_dot(dense_mean),
        "joint_moment_sum_of_logits": len(positions)*q_dot(recovered_mean),
        "naive_sum_of_logits": len(positions)*q_dot(naive_center),
        "scope": "The joint first moment recovers the arithmetic sum of logits, not the exponential partition or attention readout.",
        "cost": "A lossless per-token transport keeps N feature rows and relative offsets. A first-moment summary costs O(ND) to construct and O(D) memory per block, but preserves only that first moment.",
        "passed": True,
    }


def two_atom_series():
    keys = np.array([[-1.0], [1.0]])
    values = np.array([[-1.0], [1.0]])
    rows = []
    for query in [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]:
        dense = block_stats(np.array([query]), keys, values)
        reference = float(dense["o"][0])
        predictions = {
            "mean_pool": (2.0, 0.0),
            "taylor1": (2.0, 2.0*query),
            "taylor2": (2.0+query**2, 2.0*query),
            "two_point_positive_representatives": (2.0*math.cosh(query), 2.0*math.sinh(query)),
        }
        methods = {}
        for name, (z, u) in predictions.items():
            output = u/z
            methods[name] = {"Z": z, "U": u, "o": output,
                "abs_output_error": abs(output-reference),
                "relative_partition_error": abs(z-dense["Z"])/dense["Z"]}
        dense_derivative = 1.0-reference**2
        taylor2_derivative = (4.0-2.0*query**2)/(2.0+query**2)**2
        methods["taylor1"]["do_dq"] = 1.0
        methods["taylor2"]["do_dq"] = taylor2_derivative
        methods["mean_pool"]["do_dq"] = 0.0
        methods["two_point_positive_representatives"]["do_dq"] = dense_derivative
        rows.append({"q": query,
            "dense": {"Z": dense["Z"], "U": float(dense["U"][0]), "o": reference, "do_dq": dense_derivative},
            "methods": methods})
        assert abs(reference-math.tanh(query)) < ATOL
        assert abs(methods["two_point_positive_representatives"]["o"]-reference) < ATOL
        assert abs(methods["taylor2"]["o"]) <= 1.0+ATOL
    q2 = next(row for row in rows if row["q"] == 2.0)
    assert q2["dense"]["o"] > 0.96
    assert q2["methods"]["mean_pool"]["o"] == 0.0
    assert q2["methods"]["taylor1"]["o"] > 1.0
    assert q2["methods"]["taylor2"]["do_dq"] < 0.0 < q2["dense"]["do_dq"]
    return {
        "id": "two_atom_cancellation_and_recovery",
        "keys": keys,
        "values": values,
        "q0": 0.0,
        "key_first_moment": 0.0,
        "key_second_moment": 1.0,
        "key_value_cross_moment": 1.0,
        "dense_formula": "Z=2 cosh(q); U=2 sinh(q); o=tanh(q)",
        "taylor1_formula": "Z=2; U=2q; o=q; first derivative at q0 is exact but output can exceed the value range.",
        "taylor2_formula": "Z=2+q^2; U=2q; o=2q/(2+q^2); positive per-token quadratic weights preserve the value range, but distant response can have the wrong sign.",
        "series": rows,
        "scope": "Two effective post-RoPE keys with opposite phases and paired values. This is an exact toy distribution, not a measured H3 block.",
        "passed": True,
    }


def witness_anchor_moments(rng):
    n, d, dv = 12, 3, 2
    keys = rng.uniform(-0.85, 0.85, size=(n, d))
    values = np.column_stack((
        np.sin(1.2*keys[:, 0])+0.3*keys[:, 1],
        0.4*keys[:, 0]*keys[:, 2]-0.2*keys[:, 1],
    ))
    q0 = np.array([0.3, -0.2, 0.1])
    direction = np.array([0.7, -0.4, 0.6])
    direction /= np.linalg.norm(direction)
    summary = anchor_summary(q0, keys, values)
    alpha = block_stats(q0, keys, values)["alpha"]
    centered = keys-summary["mu"]
    rows, max_polynomial_error = [], 0.0
    for radius in [0.0, 0.05, 0.15, 0.4, 0.8, 1.6, 3.2, 6.4]:
        delta = radius*direction
        query = q0+delta
        dense = block_stats(query, keys, values)
        eta_bound = float(np.linalg.norm(delta))*summary["radius"]
        log_prefactor = summary["logZ0"]+float(delta@summary["mu"])
        prefactor = math.exp(log_prefactor)
        methods = {}
        for order in (1, 2):
            predicted = anchor_predict(summary, query, order)
            error = float(np.linalg.norm(predicted["o"]-dense["o"]))
            z_error = abs(predicted["Z"]-dense["Z"])
            u_error = float(np.linalg.norm(predicted["U"]-dense["U"]))
            remainder = math.exp(eta_bound)*eta_bound**(order+1)/math.factorial(order+1)
            z_bound = prefactor*remainder
            u_bound = summary["max_value_norm"]*z_bound
            output_bound = math.exp(eta_bound)*remainder*(summary["max_value_norm"]+float(np.linalg.norm(predicted["o"])))
            assert z_error <= z_bound+1e-11
            assert u_error <= u_bound+1e-11
            assert error <= output_bound+1e-11
            methods[f"taylor{order}"] = {
                **compact(predicted), "abs_output_error_l2": error,
                "relative_partition_error": z_error/dense["Z"],
                "numerator_error_l2": u_error,
                "partition_absolute_error_bound": z_bound,
                "numerator_l2_error_bound": u_bound,
                "output_l2_error_bound": output_bound,
            }
        argument = centered@delta
        quadratic_weights = alpha*(1.0+argument+0.5*argument**2)
        direct_quadratic_output = quadratic_weights@values/np.sum(quadratic_weights)
        agreement = float(np.max(np.abs(direct_quadratic_output-methods["taylor2"]["o"])))
        max_polynomial_error = max(max_polynomial_error, agreement)
        assert np.min(1.0+argument+0.5*argument**2) >= 0.5-ATOL
        assert np.all(methods["taylor2"]["o"] >= np.min(values, axis=0)-ATOL)
        assert np.all(methods["taylor2"]["o"] <= np.max(values, axis=0)+ATOL)
        rows.append({"query_displacement_norm": radius, "q": query,
            "eta_from_stored_radius": eta_bound,
            "dense": compact(dense), "methods": methods})
    for row in rows[1:3]:
        assert row["methods"]["taylor2"]["abs_output_error_l2"] < row["methods"]["taylor1"]["abs_output_error_l2"]
    epsilon = 1e-5
    finite_difference = np.column_stack([
        (block_stats(q0+epsilon*np.eye(d)[i], keys, values)["o"]
         -block_stats(q0-epsilon*np.eye(d)[i], keys, values)["o"])/(2*epsilon)
        for i in range(d)
    ])
    jacobian = summary["value_key_cross"]
    finite_error = float(np.max(np.abs(jacobian-finite_difference)))
    assert finite_error < 1e-9
    assert np.linalg.norm(jacobian) > 0.05
    assert max_polynomial_error < ATOL
    return {
        "id": "query_anchor_central_moment_recovery",
        "shape": {"tokens": n, "key_dim": d, "value_dim": dv},
        "q0": q0, "direction": direction, "stored_radius": summary["radius"],
        "first_response_jacobian": jacobian,
        "dense_central_finite_difference_jacobian": finite_difference,
        "first_response_max_abs_error": finite_error,
        "constant_readout_baseline_response_error_frobenius": float(np.linalg.norm(jacobian)),
        "moment_vs_direct_positive_polynomial_max_abs_error": max_polynomial_error,
        "series": rows,
        "scope": "A fixed synthetic block; the Taylor approximation is local in effective query space, not necessarily local in physical token coordinates.",
        "cost": {
            "first_order_summary_scalars_excluding_anchor": 1+d+dv+dv*d,
            "second_order_additional_dense_scalars": d*d+dv*d*d,
            "first_order_application": "O(D*Dv) per query and block",
            "second_order_application": "O(D^2*Dv) per query and block, without symmetry or low-rank compression",
            "construction": "Exact anchor logits read every original key; value-weighted second moments cost O(N*D^2*Dv) in this direct construction.",
            "warning": "These costs can exceed sparse exact attention at H3 dimensions. This oracle demonstrates recovery and its cost, not a speedup.",
        },
        "passed": True,
    }


def witness_shared_normalizer():
    query = np.array([1.0])
    kept_keys = np.array([[0.0], [2.0]])
    kept_values = np.array([[0.0], [1.0]])
    tail_keys = np.linspace(-0.4, 0.4, 31)[:, None]
    tail_values = 0.3*np.sin(2.0*tail_keys)
    kept = block_stats(query, kept_keys, kept_values)
    tail = block_stats(query, tail_keys, tail_values)
    dense = block_stats(query, np.concatenate((kept_keys, tail_keys)), np.concatenate((kept_values, tail_values)))
    exact_merge = merge_blocks([kept, tail])
    summary = anchor_summary(np.array([0.0]), tail_keys, tail_values)
    approximate_tail = anchor_predict(summary, query, 2)
    recovered = merge_blocks([kept, approximate_tail])
    independent_half_average = 0.5*(kept["o"]+approximate_tail["o"])
    exact_error = float(np.max(np.abs(exact_merge["o"]-dense["o"])))
    recovery_error = float(np.max(np.abs(recovered["o"]-dense["o"])))
    wrong_error = float(np.max(np.abs(independent_half_average-dense["o"])))
    protected_mass = math.exp(2.0)/dense["Z"]
    omitted_mass = math.exp(2.0)/kept["Z"]
    recovered_mass = math.exp(2.0)/recovered["Z"]
    assert exact_error < ATOL
    assert recovery_error < 0.01
    assert wrong_error > 10*recovery_error+0.01
    assert omitted_mass-protected_mass > 0.5
    return {
        "id": "exact_sparse_plus_recovered_tail_shared_normalizer",
        "shape": {"kept_tokens": 2, "tail_tokens": 31, "key_dim": 1, "value_dim": 1},
        "q": query, "tail_anchor_q0": [0.0],
        "protected_source_token": {"key": 2.0, "value": 1.0, "logit_is_identical_in_all_routes": 2.0},
        "dense": compact(dense),
        "exact_kept": compact(kept),
        "exact_tail": compact(tail),
        "quadratic_moment_tail": compact(approximate_tail),
        "exact_block_merge_max_abs_error": exact_error,
        "shared_normalizer_recovered": {**compact(recovered), "abs_output_error": recovery_error},
        "independently_normalized_half_average": {"o": independent_half_average, "abs_output_error": wrong_error},
        "omitted_tail": {**compact(kept), "abs_output_error": float(np.max(np.abs(kept["o"]-dense["o"])))},
        "protected_source_attention_mass": {"dense": protected_mass, "tail_omitted": omitted_mass, "tail_recovered": recovered_mass},
        "scope": "The protected source logit is unchanged. Its attention mass still changes when other sources are removed; restoring Z and U and merging once fixes that mechanism.",
        "passed": True,
    }


def witness_positive_representatives():
    n_per_group = 32
    keys = np.repeat(np.array([[-1.0], [1.0]]), n_per_group, axis=0)
    within_group = np.tile(np.array([-0.3, 0.3]), n_per_group//2)
    values = np.concatenate((-1.0+within_group, 1.0+within_group))[:, None]
    representative_keys = np.array([[-1.0], [1.0]])
    representative_values = np.array([
        np.mean(values[:n_per_group], axis=0), np.mean(values[n_per_group:], axis=0)
    ])
    weights = np.array([float(n_per_group), float(n_per_group)])
    errors, derivative_errors = [], []
    for query in np.linspace(-4.0, 4.0, 33):
        q = np.array([query])
        dense = block_stats(q, keys, values)
        recovered = block_stats(q, representative_keys, representative_values, weights)
        errors.append(float(np.max(np.abs(dense["o"]-recovered["o"]))))
        dense_jac = float(np.sum(dense["alpha"]*(values[:, 0]-dense["o"][0])*keys[:, 0]))
        rep_jac = float(np.sum(recovered["alpha"]*(representative_values[:, 0]-recovered["o"][0])*representative_keys[:, 0]))
        derivative_errors.append(abs(dense_jac-rep_jac))
        assert abs(dense["Z"]-recovered["Z"]) <= ATOL*max(1.0, dense["Z"])
    assert max(errors) < ATOL
    assert max(derivative_errors) < ATOL
    return {
        "id": "positive_representatives_of_identical_effective_keys",
        "original_tokens": len(keys), "representatives": 2,
        "keys": representative_keys, "values": representative_values, "weights": weights,
        "original_values_vary_within_each_key_group": True,
        "query_test_range": [-4.0, 4.0], "query_test_count": 33,
        "max_abs_output_error": max(errors),
        "max_abs_first_response_error": max(derivative_errors),
        "identity": "For a group with identical effective keys, sum_j exp(q*k)*v_j = n*exp(q*k)*mean(v). Counts, one key and the group mean value preserve Z/U for every q.",
        "scope": "Exact repeated-key toy structure only. This does not establish that real H3 geometric blocks have repeated keys or admit two representatives.",
        "position_contract": "Representatives evaluate an attention-kernel sum; original model token coordinates and downstream state rows are not replaced or renumbered.",
        "passed": True,
    }


def query_directional_response(stats, keys, values, direction):
    projection = keys@direction
    mean_projection = float(stats["alpha"]@projection)
    return (stats["alpha"]*projection)@values-stats["o"]*mean_projection


def witness_original_token_positive_cubature():
    """Positive original-token rule matching Z/U and query response at anchors."""
    from scipy.optimize import linprog

    n, d, dv = 64, 2, 2
    positions = np.arange(n, dtype=np.float64)
    frequency = 0.19
    angles = frequency*positions
    content = np.column_stack((
        1.0+0.25*np.cos(0.31*positions),
        0.2*np.sin(0.17*positions+0.2),
    ))
    keys = rope(content, positions[:, None], np.array([frequency]))
    values = np.column_stack((
        np.sin(0.23*positions)+0.1*np.cos(0.71*positions),
        np.cos(0.37*positions)-0.2*np.sin(0.11*positions),
    ))
    anchors = np.array([[0.0, 0.0], [1.1, -0.7], [-0.8, 1.3]])
    direction = np.array([0.6, 0.8])
    directional_key = keys@direction
    features = [np.ones(n)]
    for anchor in anchors:
        exponential = np.exp(keys@anchor)
        features.append(exponential)
        features.extend(exponential*values[:, i] for i in range(dv))
        features.append(exponential*directional_key)
        features.extend(exponential*directional_key*values[:, i] for i in range(dv))
    feature_matrix = np.array(features)
    row_scale = np.maximum(np.max(np.abs(feature_matrix), axis=1), 1e-15)
    scaled = feature_matrix/row_scale[:, None]
    target = scaled@np.ones(n)
    solution = linprog(
        c=np.cos(np.arange(n)*math.sqrt(2)),
        A_eq=scaled, b_eq=target, bounds=(0.0, None), method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    assert solution.success, solution.message
    assert np.min(solution.x) >= -ATOL
    active = np.flatnonzero(solution.x > 1e-8)
    weights = solution.x[active]
    rep_keys, rep_values = keys[active], values[active]
    retained_feature_error = float(np.max(np.abs(scaled[:, active]@weights-target)))
    assert len(active) <= feature_matrix.shape[0] < n
    assert retained_feature_error < 1e-8
    anchor_records = []
    for anchor in anchors:
        dense = block_stats(anchor, keys, values)
        recovered = block_stats(anchor, rep_keys, rep_values, weights)
        dense_response = query_directional_response(dense, keys, values, direction)
        recovered_response = query_directional_response(recovered, rep_keys, rep_values, direction)
        record = {
            "q": anchor, "dense": compact(dense), "recovered": compact(recovered),
            "relative_partition_error": abs(recovered["Z"]-dense["Z"])/dense["Z"],
            "abs_output_error_l2": float(np.linalg.norm(recovered["o"]-dense["o"])),
            "directional_response_dense": dense_response,
            "directional_response_recovered": recovered_response,
            "directional_response_error_l2": float(np.linalg.norm(recovered_response-dense_response)),
        }
        assert record["relative_partition_error"] < 1e-8
        assert record["abs_output_error_l2"] < 1e-8
        assert record["directional_response_error_l2"] < 1e-8
        anchor_records.append(record)
    series = []
    representative_log_partition_min_eigenvalues = []
    for radius in [0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0]:
        query = radius*direction
        dense = block_stats(query, keys, values)
        recovered = block_stats(query, rep_keys, rep_values, weights)
        key_mean = recovered["alpha"]@rep_keys
        key_deviation = rep_keys-key_mean
        log_partition_hessian = np.einsum("n,nd,ne->de", recovered["alpha"], key_deviation, key_deviation)
        minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(log_partition_hessian)))
        representative_log_partition_min_eigenvalues.append(minimum_eigenvalue)
        assert minimum_eigenvalue >= -ATOL
        series.append({"query_displacement_norm": radius, "q": query,
            "dense": compact(dense), "recovered": compact(recovered),
            "relative_partition_error": abs(recovered["Z"]-dense["Z"])/dense["Z"],
            "abs_output_error_l2": float(np.linalg.norm(recovered["o"]-dense["o"])),
            "directional_response_error_l2": float(np.linalg.norm(
                query_directional_response(recovered, rep_keys, rep_values, direction)
                -query_directional_response(dense, keys, values, direction))),
        })
    return {
        "id": "original_token_positive_cubature_at_query_anchors",
        "shape": {"original_tokens": n, "key_dim": d, "value_dim": dv, "anchors": len(anchors)},
        "feature_count_including_one_duplicate": len(features),
        "feature_matrix_rank_at_tolerance_1e_minus_10": int(np.linalg.matrix_rank(scaled, tol=1e-10)),
        "feature_definition": "[1] plus [exp(q_a*k), exp(q_a*k)*v, exp(q_a*k)*(k*d), exp(q_a*k)*(k*d)*v] for each anchor a",
        "solver": "scipy.optimize.linprog(method='highs'), nonnegative original-token weights, equality constraints with row scaling",
        "solver_primal_feasibility_tolerance": 1e-9,
        "representative_count": len(active),
        "selected_original_token_ids": active,
        "selected_original_positions": positions[active],
        "selected_original_rope_angles": angles[active],
        "selected_original_post_rope_keys": rep_keys,
        "selected_original_values": rep_values,
        "positive_weights": weights,
        "sum_of_weights": float(np.sum(weights)),
        "scaled_feature_match_max_abs_error": retained_feature_error,
        "query_response_direction": direction,
        "anchor_records": anchor_records,
        "series": series,
        "minimum_log_partition_hessian_eigenvalue_over_series": min(representative_log_partition_min_eigenvalues),
        "preserved_family_structure": "Fixed positive weights on actual exponential key atoms keep logZ convex in q; its Hessian is the weighted key covariance. This does not by itself match the dense covariance or a full-model response away from anchors.",
        "position_contract": "The selected tokens retain their original positions and actual post-RoPE keys. Quadrature weights are not new position IDs or attention probabilities.",
        "response_scope": "Exact anchor matching includes one directional query derivative with fixed K/V, not a full-model or cross-modal Jacobian.",
        "cost": {
            "post_build_exact_kernel_interactions_per_query": len(active),
            "original_exact_kernel_interactions_per_query": n,
            "construction": "Read all N keys/values, construct anchor and directional features, then solve a nonnegative LP. Dynamic K/V changes require rebuild or a separately validated reuse rule.",
            "warning": "This proves a constructive compression for this finite query-feature set. LP/feature construction cost is not amortized or benchmarked on GPU.",
        },
        "passed": True,
    }


def witness_bessel_and_fejer_harmonics():
    """Shared key prototype in one rotation plane; preserve harmonic moments."""
    from scipy.special import iv

    n, dv = 64, 2
    positions = np.arange(n, dtype=np.float64)
    frequency = 0.17
    angles = frequency*positions
    prototype = np.array([1.0, 0.0])
    keys = rope(np.tile(prototype, (n, 1)), positions[:, None], np.array([frequency]))
    values = np.column_stack((np.sin(2*angles)+0.2*np.cos(5*angles), np.cos(3*angles)))
    query_norm, query_angle = 3.0, 0.65
    query = query_norm*np.array([math.cos(query_angle), math.sin(query_angle)])
    dense = block_stats(query, keys, values)
    orders = [0, 1, 2, 4, 8]
    max_order = max(orders)
    harmonics = np.exp(1j*np.arange(max_order+1)[:, None]*angles[None, :])
    geometry_moments = np.sum(harmonics, axis=1)
    value_moments = harmonics@values
    bessel = iv(np.arange(max_order+1), query_norm)
    methods = {"fourier_truncation": [], "fejer_positive_filter": []}
    dense_kernel = np.exp(keys@query)
    max_merge_error = 0.0
    for order in orders:
        tail_bound = max(0.0, math.exp(query_norm)-bessel[0]-2.0*float(np.sum(bessel[1:order+1])))
        for name, positive_filter in (("fourier_truncation", False), ("fejer_positive_filter", True)):
            z = float(bessel[0]*geometry_moments[0].real)
            u = bessel[0]*value_moments[0].real
            token_kernel = np.full(n, bessel[0])
            extra_filter_error_bound = 0.0
            for mode in range(1, order+1):
                damping = 1.0-mode/(order+1) if positive_filter else 1.0
                coefficient = 2.0*damping*bessel[mode]
                query_phase = np.exp(-1j*mode*query_angle)
                z += coefficient*float((query_phase*geometry_moments[mode]).real)
                u = u+coefficient*(query_phase*value_moments[mode]).real
                token_kernel += coefficient*np.cos(mode*(angles-query_angle))
                extra_filter_error_bound += 2.0*(1.0-damping)*bessel[mode]
            assert z > 0
            output = u/z
            direct_z, direct_u = float(np.sum(token_kernel)), token_kernel@values
            moment_error = max(abs(z-direct_z), float(np.max(np.abs(u-direct_u))))
            max_merge_error = max(max_merge_error, moment_error)
            per_token_bound = tail_bound+extra_filter_error_bound
            observed_kernel_error = float(np.max(np.abs(token_kernel-dense_kernel)))
            assert observed_kernel_error <= per_token_bound+ATOL
            if positive_filter:
                assert np.min(token_kernel) >= math.exp(-query_norm)-ATOL
                assert np.max(token_kernel) <= math.exp(query_norm)+ATOL
                assert np.all(output >= np.min(values, axis=0)-ATOL)
                assert np.all(output <= np.max(values, axis=0)+ATOL)
            methods[name].append({
                "M": order, "Z": z, "U": u, "o": output,
                "relative_partition_error": abs(z-dense["Z"])/dense["Z"],
                "abs_output_error_l2": float(np.linalg.norm(output-dense["o"])),
                "minimum_approximate_per_token_kernel": float(np.min(token_kernel)),
                "maximum_kernel_absolute_error": observed_kernel_error,
                "uniform_kernel_absolute_error_bound": float(per_token_bound),
            })
    assert max_merge_error < 1e-10
    assert methods["fourier_truncation"][1]["minimum_approximate_per_token_kernel"] < 0
    assert methods["fourier_truncation"][-1]["abs_output_error_l2"] < 0.01*methods["fourier_truncation"][0]["abs_output_error_l2"]
    return {
        "id": "single_plane_prototype_bessel_and_positive_fejer_recovery",
        "shape": {"tokens": n, "rotary_planes": 1, "key_dim": 2, "value_dim": dv},
        "shared_pre_rope_key_prototype": prototype,
        "original_positions": positions,
        "frequency": frequency,
        "q": query, "query_norm_times_prototype_norm": query_norm,
        "query_angle_minus_prototype_angle": query_angle,
        "dense": compact(dense),
        "cached_geometry_moments_real_imag": np.column_stack((geometry_moments.real, geometry_moments.imag)),
        "cached_value_moments_real": value_moments.real,
        "cached_value_moments_imag": value_moments.imag,
        "methods": methods,
        "harmonic_moment_vs_direct_kernel_sum_max_abs_error": max_merge_error,
        "fourier_identity": "exp(a*cos(theta)) = I_0(a) + 2*sum_{m>=1} I_m(a)*cos(m*theta)",
        "fejer_construction": "Multiply harmonic m by 1-m/(M+1). This is convolution with a positive normalized Fejer kernel, preserving positivity of exp(a*cos(theta)) at every position.",
        "cost": "For maximum harmonic M, O(N*M*Dv) direct moment construction and O(M*Dv) readout per query after construction, plus Bessel coefficient evaluation. These counts are not hardware timing.",
        "scope": "Exact infinite-series representation assumes a shared content key prototype in one rotary plane. Finite M is approximate. Multiple planes, arbitrary content, and dynamic K/V require additional structure or rebuilding; no H3 speedup is established.",
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("phase-recovery-results.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    witnesses = [
        witness_permutation(rng), witness_joint_phase_content(), two_atom_series(),
        witness_anchor_moments(rng), witness_shared_normalizer(), witness_positive_representatives(),
        witness_original_token_positive_cubature(), witness_bessel_and_fejer_harmonics(),
    ]
    import scipy
    result = {
        "schema_version": 1, "seed": SEED, "dtype": "float64", "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "absolute_tolerance": ATOL,
        "evidence_type": "executed_independent_synthetic_cpu_algebra_witnesses",
        "model_scope": "No H3/Wan checkpoint, GPU, production kernel, or real media quality/performance measurement.",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "all_passed": all(item["passed"] for item in witnesses),
        "witness_count": len(witnesses),
        "witnesses": witnesses,
        "interactive_series": witnesses[2]["series"],
        "interactive_series_contract": {
            "read_only_precomputed": True,
            "query_grid": [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0],
            "description": "Exact two-atom toy and four executed recovery formulas; selecting a row does not run or simulate H3.",
            "methods": ["mean_pool", "taylor1", "taylor2", "two_point_positive_representatives"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(serializable(result), ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "all_passed": result["all_passed"],
        "witness_count": len(witnesses), "source_sha256": result["source_sha256"]}))


if __name__ == "__main__":
    main()
