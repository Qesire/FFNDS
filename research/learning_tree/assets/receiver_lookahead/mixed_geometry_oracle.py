#!/usr/bin/env python3
"""Deterministic Float64 witnesses for modality, layout and block geometry.

These are small constructed attention operators, not H3 checkpoint experiments.
No model, media, network access, training, or GPU timing is involved.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEED = 20261215
TOL = 1e-12


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)


def attention(q, k, v, mask=None):
    logits = q @ k.T / np.sqrt(q.shape[-1])
    if mask is not None:
        assert np.asarray(mask).any(axis=-1).all()
        logits = np.where(mask, logits, -np.inf)
    return softmax(logits) @ v


def rope_three_planes(x, positions):
    """One rotating plane per coordinate, plus two passthrough dimensions.

    This is a synthetic 8-dimensional head, not an H3 head configuration.
    Each logical position travels with its token under physical permutation.
    """
    assert x.shape[-1] == 8
    frequencies = np.array([0.91, 0.37, 0.11], dtype=np.float64)
    result = x.copy()
    for axis, frequency in enumerate(frequencies):
        angle = positions[:, axis] * frequency
        cosine, sine = np.cos(angle), np.sin(angle)
        even, odd = x[:, 2 * axis], x[:, 2 * axis + 1]
        result[:, 2 * axis] = cosine * even - sine * odd
        result[:, 2 * axis + 1] = sine * even + cosine * odd
    return result


def permutation_case(rng):
    nq, nk, dk, dv = 6, 9, 8, 3
    q_content = rng.normal(size=(nq, dk))
    k_content = rng.normal(size=(nk, dk))
    values = rng.normal(size=(nk, dv))
    q_position = np.column_stack(
        (np.arange(nq), [0, 1, 0, 2, 1, 0], [0, 0, 2, 1, 0, 2])
    ).astype(np.float64)
    k_position = np.column_stack(
        (np.arange(nk), [0, 1, 2, 0, 0, 2, 1, 1, 0], [1, 0, 0, 2, 1, 0, 2, 0, 1])
    ).astype(np.float64)
    mask = rng.random((nq, nk)) > 0.30
    mask[np.arange(nq), np.arange(nq)] = True
    q_order = np.array([4, 1, 5, 0, 3, 2])
    kv_order = np.array([7, 2, 5, 0, 8, 3, 1, 6, 4])

    q = rope_three_planes(q_content, q_position)
    k = rope_three_planes(k_content, k_position)
    original = attention(q, k, values, mask)
    permuted_mask = mask[np.ix_(q_order, kv_order)]
    permuted = attention(
        rope_three_planes(q_content[q_order], q_position[q_order]),
        rope_three_planes(k_content[kv_order], k_position[kv_order]),
        values[kv_order],
        permuted_mask,
    )
    inverse_q = np.argsort(q_order)
    restored = permuted[inverse_q]
    exact_error = float(np.max(np.abs(restored - original)))

    # Deliberate incorrect implementation: replace original time coordinate by
    # the new physical row number. Other metadata, content and mask stay aligned.
    wrong_q_position = q_position[q_order].copy()
    wrong_k_position = k_position[kv_order].copy()
    wrong_q_position[:, 0] = np.arange(nq)
    wrong_k_position[:, 0] = np.arange(nk)
    wrong = attention(
        rope_three_planes(q_content[q_order], wrong_q_position),
        rope_three_planes(k_content[kv_order], wrong_k_position),
        values[kv_order],
        permuted_mask,
    )[inverse_q]
    wrong_error = float(np.max(np.abs(wrong - original)))
    assert exact_error < TOL
    assert wrong_error > 1e-3
    return {
        "query_permutation": q_order.tolist(),
        "kv_permutation": kv_order.tolist(),
        "correct_position_and_mask_max_abs_error": exact_error,
        "wrong_new_row_number_rope_max_abs_error": wrong_error,
        "wrong_new_row_number_rope_l2_error": float(np.linalg.norm(wrong - original)),
        "scope": "Independent Q/KV layouts preserve attention when logical positions, values and masks travel together.",
    }


def partition_case():
    partitions = {
        "modality_pure": [[0, 1], [2, 3]],
        "mixed": [[0, 2], [1, 3]],
    }
    cases = {}
    for name, value_list in {
        "mixed_wins": [0.0, 0.0, 2.0, 2.0],
        "pure_wins": [0.0, 2.0, 0.0, 2.0],
    }.items():
        values = np.array(value_list, dtype=np.float64)[:, None]
        dense = float((softmax(np.zeros((1, 4))) @ values)[0, 0])
        result = {"values": value_list, "dense_output": dense}
        for kind, blocks in partitions.items():
            outputs = [
                float((softmax(np.zeros((1, len(block)))) @ values[block])[0, 0])
                for block in blocks
            ]
            errors = [abs(output - dense) for output in outputs]
            result[kind] = {
                "candidate_outputs": outputs,
                "candidate_absolute_errors": errors,
                "best_absolute_error": min(errors),
            }
        cases[name] = result
    assert cases["mixed_wins"]["mixed"]["best_absolute_error"] == 0.0
    assert cases["mixed_wins"]["modality_pure"]["best_absolute_error"] == 1.0
    assert cases["pure_wins"]["mixed"]["best_absolute_error"] == 1.0
    assert cases["pure_wins"]["modality_pure"]["best_absolute_error"] == 0.0
    return {
        "logical_labels": ["A1", "A2", "B1", "B2"],
        "partitions": partitions,
        "budget": {"selected_blocks": 1, "keys_per_block": 2, "retained_mass": 0.5},
        "cases": cases,
        "scope": "Constructed equal-cost counterexamples; neither partition family uniformly dominates the other.",
    }


def observable_subspace_merge_case():
    # These are already-positioned keys. The query family only observes dim 0.
    queries = np.array([[0.7, 0.0], [2.0, 0.0], [-1.2, 0.0]], dtype=np.float64)
    keys = np.array([[1.0, -3.0], [1.0, 5.0], [-0.5, 7.0]], dtype=np.float64)
    values = np.array([[1.0, -2.0], [3.0, 4.0], [-1.0, 2.0]], dtype=np.float64)
    dense = attention(queries, keys, values)
    merged_keys = np.stack([keys[:2].mean(axis=0), keys[2]])
    merged_values = np.stack([values[:2].mean(axis=0), values[2]])
    merged_logits = queries @ merged_keys.T / np.sqrt(2.0)
    merged_logits[:, 0] += np.log(2.0)
    merged = softmax(merged_logits) @ merged_values
    error = float(np.max(np.abs(merged - dense)))
    visible_key_difference = queries @ (keys[0] - keys[1])
    assert np.max(np.abs(visible_key_difference)) == 0.0
    assert error < TOL
    return {
        "source_labels": ["modality_A", "modality_B", "extra_source"],
        "queries": queries.tolist(),
        "already_positioned_keys": keys.tolist(),
        "values": values.tolist(),
        "key_difference_l2": float(np.linalg.norm(keys[0] - keys[1])),
        "visible_key_difference_max_abs": float(np.max(np.abs(visible_key_difference))),
        "multiplicity_logit_correction": float(np.log(2.0)),
        "dense_output": dense.tolist(),
        "merged_output": merged.tolist(),
        "max_abs_error": error,
        "scope": "Exact only for this query-visible subspace and matching source visibility; differing modality labels do not obstruct the merge.",
    }


def phase_pooling_case():
    a = 2.0
    # Identical content at two positions, with one original RoPE-plane phase
    # difference pi. This is a mathematical witness, not an H3 grid measurement.
    pre_rope_keys = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    phases = np.array([0.0, np.pi], dtype=np.float64)
    keys = np.column_stack((np.cos(phases), np.sin(phases)))
    query = np.array([[a * np.sqrt(2.0), 0.0]], dtype=np.float64)
    values = np.array([[1.0], [-1.0]], dtype=np.float64)
    logits = (query @ keys.T / np.sqrt(2.0))[0]
    dense_pair = float(attention(query, keys, values)[0, 0])
    pooled_pair = float(attention(query, keys.mean(axis=0, keepdims=True), values.mean(axis=0, keepdims=True))[0, 0])
    log_mass = float(np.logaddexp(a, -a))
    conditional_value = float(np.tanh(a))

    # Check that the query-conditioned summary also merges correctly with an
    # outside source, preserving both normalization mass and weighted value.
    extra_key = np.array([[0.25, -0.3]], dtype=np.float64)
    extra_value = np.array([[0.4]], dtype=np.float64)
    all_dense = float(attention(query, np.concatenate([keys, extra_key]), np.concatenate([values, extra_value]))[0, 0])
    outside_logit = float((query @ extra_key.T / np.sqrt(2.0))[0, 0])
    summary_output = float((softmax(np.array([[log_mass, outside_logit]])) @ np.array([[conditional_value], [0.4]]))[0, 0])
    assert np.max(np.abs(logits - np.array([a, -a]))) < TOL
    assert abs(dense_pair - conditional_value) < TOL
    assert pooled_pair == 0.0
    assert abs(all_dense - summary_output) < TOL
    return {
        "source_labels": ["same_modality", "same_modality"],
        "pre_rope_keys": pre_rope_keys.tolist(),
        "original_phases": phases.tolist(),
        "a": a,
        "scaled_logits": logits.tolist(),
        "dense_pair_output": dense_pair,
        "tanh_a": conditional_value,
        "single_mean_pooled_output": pooled_pair,
        "true_log_mass": log_mass,
        "naive_mean_key_log_mass_with_log2": float(np.log(2.0)),
        "dense_with_extra_source": all_dense,
        "mass_and_conditional_value_with_extra_source": summary_output,
        "restored_max_abs_error": abs(all_dense - summary_output),
        "scope": "Same-modality mean pooling loses query-dependent mass/value correlation. The exact summary depends on the query and is not a free compressed KV vector.",
    }


def tile_closure(mask, tile_size):
    """All physical edges executed when any required edge activates a tile."""
    n = mask.shape[0]
    assert mask.shape == (n, n) and n % tile_size == 0
    closure = np.zeros_like(mask)
    for row in range(0, n, tile_size):
        for col in range(0, n, tile_size):
            if mask[row : row + tile_size, col : col + tile_size].any():
                closure[row : row + tile_size, col : col + tile_size] = True
    return closure


def protected_tile_cost_case():
    n, protected_count, tile_size = 16, 4, 4
    video_count = n - protected_count
    protected = np.arange(n) < protected_count
    protected_edges = protected[:, None] | protected[None, :]
    pure_closure = tile_closure(protected_edges, tile_size)
    mixed_order = np.array([0, 4, 5, 6, 1, 7, 8, 9, 2, 10, 11, 12, 3, 13, 14, 15])
    mixed_edges = protected_edges[np.ix_(mixed_order, mixed_order)]
    mixed_closure = tile_closure(mixed_edges, tile_size)

    # 25% VV is a logical pair budget. At 4x4 tile granularity, 9 VV tiles
    # cannot execute exactly 2.25 tiles; show the two adjacent realizable costs.
    protected_pairs = int(protected_edges.sum())
    target_vv_pairs = video_count * video_count // 4
    logical_total = protected_pairs + target_vv_pairs
    tiles_below, tiles_above = 2, 3
    below_pairs = protected_pairs + tiles_below * tile_size**2
    above_pairs = protected_pairs + tiles_above * tile_size**2
    assert protected_pairs == 112
    assert int(pure_closure.sum()) == 112
    assert int(mixed_closure.sum()) == 256
    assert logical_total == 148
    assert below_pairs == 144 and above_pairs == 160
    return {
        "tokens": n,
        "protected_tokens": protected_count,
        "video_tokens": video_count,
        "tile_shape": [tile_size, tile_size],
        "mixed_original_token_order": mixed_order.tolist(),
        "logical_protected_pairs": protected_pairs,
        "pure_layout_protected_tile_closure_pairs": int(pure_closure.sum()),
        "mixed_layout_protected_tile_closure_pairs": int(mixed_closure.sum()),
        "target_logical_vv_density": 0.25,
        "target_logical_vv_pairs": target_vv_pairs,
        "target_logical_total_pairs": logical_total,
        "whole_tiles_can_realize_target_exactly": False,
        "adjacent_whole_tile_budgets": [
            {"vv_tiles": tiles_below, "vv_density": tiles_below / 9.0, "total_executed_pairs": below_pairs},
            {"vv_tiles": tiles_above, "vv_density": tiles_above / 9.0, "total_executed_pairs": above_pairs},
        ],
        "scope": "Pair counts for an all-or-none physical tile protection rule; these are not model speedups or quality predictions.",
    }


def single_modality_64_phase_case():
    count = 64
    omega, time_step = 1.0, 1.0
    phases = np.arange(count, dtype=np.float64) * time_step * omega
    mean_carrier = np.exp(1j * phases).mean()
    measured_ratio = float(np.abs(mean_carrier))
    closed_form = float(abs(np.sin(count * omega * time_step / 2.0)) / (count * abs(np.sin(omega * time_step / 2.0))))
    assert abs(measured_ratio - closed_form) < TOL
    return {
        "modality": "one_synthetic_audio_channel",
        "rows": count,
        "omega": omega,
        "original_time_step": time_step,
        "pre_rope_content": "Identical unit vector in one rotary plane for every row.",
        "phase_carrier_norm_ratio": measured_ratio,
        "closed_form_ratio": closed_form,
        "closed_form_abs_error": abs(measured_ratio - closed_form),
        "scope": "Pure mathematical phase-carrier cancellation with unit-spaced coordinates; not real H3 activations and not an attention or media-quality metric.",
    }


def main():
    rng = np.random.default_rng(SEED)
    result = {
        "evidence_kind": "deterministic_synthetic_float64_oracle",
        "seed": SEED,
        "dtype": "float64",
        "tolerance": TOL,
        "real_h3_checkpoint_used": False,
        "gpu_or_latency_measurement": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "permutation_and_position": permutation_case(rng),
        "equal_budget_partition_counterexamples": partition_case(),
        "cross_modality_observable_subspace_merge": observable_subspace_merge_case(),
        "same_modality_phase_pooling": phase_pooling_case(),
        "protected_query_tile_cost": protected_tile_cost_case(),
        "single_modality_64_phase_carrier": single_modality_64_phase_case(),
        "all_assertions_passed": True,
    }
    destination = HERE / "mixed-geometry-results.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
