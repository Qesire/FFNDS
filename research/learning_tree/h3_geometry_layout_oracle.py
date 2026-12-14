#!/usr/bin/env python3
"""Synthetic oracles for geometry-aware layouts of one joint attention.

This script uses no MiniMax-H3 weights, GPU kernels, training, or generated media.
The 4096-token fixture counts executed 64x64 tiles for a fixed geometric graph.
The 128-token float64 fixture independently checks attention arithmetic. Its
16-dimensional three-axis rotary embedding is illustrative, not H3's head.

Run: python h3_geometry_layout_oracle.py
Dependency: NumPy. The JSON result is written next to this script.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


SEED = 20261214
TOL = 2e-11


def layout_ranks(shape):
    """Map each canonical frame-major token ID to its address in each layout."""
    t_size, h_size, w_size = shape
    assert all(size % 4 == 0 for size in shape)
    t, h, w = np.indices(shape)
    return {
        "frame_major": ((t * h_size + h) * w_size + w).ravel(),
        "fiber_major": ((h * w_size + w) * t_size + t).ravel(),
        "cube_major_4x4x4": (
            64 * (((t // 4) * (h_size // 4) + h // 4) * (w_size // 4) + w // 4)
            + 16 * (t % 4) + 4 * (h % 4) + w % 4
        ).ravel(),
    }


def edge_lists(shape):
    """Same-frame full-space and same-spatial-site full-time directed edges."""
    t_size, h_size, w_size = shape
    ids = np.arange(math.prod(shape)).reshape(shape)
    frames = ids.reshape(t_size, h_size * w_size)
    fibers = ids.transpose(1, 2, 0).reshape(h_size * w_size, t_size)
    q_space = np.repeat(frames, h_size * w_size, axis=1).ravel()
    k_space = np.tile(frames, (1, h_size * w_size)).ravel()
    q_time = np.repeat(fibers, t_size, axis=1).ravel()
    k_time = np.tile(fibers, (1, t_size)).ravel()
    return q_space, k_space, q_time, k_time


def count_tiles(q_ids, k_ids, query_rank, key_rank, n, tile=64):
    key_blocks = (n + tile - 1) // tile
    tile_ids = (query_rank[q_ids] // tile) * key_blocks + key_rank[k_ids] // tile
    return int(np.unique(tile_ids).size)


def tile_coverage():
    shape = (64, 8, 8)
    n = math.prod(shape)
    ranks = layout_ranks(shape)
    qs, ks, qt, kt = edge_lists(shape)
    encoded_union = np.unique(np.concatenate([qs * n + ks, qt * n + kt]))
    qu, ku = encoded_union // n, encoded_union % n
    expected_edges = n * (shape[0] + shape[1] * shape[2] - 1)
    assert len(encoded_union) == expected_edges == 520192
    report = {
        "passed": True,
        "scope": "Exact tile counts for a synthetic fixed edge graph; not GPU timing.",
        "grid": list(shape), "tokens": n, "gpu_tile": [64, 64],
        "semantic_union_edges": len(encoded_union),
        "same_frame_edges": len(qs), "same_spatial_site_edges": len(qt),
        "layouts": {},
    }
    for name, rank in ranks.items():
        assert np.array_equal(np.sort(rank), np.arange(n))
        tiles = count_tiles(qu, ku, rank, rank, n)
        report["layouts"][name] = {
            "active_union_tiles": tiles,
            "executed_pairs": tiles * 64 * 64,
            "coverage_inflation": tiles * 64 * 64 / len(encoded_union),
            "same_frame_tiles": count_tiles(qs, ks, rank, rank, n),
            "same_spatial_site_tiles": count_tiles(qt, kt, rank, rank, n),
        }
    # The intersection is exactly the diagonal. Assign these edges to the
    # spatial branch; keep the temporal branch's diagonal masked out.
    nonself = qt != kt
    relation_tiles = count_tiles(qs, ks, ranks["frame_major"], ranks["frame_major"], n)
    relation_tiles += count_tiles(qt[nonself], kt[nonself], ranks["fiber_major"], ranks["fiber_major"], n)
    report["relation_specific_two_layouts"] = {
        "active_tiles": relation_tiles,
        "executed_pairs": relation_tiles * 64 * 64,
        "coverage_inflation": relation_tiles * 64 * 64 / len(encoded_union),
        "self_edges_masked_in_temporal_branch": n,
        "cube_to_two_layout_pair_count_ratio": (
            report["layouts"]["cube_major_4x4x4"]["executed_pairs"] / (relation_tiles * 64 * 64)
        ),
    }
    assert report["layouts"]["frame_major"]["active_union_tiles"] == 4096
    assert report["layouts"]["fiber_major"]["active_union_tiles"] == 4096
    assert report["layouts"]["cube_major_4x4x4"]["active_union_tiles"] == 1216
    assert relation_tiles == 128
    return report


def rope(content, positions):
    """Toy head: two rotary pairs per axis, followed by four pass-through dims."""
    result = content.copy()
    for axis in range(3):
        for frequency_index, frequency in enumerate((1.0, 0.13)):
            channel = axis * 4 + frequency_index * 2
            angle = positions[:, axis] * frequency
            c, s = np.cos(angle), np.sin(angle)
            x, y = content[:, channel], content[:, channel + 1]
            result[:, channel] = c * x - s * y
            result[:, channel + 1] = s * x + c * y
    return result


def attention(q, k, v, mask):
    """Dense masked reference, returning normalized output and absolute log Z."""
    logits = q @ k.T / math.sqrt(q.shape[1])
    masked_logits = np.where(mask, logits, -np.inf)
    row_max = np.max(masked_logits, axis=1)
    nonempty = np.isfinite(row_max)
    safe_max = np.where(nonempty, row_max, 0.0)
    weight = np.exp(masked_logits - safe_max[:, None])
    denominator = weight.sum(axis=1)
    numerator = weight @ v
    out = np.divide(numerator, denominator[:, None], out=np.zeros_like(numerator),
                    where=denominator[:, None] != 0)
    log_z = np.full(len(q), -np.inf)
    log_z[nonempty] = safe_max[nonempty] + np.log(denominator[nonempty])
    return out, log_z


def evaluate_layout(q, k, v, mask, query_rank, key_rank):
    """Q and K use independent layouts; K and V move together."""
    query_order = np.argsort(query_rank)
    key_order = np.argsort(key_rank)
    out, log_z = attention(q[query_order], k[key_order], v[key_order],
                           mask[np.ix_(query_order, key_order)])
    # Scatter into the canonical query token IDs before branches/heads merge.
    restored_out, restored_lse = np.empty_like(out), np.empty_like(log_z)
    restored_out[query_order], restored_lse[query_order] = out, log_z
    return restored_out, restored_lse


def merge_states(outputs, log_partitions):
    """One shared softmax across disjoint per-query key domains."""
    lse = np.stack(log_partitions, axis=1)
    m = np.max(lse, axis=1)
    weight = np.exp(lse - m[:, None])
    denom = weight.sum(axis=1)
    out = np.einsum("nr,nrv->nv", weight, np.stack(outputs, axis=1)) / denom[:, None]
    return out, m + np.log(denom)


def arithmetic_fixture(rng):
    shape = (8, 4, 4)
    n = math.prod(shape)
    t, h, w = np.indices(shape)
    # Nonuniform time is used to test that row order is not a positional clock.
    spans = np.resize(np.array([1.0, 4.0, 4.0, 4.0, 4.0]), shape[0]) * (5.0 / 3.0)
    time = np.concatenate([[0.0], np.cumsum(spans[:-1])]) + 7.0
    positions = np.stack([time[t], h * 8.0, w * 8.0], axis=-1).reshape(n, 3)
    q_raw, k_raw = rng.normal(size=(n, 16)), rng.normal(size=(n, 16))
    q_raw /= np.sqrt(np.mean(q_raw * q_raw, axis=1, keepdims=True))
    k_raw /= np.sqrt(np.mean(k_raw * k_raw, axis=1, keepdims=True))
    q, k = rope(q_raw, positions), rope(k_raw, positions)
    v = rng.normal(size=(n, 5))
    t, h, w = t.ravel(), h.ravel(), w.ravel()
    spatial = t[:, None] == t[None, :]
    temporal = (h[:, None] == h[None, :]) & (w[:, None] == w[None, :])
    temporal_disjoint = temporal & ~spatial
    return shape, q_raw, k_raw, positions, q, k, v, spatial, temporal, temporal_disjoint


def joint_merge_and_counterexamples(fixture):
    shape, _, _, _, q, k, v, spatial, temporal, temporal_disjoint = fixture
    ranks = layout_ranks(shape)
    union = spatial | temporal
    expected, expected_lse = attention(q, k, v, union)
    out_s, lse_s = evaluate_layout(q, k, v, spatial,
                                 ranks["frame_major"], ranks["frame_major"])
    out_t, lse_t = evaluate_layout(q, k, v, temporal_disjoint,
                                 ranks["fiber_major"], ranks["fiber_major"])
    actual, actual_lse = merge_states([out_s, out_t], [lse_s, lse_t])
    out_error = float(np.max(np.abs(actual - expected)))
    lse_error = float(np.max(np.abs(actual_lse - expected_lse)))
    assert out_error < TOL and lse_error < TOL
    assert not np.any(spatial & temporal_disjoint)
    assert np.array_equal(spatial | temporal_disjoint, union)

    # Duplicated diagonal edges receive twice their original exponential mass.
    out_t_overlap, lse_t_overlap = attention(q, k, v, temporal)
    doubled, _ = merge_states([out_s, out_t_overlap], [lse_s, lse_t_overlap])
    overlap_error = float(np.max(np.abs(doubled - expected)))
    independent_sum_error = float(np.max(np.abs(out_s + out_t - expected)))
    independent_mean_error = float(np.max(np.abs((out_s + out_t) * 0.5 - expected)))

    # Even fixed-probability sequential axial application multiplies two
    # normalized kernels instead of normalizing a union of their edges.
    sequential, _ = attention(q, k, out_t_overlap, spatial)
    sequential_error = float(np.max(np.abs(sequential - expected)))
    assert min(overlap_error, independent_sum_error, independent_mean_error,
               sequential_error) > 1e-4

    # Executing a covered dense tile does not authorize its extra edges.
    cube_rank = ranks["cube_major_4x4x4"]
    key_blocks = len(q) // 64
    qi, ki = np.where(union)
    touched = set(((cube_rank[qi] // 64) * key_blocks + cube_rank[ki] // 64).tolist())
    tile_ids = (cube_rank[:, None] // 64) * key_blocks + cube_rank[None, :] // 64
    cover = np.isin(tile_ids, list(touched))
    expanded_out, _ = attention(q, k, v, cover)
    expanded_support_error = float(np.max(np.abs(expanded_out - expected)))
    assert np.all(cover[union])
    assert expanded_support_error > 1e-4
    return {
        "passed": True, "arithmetic_grid": list(shape),
        "same_joint_softmax_output_max_error": out_error,
        "same_joint_softmax_log_partition_max_error": lse_error,
        "overlap_without_self_mask_output_error": overlap_error,
        "independent_softmax_sum_output_error": independent_sum_error,
        "independent_softmax_mean_output_error": independent_mean_error,
        "sequential_fixed_probability_axial_output_error": sequential_error,
        "dropping_inner_mask_and_using_entire_covered_tiles_output_error": expanded_support_error,
        "interpretation": "Separate layouts preserve the chosen union operator only after edge ownership, inverse query maps, and LSE-weighted merging.",
    }


def permutation_and_rope(fixture, rng):
    _, q_raw, k_raw, positions, q, k, v, spatial, temporal, _ = fixture
    n = len(q)
    mask = spatial | temporal
    expected, _ = attention(q, k, v, mask)
    query_order, key_order = rng.permutation(n), rng.permutation(n)
    q_good = rope(q_raw[query_order], positions[query_order])
    k_good = rope(k_raw[key_order], positions[key_order])
    rope_commutation_error = max(float(np.max(np.abs(q_good - q[query_order]))),
                                 float(np.max(np.abs(k_good - k[key_order]))))
    good, _ = attention(q_good, k_good, v[key_order], mask[np.ix_(query_order, key_order)])
    restored = np.empty_like(good)
    restored[query_order] = good
    correct_error = float(np.max(np.abs(restored - expected)))

    # Wrong: assign each new address the old address's coordinates.
    q_wrong, k_wrong = rope(q_raw[query_order], positions), rope(k_raw[key_order], positions)
    wrong, _ = attention(q_wrong, k_wrong, v[key_order], mask[np.ix_(query_order, key_order)])
    restored_wrong = np.empty_like(wrong)
    restored_wrong[query_order] = wrong
    wrong_rope_error = float(np.max(np.abs(restored_wrong - expected)))

    # Wrong: permute keys but not their associated values.
    value_wrong, _ = attention(q_good, k_good, v, mask[np.ix_(query_order, key_order)])
    restored_value_wrong = np.empty_like(value_wrong)
    restored_value_wrong[query_order] = value_wrong
    wrong_value_error = float(np.max(np.abs(restored_value_wrong - expected)))
    assert rope_commutation_error < TOL and correct_error < TOL
    assert wrong_rope_error > 1e-4 and wrong_value_error > 1e-4
    return {
        "passed": True, "independent_query_key_permutations": True,
        "rope_with_attached_original_coordinates_max_error": rope_commutation_error,
        "restored_attention_output_max_error": correct_error,
        "using_new_addresses_as_rope_coordinates_output_error": wrong_rope_error,
        "permuting_keys_without_values_output_error": wrong_value_error,
    }


def stereo_layout_semantics():
    rate, u = 40.0, 128
    original = np.arange(2 * u).reshape(2, u)
    left_right_64 = np.concatenate([original[0, :64], original[1, :64]])
    interleaved = original.T.ravel()
    interleaved_64 = interleaved[:64]
    interleaved_128 = interleaved[:128]
    time_lr = np.unique(left_right_64 % u)
    time_interleaved = np.unique(interleaved_64 % u)
    assert len(left_right_64) == 128 and len(time_lr) == 64
    assert len(interleaved_64) == 64 and len(time_interleaved) == 32
    assert np.array_equal(np.sort(left_right_64), np.sort(interleaved_128))
    block_paired = np.array([
        c * u + j for block in range(u // 64) for c in range(2)
        for j in range(block * 64, (block + 1) * 64)
    ])
    assert np.array_equal(block_paired[:128], left_right_64)
    # A channel length not divisible by 64 creates a false time boundary if
    # its two channels are blindly chunked as a single flat sequence.
    u_ragged = 100
    mixed_tile = np.arange(64, 128)
    channels, time = mixed_tile // u_ragged, mixed_tile % u_ragged
    assert set(channels.tolist()) == {0, 1}
    return {
        "passed": True, "audio_latent_rate_assumed_hz": rate,
        "left64_plus_right64": {
            "tokens": len(left_right_64), "time_positions_per_channel": len(time_lr),
            "time_cell_coverage_seconds": len(time_lr) / rate,
            "first_to_last_token_start_seconds": (len(time_lr) - 1) / rate,
            "hardware_64_token_tiles": 2,
        },
        "interleaved_first64": {
            "tokens": len(interleaved_64), "time_positions_per_channel": len(time_interleaved),
            "time_cell_coverage_seconds": len(time_interleaved) / rate,
            "first_to_last_token_start_seconds": (len(time_interleaved) - 1) / rate,
            "hardware_64_token_tiles": 1,
        },
        "interleaved_first128_preserves_left64_right64_token_set": True,
        "corresponding_stereo_pair_address_gap_channel_major": u,
        "corresponding_stereo_pair_address_gap_interleaved": 1,
        "ragged_channel_flat_tile": {
            "channel_length": u_ragged,
            "left_time_indices": time[channels == 0].tolist(),
            "right_time_indices": time[channels == 1].tolist(),
        },
        "interpretation": "A permutation preserves token identity; re-cutting the permuted sequence into 64-token groups can change the represented physical time interval.",
    }


def main():
    rng = np.random.default_rng(SEED)
    fixture = arithmetic_fixture(rng)
    result = {
        "scope": "Synthetic geometry counts and float64 algebra only; no H3 weights, GPU timing, training, or generated media.",
        "seed": SEED, "dtype": "float64", "tolerance": TOL,
        "tile_coverage_fixed_semantic_graph": tile_coverage(),
        "relation_layout_joint_softmax_and_counterexamples": joint_merge_and_counterexamples(fixture),
        "permutation_and_rope_identity": permutation_and_rope(fixture, rng),
        "stereo_grouping_semantics": stereo_layout_semantics(),
        "all_passed": True,
    }
    destination = Path(__file__).with_name("h3_geometry_layout_oracle_results.json")
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
