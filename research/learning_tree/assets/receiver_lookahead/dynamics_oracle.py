#!/usr/bin/env python3
"""Independent two-block Float64 witness for H3's conditional receiver frontier.

The operator order follows the pinned H3 source: row RMSNorm/Ada modulation,
shared QKV projections, head RMSNorm, partial three-axis RoPE, joint softmax,
gated WO residual, then row RMSNorm/Ada/SwiGLU/gated residual. Dimensions,
weights, inputs, role counts, and coordinates are synthetic. No checkpoint,
GPU kernel, media quality, or performance result is claimed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 20261216
D, H, DH, F = 12, 2, 8, 32
M, NV = 7, 12
N = M + NV
EPS = 1e-5
rng = np.random.default_rng(SEED)
ids = np.arange(N)
s_ids = ids[:M]
v_ids = ids[M:]
tags = np.array([1, 1, 0, 2, 2, 2, 2] + [0] * NV)
times = np.array([0, 0, 2, 1, 1, 1, 1] + [0] * NV)
ada_ids = 3 * times + tags
positions = np.array(
    [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [-0.5, 0.0, 0.0],
     [0.2, 0.0, 0.0], [0.7, 0.0, 0.0],
     [0.2, 0.0, 1.0], [0.7, 0.0, 1.0]]
    + [[float(t), float(y), float(x)] for t in range(2) for y in range(2) for x in range(3)]
)


def make_params():
    def mat(a, b, gain=1.0):
        return rng.normal(size=(a, b)) * gain / np.sqrt(a)
    ada = rng.normal(scale=0.12, size=(9, 6, D))
    ada[:, 2] += 0.65
    ada[:, 5] += 0.50
    return {
        "n1": rng.uniform(0.8, 1.2, D),
        "n2": rng.uniform(0.8, 1.2, D),
        "nq": rng.uniform(0.8, 1.2, DH),
        "nk": rng.uniform(0.8, 1.2, DH),
        "q": mat(D, H * DH), "k": mat(D, H * DH),
        "v": mat(D, H * DH), "o": mat(H * DH, D),
        "up": mat(D, F), "gate": mat(D, F), "down": mat(F, D),
        "ada": ada,
    }


def rms(x, gamma):
    return gamma * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, row_ids):
    # One frequency on each original t/h/w axis; six rotary and two pass-through
    # coordinates per head, in H3's rotate_half physical layout.
    angle = np.concatenate([positions[row_ids], positions[row_ids]], axis=-1)
    c, s = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]
    a = x[..., :6]
    rotated = np.concatenate([-a[..., 3:], a[..., :3]], axis=-1)
    return np.concatenate([a * c + rotated * s, x[..., 6:]], axis=-1)


def qkv_rows(x, par, row_ids):
    mod = par["ada"][ada_ids[row_ids]]
    u = rms(x, par["n1"]) * (1.0 + mod[:, 1]) + mod[:, 0]
    q = (u @ par["q"]).reshape(-1, H, DH)
    k = (u @ par["k"]).reshape(-1, H, DH)
    v = (u @ par["v"]).reshape(-1, H, DH)
    return rope(rms(q, par["nq"]), row_ids), rope(rms(k, par["nk"]), row_ids), v


def attend(q, k, v, mask=None):
    logits = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(DH)
    if mask is not None:
        logits = np.where(mask[None], logits, -np.inf)
    maximum = np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(logits - maximum)
    denominator = np.sum(weights, axis=-1, keepdims=True)
    prob = weights / denominator
    output = np.einsum("hij,jhd->ihd", prob, v)
    return output, prob, np.squeeze(maximum + np.log(denominator), -1)


def row_finish(x, attn, par, row_ids):
    mod = par["ada"][ada_ids[row_ids]]
    y = x + mod[:, 2] * (attn.reshape(-1, H * DH) @ par["o"])
    z = rms(y, par["n2"]) * (1.0 + mod[:, 4]) + mod[:, 3]
    ff = (silu(z @ par["gate"]) * (z @ par["up"])) @ par["down"]
    return y + mod[:, 5] * ff


def block(x, par, mask=None):
    q, k, v = qkv_rows(x, par, ids)
    o, p, lse = attend(q, k, v, mask)
    return row_finish(x, o, par, ids), {"q": q, "k": k, "v": v, "o": o, "p": p, "lse": lse}


def repair_rows_by_missing_edges(x0, par, sparse_cache, mask, rows):
    # Evaluate only the missing source columns of the requested current query
    # rows. Combine with saved sparse o/lse, then run the original row WO/FFN.
    q, k, v = (sparse_cache[key] for key in ("q", "k", "v"))
    result = np.empty((len(rows), H, DH))
    products = 0
    for out_index, row in enumerate(rows):
        missing = np.flatnonzero(~mask[row])
        for head in range(H):
            ell = k[missing, head] @ q[row, head] / np.sqrt(DH)
            products += len(missing)
            scale = max(float(sparse_cache["lse"][head, row]), float(ell.max()))
            old_mass = np.exp(sparse_cache["lse"][head, row] - scale)
            new_mass = np.exp(ell - scale)
            result[out_index, head] = (
                old_mass * sparse_cache["o"][row, head]
                + new_mass @ v[missing, head]
            ) / (old_mass + new_mass.sum())
    return row_finish(x0[rows], result, par, rows), products


def finite_replacement(base_o, base_prob, receiver_q, old_k, old_v, new_k, new_v, rows):
    # All returned quantities use the base denominator as their common scale.
    delta_k = new_k - old_k[rows]
    ratio = np.exp(np.einsum("ahd,jhd->haj", receiver_q, delta_k) / np.sqrt(DH))
    p = base_prob[:, :, rows]
    old_values = np.transpose(old_v[rows], (1, 0, 2))[:, None]
    new_values = np.transpose(new_v, (1, 0, 2))[:, None]
    dz_columns = p * (ratio - 1.0)
    du_columns = p[..., None] * (ratio[..., None] * new_values - old_values)
    zratio = 1.0 + dz_columns.sum(axis=-1)
    numerator = np.transpose(base_o, (1, 0, 2)) + du_columns.sum(axis=-2)
    output = np.transpose(numerator / zratio[..., None], (1, 0, 2))
    centered = p[..., None] * (
        (ratio - 1.0)[..., None]
        * (old_values - np.transpose(base_o, (1, 0, 2))[:, :, None])
        + ratio[..., None] * (new_values - old_values)
    )
    delta_output = np.transpose(centered.sum(axis=-2) / zratio[..., None], (1, 0, 2))
    return output, dz_columns, du_columns, zratio, delta_output


def maxerr(a, b):
    return float(np.max(np.abs(a - b)))


par0, par1 = make_params(), make_params()
x0 = rng.normal(size=(N, D))
x0[3:7] += np.linspace(-0.2, 0.3, D)
mask = np.ones((N, N), dtype=bool)
for i in range(NV):
    mask[M + i, M:] = np.arange(NV) % 4 == i % 4

dense1, dense_cache = block(x0, par0)
sparse1, sparse_cache = block(x0, par0, mask)
q1_d, k1_d, v1_d = qkv_rows(dense1, par1, ids)
q1_s, k1_s, v1_s = qkv_rows(sparse1, par1, ids)
base_o, base_p, base_lse = attend(q1_s[s_ids], k1_s, v1_s)
target_o, target_p, target_lse = attend(q1_d[s_ids], k1_d, v1_d)

patch_rows = v_ids[[0, 4, 9]]
patch_states, missing_products = repair_rows_by_missing_edges(x0, par0, sparse_cache, mask, patch_rows)
patch_x = sparse1.copy()
patch_x[patch_rows] = patch_states
_, patch_k, patch_v = qkv_rows(patch_states, par1, patch_rows)
incremental_o, dz, du, zratio, delta_o = finite_replacement(
    base_o, base_p, q1_s[s_ids], k1_s, v1_s, patch_k, patch_v, patch_rows
)
q1_patch, k1_patch, v1_patch = qkv_rows(patch_x, par1, ids)
direct_patch_o, _, _ = attend(q1_patch[s_ids], k1_patch, v1_patch)
incremental_s2 = row_finish(patch_x[s_ids], incremental_o, par1, s_ids)
direct_s2 = row_finish(patch_x[s_ids], direct_patch_o, par1, s_ids)

all_o, all_dz, all_du, all_zratio, _ = finite_replacement(
    base_o, base_p, q1_s[s_ids], k1_s, v1_s, k1_d[v_ids], v1_d[v_ids], v_ids
)
target_zratio = np.exp(target_lse - base_lse)

# Exposure-only proposal, balanced across context, reference, L, R and heads.
groups = [np.array([0, 1]), np.array([2]), np.array([3, 4]), np.array([5, 6])]
proposal = np.zeros(NV)
for group in groups:
    for head in range(H):
        exposure = base_p[head, group][:, v_ids].mean(axis=0)
        proposal += exposure / exposure.sum() / (len(groups) * H)
floor = 0.20
proposal = (1.0 - floor) * proposal + floor / NV
assert np.all(proposal > 0) and abs(proposal.sum() - 1.0) < 1e-12

# Enumerated one-draw expectation is an exact finite sum; no Monte Carlo
# convergence claim is needed for unbiasedness of the components.
obs_head, obs_receiver, obs_channel = 0, 3, 0
dzj = all_dz[obs_head, obs_receiver]
duj = all_du[obs_head, obs_receiver, :, obs_channel]
base_scalar = base_o[obs_receiver, obs_head, obs_channel]
den_one = 1.0 + dzj / proposal
num_one = base_scalar + duj / proposal
true_den = target_zratio[obs_head, obs_receiver]
true_num = target_o[obs_receiver, obs_head, obs_channel] * true_den
true_scalar = target_o[obs_receiver, obs_head, obs_channel]

replicates, draws = 50000, 6
samples = rng.choice(NV, size=(replicates, draws), replace=True, p=proposal)
den_mc = 1.0 + (dzj[samples] / proposal[samples]).mean(axis=1)
num_mc = base_scalar + (duj[samples] / proposal[samples]).mean(axis=1)
valid = den_mc > 0
ratio_mc = num_mc[valid] / den_mc[valid]

# Positive raw estimator has positive weights, but is still a ratio estimator.
zp_base = base_p[obs_head, obs_receiver, v_ids]
rp = np.exp(np.einsum("d,jd->j", q1_s[obs_receiver, obs_head],
    k1_d[v_ids, obs_head] - k1_s[v_ids, obs_head]) / np.sqrt(DH))
zs = base_p[obs_head, obs_receiver, s_ids].sum()
us = base_p[obs_head, obs_receiver, s_ids] @ v1_s[s_ids, obs_head, obs_channel]
z_true_atoms = zp_base * rp
u_true_atoms = z_true_atoms * v1_d[v_ids, obs_head, obs_channel]
raw_den_one = zs + z_true_atoms / proposal
raw_num_one = us + u_true_atoms / proposal

# Content-source response: a change in input audio changes next-layer S queries.
# The receiver is fixed for the video-row repair comparison, not across a change
# of the original request's source content.
direction = np.zeros_like(x0)
direction[3] = rng.normal(size=D)
direction /= np.linalg.norm(direction)
step = 1e-5
pm = []
for sign in (1.0, -1.0):
    state, _ = block(x0 + sign * step * direction, par0)
    q, k, v = qkv_rows(state, par1, ids)
    output, _, _ = attend(q[s_ids], k, v)
    q_part, _, _ = attend(q[s_ids], k1_d, v1_d)
    kv_part, _, _ = attend(q1_d[s_ids], k, v)
    provisional, _ = block(x0 + sign * step * direction, par0, mask)
    pq, pk, pv = qkv_rows(provisional, par1, ids)
    po, pp, _ = attend(pq[s_ids], pk, pv)
    reconstructed, *_ = finite_replacement(po, pp, pq[s_ids], pk, pv, k[v_ids], v[v_ids], v_ids)
    pm.append((output, q_part, kv_part, reconstructed, q[s_ids]))
full_fd = (pm[0][0] - pm[1][0]) / (2 * step)
q_fd = (pm[0][1] - pm[1][1]) / (2 * step)
kv_fd = (pm[0][2] - pm[1][2]) / (2 * step)
reconstructed_fd = (pm[0][3] - pm[1][3]) / (2 * step)

# Explicit positive source sums with a negative control-variate denominator.
z_s = 1.0
z_base = np.array([8.0, 1.0])
z_true = np.array([0.1, 1.0])
v_true = np.array([1.0, 0.0])
pi = np.array([0.5, 0.5])
z0 = z_s + z_base.sum()
u0 = z_base @ v_true
cv_z = z0 + (z_true - z_base) / pi
cv_u = u0 + (z_true * v_true - z_base * v_true) / pi
positive_z = z_s + z_true / pi
positive_u = z_true * v_true / pi

# Fixed, unselected teaching records. These are not an optimized sequence or a
# monotone recovery curve: every set is evaluated independently from the same
# provisional state, with the same original input and original query/key IDs.
target_s2 = row_finish(dense1[s_ids], target_o, par1, s_ids)
base_s2 = row_finish(sparse1[s_ids], base_o, par1, s_ids)
group_ids = {"context": [0, 1], "reference": [2], "audio_L": [3, 4], "audio_R": [5, 6]}
fixed_sets = [
    ("none", []),
    ("single_first", [7]),
    ("single_fifth", [11]),
    ("pair_first_fifth", [7, 11]),
    ("three_spread_rows", [7, 11, 16]),
    ("six_alternating", [7, 9, 11, 13, 15, 17]),
    ("six_first", [7, 8, 9, 10, 11, 12]),
    ("all", v_ids.tolist()),
]


def record_patch(name, original_rows):
    rows = np.asarray(original_rows, dtype=int)
    states, products = repair_rows_by_missing_edges(x0, par0, sparse_cache, mask, rows)
    patched = sparse1.copy()
    patched[rows] = states
    _, nk, nv = qkv_rows(states, par1, rows)
    repaired_o, _, _, _, _ = finite_replacement(base_o, base_p, q1_s[s_ids], k1_s, v1_s, nk, nv, rows)
    pq, pk, pv = qkv_rows(patched, par1, ids)
    direct_o, _, _ = attend(pq[s_ids], pk, pv)
    repaired_s2 = row_finish(patched[s_ids], repaired_o, par1, s_ids)
    direct_state = row_finish(patched[s_ids], direct_o, par1, s_ids)
    return {
        "id": name,
        "original_video_row_ids": rows.tolist(),
        "completed_fraction": len(rows) / NV,
        "completed_rows": len(rows),
        "missing_qk_pairs_over_all_heads": products,
        "current_video_state_dense_error_norm": float(np.linalg.norm(patched[v_ids] - dense1[v_ids])),
        "next_protected_attention_dense_error_norm": float(np.linalg.norm(repaired_o - target_o)),
        "next_protected_block_dense_error_norm": float(np.linalg.norm(repaired_s2 - target_s2)),
        "next_protected_attention_change_norm": float(np.linalg.norm(repaired_o - base_o)),
        "next_protected_block_change_norm": float(np.linalg.norm(repaired_s2 - base_s2)),
        "ledger_attention_recompute_max_abs_error": maxerr(repaired_o, direct_o),
        "ledger_block_recompute_max_abs_error": maxerr(repaired_s2, direct_state),
        "groups": {
            label: {
                "original_protected_row_ids": rows_s,
                "attention_dense_error_norm": float(np.linalg.norm(repaired_o[rows_s] - target_o[rows_s])),
                "block_dense_error_norm": float(np.linalg.norm(repaired_s2[rows_s] - target_s2[rows_s])),
                "attention_change_norm": float(np.linalg.norm(repaired_o[rows_s] - base_o[rows_s])),
                "block_change_norm": float(np.linalg.norm(repaired_s2[rows_s] - base_s2[rows_s])),
            }
            for label, rows_s in group_ids.items()
        },
    }


records = [record_patch(name, rows) for name, rows in fixed_sets]
per_row_records = []
for row in v_ids:
    rec = record_patch(f"video_row_{row}", [int(row)])
    per_row_records.append({
        "original_video_row_id": int(row),
        "original_position": positions[row].tolist(),
        "local_state_error_norm": float(np.linalg.norm(sparse1[row] - dense1[row])),
        "receiver_attention_effect_norm": rec["next_protected_attention_change_norm"],
        "receiver_block_effect_norm": rec["next_protected_block_change_norm"],
        "receiver_block_dense_error_after_repair": rec["next_protected_block_dense_error_norm"],
        "receiver_block_dense_error_change": rec["next_protected_block_dense_error_norm"] - records[0]["next_protected_block_dense_error_norm"],
        "groups": rec["groups"],
    })
local_order = sorted(per_row_records, key=lambda row: row["local_state_error_norm"], reverse=True)
receiver_order = sorted(per_row_records, key=lambda row: row["receiver_block_effect_norm"], reverse=True)

# The dense receiver is also the minimizer of a positive weighted quadratic.
# This supplies an unbiased training gradient without using a ratio label.
trial_o = true_scalar + 0.25
target_gradient = true_den * trial_o - true_num
positive_sample_gradient = raw_den_one * trial_o - raw_num_one
cv_sample_gradient = den_one * trial_o - num_one
s_values = v1_s[s_ids, obs_head, obs_channel]
source_loss = 0.5 * np.sum(base_p[obs_head, obs_receiver, s_ids] * (trial_o - s_values) ** 2)
positive_sample_loss = source_loss + 0.5 * z_true_atoms * (trial_o - v1_d[v_ids, obs_head, obs_channel]) ** 2 / proposal
target_loss = source_loss + 0.5 * np.sum(z_true_atoms * (trial_o - v1_d[v_ids, obs_head, obs_channel]) ** 2)

checks = {
    "receiver_frontier": {
        "protected_state_max_abs_error": maxerr(sparse1[s_ids], dense1[s_ids]),
        "protected_next_query_max_abs_error": maxerr(q1_s[s_ids], q1_d[s_ids]),
        "video_state_error_norm": float(np.linalg.norm(sparse1[v_ids] - dense1[v_ids])),
        "protected_next_output_error_norm_before_repair": float(np.linalg.norm(base_o - target_o)),
    },
    "missing_edge_row_completion": {
        "original_video_row_ids": patch_rows.tolist(),
        "repaired_state_max_abs_error": maxerr(patch_states, dense1[patch_rows]),
        "missing_qk_pairs_over_all_heads": missing_products,
        "scope": "Only requested query rows; original K/V, RoPE positions, row modulation, WO and FFN retained.",
    },
    "finite_next_receiver_update": {
        "attention_output_max_abs_error": maxerr(incremental_o, direct_patch_o),
        "centered_formula_max_abs_error": maxerr(base_o + delta_o, direct_patch_o),
        "whole_protected_block_state_max_abs_error": maxerr(incremental_s2, direct_s2),
        "receiver_query_invariance_max_abs_error": maxerr(q1_s[s_ids], q1_patch[s_ids]),
        "minimum_positive_denominator_ratio": float(zratio.min()),
    },
    "all_row_additive_dense_target": {
        "attention_output_max_abs_error": maxerr(all_o, target_o),
        "partition_ratio_max_abs_error": maxerr(all_zratio, target_zratio),
        "scope": "Dense current VV at fixed current block input; no dense-prefix or final-model claim.",
    },
    "source_direction_response": {
        "step": step,
        "full_response_norm": float(np.linalg.norm(full_fd)),
        "next_receiver_query_branch_norm": float(np.linalg.norm(q_fd)),
        "source_kv_branch_norm": float(np.linalg.norm(kv_fd)),
        "full_minus_fixed_query_response_norm": float(np.linalg.norm(full_fd - kv_fd)),
        "q_plus_kv_branch_fd_error": maxerr(full_fd, q_fd + kv_fd),
        "recomputed_receiver_reconstruction_fd_error": maxerr(full_fd, reconstructed_fd),
    },
    "row_sampling_components": {
        "proposal": proposal.tolist(), "uniform_mixture_weight": floor,
        "minimum_probability": float(proposal.min()),
        "group_balance": ["context", "reference", "audio_L", "audio_R"],
        "one_draw_exact_expectation_Z_error": float(abs(proposal @ den_one - true_den)),
        "one_draw_exact_expectation_U_error": float(abs(proposal @ num_one - true_num)),
        "one_draw_ratio_bias": float(proposal @ (num_one / den_one) - true_scalar),
        "one_draw_minimum_denominator_ratio": float(den_one.min()),
        "raw_positive_minimum_denominator_ratio": float(raw_den_one.min()),
        "raw_positive_exact_expectation_Z_error": float(abs(proposal @ raw_den_one - true_den)),
        "raw_positive_exact_expectation_U_error": float(abs(proposal @ raw_num_one - true_num)),
        "raw_positive_one_draw_ratio_bias": float(proposal @ (raw_num_one / raw_den_one) - true_scalar),
        "replicates": replicates, "draws_per_replicate": draws,
        "monte_carlo_Z_component_mean_error": float(den_mc.mean() - true_den),
        "monte_carlo_U_component_mean_error": float(num_mc.mean() - true_num),
        "monte_carlo_nonpositive_denominator_count": int((~valid).sum()),
        "monte_carlo_ratio_mean_error_given_positive_denominator": float(ratio_mc.mean() - true_scalar),
        "monte_carlo_ratio_rmse_given_positive_denominator": float(np.sqrt(np.mean((ratio_mc - true_scalar) ** 2))),
    },
    "negative_denominator_counterexample": {
        "source_Z": z_s, "provisional_video_Z_atoms": z_base.tolist(),
        "dense_video_Z_atoms": z_true.tolist(), "proposal": pi.tolist(),
        "true_Z": float(z_s + z_true.sum()),
        "cv_Z_possible_outcomes": cv_z.tolist(),
        "cv_U_possible_outcomes": cv_u.tolist(),
        "cv_Z_exact_expectation": float(pi @ cv_z),
        "cv_U_exact_expectation": float(pi @ cv_u),
        "cv_ratio_expectation": float(pi @ (cv_u / cv_z)),
        "true_output": float((z_true @ v_true) / (z_s + z_true.sum())),
        "positive_Z_possible_outcomes": positive_z.tolist(),
        "positive_ratio_expectation": float(pi @ (positive_u / positive_z)),
    },
    "positive_receiver_energy": {
        "trial_output": float(trial_o),
        "dense_receiver_output": float(true_scalar),
        "target_gradient": float(target_gradient),
        "positive_sample_minimum_loss": float(positive_sample_loss.min()),
        "positive_sample_minimum_curvature": float(raw_den_one.min()),
        "positive_loss_exact_expectation_error": float(abs(proposal @ positive_sample_loss - target_loss)),
        "positive_gradient_exact_expectation_error": float(abs(proposal @ positive_sample_gradient - target_gradient)),
        "control_variate_gradient_exact_expectation_error": float(abs(proposal @ cv_sample_gradient - target_gradient)),
        "gradient_at_dense_output": float(true_den * true_scalar - true_num),
        "scope": "Fixed local input and detached target/proposal; headwise receiver output is the optimization variable. No unbiased full-model or normalized-ratio loss claim.",
    },
    "exposure_only_routing_counterexample": {
        "source_Z": 1.0,
        "provisional_video_Z_atoms": [0.001, 1.0],
        "dense_video_Z_atoms": [100.0, 1.0],
        "first_source_provisional_probability": 0.001 / 2.001,
        "first_source_dense_probability": 100.0 / 102.0,
        "scope": "Allowed bounded logit values in a 128-dimensional RMS-normalized head; no actual H3 activation claim.",
    },
    "cancellation_and_nonmonotone_repair": {
        "fixed_video_probabilities": [0.5, 0.5],
        "dense_values": [1.0, -1.0], "provisional_values": [0.0, 0.0],
        "dense_output": 0.0, "provisional_output": 0.0,
        "after_repairing_only_first_row": 0.5,
        "changed_reader_probabilities": [0.9, 0.1],
        "later_readout_of_the_previously_cancelling_difference": 0.8,
        "scope": "Current finite readout change is not automatically a dense-error decrease or permanent unobservability.",
    },
}

assert checks["receiver_frontier"]["protected_state_max_abs_error"] < 1e-12
assert checks["receiver_frontier"]["protected_next_query_max_abs_error"] < 1e-12
assert checks["receiver_frontier"]["video_state_error_norm"] > 1e-3
assert checks["missing_edge_row_completion"]["repaired_state_max_abs_error"] < 1e-12
assert checks["finite_next_receiver_update"]["attention_output_max_abs_error"] < 1e-12
assert checks["finite_next_receiver_update"]["whole_protected_block_state_max_abs_error"] < 1e-12
assert checks["all_row_additive_dense_target"]["attention_output_max_abs_error"] < 1e-12
assert checks["all_row_additive_dense_target"]["partition_ratio_max_abs_error"] < 1e-12
assert checks["source_direction_response"]["q_plus_kv_branch_fd_error"] < 1e-7
assert checks["source_direction_response"]["recomputed_receiver_reconstruction_fd_error"] < 1e-7
assert checks["source_direction_response"]["next_receiver_query_branch_norm"] > 1e-5
assert checks["row_sampling_components"]["one_draw_exact_expectation_Z_error"] < 1e-12
assert checks["row_sampling_components"]["one_draw_exact_expectation_U_error"] < 1e-12
assert checks["negative_denominator_counterexample"]["cv_Z_possible_outcomes"][0] < 0
assert min(checks["negative_denominator_counterexample"]["positive_Z_possible_outcomes"]) > 0
assert checks["positive_receiver_energy"]["positive_loss_exact_expectation_error"] < 1e-12
assert checks["positive_receiver_energy"]["positive_gradient_exact_expectation_error"] < 1e-12
assert records[-1]["current_video_state_dense_error_norm"] < 1e-12
assert records[-1]["next_protected_block_dense_error_norm"] < 1e-12
assert max(row["ledger_block_recompute_max_abs_error"] for row in records) < 1e-12

result = {
    "schema_version": 1, "seed": SEED, "dtype": "float64", "numpy_version": np.__version__,
    "scope": "Independent synthetic H3-like two-block algebra; no H3/Wan checkpoint, GPU timing, decoder or media quality.",
    "source_model": "diffusers 7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9 transformer_minimax_h3.py",
    "shape": {"protected_tokens": M, "video_tokens": NV, "residual_dim": D, "heads": H,
        "head_dim": DH, "rotary_dim": 6, "pass_through_dim": 2, "ffn_dim": F},
    "all_passed": True,
    "checks": checks,
    "records_contract": {
        "read_only_precomputed": True,
        "sets_chosen_before_evaluation": True,
        "monotone_curve_claimed": False,
        "shared_base": "Same provisional first-block output and fixed dense current-block target for every set.",
        "dense_target_scope": "At the same current input, replace all current VV by dense; then evaluate the next protected rows. This is not the full original dense-prefix trajectory.",
        "record_ids": [name for name, _ in fixed_sets],
        "effect_vs_benefit": "receiver effect is a finite change from the provisional state; dense_error_change needs the oracle dense target and is not generally online-known.",
    },
    "records": records,
    "per_row_records": per_row_records,
    "rankings": {
        "local_state_error_descending_original_row_ids": [row["original_video_row_id"] for row in local_order],
        "receiver_block_effect_descending_original_row_ids": [row["original_video_row_id"] for row in receiver_order],
    },
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
path = Path(__file__).with_name("dynamics-oracle-results.json")
path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
