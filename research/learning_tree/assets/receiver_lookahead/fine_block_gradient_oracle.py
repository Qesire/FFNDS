#!/usr/bin/env python3
"""Finite-difference witness for receiver supervision of current VV gates.

This synthetic Float64 calculation reuses the frozen dynamics oracle's exact
operator definitions and deterministic initialization. It does not load a
checkpoint, run Monte Carlo, or claim a discrete-support routing gradient.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "dynamics_oracle.py"
ORIGINAL_JSON = HERE / "dynamics-oracle-results.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


frozen_before = {p.name: digest(p) for p in (ORIGINAL, ORIGINAL_JSON)}
source = ORIGINAL.read_text()
marker = "# Enumerated one-draw expectation"
assert source.count(marker) == 1
# Executing the complete original would repeat its MC and rewrite its JSON.
# Load its unchanged, deterministic prefix with runpy instead; no definitions
# or initialization statements within this prefix are modified.
prefix = source.split(marker)[0]
with tempfile.NamedTemporaryFile("w", suffix=".py", dir=HERE, delete=False) as temp:
    temp.write(prefix)
    loader = Path(temp.name)
try:
    env = runpy.run_path(str(loader))
finally:
    loader.unlink()

N, M, NV, H, DH = (env[k] for k in ("N", "M", "NV", "H", "DH"))
ids, s_ids, v_ids = (env[k] for k in ("ids", "s_ids", "v_ids"))
x0, par0, par1, mask = (env[k] for k in ("x0", "par0", "par1", "mask"))
qkv_rows, attend, row_finish = (env[k] for k in ("qkv_rows", "attend", "row_finish"))
query_rows = v_ids[:4].copy()
key_blocks = (v_ids[:4].copy(), v_ids[4:8].copy())
theta = np.array([0.17, -0.11], dtype=np.float64)
fd_step = 1e-5


def student_forward(gates):
    """Both layers remain student states; teacher probes never patch them."""
    q, k, v = qkv_rows(x0, par0, ids)
    logits = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(DH)
    for gate, block_rows in zip(gates, key_blocks):
        tile = np.zeros((N, N), dtype=bool)
        tile[np.ix_(query_rows, block_rows)] = True
        logits += gate * tile[None]
    logits = np.where(mask[None], logits, -np.inf)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probability = np.exp(shifted)
    probability /= probability.sum(axis=-1, keepdims=True)
    current_o = np.einsum("hij,jhd->ihd", probability, v)
    current_state = row_finish(x0, current_o, par0, ids)
    next_q, next_k, next_v = qkv_rows(current_state, par1, ids)
    next_o, _, _ = attend(next_q[s_ids], next_k, next_v)
    return next_o, current_state, next_q[s_ids]


# Produce the student's forward independently before querying teacher atoms.
initial_o, initial_state, initial_q = student_forward(theta)
student_state_hash_before_probes = hashlib.sha256(initial_state.tobytes()).hexdigest()

# The protected current states are exact, so their actual next Q is known.
protected_state = env["sparse1"][s_ids].copy()
receiver_q, sk, sv = qkv_rows(protected_state, par1, s_ids)
target_k = np.empty((N, H, DH))
target_v = np.empty_like(target_k)
target_k[s_ids], target_v[s_ids] = sk, sv
probe_state_max_error = 0.0
for row in v_ids:
    repaired, _ = env["repair_rows_by_missing_edges"](
        x0, par0, env["sparse_cache"], mask, np.array([row])
    )
    _, kj, vj = qkv_rows(repaired, par1, np.array([row]))
    target_k[row], target_v[row] = kj[0], vj[0]
    probe_state_max_error = max(
        probe_state_max_error, float(np.max(np.abs(repaired[0] - env["dense1"][row])))
    )

# All teacher quantities, proposal and scale are frozen with respect to gates.
proposal = env["proposal"].copy()
fixed_log_scale = env["base_lse"].copy()
target_logits = np.einsum("ihd,jhd->hij", receiver_q, target_k) / np.sqrt(DH)
target_weight = np.exp(target_logits - fixed_log_scale[..., None])
for array in (receiver_q, target_k, target_v, proposal, fixed_log_scale, target_weight):
    array.setflags(write=False)
target_z = target_weight.sum(axis=-1)
target_u = np.einsum("hij,jhd->hid", target_weight, target_v)
target_o = np.transpose(target_u / target_z[..., None], (1, 0, 2))


def losses(output):
    """Exact energy and all twelve single-video-row sample losses."""
    oh = np.transpose(output, (1, 0, 2))
    vh = np.transpose(target_v, (1, 0, 2))
    squared = np.sum((oh[:, :, None, :] - vh[:, None, :, :]) ** 2, axis=-1)
    atom_loss = 0.5 * np.sum(target_weight * squared, axis=(0, 1))
    protected_loss = atom_loss[s_ids].sum()
    sampled = protected_loss + atom_loss[v_ids] / proposal
    return float(atom_loss.sum()), sampled


base_o, base_state, base_q = student_forward(theta)
full_loss, sample_losses = losses(base_o)
expected_sample_loss = float(proposal @ sample_losses)
student_state_hash_after_probes = hashlib.sha256(base_state.tobytes()).hexdigest()
output_gradient = target_z[..., None] * np.transpose(base_o, (1, 0, 2)) - target_u
gate_records = []
all_receiver_q_error = float(np.max(np.abs(base_q - receiver_q)))
for gate_index in range(len(theta)):
    perturbation = np.zeros_like(theta)
    perturbation[gate_index] = fd_step
    plus_o, _, plus_q = student_forward(theta + perturbation)
    minus_o, _, minus_q = student_forward(theta - perturbation)
    plus_loss, plus_samples = losses(plus_o)
    minus_loss, minus_samples = losses(minus_o)
    fd_full = (plus_loss - minus_loss) / (2 * fd_step)
    fd_samples = (plus_samples - minus_samples) / (2 * fd_step)
    fd_expected = float(proposal @ fd_samples)
    output_direction = (plus_o - minus_o) / (2 * fd_step)
    fd_chain = float(np.sum(output_gradient * np.transpose(output_direction, (1, 0, 2))))
    half_o_plus, _, _ = student_forward(theta + perturbation / 2)
    half_o_minus, _, _ = student_forward(theta - perturbation / 2)
    fd_half = (losses(half_o_plus)[0] - losses(half_o_minus)[0]) / fd_step
    all_receiver_q_error = max(
        all_receiver_q_error, float(np.max(np.abs(plus_q - receiver_q))),
        float(np.max(np.abs(minus_q - receiver_q)))
    )
    retained_pairs = [
        [int(i), int(j)] for i in query_rows for j in key_blocks[gate_index] if mask[i, j]
    ]
    gate_records.append({
        "gate_index": gate_index,
        "log_gate": float(theta[gate_index]),
        "original_video_query_row_ids": query_rows.tolist(),
        "original_video_key_block_row_ids": key_blocks[gate_index].tolist(),
        "retained_original_query_key_pairs_per_head": retained_pairs,
        "fd_step": fd_step,
        "full_energy_central_fd_gradient": fd_full,
        "enumerated_expected_sample_central_fd_gradient": fd_expected,
        "gradient_expectation_abs_error": abs(fd_full - fd_expected),
        "central_fd_output_direction_norm": float(np.linalg.norm(output_direction)),
        "energy_output_gradient_dot_central_fd_output_direction": fd_chain,
        "chain_rule_central_fd_comparison_abs_error": abs(fd_full - fd_chain),
        "half_step_full_energy_central_fd_gradient": fd_half,
        "step_halving_gradient_abs_difference": abs(fd_full - fd_half),
        "single_draw_sample_central_fd_gradients": fd_samples.tolist(),
    })

frozen_after = {p.name: digest(p) for p in (ORIGINAL, ORIGINAL_JSON)}
checks = {
    "frozen_source_and_json_unchanged": frozen_before == frozen_after,
    "student_state_unchanged_by_teacher_probe_queries": student_state_hash_before_probes == student_state_hash_after_probes,
    "protected_next_q_is_gate_independent": all_receiver_q_error < 1e-13,
    "target_atoms_equal_dense_local_reference": probe_state_max_error < 2e-14,
    "target_receiver_equals_dense_local_reference": float(np.max(np.abs(target_o - env["target_o"]))) < 2e-14,
    "energy_loss_expectation_matches_full": abs(full_loss - expected_sample_loss) < 1e-11,
    "every_gate_has_nonzero_receiver_gradient": all(abs(g["full_energy_central_fd_gradient"]) > 1e-7 for g in gate_records),
    "every_enumerated_fd_gradient_matches_full_fd": all(g["gradient_expectation_abs_error"] < 5e-8 for g in gate_records),
    "chain_rule_fd_comparisons_agree": all(g["chain_rule_central_fd_comparison_abs_error"] < 5e-8 for g in gate_records),
    "fd_step_halving_is_stable": all(g["step_halving_gradient_abs_difference"] < 5e-8 for g in gate_records),
    "all_sample_losses_and_receiver_curvatures_positive": bool(np.all(sample_losses > 0) and np.all(target_z > 0)),
}
result = {
    "execution_date_user_timezone": "2026-12-15",
    "method": "NumPy Float64; two central finite differences; exact finite enumeration; no autograd or Monte Carlo",
    "seed_inherited": env["SEED"],
    "source_sha256": digest(Path(__file__)),
    "frozen_parent_files_sha256": frozen_after,
    "loader": "runpy on the original unchanged deterministic prefix before its Monte Carlo section; temporary loader deleted",
    "conditional_scope": {
        "common_current_input_frozen": True,
        "target_backbone_and_next_receiver_q_frozen": True,
        "proposal_and_common_log_scale_stop_gradient": True,
        "student_current_vv_gate_trainable": True,
        "teacher_probe_states_inserted_into_student": False,
        "gates_reweight_only_retained_edges": True,
        "hard_zero_support_selection_gradient_claimed": False,
        "global_model_or_earlier_input_gradient_unbiasedness_claimed": False,
        "positive_curvature_applies_to_output_o_not_nonlinear_gate_parameters": True,
    },
    "dimensions": {"protected_rows": M, "video_rows": NV, "heads": H, "head_dim": DH},
    "original_protected_row_ids": s_ids.tolist(),
    "original_video_row_ids": v_ids.tolist(),
    "sampling": {
        "single_draw_support_original_video_ids": v_ids.tolist(),
        "proposal": proposal.tolist(),
        "exact_protected_source_energy_in_every_sample": True,
        "sample_count_for_exact_enumeration": NV,
        "monte_carlo_samples": 0,
    },
    "full_positive_weight_target_energy": full_loss,
    "enumerated_expected_single_draw_energy": expected_sample_loss,
    "energy_expectation_abs_error": abs(full_loss - expected_sample_loss),
    "minimum_single_draw_sample_energy": float(sample_losses.min()),
    "minimum_full_receiver_curvature": float(target_z.min()),
    "student_video_state_error_to_local_dense_norm": float(np.linalg.norm(base_state[v_ids] - env["dense1"][v_ids])),
    "protected_next_q_max_abs_error_over_gate_evaluations": all_receiver_q_error,
    "teacher_probe_state_max_abs_error": probe_state_max_error,
    "teacher_target_receiver_max_abs_error": float(np.max(np.abs(target_o - env["target_o"]))),
    "student_state_hash_before_teacher_probes": student_state_hash_before_probes,
    "student_state_hash_after_teacher_probes": student_state_hash_after_probes,
    "gate_records": gate_records,
    "interpretation": [
        "The exact expectation identity holds as a function of either gate; displayed gradients are central-FD numerical approximations.",
        "The loss acts on actual student next-S attention after current VV, WO, full SwiGLU FFN, next norm, K/V and original-position RoPE.",
        "Teacher samples only select loss atoms; every sampled loss uses the same independent student output.",
        "This verifies a usable supervision path, not checkpoint quality, optimal routing, sparse-kernel speed, or an unbiased gradient of a trainable teacher.",
    ],
    "checks": checks,
    "all_passed": all(checks.values()),
}
assert result["all_passed"], json.dumps(checks, indent=2)
output_path = HERE / "fine-block-gradient-results.json"
output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({
    "output": str(output_path), "all_passed": result["all_passed"],
    "energy_expectation_abs_error": result["energy_expectation_abs_error"],
    "gate_gradients": [{k: row[k] for k in (
        "gate_index", "full_energy_central_fd_gradient",
        "gradient_expectation_abs_error", "chain_rule_central_fd_comparison_abs_error",
        "step_halving_gradient_abs_difference") } for row in gate_records],
    "source_sha256": result["source_sha256"],
}, ensure_ascii=False, indent=2))
