#!/usr/bin/env python3
"""Independent NumPy witnesses for three scoped algebraic claims.

These are synthetic Float64 cases, not executions of H3/Wan model weights,
their native kernels, their schedulers, or their quality/performance metrics.
Run: python source_math_witnesses.py --output source_math_witnesses.json
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 20261215
TOL = 1e-11


def require(value, description):
    if not bool(value):
        raise AssertionError(description)


def wide_projection(rng):
    # Column-vector convention: W : R^8 -> R^6. H3 is 7168 -> 5376;
    # this witness shares its 4:3 dimension ratio, not its weights/statistics.
    w = rng.normal(size=(6, 8)).astype(np.float64)
    _, singular_values, vh = np.linalg.svd(w, full_matrices=True)
    rank = int(np.linalg.matrix_rank(w))
    null_direction = vh[rank]
    visible_direction = vh[0]
    gate = rng.uniform(0.3, 1.2, size=6)
    large_error = 10.0 * null_direction
    small_error = 0.1 * visible_direction
    write_large = gate * (w @ large_error)
    write_small = gate * (w @ small_error)
    base = rng.normal(size=8)
    residual = rng.normal(size=6)
    y = residual + gate * (w @ base)
    y_with_null_error = residual + gate * (w @ (base + large_error))
    equality_error = float(np.max(np.abs(y - y_with_null_error)))
    raw_large = float(np.linalg.norm(large_error))
    raw_small = float(np.linalg.norm(small_error))
    projected_large = float(np.linalg.norm(write_large))
    projected_small = float(np.linalg.norm(write_small))
    require(rank == 6, "toy projection must have full row rank")
    require(equality_error < TOL, "null error must preserve toy gated writeback")
    require(raw_large > raw_small and projected_large < projected_small,
            "raw error norm ordering must reverse after writeback")
    require(projected_small > 1e-3, "negative/control direction must remain visible")
    return {
        "id": "wide_projection_quotient",
        "opportunities": ["S11", "S14"],
        "object": "synthetic 6x8 full-row-rank linear projection and fixed gate",
        "claim": "A kernel error leaves gated writeback unchanged; raw error norm need not rank writeback error.",
        "shape": [6, 8], "rank": rank, "nullity": 8 - rank,
        "smallest_nonzero_singular_value": float(singular_values[-1]),
        "positive": {"max_abs_writeback_difference": equality_error,
                     "large_raw_error_norm": raw_large,
                     "large_projected_error_norm": projected_large},
        "negative_control": {"small_raw_error_norm": raw_small,
                             "small_projected_error_norm": projected_small},
        "ranking_reversed": True, "passed": True,
        "scope": "Dimension-ratio analogy only. No H3 singular values, sparsity-achievable error directions, or useful speedup are measured. Fixed gate is after W.",
    }


def attention(q, k, v):
    logits = np.einsum("hid,hjd->hij", q, k) / np.sqrt(q.shape[-1])
    logits -= logits.max(axis=-1, keepdims=True)
    unnormalized = np.exp(logits)
    probs = unnormalized / unnormalized.sum(axis=-1, keepdims=True)
    return np.einsum("hij,hjd->hid", probs, v)


def rotary(x, coordinates):
    # A toy, declared pairwise rotation. It is not H3's axis/frequency layout.
    angle = np.asarray(coordinates, dtype=np.float64)[:, None] * np.array([0.2, 0.7])
    pairs = x.reshape(x.shape[0], x.shape[1], 2, 2)
    y = np.empty_like(pairs)
    y[..., 0] = pairs[..., 0] * np.cos(angle) - pairs[..., 1] * np.sin(angle)
    y[..., 1] = pairs[..., 0] * np.sin(angle) + pairs[..., 1] * np.cos(angle)
    return y.reshape(x.shape)


def target_queries(rng):
    heads, tokens, d = 2, 9, 4
    raw_q = rng.normal(size=(heads, tokens, d))
    raw_k = rng.normal(size=(heads, tokens, d))
    q = rotary(raw_q, np.arange(tokens))
    k = rotary(raw_k, np.arange(tokens))
    v = rng.normal(size=(heads, tokens, d))
    v[:, :4, 0] += 2.0  # A deliberate readable condition value for the negative case.
    targets = np.arange(4, 9)
    full = attention(q, k, v)
    target_only = attention(q[:, targets], k, v)
    wrong_drop_condition_kv = attention(q[:, targets], k[:, targets], v[:, targets])
    attention_error = float(np.max(np.abs(full[:, targets] - target_only)))
    wrong_error = float(np.max(np.abs(full[:, targets] - wrong_drop_condition_kv)))

    # Fixed row-local suffix: projection, gated residual, RMSNorm, SwiGLU,
    # residual writeback, output projection. No subsequent token mixing.
    w_o = rng.normal(scale=0.2, size=(heads * d, 6))
    residual = rng.normal(size=(tokens, 6))
    gate = rng.normal(scale=0.4, size=(tokens, 6))
    w_a = rng.normal(scale=0.2, size=(6, 10))
    w_b = rng.normal(scale=0.2, size=(6, 10))
    w_down = rng.normal(scale=0.2, size=(10, 6))
    w_head = rng.normal(scale=0.2, size=(6, 3))

    def row_suffix(o, idx):
        flat = o.transpose(1, 0, 2).reshape(len(idx), heads * d)
        state = residual[idx] + gate[idx] * (flat @ w_o)
        norm = state / np.sqrt(np.mean(state * state, axis=-1, keepdims=True) + 1e-6)
        a = norm @ w_a
        silu = a / (1.0 + np.exp(-a))
        state = state + (silu * (norm @ w_b)) @ w_down
        return state @ w_head

    output_full = row_suffix(full, np.arange(tokens))[targets]
    output_subset = row_suffix(target_only, targets)
    suffix_error = float(np.max(np.abs(output_full - output_subset)))
    wrong_suffix_error = float(np.max(np.abs(output_full - row_suffix(wrong_drop_condition_kv, targets))))
    require(attention_error < TOL, "target queries must equal the matching full-attention rows")
    require(suffix_error < TOL, "row-local suffix must preserve matching target outputs")
    require(wrong_error > 1e-3 and wrong_suffix_error > 1e-5,
            "deleting condition KV must change this negative witness")
    return {
        "id": "target_query_dependency_cut",
        "opportunities": ["S15"],
        "object": "synthetic two-head bidirectional dense attention, fixed toy coordinates, row-local suffix",
        "claim": "Computing target Q rows against all K/V preserves target outputs when no further token mixing reads omitted query outputs.",
        "shape": {"heads": heads, "tokens": tokens, "head_dim": d, "target_tokens": len(targets)},
        "positive": {"max_abs_attention_difference": attention_error,
                     "max_abs_after_row_local_suffix": suffix_error},
        "negative_control": {"change": "delete condition K/V rows",
                             "max_abs_attention_difference": wrong_error,
                             "max_abs_after_row_local_suffix": wrong_suffix_error},
        "passed": True,
        "scope": "No native H3 kernel or model weights. Toy rotary layout is explicitly not H3 RoPE. Early-layer condition outputs may have future readers; this test does not justify their deletion. Audio-velocity deletion is valid only at final sampling update for a video-only task.",
    }


def multistep_history(rng):
    # Synthetic Adams–Bashforth 2, not Wan UniPC, and not the H3 scheduler.
    step = 0.1
    latent = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    time = 0.6
    current_f = -0.2 * latent + time * np.array([0.1, 0.2, -0.3])
    history_a = rng.normal(size=3)
    delta_history = np.array([0.4, -0.6, 0.2], dtype=np.float64)
    history_b = history_a + delta_history

    def ab2(x, f_current, f_previous):
        return x + step * (1.5 * f_current - 0.5 * f_previous)

    next_a = ab2(latent, current_f, history_a)
    next_b = ab2(latent, current_f, history_b)
    predicted_change = -0.5 * step * delta_history
    transition_error = float(np.max(np.abs((next_b - next_a) - predicted_change)))
    replay = ab2(latent.copy(), current_f.copy(), history_a.copy())
    replay_error = float(np.max(np.abs(replay - next_a)))
    difference = float(np.max(np.abs(next_a - next_b)))
    require(transition_error < TOL, "AB2 history perturbation must follow its update equation")
    require(replay_error == 0.0, "restoring complete toy state must replay exactly")
    require(difference > 1e-3, "same latent with different history must produce different next states")
    return {
        "id": "multistep_state_is_more_than_latent",
        "opportunities": ["S16"],
        "object": "synthetic Float64 Adams–Bashforth 2 update",
        "claim": "A multistep integrator can require history in addition to latent/time for exact continuation.",
        "positive": {"max_abs_complete_state_replay_difference": replay_error,
                     "max_abs_predicted_history_effect_error": transition_error},
        "negative_control": {"same_latent_and_current_prediction": True,
                             "different_previous_prediction": True,
                             "max_abs_next_state_difference": difference,
                             "next_a": next_a.tolist(), "next_b": next_b.tolist()},
        "passed": True,
        "scope": "AB2 is a simple independent state-dependence witness, not an implementation or numerical validation of Wan UniPC/DPM++ or H3. Current model evaluation held fixed.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    witnesses = [wide_projection(rng), target_queries(rng), multistep_history(rng)]
    result = {
        "schema_version": 1, "seed": SEED, "dtype": "float64",
        "numpy_version": np.__version__, "absolute_tolerance": TOL,
        "evidence_type": "executed_synthetic_cpu_algebra_witnesses",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "all_passed": all(x["passed"] for x in witnesses),
        "witness_count": len(witnesses), "witnesses": witnesses,
        "not_claimed": ["GPU execution", "original H3/Wan weights", "native-kernel parity",
                        "native scheduler parity", "quality preservation", "performance speedup",
                        "a percentage of removable model computation"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "all_passed": result["all_passed"],
                      "witness_count": result["witness_count"],
                      "source_sha256": result["source_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
