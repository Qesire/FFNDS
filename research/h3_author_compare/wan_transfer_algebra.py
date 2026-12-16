"""Small NumPy algebra oracle; no Wan weights, PyTorch, GPU, or native BF16 kernels.

Checks finite gain elimination, centered LayerNorm projection, full-width RMS,
G C G weighted least squares, and the isolated input-history error map. BF16
is round-to-nearest-even emulation of the final candidate output only, intended
to expose loss of algebraic rank. All arrays are synthetic.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def bf16_rne(x):
    a = np.asarray(x, dtype=np.float32)
    bits = a.view(np.uint32)
    rounded = (
        bits + np.uint32(0x7FFF)
        + ((bits >> np.uint32(16)) & np.uint32(1))
    ) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def run():
    rng = np.random.default_rng(77)
    n, d, p, rank = 257, 64, 8, 4
    q = rng.normal(size=(n, rank))
    v = rng.normal(size=(rank, d))
    kernel_features = rng.normal(size=(n, 13))
    k = kernel_features @ kernel_features[:p].T / 13
    h0 = rng.normal(size=(p, p))
    h = k[:p] + h0 @ h0.T + np.eye(p)
    target = rng.normal(size=(p, d))
    base = rng.normal(size=(n, d))
    eta = 0.5
    qp = q[:p]
    h_inv_q = np.linalg.solve(h, qp)
    feature = q - eta * k @ h_inv_q
    gain0 = rng.normal(size=rank)
    delta_gain = rng.normal(size=rank) * 0.1

    observed = base[:p] + target

    def candidate(gain, overwrite=True):
        coeff = np.linalg.solve(h, target - qp @ np.diag(gain) @ v)
        y = base + q @ np.diag(gain) @ v + eta * k @ coeff
        if overwrite:
            # The final protected rows are not a post-overwrite fitting loss.
            y[:p] = observed
        return y

    y0, y1 = candidate(gain0), candidate(gain0 + delta_gain)
    profile = target - (qp * gain0) @ v
    pre_error = observed - candidate(gain0, overwrite=False)[:p]
    pre_formula = (np.eye(p) - eta * k[:p] @ np.linalg.inv(h)) @ profile
    pre_error_difference = np.max(np.abs(pre_error - pre_formula))
    delta = feature @ np.diag(delta_gain) @ v
    delta[:p] = 0
    gain_error = np.max(np.abs(y1 - y0 - delta))
    real_rank = np.linalg.matrix_rank(y1 - y0, tol=1e-10)
    gate = rng.uniform(0.3, 1.5, size=d)
    xbase = rng.normal(size=(n, d)) + y0 * gate
    a = xbase - xbase.mean(1, keepdims=True)
    direction = v * gate
    centered_direction = direction - direction.mean(1, keepdims=True)
    coefficient = rng.normal(scale=0.1, size=(n, rank))
    coefficient[:p] = 0
    dx = coefficient @ direction
    eps = 1e-6
    ada_scale = rng.normal(size=d)
    ada_shift = rng.normal(size=d)
    wk = rng.normal(size=(d, d))
    bk = rng.normal(size=d)
    denom = np.sqrt(
        (a * a).mean(1, keepdims=True)
        + 2 * np.sum(coefficient * (a @ centered_direction.T), axis=1, keepdims=True) / d
        + np.einsum("na,ab,nb->n", coefficient,
                    centered_direction @ centered_direction.T, coefficient)[:, None] / d
        + eps
    )
    fast_key = (
        (a * ada_scale) @ wk
        + coefficient @ ((centered_direction * ada_scale) @ wk)
    ) / denom + ada_shift @ wk + bk
    direct_x = xbase + dx
    centered_x = direct_x - direct_x.mean(1, keepdims=True)
    direct_key = (
        centered_x
        / np.sqrt((centered_x * centered_x).mean(1, keepdims=True) + eps)
        * ada_scale
        + ada_shift
    ) @ wk + bk
    ln_projection_error = np.max(np.abs(fast_key - direct_key))
    fast_key /= np.sqrt((fast_key * fast_key).mean(1, keepdims=True) + eps)
    direct_key /= np.sqrt((direct_key * direct_key).mean(1, keepdims=True) + eps)
    rms_projection_error = np.max(np.abs(fast_key - direct_key))

    # An independently evaluated terminal head versus its small finite-LN
    # loss Gram. This is a synthetic target, not a model velocity receipt.
    whead = rng.normal(size=(d, 11))
    bhead = rng.normal(size=11)
    velocity_target = rng.normal(size=(n, 11))
    basis = np.concatenate((a[:, None, :],
                            np.broadcast_to(centered_direction, (n, rank, d))), axis=1)
    coords = np.concatenate((np.ones((n, 1)), coefficient), axis=1)
    gram_norm = basis @ basis.transpose(0, 2, 1)
    projected_basis = basis @ (ada_scale[:, None] * whead)
    gram_head = projected_basis @ projected_basis.transpose(0, 2, 1)
    terminal_bias = ada_shift @ whead + bhead
    terminal_target = velocity_target - terminal_bias
    target_cross = np.einsum("nad,nd->na", projected_basis, terminal_target)
    sigma = np.sqrt(eps + np.einsum("na,nab,nb->n", coords, gram_norm, coords) / d)
    small_loss = (
        np.einsum("na,nab,nb->n", coords, gram_head, coords) / sigma**2
        - 2 * np.sum(coords * target_cross, axis=1) / sigma
        + np.sum(terminal_target**2, axis=1)
    )
    direct_head = (centered_x / np.sqrt(np.mean(centered_x**2, axis=1, keepdims=True) + eps)
                   * ada_scale + ada_shift) @ whead + bhead
    direct_loss = np.sum((direct_head - velocity_target)**2, axis=1)
    terminal_gram_error = np.max(np.abs(small_loss - direct_loss))

    centering = np.eye(d) - np.ones((d, d)) / d
    gate_matrix = np.diag(gate)
    metric = gate_matrix @ centering @ gate_matrix
    metric_factor = gate_matrix @ centering
    system = (qp.T @ h_inv_q) * (v @ metric @ v.T)
    rhs = (h_inv_q * (target @ metric @ v.T)).sum(0)
    gain_closed = np.linalg.solve(system, rhs)
    chol = np.linalg.cholesky(h)
    design = np.stack(
        [
            (np.linalg.solve(chol, qp[:, j, None] @ v[j : j + 1])
             @ metric_factor).ravel()
            for j in range(rank)
        ],
        axis=1,
    )
    rhs_direct = (np.linalg.solve(chol, target) @ metric_factor).ravel()
    gain_direct = np.linalg.lstsq(design, rhs_direct, rcond=None)[0]

    shift = rng.normal(size=(n, 1)) * 5

    def layer_norm(x):
        centered = x - x.mean(1, keepdims=True)
        return centered / np.sqrt(
            (centered * centered).mean(1, keepdims=True) + eps
        )

    # Independent finite substitution in the algebraic dependency chain.
    # The exact P sidecar makes history_error zero on the observed rows.
    du = rng.normal(size=(n, d))
    history_error = rng.normal(scale=0.03, size=(n, d))
    history_error[:p] = 0
    a0 = rng.normal(size=(d, d))
    jmap = rng.normal(size=(d, rank))
    selected_feature = rng.normal(size=(n, rank))
    cached_base = rng.normal(size=(n, d))

    def history_candidate(difference):
        b = cached_base + difference @ a0
        modes = selected_feature - difference @ jmap
        residual = observed - b[:p] - (modes[:p] * gain0) @ v
        coeff = np.linalg.solve(h, residual)
        y = b + (modes * gain0) @ v + eta * k @ coeff
        y[:p] = observed
        return y

    history_delta = history_candidate(du - history_error) - history_candidate(du)
    predicted_history_delta = -history_error @ (a0 - (jmap * gain0) @ v)
    history_map_error = np.max(np.abs(history_delta - predicted_history_delta))

    rounded_delta = bf16_rne(y1) - bf16_rne(y0)
    n_w, d_w, hidden, selected, p_w, r_w = 31668, 5120, 13824, 2560, 64, 16
    result = {
        "status": "synthetic_algebra_only",
        "native_wan_run": False,
        "seed": 77,
        "numpy_version": np.__version__,
        "shape": {"N": n, "D": d, "P": p, "mode_count": rank},
        "bf16_scope": (
            "IEEE-style RNE of final output only; no native BF16 matmul, "
            "LayerNorm, gate fusion, or GPU execution"
        ),
        "algebra": {
            "gain_elimination_max_abs": float(gain_error),
            "profile_to_pre_overwrite_error_max_abs": float(pre_error_difference),
            "real_candidate_rank": int(real_rank),
            "post_overwrite_probe_loss": float(
                np.linalg.norm(y1[:p] - y0[:p])
            ),
            "exact_ln_projection_max_abs": float(ln_projection_error),
            "full_width_rms_projection_max_abs": float(rms_projection_error),
            "terminal_finite_ln_small_gram_loss_max_abs": float(terminal_gram_error),
            "gcg_gain_vs_direct_lstsq_max_abs": float(
                np.max(np.abs(gain_closed - gain_direct))
            ),
            "gcg_null_norm": float(np.linalg.norm(metric @ (1 / gate))),
            "ln_row_shift_max_abs": float(
                np.max(np.abs(layer_norm(xbase + shift) - layer_norm(xbase)))
            ),
            "isolated_history_error_map_max_abs": float(history_map_error),
            "emulated_bf16_candidate_rank_in_this_toy": int(
                np.linalg.matrix_rank(rounded_delta, tol=1e-10)
            ),
            "emulated_bf16_low_rank_residual_relative": float(
                np.linalg.norm(rounded_delta - delta) / np.linalg.norm(delta)
            ),
        },
        "wan_static_cost_ratios": {
            "P_over_N": p_w / n_w,
            "leading_base_mac_over_native_ffn": (
                d_w * d_w + 2 * d_w * selected
            ) / (2 * d_w * hidden),
            "one_extra_full_KV_over_native_ffn": d_w / hidden,
            "projected_r16_over_full_projection": r_w / n_w + r_w / d_w,
            "projected_r64_over_full_projection": 64 / n_w + 64 / d_w,
            "projected_r80_over_full_projection": 80 / n_w + 80 / d_w,
        },
    }
    assert gain_error < 1e-10
    assert real_rank <= rank
    assert ln_projection_error < 1e-10
    assert rms_projection_error < 1e-10
    assert np.max(np.abs(gain_closed - gain_direct)) < 1e-10
    assert pre_error_difference < 1e-10
    assert history_map_error < 1e-10
    assert terminal_gram_error < 1e-9
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    result["script_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    body = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(body, encoding="utf-8")
    print(body, end="")
