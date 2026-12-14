#!/usr/bin/env python3
"""Independent synthetic checks for native-coordinate tensor-product attention.

This is a mathematical oracle, not an H3 implementation or performance test.
There are no model weights, learned parameters, CUDA kernels, or video samples.
The synthetic 128-channel head uses three 32-channel rotary groups and a
32-channel pass-through group, in a contiguous per-axis basis. Actual H3
rotate-half storage uses a different channel permutation. All tensor shapes,
position coordinates, and content projections here are explicit fixtures.

The approximation projects already-normalized, pre-RoPE Q/K content onto
coordinate-dependent functions. It does NOT normalize the projected vectors
again. Factored attention preserves arbitrary Value tensors exactly for that
projected Q/K kernel. Joint outputs merge unnormalized numerators and masses.

Run: python h3_geometry_tensor_product_oracle.py
Dependency: NumPy. Results are also written beside this file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


SEED = 20261214
D_AXIS = 32
D = 4 * D_AXIS
DV = 7
TOL = 3e-10
FREQUENCIES = 10000.0 ** (-np.arange(D_AXIS // 2) / (D_AXIS // 2))


def rms_norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True))


def normed_rows(rng, shape):
    return rms_norm(rng.normal(size=shape))


def make_envelope(rng, shape):
    """Each rotary group depends only on its named source coordinate."""
    axes = [normed_rows(rng, (n, D_AXIS)) for n in shape]
    fixed = normed_rows(rng, (D_AXIS,))
    return axes, fixed


def assemble(axes, fixed):
    shape = tuple(len(a) for a in axes)
    result = np.empty((*shape, D), dtype=np.float64)
    for axis, a in enumerate(axes):
        view_shape = [1, 1, 1, D_AXIS]
        view_shape[axis] = len(a)
        result[..., axis * D_AXIS : (axis + 1) * D_AXIS] = a.reshape(view_shape)
    result[..., 3 * D_AXIS :] = fixed
    return result


def project_envelope(content):
    """L2 projection on the coordinate-dependent subspace, before RoPE."""
    axes = []
    for axis in range(3):
        other_axes = tuple(k for k in range(3) if k != axis)
        axes.append(content[..., axis * D_AXIS : (axis + 1) * D_AXIS].mean(axis=other_axes))
    fixed = content[..., 3 * D_AXIS :].mean(axis=(0, 1, 2))
    return axes, fixed, assemble(axes, fixed)


def rotate_rows(x, positions):
    angle = np.asarray(positions)[:, None] * FREQUENCIES[None, :]
    c, s = np.cos(angle), np.sin(angle)
    result = np.empty_like(x)
    result[:, 0::2] = c * x[:, 0::2] - s * x[:, 1::2]
    result[:, 1::2] = s * x[:, 0::2] + c * x[:, 1::2]
    return result


def apply_rope(content, positions):
    result = content.copy()
    for axis in range(3):
        part = content[..., axis * D_AXIS : (axis + 1) * D_AXIS]
        angle_shape = [1, 1, 1, D_AXIS // 2]
        angle_shape[axis] = len(positions[axis])
        angle = (np.asarray(positions[axis])[:, None] * FREQUENCIES).reshape(angle_shape)
        c, s = np.cos(angle), np.sin(angle)
        target = result[..., axis * D_AXIS : (axis + 1) * D_AXIS]
        target[..., 0::2] = c * part[..., 0::2] - s * part[..., 1::2]
        target[..., 1::2] = s * part[..., 0::2] + c * part[..., 1::2]
    return result


def factors(q_axes, q_fixed, q_pos, k_axes, k_fixed, k_pos):
    mats = []
    for a in range(3):
        qr = rotate_rows(q_axes[a], q_pos[a])
        kr = rotate_rows(k_axes[a], k_pos[a])
        mats.append(np.exp(qr @ kr.T / math.sqrt(D)))
    scalar = math.exp(float(q_fixed @ k_fixed / math.sqrt(D)))
    return mats, scalar


def tensor_partial(mats, scalar, values):
    """Three sequential mode products; no Value rank assumption."""
    ft, fh, fw = mats
    after_t = np.einsum("at,thwd->ahwd", ft, values)
    after_h = np.einsum("bh,ahwd->abwd", fh, after_t)
    numerator = scalar * np.einsum("cw,abwd->abcd", fw, after_h)
    mass = scalar * (
        ft.sum(axis=1)[:, None, None]
        * fh.sum(axis=1)[None, :, None]
        * fw.sum(axis=1)[None, None, :]
    )
    return mass.reshape(-1), numerator.reshape(-1, values.shape[-1])


def dense_partial(q_post, k_post, values):
    q_flat, k_flat = q_post.reshape(-1, D), k_post.reshape(-1, D)
    logits = q_flat @ k_flat.T / math.sqrt(D)
    w = np.exp(logits)
    return w, w.sum(axis=1), w @ values.reshape(-1, values.shape[-1])


def max_error(a, b):
    return float(np.max(np.abs(a - b)))


def positions_for_cubes():
    spans = (np.array([1, 4, 4, 4, 4, 1, 4, 4], dtype=np.float64) * (5.0 / 3.0))
    times = np.r_[0.0, np.cumsum(spans[:-1])]
    q_pos = [times[:4], np.arange(4.0) + 2.0, np.arange(4.0) + 6.0]
    k_pos = [times[4:8], np.arange(4.0) + 10.0, np.arange(4.0) + 20.0]
    return q_pos, k_pos


def cartesian_full_rank_and_joint_merge(rng):
    shape = (4, 4, 4)
    qa, qf = make_envelope(rng, shape)
    ka, kf = make_envelope(rng, shape)
    q_raw, k_raw = assemble(qa, qf), assemble(ka, kf)
    q_pos, k_pos = positions_for_cubes()
    q_post, k_post = apply_rope(q_raw, q_pos), apply_rope(k_raw, k_pos)
    values = rng.normal(size=(*shape, DV))
    mats, scalar = factors(qa, qf, q_pos, ka, kf, k_pos)
    dense_w, dense_z, dense_u = dense_partial(q_post, k_post, values)
    z, u = tensor_partial(mats, scalar, values)
    kron_w = scalar * np.kron(np.kron(mats[0], mats[1]), mats[2])
    errors = {
        "positive_kernel_max_error": max_error(dense_w, kron_w),
        "mass_max_error": max_error(dense_z, z),
        "arbitrary_value_numerator_max_error": max_error(dense_u, u),
    }
    assert max(errors.values()) < TOL
    rank = int(np.linalg.matrix_rank(dense_w))
    assert rank == 64
    # Realignment pairs each query coordinate with its corresponding key
    # coordinate. This is a different matricization, not Pq @ W @ Pk.T.
    paired_tensor = dense_w.reshape(4, 4, 4, 4, 4, 4).transpose(0, 3, 1, 4, 2, 5)
    realigned_rank = int(np.linalg.matrix_rank(paired_tensor.reshape(16, 256)))
    assert realigned_rank == 1
    # The exact projected fixture is compatible with unit-gain QK RMSNorm.
    norm_error = max(max_error(np.mean(q_raw * q_raw, axis=-1), 1),
                     max_error(np.mean(k_raw * k_raw, axis=-1), 1))
    assert norm_error < TOL

    # Protected context is an arbitrary original kernel, not a tensor factor.
    context_k = normed_rows(rng, (9, D))
    context_v = rng.normal(size=(9, DV))
    context_w = np.exp(q_post.reshape(-1, D) @ context_k.T / math.sqrt(D))
    context_z, context_u = context_w.sum(axis=1), context_w @ context_v
    merged = (u + context_u) / (z + context_z)[:, None]
    whole_w = np.concatenate([dense_w, context_w], axis=1)
    whole_v = np.concatenate([values.reshape(-1, DV), context_v], axis=0)
    whole_output = (whole_w @ whole_v) / whole_w.sum(axis=1, keepdims=True)
    merge_error = max_error(merged, whole_output)
    assert merge_error < TOL
    wrong_equal_merge = 0.5 * (u / z[:, None] + context_u / context_z[:, None])
    wrong_merge_error = max_error(wrong_equal_merge, whole_output)
    assert wrong_merge_error > 1e-4

    # These counts omit setup, RoPE, projections, exponentials, IO and routing.
    # They are symbolic arithmetic counts, never GPU timing claims.
    dense_qk_macs = 64 * 64 * D
    factor_qk_macs = 3 * 4 * 4 * D_AXIS + D_AXIS
    return {
        "passed": True,
        "query_shape": list(shape), "key_shape": list(shape),
        "head_dimension": D, "arbitrary_value_dimension": DV,
        "axis_kernel_ranks": [int(np.linalg.matrix_rank(a)) for a in mats],
        "full_positive_kernel_rank": rank,
        "paired_axis_realignment_matrix_rank": realigned_rank,
        "original_content_rms_squared_max_error": norm_error,
        **errors,
        "joint_softmax_merge_max_error": merge_error,
        "incorrect_equal_merge_output_error": wrong_merge_error,
        "symbolic_macs_excluding_setup": {
            "dense_qk": dense_qk_macs, "axis_qk": factor_qk_macs,
            "dense_value_per_value_channel": 4096,
            "three_mode_products_per_value_channel": 768,
            "value_mac_ratio": 768 / 4096,
        },
    }, (q_raw, k_raw, q_pos, k_pos, values, mats, scalar)


def perturbation_bound_and_normalization(rng, base):
    q_base, k_base, q_pos, k_pos, values, _, _ = base
    # Noise can vary in ALL content channels and all coordinate directions.
    q_true = rms_norm(q_base + 0.012 * rng.normal(size=q_base.shape))
    k_true = rms_norm(k_base + 0.012 * rng.normal(size=k_base.shape))
    qa, qf, q_hat = project_envelope(q_true)
    ka, kf, k_hat = project_envelope(k_true)
    q_post = apply_rope(q_true, q_pos)
    k_post = apply_rope(k_true, k_pos)
    qh_post = apply_rope(q_hat, q_pos)
    kh_post = apply_rope(k_hat, k_pos)
    mats, scalar = factors(qa, qf, q_pos, ka, kf, k_pos)
    z_hat_v, u_hat_v = tensor_partial(mats, scalar, values)
    w_true, z_true_v, u_true_v = dense_partial(q_post, k_post, values)
    w_hat, z_hat_dense, u_hat_dense = dense_partial(qh_post, kh_post, values)
    assert max(max_error(z_hat_v, z_hat_dense), max_error(u_hat_v, u_hat_dense)) < TOL

    q_flat, k_flat = q_true.reshape(-1, D), k_true.reshape(-1, D)
    qh_flat, kh_flat = q_hat.reshape(-1, D), k_hat.reshape(-1, D)
    eq = np.linalg.norm(q_flat - qh_flat, axis=1)
    ek = np.linalg.norm(k_flat - kh_flat, axis=1)
    qn, qhn = np.linalg.norm(q_flat, axis=1), np.linalg.norm(qh_flat, axis=1)
    kn, khn = np.linalg.norm(k_flat, axis=1), np.linalg.norm(kh_flat, axis=1)
    # Two exact expansions give two safe Cauchy bounds; take their minimum.
    bounds_a = (eq * kn.max() + qhn * ek.max()) / math.sqrt(D)
    bounds_b = (qn * ek.max() + eq * khn.max()) / math.sqrt(D)
    eps_bound = np.minimum(bounds_a, bounds_b)
    actual_logit_error = np.max(np.abs(np.log(w_true) - np.log(w_hat)), axis=1)
    assert np.all(actual_logit_error <= eps_bound + TOL)

    context_k = normed_rows(rng, (7, D))
    context_v = rng.normal(size=(7, DV))
    # Exact protected edges use true q, not the projected q used in VV.
    ws = np.exp(q_post.reshape(-1, D) @ context_k.T / math.sqrt(D))
    zs, us = ws.sum(axis=1), ws @ context_v
    z_true, z_hat = z_true_v + zs, z_hat_v + zs
    out_true = (u_true_v + us) / z_true[:, None]
    out_hat = (u_hat_v + us) / z_hat[:, None]
    p_true = np.concatenate([w_true, ws], axis=1) / z_true[:, None]
    p_hat = np.concatenate([w_hat, ws], axis=1) / z_hat[:, None]
    log_mass_error = np.abs(np.log(z_true) - np.log(z_hat))
    probability_l1 = np.sum(np.abs(p_true - p_hat), axis=1)
    l1_bound = 2 * np.tanh(eps_bound / 2)
    all_values = np.concatenate([values.reshape(-1, DV), context_v])
    value_radius = np.linalg.norm(all_values, axis=1).max()
    output_error = np.linalg.norm(out_true - out_hat, axis=1)
    output_bound = value_radius * l1_bound
    context_log_error = np.max(np.abs(np.log(p_true[:, -7:] / p_hat[:, -7:])), axis=1)
    assert np.all(log_mass_error <= eps_bound + TOL)
    assert np.all(probability_l1 <= l1_bound + TOL)
    assert np.all(output_error <= output_bound + TOL)
    assert np.all(context_log_error <= eps_bound + TOL)

    # Reapplying whole-vector RMSNorm couples axes through position-dependent
    # norms. The factors above then cease to describe the new kernel.
    q_renorm = apply_rope(rms_norm(q_hat), q_pos)
    k_renorm = apply_rope(rms_norm(k_hat), k_pos)
    w_renorm, _, _ = dense_partial(q_renorm, k_renorm, values)
    renorm_error = max_error(w_hat, w_renorm)
    assert renorm_error > 1e-8
    return {
        "passed": True,
        "content_noise_standard_deviation_before_rmsnorm": 0.012,
        "max_measured_logit_error": float(actual_logit_error.max()),
        "max_cauchy_logit_error_bound": float(eps_bound.max()),
        "min_logit_bound_slack": float((eps_bound - actual_logit_error).min()),
        "max_joint_log_mass_error": float(log_mass_error.max()),
        "max_probability_l1_error": float(probability_l1.max()),
        "min_probability_bound_slack": float((l1_bound - probability_l1).min()),
        "max_output_error": float(output_error.max()),
        "min_output_bound_slack": float((output_bound - output_error).min()),
        "max_protected_context_log_probability_error": float(context_log_error.max()),
        "kernel_error_if_projected_vectors_are_normalized_again": renorm_error,
    }


def rectangular_video_audio(rng, base):
    q_raw_v, k_raw_v, q_pos_v, k_pos_v, video_values, _, _ = base
    qav, qfv, _ = project_envelope(q_raw_v)
    kav, kfv, _ = project_envelope(k_raw_v)
    q_post_v, k_post_v = apply_rope(q_raw_v, q_pos_v), apply_rope(k_raw_v, k_pos_v)
    audio_parts = []
    va_z_sum = np.zeros(64)
    va_u_sum = np.zeros((64, DV))
    av_error = 0.0
    for channel in range(2):
        # Each channel has independent content. Only the explicitly projected
        # fixture has time-independent h/w/pass content within a channel.
        aa, af = make_envelope(rng, (64, 1, 1))
        audio_raw = assemble(aa, af)
        audio_pos = [np.arange(64.0), np.array([0.0]), np.array([31.0 * channel])]
        audio_post = apply_rope(audio_raw, audio_pos)
        audio_v = rng.normal(size=(64, 1, 1, DV))
        va_mats, va_scalar = factors(qav, qfv, q_pos_v, aa, af, audio_pos)
        va_z, va_u = tensor_partial(va_mats, va_scalar, audio_v)
        _, va_dz, va_du = dense_partial(q_post_v, audio_post, audio_v)
        assert max(max_error(va_z, va_dz), max_error(va_u, va_du)) < TOL
        va_z_sum += va_z
        va_u_sum += va_u
        av_mats, av_scalar = factors(aa, af, audio_pos, kav, kfv, k_pos_v)
        av_z, av_u = tensor_partial(av_mats, av_scalar, video_values)
        _, av_dz, av_du = dense_partial(audio_post, k_post_v, video_values)
        av_error = max(av_error, max_error(av_z, av_dz), max_error(av_u, av_du))
        assert av_error < TOL
        audio_parts.append((audio_raw, audio_post, audio_v, audio_pos))

    concatenated_k = np.concatenate([p[1].reshape(-1, D) for p in audio_parts])
    concatenated_v = np.concatenate([p[2].reshape(-1, DV) for p in audio_parts])
    both_w = np.exp(q_post_v.reshape(-1, D) @ concatenated_k.T / math.sqrt(D))
    va_merge_error = max(max_error(va_z_sum, both_w.sum(axis=1)),
                         max_error(va_u_sum, both_w @ concatenated_v))
    assert va_merge_error < TOL

    # Native h=0 does not make h-channel CONTENT constant over audio time.
    raw, _, av, pos = audio_parts[0]
    time_varying = raw.copy()
    direction = rng.normal(size=D_AXIS)
    direction /= np.linalg.norm(direction)
    signal = 0.6 * np.sin(np.arange(64.0) * 0.31)
    time_varying[:, 0, 0, D_AXIS : 2 * D_AXIS] += signal[:, None] * direction
    ap, fp, ahat = project_envelope(time_varying)
    true_post, hat_post = apply_rope(time_varying, pos), apply_rope(ahat, pos)
    true_w, _, _ = dense_partial(q_post_v, true_post, av)
    hat_w, _, _ = dense_partial(q_post_v, hat_post, av)
    h_content_residual = float(np.max(np.linalg.norm(time_varying - ahat, axis=-1)))
    h_kernel_error = max_error(true_w, hat_w)
    assert h_content_residual > 0.1 and h_kernel_error > 1e-4
    return {
        "passed": True,
        "video_chart": [4, 4, 4],
        "audio_chart_per_channel": [64, 1, 1],
        "audio_storage_order": "channel-major, time-minor; independent left/right branches",
        "video_to_audio_axis_matrix_shapes_per_channel": [[4, 64], [4, 1], [4, 1]],
        "audio_to_video_axis_matrix_shapes_per_channel": [[64, 4], [1, 4], [1, 4]],
        "max_audio_to_video_partial_error": av_error,
        "two_channel_video_to_audio_merge_error": va_merge_error,
        "non_temporal_audio_content_counterexample": {
            "audio_height_coordinate": 0,
            "max_content_projection_residual": h_content_residual,
            "max_kernel_error_if_that_content_is_dropped": h_kernel_error,
        },
    }


def merge_time_and_space_axes(rng):
    """A coarser factor partition preserves arbitrary within-frame coupling.

    The t rotary group depends on t. The h/w/pass groups jointly depend on
    (h,w), with their original h/w rotations still applied. No re-normalization
    follows this projection. This subspace contains the three-axis envelope.
    """
    q_t = normed_rows(rng, (4, D_AXIS))
    k_t = normed_rows(rng, (4, D_AXIS))
    q_space = normed_rows(rng, (4, 4, 3 * D_AXIS))
    k_space = normed_rows(rng, (4, 4, 3 * D_AXIS))
    q_raw, k_raw = np.empty((4, 4, 4, D)), np.empty((4, 4, 4, D))
    q_raw[..., :D_AXIS], k_raw[..., :D_AXIS] = q_t[:, None, None], k_t[:, None, None]
    q_raw[..., D_AXIS:], k_raw[..., D_AXIS:] = q_space[None], k_space[None]
    q_pos, k_pos = positions_for_cubes()
    q_post, k_post = apply_rope(q_raw, q_pos), apply_rope(k_raw, k_pos)
    values = rng.normal(size=(4, 4, 4, DV))
    dense_w, dense_z, dense_u = dense_partial(q_post, k_post, values)
    kt = np.exp(rotate_rows(q_t, q_pos[0]) @ rotate_rows(k_t, k_pos[0]).T / math.sqrt(D))
    ks = np.exp(q_post[0, ..., D_AXIS:].reshape(16, 3 * D_AXIS)
                @ k_post[0, ..., D_AXIS:].reshape(16, 3 * D_AXIS).T / math.sqrt(D))
    tensor_w = np.kron(kt, ks)
    after_t = np.einsum("at,tsd->asd", kt, values.reshape(4, 16, DV))
    numerator = np.einsum("bs,asd->abd", ks, after_t).reshape(64, DV)
    mass = (kt.sum(axis=1)[:, None] * ks.sum(axis=1)[None, :]).reshape(64)
    error = max(max_error(tensor_w, dense_w), max_error(numerator, dense_u), max_error(mass, dense_z))
    assert error < TOL

    # Three independent t/h/w envelope functions omit h-w content coupling.
    qa, qf, q_three = project_envelope(q_raw)
    ka, kf, k_three = project_envelope(k_raw)
    mats_three, scalar_three = factors(qa, qf, q_pos, ka, kf, k_pos)
    z_three, u_three = tensor_partial(mats_three, scalar_three, values)
    output_error_three = max_error(u_three / z_three[:, None], dense_u / dense_z[:, None])
    three_content_residual = float(np.linalg.norm(q_raw - q_three) + np.linalg.norm(k_raw - k_three))
    assert output_error_three > 1e-3 and three_content_residual > 1

    # Explicit two-group conditional-mean projection reproduces this fixture.
    q_two, k_two = np.empty_like(q_raw), np.empty_like(k_raw)
    q_two[..., :D_AXIS] = q_raw[..., :D_AXIS].mean(axis=(1, 2))[:, None, None]
    k_two[..., :D_AXIS] = k_raw[..., :D_AXIS].mean(axis=(1, 2))[:, None, None]
    q_two[..., D_AXIS:] = q_raw[..., D_AXIS:].mean(axis=0)[None]
    k_two[..., D_AXIS:] = k_raw[..., D_AXIS:].mean(axis=0)[None]
    two_content_error = max(max_error(q_raw, q_two), max_error(k_raw, k_two))
    assert two_content_error < TOL
    return {
        "passed": True,
        "axis_partition": [["t"], ["h", "w"]],
        "channel_assignment": "t rotary channels to t; h/w/pass channels to joint (h,w)",
        "factor_shapes": [[4, 4], [16, 16]],
        "positive_kernel_rank": int(np.linalg.matrix_rank(dense_w)),
        "kernel_mass_arbitrary_value_max_error": error,
        "two_group_content_reconstruction_error": two_content_error,
        "fully_split_three_axis_content_residual_frobenius_sum": three_content_residual,
        "fully_split_three_axis_output_error": output_error_three,
        "value_macs_per_value_channel": 1280,
        "value_mac_ratio_to_dense": 1280 / 4096,
        "scope_of_advantage": "Constructed spatially coupled fixture; no claim that a fixed partition fits H3.",
    }


def flatten_and_permutation(rng, base):
    q_raw, k_raw, q_pos, k_pos, values, mats, scalar = base
    q_post, k_post = apply_rope(q_raw, q_pos), apply_rope(k_raw, k_pos)
    w, z, u = dense_partial(q_post, k_post, values)
    reference = u / z[:, None]
    pq, pk = rng.permutation(64), rng.permutation(64)
    q_flat, k_flat, v_flat = q_post.reshape(-1, D), k_post.reshape(-1, D), values.reshape(-1, DV)
    reordered_w = np.exp(q_flat[pq] @ k_flat[pk].T / math.sqrt(D))
    reordered_output = (reordered_w @ v_flat[pk]) / reordered_w.sum(axis=1, keepdims=True)
    recovered = reordered_output[np.argsort(pq)]
    legal_error = max_error(reference, recovered)
    assert legal_error < TOL

    # A storage transpose is harmless only if the mode maps are updated too.
    p_axis = np.arange(64).reshape(4, 4, 4).transpose(2, 1, 0).reshape(-1)
    v_wrong = v_flat[p_axis].reshape(4, 4, 4, DV)
    _, wrong_u = tensor_partial(mats, scalar, v_wrong)
    wrong_axis_error = max_error(reference, wrong_u / z[:, None])
    assert wrong_axis_error > 1e-4

    # Reapply RoPE by NEW storage rank, instead of carrying old coordinates.
    wrongly_rotated_k = apply_rope(k_raw.reshape(-1, D)[pk].reshape(4, 4, 4, D), k_pos)
    wrong_w = np.exp(q_flat @ wrongly_rotated_k.reshape(-1, D).T / math.sqrt(D))
    wrong_output = (wrong_w @ v_flat[pk]) / wrong_w.sum(axis=1, keepdims=True)
    wrong_rope_error = max_error(reference, wrong_output)
    assert wrong_rope_error > 1e-4

    global_grid = np.arange(8**3).reshape(8, 8, 8)
    cube_indices = global_grid[:4, :4, :4].reshape(-1)
    naive_indices = global_grid.reshape(-1)[:64]
    pack = global_grid.reshape(2, 4, 2, 4, 2, 4).transpose(0, 2, 4, 1, 3, 5).reshape(-1)
    packed_then_restored = global_grid.reshape(-1)[pack][np.argsort(pack)]
    assert np.array_equal(packed_then_restored, global_grid.reshape(-1))
    overlap = int(np.intersect1d(cube_indices, naive_indices).size)
    assert overlap == 16
    return {
        "passed": True,
        "independent_query_key_permutation_max_error_after_inverse": legal_error,
        "wrong_tensor_axis_map_output_error": wrong_axis_error,
        "wrong_rope_ids_after_key_reordering_output_error": wrong_rope_error,
        "raster_block_vs_native_cube": {
            "global_shape": [8, 8, 8],
            "tokens_per_block": 64,
            "native_cube_shape": [4, 4, 4],
            "native_cube_distinct_times": int(np.unique(cube_indices // 64).size),
            "first_64_raster_tokens_distinct_times": int(np.unique(naive_indices // 64).size),
            "intersection_tokens": overlap,
            "cube_first_16_original_indices": cube_indices[:16].tolist(),
            "block_pack_inverse_exact": True,
        },
    }


def post_rope_pooling_counterexample():
    # One rotary plane, identical unrotated keys; scale absorbed into q.
    q = np.array([1.0, 0.0])
    keys = np.array([[1.0, 0.0], [-1.0, 0.0]])
    values = np.array([1.0, -1.0])
    logits = keys @ q
    weights = np.exp(logits)
    exact_mass = float(weights.sum())
    exact_output = float(weights @ values / exact_mass)
    pooled_mass = float(2 * np.exp(q @ keys.mean(axis=0)))
    pooled_output = float(values.mean())
    assert abs(exact_output - math.tanh(1)) < TOL
    assert exact_mass > pooled_mass
    assert abs(exact_output - pooled_output) > 0.7
    return {
        "passed": True,
        "unrotated_key_content_residual": 0.0,
        "phase_difference_radians": math.pi,
        "exact_mass": exact_mass,
        "pooled_post_rope_mass_with_count_correction": pooled_mass,
        "exact_output": exact_output,
        "pooled_output": pooled_output,
        "interpretation": "Known phase may vary strongly even when the unrotated content envelope is constant.",
    }


def one_sided_mass_bounds():
    """Exact mass for structured K and arbitrary original Q; then K bounds.

    A separate RNG leaves all previously recorded fixture values unchanged.
    This checks a potential sparse-routing primitive only: it does not build
    a search tree, choose sparse routes, approximate Values, or time inference.
    """
    rng = np.random.default_rng(SEED + 1009)
    ka, kf = make_envelope(rng, (4, 4, 4))
    k_raw = assemble(ka, kf)
    _, k_pos = positions_for_cubes()
    q_raw = normed_rows(rng, (11, D))
    # These queries need not lie in a Cartesian block or share any envelope.
    q_coordinates = rng.uniform(-7.0, 21.0, size=(11, 3))
    q_post = q_raw.copy()
    for axis in range(3):
        sl = slice(axis * D_AXIS, (axis + 1) * D_AXIS)
        q_post[:, sl] = rotate_rows(q_raw[:, sl], q_coordinates[:, axis])

    def analytic_mass(key_axes, key_fixed):
        mass = np.exp(q_post[:, 3 * D_AXIS :] @ key_fixed / math.sqrt(D))
        for axis in range(3):
            sl = slice(axis * D_AXIS, (axis + 1) * D_AXIS)
            rotated_keys = rotate_rows(key_axes[axis], k_pos[axis])
            mass *= np.exp(q_post[:, sl] @ rotated_keys.T / math.sqrt(D)).sum(axis=1)
        return mass

    k_post = apply_rope(k_raw, k_pos).reshape(-1, D)
    z_dense = np.exp(q_post @ k_post.T / math.sqrt(D)).sum(axis=1)
    z_analytic = analytic_mass(ka, kf)
    mass_error = max_error(z_dense, z_analytic)
    assert mass_error < TOL

    true_raw = rms_norm(k_raw + 0.012 * rng.normal(size=k_raw.shape))
    projected_axes, projected_fixed, projected_raw = project_envelope(true_raw)
    true_post = apply_rope(true_raw, k_pos).reshape(-1, D)
    projected_post = apply_rope(projected_raw, k_pos).reshape(-1, D)
    true_logits = q_post @ true_post.T / math.sqrt(D)
    projected_logits = q_post @ projected_post.T / math.sqrt(D)
    z_true = np.exp(true_logits).sum(axis=1)
    z_hat = analytic_mass(projected_axes, projected_fixed)
    z_projected_dense = np.exp(projected_logits).sum(axis=1)
    projected_mass_error = max_error(z_hat, z_projected_dense)
    assert projected_mass_error < TOL

    key_radius = float(np.linalg.norm(true_raw - projected_raw, axis=-1).max())
    eps = np.linalg.norm(q_post, axis=1) * key_radius / math.sqrt(D)
    lower, upper = np.exp(-eps) * z_hat, np.exp(eps) * z_hat
    measured_logit_error = np.max(np.abs(true_logits - projected_logits), axis=1)
    measured_log_mass_error = np.abs(np.log(z_true) - np.log(z_hat))
    assert np.all(measured_logit_error <= eps + TOL)
    assert np.all(z_true >= lower - TOL)
    assert np.all(z_true <= upper + TOL)
    assert np.all(measured_log_mass_error <= eps + TOL)
    return {
        "passed": True,
        "scope": "Mass/routing primitive only; no Value approximation, tree router, sparse execution or complexity claim.",
        "independent_seed": SEED + 1009,
        "arbitrary_original_query_count": 11,
        "query_projected": False,
        "key_chart": [4, 4, 4],
        "exact_structured_key_mass_max_error": mass_error,
        "perturbed_key_projected_mass_max_error": projected_mass_error,
        "maximum_pre_rope_key_projection_residual": key_radius,
        "maximum_logit_error": float(measured_logit_error.max()),
        "maximum_epsilon_bound": float(eps.max()),
        "maximum_log_mass_error": float(measured_log_mass_error.max()),
        "minimum_lower_mass_bound_slack": float((z_true - lower).min()),
        "minimum_upper_mass_bound_slack": float((upper - z_true).min()),
        "all_11_mass_intervals_contain_true_mass": True,
    }


def main():
    rng = np.random.default_rng(SEED)
    exact, base = cartesian_full_rank_and_joint_merge(rng)
    result = {
        "scope": "Synthetic Float64 algebra only; no H3 weights, training, generation or GPU timing.",
        "seed": SEED, "dtype": "float64", "tolerance": TOL,
        "coordinate_basis": "Contiguous t/h/w/pass channel groups; not H3 rotate-half storage order.",
        "cartesian_full_rank_kernel_and_joint_merge": exact,
        "small_content_residual_bound": perturbation_bound_and_normalization(rng, base),
        "rectangular_audio_video_factors": rectangular_video_audio(rng, base),
        "adaptive_axis_merge_example": merge_time_and_space_axes(rng),
        "flattening_and_reordering": flatten_and_permutation(rng, base),
        "post_rope_pooling_counterexample": post_rope_pooling_counterexample(),
        "one_sided_mass_and_routing_bounds": one_sided_mass_bounds(),
        "all_passed": True,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    output_path = Path(__file__).with_name("h3_geometry_tensor_product_oracle_results.json")
    output_path.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
