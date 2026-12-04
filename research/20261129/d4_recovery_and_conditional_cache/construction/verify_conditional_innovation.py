#!/usr/bin/env python3
"""CPU algebra witnesses; genuine frozen CAL reader, synthetic activations only.

The model-shaped tensors in this file are generated, not captured from Wan.
No video, quality, latency, or learned-correlation claim follows from this test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def bf16(x):
    # Exact round-to-nearest-even BF16 conversion for the finite FP32 inputs
    # generated here; integer bits avoid requiring a tensor/GPU runtime.
    y = np.asarray(x, dtype=np.float32)
    assert np.isfinite(y).all()
    bits = y.view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(np.float64)


def norm(x):
    return float(np.linalg.norm(x))


def maxabs(x):
    return float(np.max(np.abs(x)))


def basis(x, rank):
    return np.linalg.svd(x, full_matrices=False)[2][:rank].T


def conditional_encode(c, a, u):
    m0 = np.linalg.lstsq(a, c, rcond=None)[0]
    m = m0 - (m0 @ u) @ u.T
    z = c @ u
    return z, m


def recovered(c, x, probes, teacher, q, scale, alpha=6.4):
    b = q + c * scale
    xp = x[probes]
    gamma = np.linalg.solve(xp.T @ xp + alpha * np.eye(x.shape[1]), xp.T @ (teacher - b[probes]))
    o = b + x @ gamma
    o[probes] = teacher
    return o, gamma


def i8(x, group=128):
    y = np.empty_like(x)
    for start in range(0, len(x), group):
        block = x[start:start + group]
        s = np.max(np.abs(block), axis=0) / 127
        s = np.where(s > 0, s, 1)
        y[start:start + group] = np.rint(block / s).clip(-127, 127) * s
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cal-root', type=Path, default=Path('current_review_math/replay'))
    ap.add_argument('--output', type=Path, default=Path(__file__).with_name('CONDITIONAL_INNOVATION_CERTIFICATES.json'))
    args = ap.parse_args()
    paths = [args.cal_root / 'plan_assets/bases/P_v.npy', args.cal_root / 'calibration/self_low_transform.npz']
    pv = np.load(paths[0], allow_pickle=False)[:, :64]
    with np.load(paths[1], allow_pickle=False) as cal:
        transform = cal['out_delta_basis'].copy()
        cal_sources = cal['cal_sources'].tolist()
    reader = pv @ transform
    assert reader.shape == (128, 31)
    rng = np.random.default_rng(20261129)
    n, d, f, pnum = 769, 128, 31, 64
    p = np.sort(rng.choice(n, pnum, replace=False))
    h = np.ones(n, dtype=bool)
    h[p] = False
    anchor_s = rng.normal(size=(n, d))
    a = bf16(anchor_s @ reader)
    current_s = anchor_s + .3 * rng.normal(size=(n, d))
    phi = bf16(current_s @ reader)
    x = np.c_[np.ones(n), phi - a]
    sigma = np.exp(.2 * rng.normal(size=d))
    q = rng.normal(size=(n, d))

    # Favorable witness: C has an A-predictable rank-31 part plus a rank-32
    # innovation. The witness deliberately instantiates the required relation.
    predictor = rng.normal(size=(f, d)) / np.sqrt(f)
    innovation_right = np.linalg.qr(rng.normal(size=(d, 32)))[0]
    structured_c = bf16(a @ predictor + rng.normal(size=(n, 32)) @ innovation_right.T
                       + .02 * rng.normal(size=(n, d)))
    # Counter-regime: C is independent of A and has full isotropic channel rank.
    independent_c = bf16(rng.normal(size=(n, d)))
    results = {}
    for name, c in [('A_predictable_plus_rank32', structured_c), ('A_independent_full_rank', independent_c)]:
        fitted = np.linalg.lstsq(a, c, rcond=None)[0]
        e = c - a @ fitted
        u32 = basis(e, 32)
        z, m = conditional_encode(c, a, u32)
        chat = z @ u32.T + a @ m
        pure32 = c @ u32 @ u32.T
        u64 = basis(c, 64)
        pure64 = c @ u64 @ u64.T
        predicted_error = e - (e @ u32) @ u32.T
        assert maxabs((c - chat) - predicted_error) < 1e-10
        assert norm(c - chat) <= norm(c - pure32) + 1e-10
        assert maxabs(a.T @ (c - chat)) < 1e-8
        teacher = (q + c * sigma + x @ rng.normal(size=(f + 1, d)) * .1)[p]
        ref, _ = recovered(c, x, p, teacher, q, sigma)
        out, gamma = recovered(chat, x, p, teacher, q, sigma)
        # Folded reader: no materialized chat and no duplicate scalar baseline.
        folded = (q + gamma[:1]) + phi @ gamma[1:] + a @ (m * sigma - gamma[1:]) + z @ (u32.T * sigma)
        folded[p] = teacher
        fold_error = maxabs(folded - out)
        assert fold_error < 1e-10
        pure64_out, _ = recovered(pure64, x, p, teacher, q, sigma)
        native_i8 = bf16(i8(c))
        innovation_i8 = bf16(i8(e)) + a @ fitted
        rounded_u, rounded_z, rounded_m = bf16(u32), bf16(z), bf16(m)
        rounded_decode = bf16(rounded_z @ rounded_u.T + a @ rounded_m)
        rounded_base = q + rounded_decode * sigma
        rounded_unfused = rounded_base + x @ gamma
        rounded_fold = (q + gamma[:1]) + phi @ gamma[1:] + a @ (rounded_m * sigma - gamma[1:]) + rounded_z @ (rounded_u.T * sigma)
        # A practical conditional decoder fits the defect of actual BF16 code
        # and basis. This projection identity does not require U^T U = I.
        actual_u = bf16(u32)
        actual_z = bf16(c @ actual_u)
        actual_decoder_base = actual_z @ actual_u.T
        actual_m = np.linalg.lstsq(a, c - actual_decoder_base, rcond=None)[0]
        actual_prefinal = actual_decoder_base + a @ actual_m
        actual_projection_error = (c - actual_decoder_base) - a @ np.linalg.lstsq(a, c - actual_decoder_base, rcond=None)[0]
        actual_m_fp32 = actual_m.astype(np.float32).astype(np.float64)
        actual_final = bf16(actual_decoder_base + a @ actual_m_fp32)
        # Its normal-equation RHS needs A^T C and A^T Z, never full D0.
        cross_rhs = a.T @ c - (a.T @ actual_z) @ actual_u.T
        cross_identity = maxabs(cross_rhs - a.T @ (c - actual_decoder_base))
        assert cross_identity < 1e-8
        assert maxabs((c - actual_prefinal) - actual_projection_error) < 1e-10
        assert norm(c - actual_prefinal) <= norm(c - actual_decoder_base) + 1e-10
        results[name] = {
            'raw_relative_l2_conditional_rank32': norm(c - chat) / norm(c),
            'raw_relative_l2_C_only_same_basis_rank32': norm(c - pure32) / norm(c),
            'raw_relative_l2_C_only_SVD64': norm(c - pure64) / norm(c),
            'fixed_input_recovery_relative_l2_conditional_rank32': norm((out - ref)[h]) / norm(ref[h]),
            'fixed_input_recovery_relative_l2_C_only_SVD64': norm((pure64_out - ref)[h]) / norm(ref[h]),
            'conditional_projection_identity_maxabs': maxabs((c - chat) - predicted_error),
            'folded_reader_real_identity_maxabs': fold_error,
            'naive_BF16_fold_vs_explicit_BF16_decode_maxabs': maxabs(rounded_fold - rounded_unfused),
            'BF16_fold_note': 'Same algebra but omitted reconstruction BF16 cast; mismatch is intentionally not asserted zero.',
            'raw_relative_l2_C_only_INT8_BF16_decode': norm(c - native_i8) / norm(c),
            'raw_relative_l2_innovation_INT8_plus_exact_predictor': norm(c - innovation_i8) / norm(c),
            'INT8_note': 'Synthetic rate-distortion witness; innovation decode does not claim current production cast equivalence.',
            'actual_BF16_Z_U_conditional_decoder': {
                'raw_relative_l2_plain_prefinal_decode': norm(c - actual_decoder_base) / norm(c),
                'raw_relative_l2_conditional_prefinal_decode': norm(c - actual_prefinal) / norm(c),
                'raw_relative_l2_conditional_final_BF16_M_FP32': norm(c - actual_final) / norm(c),
                'projection_identity_maxabs': maxabs((c - actual_prefinal) - actual_projection_error),
                'streamed_cross_rhs_identity_maxabs': cross_identity,
                'U_orthogonality_error_maxabs': maxabs(actual_u.T @ actual_u - np.eye(32)),
                'note': 'Projection guarantee applies before final BF16 cast; actual basis need not be orthogonal. FP32 M and final cast are measured separately.',
            },
        }

    # A strict counterexample: bare-C projection improves a defect while the
    # current recovery operator loses its perfectly correctable direction.
    nc = 131
    pc = np.arange(0, nc, 4)
    hc = np.ones(nc, dtype=bool)
    hc[pc] = False
    ac = rng.normal(size=(nc, 1))
    v = ac[:, 0] + rng.normal(size=nc) * .5
    xc = np.c_[np.ones(nc), v]
    xp = xc[pc]
    lift = xc @ np.linalg.solve(xp.T @ xp, xp.T)
    raw = v[:, None]
    residual = raw - ac @ np.linalg.lstsq(ac, raw, rcond=None)[0]
    original_after = (raw - lift @ raw[pc])[hc]
    changed_after = (residual - lift @ residual[pc])[hc]
    assert norm(residual) < norm(raw) and norm(original_after) < 1e-10 and norm(changed_after) > 1

    # Production-shape counts; FLOP is 2 per multiply-add, no GPU timings.
    N, H, L, D, F, R = 31668, 40, 40, 128, 31, 32
    gh = H * L
    code = N * gh * R * 2
    a_bytes = N * gh * F * 2
    rho_bytes = N * gh * 4
    basis_bytes = gh * D * R * 2
    m_bytes = gh * F * D * 4
    payload = code + a_bytes + rho_bytes + basis_bytes + m_bytes
    perfit_gram = 2 * N * gh * F * F
    perfit_cross = 2 * N * gh * F * D
    code_flop = 2 * N * gh * D * R
    code_cross_flop = 2 * N * gh * F * R
    cost = {
        'shape': {'tokens': N, 'heads': H, 'low_layers': L, 'C_channels': D, 'A_features': F, 'innovation_rank': R},
        'fields_bytes': {'BF16_Z32': code, 'BF16_A31': a_bytes, 'FP32_rho': rho_bytes, 'BF16_U32_static': basis_bytes, 'FP32_M_dynamic': m_bytes},
        'total_GiB': payload / 2**30,
        'M_MiB': m_bytes / 2**20,
        'C64_decoded_total_GiB': (N * gh * 64 * 2 + a_bytes + rho_bytes + gh * D * 64 * 2) / 2**30,
        'INT8_decoded_total_GiB': (N * gh * D + a_bytes + rho_bytes + gh * ((N + 127) // 128) * D * 4) / 2**30,
        'anchor_A_gram_TFLOP': perfit_gram / 1e12,
        'anchor_AC_cross_TFLOP': perfit_cross / 1e12,
        'anchor_Z32_TFLOP': code_flop / 1e12,
        'anchor_AZ_cross_TFLOP_actual_BF16_code': code_cross_flop / 1e12,
        'anchor_ideal_orthonormal_basis_total_dominant_TFLOP': (perfit_gram + perfit_cross + code_flop) / 1e12,
        'anchor_actual_BF16_code_total_dominant_TFLOP': (perfit_gram + perfit_cross + code_flop + code_cross_flop) / 1e12,
        'hit_explicit_conditional_decode_plus_original_correction_TFLOP': (2 * N * gh * D * (R + F + 32)) / 1e12,
        'hit_real_fold_if_decode_cast_is_removed_TFLOP': (2 * N * gh * D * (R + 2 * F)) / 1e12,
        'C64_hit_decode_plus_original_correction_TFLOP': (2 * N * gh * D * (64 + 32)) / 1e12,
        'C64_anchor_encode_TFLOP': 2 * N * gh * D * 64 / 1e12,
        'exclusions': ['current selected attention and feature projection shared with baseline', 'teacher', 'P fit', 'small per-head solves/composition', 'layout and packing', 'quantization/reconstruction casts', 'matrix eigensolve for offline frozen U', 'allocation and memory bandwidth', 'all other model modules'],
        'important': 'Fused real-arithmetic factorization changes BF16 cast locations unless explicitly retained. Counts do not certify production equivalence or wall-clock gain.'
    }
    report = {
        'status': 'PASS_CPU_MATHEMATICAL_WITNESSES',
        'evidence_scope': 'Real frozen CAL channel reader; synthetic A, C, current features, labels and errors. No Wan C/A correlation measurement; no new forward, video, or GPU run.',
        'seed': 20261129,
        'cal_sources': cal_sources,
        'cal_inputs': [{'path': str(p.relative_to(args.cal_root)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
        'reader_shape': list(reader.shape),
        'synthetic_results': results,
        'downstream_order_counterexample': {
            'bare_defect_before': norm(raw), 'bare_defect_after': norm(residual),
            'recovery_defect_before': norm(original_after), 'recovery_defect_after': norm(changed_after),
            'meaning': 'An orthogonal row projection can reduce raw C error yet increase the recovered output error, even with full-rank probe design.'
        },
        'static_cost': cost,
        'remaining_real_evidence': ['full-token A^T A and A^T C per low layer/head', 'held-out C and X or fixed-input readout action sufficient to measure recovery error', 'actual production casts, peak memory, build+hit timing'],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
