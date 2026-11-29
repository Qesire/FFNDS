#!/usr/bin/env python3
"""Synthetic CPU witnesses for conditional decoder gauge and code quantization."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def bf16(x):
    value = np.asarray(x, dtype=np.float32)
    assert np.isfinite(value).all()
    bits = value.view(np.uint32)
    result = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return result.view(np.float32).astype(np.float64)


def maxabs(x):
    return float(np.max(np.abs(x)))


def norm(x):
    return float(np.linalg.norm(x))


def conditional_fit(a, c, z, u):
    base = z@u.T
    m = np.linalg.lstsq(a, c-base, rcond=None)[0]
    return base+a@m, m


def main():
    rng = np.random.default_rng(20261129)
    n, f, d, r = 257, 31, 128, 32
    a = bf16(rng.normal(size=(n, f)))
    # Generic gauge: no orthogonality assumption on U and no relation among
    # A, Z, M and B. The result is an exact real-arithmetic identity.
    u_generic = rng.normal(size=(d, r))
    z_generic = rng.normal(size=(n, r))
    m_generic = rng.normal(size=(f, d))
    b_generic = rng.normal(size=(f, r))
    ordinary = z_generic@u_generic.T+a@m_generic
    shifted = (z_generic-a@b_generic)@u_generic.T+a@(m_generic+b_generic@u_generic.T)
    errors = {'generic_gauge_maxabs': maxabs(ordinary-shifted)}

    # Favorable conditional structure, created rather than measured from Wan.
    # Keep C in float64 to isolate quantization introduced by the code itself;
    # A is BF16 and the tested decoder basis is also rounded to BF16 below.
    u = np.linalg.qr(rng.normal(size=(d, r)))[0]
    m_true = 8*rng.normal(size=(f, d))/np.sqrt(f)
    innovation = .1*rng.normal(size=(n, r))
    innovation -= a@np.linalg.lstsq(a, innovation, rcond=None)[0]
    c = a@m_true+innovation@u.T
    m0 = np.linalg.lstsq(a, c, rcond=None)[0]
    z = c@u
    m = m0-(m0@u)@u.T
    b = m0@u
    z_innov = z-a@b
    errors['innovation_code_identity_maxabs'] = maxabs(z_innov-(c-a@m0)@u)
    errors['innovation_predictor_identity_maxabs'] = maxabs(m+b@u.T-m0)
    errors['innovation_decode_identity_maxabs'] = maxabs(z@u.T+a@m-(z_innov@u.T+a@m0))
    errors['ideal_conditional_exact_reconstruction_maxabs'] = maxabs(c-(z_innov@u.T+a@m0))
    assert norm(z_innov) <= norm(z)+1e-10

    ub = bf16(u)
    raw_plain = c@ub
    raw_innov = raw_plain-a@(m0@ub)
    code_plain, code_innov = bf16(raw_plain), bf16(raw_innov)
    decoded_plain, m_plain = conditional_fit(a, c, code_plain, ub)
    decoded_innov, m_innov = conditional_fit(a, c, code_innov, ub)
    defect = c-code_innov@ub.T
    projection_error = defect-a@np.linalg.lstsq(a, defect, rcond=None)[0]
    errors['actual_code_refit_projection_identity_maxabs'] = maxabs((c-decoded_innov)-projection_error)
    # Independent contraction of the actual quantized RHS.
    rhs = a.T@c-(a.T@code_innov)@ub.T
    errors['actual_code_rhs_contraction_maxabs'] = maxabs(rhs-a.T@defect)
    quant_plain = norm(code_plain-raw_plain)
    quant_innov = norm(code_innov-raw_innov)
    assert quant_innov < quant_plain
    assert norm(c-decoded_innov) < norm(c-decoded_plain)

    # Orthogonal row projection need not reduce absmax, even globally.
    a_counter = np.array([[1.0], [2.0]])
    z_counter = np.array([[1.0], [-1.0]])
    after = z_counter-a_counter@np.linalg.lstsq(a_counter, z_counter, rcond=None)[0]
    errors['absmax_counterexample_values_maxabs'] = maxabs(after-np.array([[1.2],[-.6]]))
    assert norm(after) < norm(z_counter) and maxabs(after) > maxabs(z_counter)

    # A rank-one matrix can become full rank after elementwise BF16 rounding.
    rank_one = np.array([[1.0], [1.1]])@np.array([[1.0, 1.2]])
    rounded_rank_one = bf16(rank_one)
    assert np.linalg.matrix_rank(rank_one) == 1
    assert np.linalg.matrix_rank(rounded_rank_one) == 2
    rank_prefinal = int(np.linalg.matrix_rank(decoded_innov))
    assert rank_prefinal <= r+np.linalg.matrix_rank(a)
    assert max(errors.values()) < 1e-8, errors

    N, H, L, F, R, D = 31668, 40, 40, 31, 32, 128
    here = Path(__file__).resolve().parent
    result = {
        'status': 'PASS_CONDITIONAL_GAUGE_CPU',
        'evidence_kind': 'SYNTHETIC_ALGEBRA_AND_CODE_QUANTIZATION_NOT_WAN_RESULT',
        'seed': 20261129,
        'axes': {'tokens': n, 'A_features': f, 'channels': d, 'code_rank': r},
        'identity_errors': errors,
        'synthetic_favorable_example': {
            'construction': 'C=A M_true + a small rank32 innovation orthogonal to col(A)',
            'input_precision': 'A BF16; C float64 to isolate code quantization; U decoded as BF16',
            'plain_code_frobenius': norm(raw_plain),
            'innovation_code_frobenius': norm(raw_innov),
            'plain_code_absmax': maxabs(raw_plain),
            'innovation_code_absmax': maxabs(raw_innov),
            'plain_code_BF16_error_frobenius': quant_plain,
            'innovation_code_BF16_error_frobenius': quant_innov,
            'plain_decoder_refit_C_error_frobenius': norm(c-decoded_plain),
            'innovation_decoder_refit_C_error_frobenius': norm(c-decoded_innov),
            'plain_final_BF16_M_FP32_C_error_frobenius': norm(c-bf16(code_plain@ub.T+a@m_plain.astype(np.float32))),
            'innovation_final_BF16_M_FP32_C_error_frobenius': norm(c-bf16(code_innov@ub.T+a@m_innov.astype(np.float32))),
            'scope': 'One deliberately favorable synthetic relation; no claim about Wan A/C or final task quality'},
        'absmax_counterexample': {
            'A': a_counter.tolist(), 'Z': z_counter.tolist(), 'projected_Z': after.tolist(),
            'energy_before': norm(z_counter)**2, 'energy_after': norm(after)**2,
            'absmax_before': maxabs(z_counter), 'absmax_after': maxabs(after),
            'meaning': 'Lower global Frobenius energy does not ensure smaller absmax for any token group.'},
        'rank': {
            'prefinal_conditional_rank': rank_prefinal, 'upper_bound': r+int(np.linalg.matrix_rank(a)),
            'rank_one_before': rank_one.tolist(), 'rank_one_after_BF16': rounded_rank_one.tolist(),
            'rank_before': 1, 'rank_after': 2,
            'meaning': 'Rounding may raise algebraic rank but is deterministic from the same stored state.'},
        'production_shape_additional_cost': {
            'extra_full_token_A_M0U_TFLOP': 2*N*H*L*F*R/1e12,
            'extra_small_M0U_TFLOP': 2*H*L*F*D*R/1e12,
            'persistent_bytes_change': 0, 'hit_decoder_width_change': 0,
            'additional_operations': ['M0 RHS solve using the reusable A factorization',
                                      'two-stage write: fit M0 before emitting innovation code',
                                      'actual-code defect refit; casting, memory passes, workspace'],
            'timing_status': 'static arithmetic only; no GPU timing'},
        'source_sha256': {name: hashlib.sha256((here/name).read_bytes()).hexdigest()
                          for name in ['GAUGE.md', 'verify_gauge.py']},
    }
    (here/'CERTIFICATES.json').write_text(json.dumps(result, ensure_ascii=False,
                                                  indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': result['status'], 'max_identity_error': max(errors.values()),
                      'synthetic_favorable_example': result['synthetic_favorable_example'],
                      'additional_cost': result['production_shape_additional_cost']}, indent=2))


if __name__ == '__main__':
    main()
