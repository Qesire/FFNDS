#!/usr/bin/env python3
"""Independent CPU checks for the closed-form joint-strength candidate.

All features/targets are synthetic. The script removes P rows explicitly and
refits by np.linalg.solve to check the Cholesky/PRESS implementation. No model
forward, BF16 runtime or new quality/timing result is represented by this file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from joint_strength import fit_joint_strength, recover


def maxabs(value):
    return float(np.max(np.abs(value)))


def ridge(x, target, alpha):
    return np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ target)


def brute_loo(xp, r, q, eta, alpha):
    out = []
    for i in range(len(xp)):
        keep = np.arange(len(xp)) != i
        gamma_r = ridge(xp[keep], r[keep], alpha)
        gamma_q = ridge(xp[keep], q[keep], alpha)
        out.append(r[i] + q[i] - xp[i] @ (gamma_r + eta * gamma_q))
    return np.asarray(out)


def main():
    rng = np.random.default_rng(20261129)
    n, p, k, d, alpha = 512, 64, 32, 128, 6.4
    x = np.c_[np.ones(n), .3 * rng.normal(size=(n, k-1))]
    probes = np.arange(p)
    xp = x[probes]
    codec = xp @ rng.normal(size=(k, d)) + .03 * rng.normal(size=(p, d))
    temporal = -1.4 * codec + .01 * rng.normal(size=(p, d))
    coef, details = fit_joint_strength(xp, temporal, codec, alpha=alpha)
    eta = details['eta']
    brute = brute_loo(xp, temporal, codec, eta, alpha)
    gr, gq = ridge(xp, temporal, alpha), ridge(xp, codec, alpha)
    errors = {
        'analytic_vs_64_deleted_refits_maxabs': maxabs(brute-details['joint_loo_residual']),
        'coefficient_vs_independent_solve_maxabs': maxabs(coef-(gr+eta*gq)),
        'sidecar_endpoint_loo_maxabs': maxabs(brute_loo(xp, temporal, codec, 0, alpha)
            - (details['temporal_loo_residual'] + codec)),
        'decoded_endpoint_loo_maxabs': maxabs(brute_loo(xp, temporal, codec, 1, alpha)
            - (details['temporal_loo_residual'] + codec - details['codec_loo_prediction'])),
    }
    assert 0 < eta < 1, eta
    # Direct scalar minimization from independently refitted LOO predictions.
    brute_side = brute_loo(xp, temporal, codec, 0, alpha)
    brute_decoded = brute_loo(xp, temporal, codec, 1, alpha)
    brute_direction = brute_side-brute_decoded
    brute_eta = float(np.clip(np.sum(brute_side*brute_direction)
                              / np.sum(brute_direction**2), 0, 1))
    errors['closed_eta_vs_deleted_refits_abs'] = abs(eta-brute_eta)
    selected_score = details['joint_press_mse']
    polynomial = details['press_mse_polynomial']
    evaluate = lambda e: (polynomial['eta_squared']*e*e
                          + polynomial['eta_linear']*e+polynomial['constant'])
    errors['quadratic_score_selected_abs'] = abs(evaluate(eta)-selected_score)
    errors['quadratic_score_sidecar_abs'] = abs(evaluate(0)-details['sidecar_press_mse'])
    errors['quadratic_score_decoded_abs'] = abs(evaluate(1)-details['decoded_press_mse'])
    assert selected_score <= min(details['sidecar_press_mse'], details['decoded_press_mse']) + 1e-13
    # Sampling is a check of this closed form, not an algorithmic search grid.
    checked_etas = np.linspace(0, 1, 101)
    for e in checked_etas:
        score = np.mean((brute_side-e*brute_direction)**2)
        assert selected_score <= score + 1e-13

    # Exact r=-q cancellation is retained: the chosen full-data coefficient
    # vanishes. This does not rely on a channel/feature signal assumption.
    cancel_coef, cancel = fit_joint_strength(xp, -codec, codec, alpha=alpha)
    errors['exact_cancellation_eta_minus_one_abs'] = abs(cancel['eta']-1)
    errors['exact_cancellation_full_readout_maxabs'] = maxabs(x@cancel_coef)

    # q=0 makes all LOO codec predictions zero; retain eta=1 deterministically.
    zero_coef, zero = fit_joint_strength(xp, temporal, np.zeros_like(codec), alpha=alpha)
    assert zero['eta'] == 1 and zero['codec_loo_prediction_zero']
    errors['zero_codec_equals_original_ridge_maxabs'] = maxabs(zero_coef-gr)

    # A stronger degeneracy: each row owns an independent feature, so its
    # target cannot be predicted after deletion although q itself is nonzero.
    eye = np.eye(8)
    q_eye = rng.normal(size=(8, 5))
    _, zero_prediction = fit_joint_strength(eye, np.zeros_like(q_eye), q_eye, alpha=1.0)
    # Floating arithmetic may leave a roundoff-size direction. The scores
    # must remain equal even when the exact-zero branch is not taken.
    errors['nonzero_q_zero_loo_prediction_maxabs'] = maxabs(zero_prediction['codec_loo_prediction'])
    errors['zero_prediction_endpoint_score_difference_abs'] = abs(
        zero_prediction['sidecar_press_mse']-zero_prediction['decoded_press_mse'])

    # Ridge with positive alpha is valid for rank-deficient feature designs.
    deficient = xp.copy()
    deficient[:, -1] = deficient[:, -2]
    deficient_coef, deficient_detail = fit_joint_strength(deficient, temporal, codec, alpha=alpha)
    deficient_brute = brute_loo(deficient, temporal, codec, deficient_detail['eta'], alpha)
    errors['rank_deficient_loo_vs_64_refits_maxabs'] = maxabs(
        deficient_brute-deficient_detail['joint_loo_residual'])
    assert np.linalg.matrix_rank(deficient) == k-1
    assert deficient_detail['joint_press_mse'] <= min(
        deficient_detail['sidecar_press_mse'], deficient_detail['decoded_press_mse'])+1e-13

    # Real mass-centered wrapper, including signed rho and an inactive sigma.
    selected = rng.normal(size=(n, d))
    rho = rng.uniform(-.1, .4, size=(n, 1))
    mean = rng.normal(size=(1, d))
    sigma = rng.uniform(.1, 2, size=(1, d))
    sigma[0, 0] = 0
    c = rng.normal(size=(n, d))
    chat = c + .03*rng.normal(size=(n, d))
    teacher = rng.normal(size=(p, d))
    scale_r = 1.7
    out, wrapper_coef, wrapper = recover(x, probes, selected, rho, mean, sigma,
        chat, c[probes], teacher, scale_r=scale_r, alpha=alpha)
    qbase = (1-rho)*selected+rho*mean
    r = (teacher-(qbase+c*sigma)[probes])/scale_r
    q = ((c-chat)*sigma)[probes]/scale_r
    side_coef, decoded_coef = ridge(xp, r, alpha), ridge(xp, r+q, alpha)
    side = qbase+chat*sigma+scale_r*x@side_coef
    decoded = qbase+chat*sigma+scale_r*x@decoded_coef
    expected = side+wrapper['eta']*(decoded-side)
    expected[probes] = teacher
    errors['wrapper_interpolates_endpoints_real_maxabs'] = maxabs(out-expected)
    errors['wrapper_native_probe_overwrite_maxabs'] = maxabs(out[probes]-teacher)
    errors['zero_sigma_codec_coefficient_maxabs'] = maxabs(wrapper['codec_coefficient'][:, 0])

    # Wider explicit range allows >1 and is still selected without a grid.
    _, wide = fit_joint_strength(xp, np.zeros_like(codec), codec,
                                alpha=alpha, bounds=(0.0, 4.0))
    assert wide['eta'] > 1
    assert wide['joint_press_mse'] <= min(wide['sidecar_press_mse'], wide['decoded_press_mse'])+1e-13

    # eta is one scalar gain at fixed alpha; beta changes spectral shrinkage
    # independently in each Gram eigendirection. These are different families.
    orthogonal = np.linalg.qr(rng.normal(size=(p, 2)))[0]
    spectral_x = orthogonal*np.array([1.0, 3.0])
    spectral_q = spectral_x@np.eye(2)
    beta = alpha/4
    at_alpha = ridge(spectral_x, spectral_q, alpha)
    at_beta = ridge(spectral_x, spectral_q, beta)
    best_scalar = float(np.sum(at_alpha*at_beta)/np.sum(at_alpha**2))
    scalar_gap = float(np.linalg.norm(at_beta-best_scalar*at_alpha))
    assert scalar_gap > .01
    at_zero = np.linalg.lstsq(spectral_x, spectral_q, rcond=None)[0]
    _, restricted = fit_joint_strength(spectral_x, np.zeros_like(spectral_q), spectral_q,
                                      alpha=alpha)
    default_error = float(np.linalg.norm(spectral_q-spectral_x@(
        restricted['eta']*restricted['codec_coefficient'])))
    zero_beta_error = float(np.linalg.norm(spectral_q-spectral_x@at_zero))
    assert default_error > .1 and zero_beta_error < 1e-12

    assert max(errors.values()) < 2e-10, errors
    here = Path(__file__).resolve().parent
    certificate = {
        'status': 'PASS_CLOSED_FORM_JOINT_STRENGTH_CPU',
        'evidence_kind': 'SYNTHETIC_ALGEBRA_NOT_WAN_OR_GPU_RESULT',
        'seed': 20261129,
        'axes': {'token_rows': n, 'probes': p, 'features': k, 'channels': d},
        'alpha': alpha, 'default_strength_interval': [0.0, 1.0],
        'identity_errors': errors,
        'interior_example': {
            'eta': eta, 'joint_press_mse': selected_score,
            'press_mse_polynomial': polynomial,
            'sidecar_press_mse': details['sidecar_press_mse'],
            'decoded_press_mse': details['decoded_press_mse'],
            'scope': 'same P rows and fixed features/target construction; no non-P guarantee'},
        'rank_deficient_design': {'rank': int(np.linalg.matrix_rank(deficient)),
            'eta': deficient_detail['eta'], 'valid_due_to_positive_alpha': True},
        'zero_codec_tie_eta': zero['eta'],
        'exact_cancellation_eta': cancel['eta'],
        'explicit_wider_interval': {'bounds': [0.0, 4.0], 'eta': wide['eta'],
                                   'joint_press_mse': wide['joint_press_mse']},
        'difference_from_separate_beta': {
            'gram_eigenvalues': [1.0, 9.0], 'alpha': alpha, 'beta': beta,
            'spectral_gain_ratios': [(v+alpha)/(v+beta) for v in [1.0, 9.0]],
            'best_scalar_coefficient_gap': scalar_gap,
            'structured_defect_default_eta_residual': default_error,
            'structured_defect_beta_zero_residual': zero_beta_error,
            'meaning': 'One scalar is simpler but does not reproduce general beta-dependent spectral shrinkage.'},
        'fixed_conditions': [
            'features and target construction are fixed during probe deletion',
            'alpha=6.4 remains fixed when refitting on 63 rows',
            'decoded base is fixed; only the codec recovery coefficient is scaled',
            'the held-out row receives no final native overwrite',
            'real arithmetic model does not skip or certify production BF16 casts'],
        'remaining_evidence': ['same-input non-P/tail replay', 'closed-loop generated videos',
                               'production FP32/BF16 numerical behavior and measured cost'],
        'source_sha256': {name: hashlib.sha256((here/name).read_bytes()).hexdigest()
                          for name in ['joint_strength.py', 'verify_joint_strength.py']},
    }
    (here/'CERTIFICATES.json').write_text(json.dumps(certificate, ensure_ascii=False,
                                                  indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': certificate['status'], 'max_identity_error': max(errors.values()),
                      'interior_example': certificate['interior_example'],
                      'different_beta_scalar_gap': scalar_gap}, indent=2))


if __name__ == '__main__':
    main()
