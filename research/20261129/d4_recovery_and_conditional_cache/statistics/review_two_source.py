#!/usr/bin/env python3
"""Independent CPU review, including a cancellation counterexample.

No model run. Outputs stay in statistics/. Imports the candidate but computes
joint PRESS independently and compares it to explicit leave-one-row-out fits.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CANDIDATE = ROOT.parent / 'methods' / 'two_source_recovery.py'
spec = importlib.util.spec_from_file_location('reviewed_two_source', CANDIDATE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fit(x, y, penalty):
    if np.isposinf(penalty):
        return np.zeros((x.shape[1], y.shape[1]))
    if penalty == 0:
        return np.linalg.lstsq(x, y, rcond=None)[0]
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def hat(x, penalty):
    if np.isposinf(penalty):
        return np.zeros((len(x), len(x)))
    if penalty == 0:
        return x @ np.linalg.pinv(x)
    return x @ np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T)


def joint_press(x, r, delta, alpha, betas):
    ha = hat(x, alpha)
    first = (r - ha @ r) / (1 - np.diag(ha))[:, None]
    scores = []
    for beta in betas:
        hb = hat(x, beta)
        second = (delta - hb @ delta) / (1 - np.diag(hb))[:, None]
        scores.append(float(np.mean((first + second) ** 2)))
    return scores


def brute_joint_press(x, r, delta, alpha, betas):
    scores = []
    for beta in betas:
        residual = []
        for row in range(len(x)):
            keep = np.arange(len(x)) != row
            coefficient = fit(x[keep], r[keep], alpha) + fit(x[keep], delta[keep], beta)
            residual.append(r[row] + delta[row] - x[row] @ coefficient)
        scores.append(float(np.mean(np.asarray(residual) ** 2)))
    return scores


def serial_beta(v):
    return 'infinity' if np.isposinf(v) else float(v)


def main():
    rng = np.random.default_rng(7718)
    n, p, k, d = 160, 64, 32, 128
    x = np.column_stack([np.ones(n), .3 * rng.normal(size=(n, k - 1))])
    probes, nonprobe = np.arange(p), np.arange(p, n)
    xp = x[probes]
    selected = rng.normal(size=(n, d))
    rho = rng.uniform(-.1, .3, size=(n, 1))
    mu = rng.normal(size=(1, d))
    sigma = rng.uniform(.2, 2, size=(1, d))
    sigma[0, 0] = 0
    c = rng.normal(size=(n, d))
    chat = c + .1 * rng.normal(size=(n, d))
    truth = rng.normal(size=(p, d))
    alpha, beta = 6.4, 1.6
    betas = [0, .4, 1.6, 6.4, 25.6, float('inf')]
    outputs, codec_press_betas = [], []
    for scale_r in [.17, 1.7, 17]:
        out, _, detail = m.recover(x, probes, selected, rho, mu, sigma,
            chat, c[probes], truth, scale_r=scale_r, alpha=alpha, beta=beta)
        outputs.append(out)
        b, _ = m.choose_beta_press(xp, detail['codec_target'], betas)
        codec_press_betas.append(serial_beta(b))
    scale_error = max(float(np.max(np.abs(a - outputs[0]))) for a in outputs)

    # Opposite targets: the decoded truth is zero, while exact C = X W.
    w = rng.normal(size=(k, d))
    exact = x @ w
    z, zp = np.zeros((n, d)), np.zeros((p, d))
    mu0, one, rho0 = np.zeros((1, d)), np.ones((1, d)), np.zeros((n, 1))
    oa, _, da = m.recover(x, probes, z, rho0, mu0, one, z, exact[probes], zp,
                           alpha=alpha, beta=alpha)
    o0, _, d0 = m.recover(x, probes, z, rho0, mu0, one, z, exact[probes], zp,
                           alpha=alpha, beta=0)
    cb, cr = m.choose_beta_press(xp, d0['codec_target'], betas)
    joint = joint_press(xp, d0['temporal_target'], d0['codec_target'], alpha, betas)
    brute = brute_joint_press(xp, d0['temporal_target'], d0['codec_target'], alpha, betas)
    r_random, q_random = rng.normal(size=(p, d)), rng.normal(size=(p, d))
    random_joint = joint_press(xp, r_random, q_random, alpha, betas)
    random_brute = brute_joint_press(xp, r_random, q_random, alpha, betas)
    selected_joint, candidate_joint_records = m.choose_beta_joint_press(
        xp, d0['temporal_target'], d0['codec_target'], betas, alpha=alpha)
    _, candidate_random_records = m.choose_beta_joint_press(
        xp, r_random, q_random, betas, alpha=alpha)
    candidate_formula_error = max(
        float(np.max(np.abs(np.asarray(joint) - [v['joint_press_mse'] for v in candidate_joint_records]))),
        float(np.max(np.abs(np.asarray(random_joint) - [v['joint_press_mse'] for v in candidate_random_records]))))
    max_press_difference = max(float(np.max(np.abs(np.asarray(joint) - brute))),
        float(np.max(np.abs(np.asarray(random_joint) - random_brute))))
    assert scale_error < 1e-10 and max_press_difference < 1e-10
    assert candidate_formula_error < 1e-10 and selected_joint == alpha
    assert betas[int(np.argmin(joint))] == alpha

    # Report a boundary rather than change the candidate's implementation.
    try:
        with np.errstate(invalid='ignore', divide='ignore'):
            oi, _, _ = m.recover(x, probes, selected, rho, mu, sigma, chat,
                c[probes], truth, scale_r=float('inf'), alpha=alpha, beta=beta)
        validation = {'positive_infinity_rejected': False,
                      'nonprobe_nan_count': int(np.isnan(oi[nonprobe]).sum())}
    except ValueError:
        validation = {'positive_infinity_rejected': True}

    result = {
        'evidence_kind': 'INDEPENDENT_CPU_SYNTHETIC_REVIEW_NOT_MODEL_EVIDENCE',
        'candidate_sha256': hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
        'scale_r_invariance_max_abs': scale_error,
        'codec_press_selected_beta_by_scale_r': codec_press_betas,
        'signed_rho_values_included': True,
        'joint_press_vs_explicit_64_refits_max_abs': max_press_difference,
        'candidate_joint_press_vs_independent_formula_max_abs': candidate_formula_error,
        'opposing_rhs_construction': {
            'R_temporal_plus_Q_max_abs': float(np.max(np.abs(d0['temporal_target'] + d0['codec_target']))),
            'beta_alpha_nonprobe_rmse_to_known_zero_truth': float(np.sqrt(np.mean(oa[nonprobe] ** 2))),
            'beta_zero_nonprobe_rmse_to_known_zero_truth': float(np.sqrt(np.mean(o0[nonprobe] ** 2))),
            'codec_only_press_selected_beta': serial_beta(cb),
            'codec_only_beta_zero_press_mse': cr[0]['press_mse'],
            'joint_press_selected_beta': serial_beta(betas[int(np.argmin(joint))]),
            'joint_press_scores': [{'beta': serial_beta(b), 'mse': v} for b, v in zip(betas, joint)],
            'final_P_exact_for_both': bool(np.array_equal(oa[probes], zp) and np.array_equal(o0[probes], zp)),
            'scope': 'Counterexample to codec-only selection as total-error objective. Joint PRESS includes cancellation and selects alpha. Not evidence of real-model failure.'},
        'nonfinite_scale_r_validation': validation}
    (ROOT / 'METHOD_REVIEW_CHECKS.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
