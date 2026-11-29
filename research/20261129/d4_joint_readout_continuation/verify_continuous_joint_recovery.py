#!/usr/bin/env python3
"""Independent explicit-LOO checks for a D4 recovery construction.

Synthetic CPU evidence only.  Does not run Wan, a GPU kernel, or a video.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from continuous_joint_recovery import choose_eta_joint_press, recover


ROOT = Path(__file__).resolve().parent


def direct_fit(x, y, alpha):
    # Independent fit: no exported helper from the tested candidate is used.
    return np.linalg.lstsq(np.concatenate((x, np.sqrt(alpha) * np.eye(x.shape[1]))),
                          np.concatenate((y, np.zeros((x.shape[1], y.shape[1])))),
                          rcond=None)[0]


def explicit_loo(x, r, q, alpha):
    a, b = [], []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        rr = direct_fit(x[keep], r[keep], alpha)
        qq = direct_fit(x[keep], q[keep], alpha)
        a.append(r[i] + q[i] - x[i] @ rr)
        b.append(x[i] @ qq)
    return np.asarray(a), np.asarray(b)


def maxabs(x):
    return float(np.max(np.abs(x)))


def main():
    rng = np.random.default_rng(202611291)
    n, p, k, d = 257, 64, 32, 128
    probes = np.sort(rng.choice(n, p, replace=False))
    x = np.c_[np.ones(n), .4 * rng.normal(size=(n, k - 1))]
    alpha = 6.4
    exact = rng.normal(size=(n, d))
    sigma = np.exp(.2 * rng.normal(size=(1, d)))
    sigma[0, 0] = 0.0
    selected = rng.normal(size=(n, d))
    rho = rng.uniform(-.1, .3, size=(n, 1))
    mean = rng.normal(size=(1, d))
    base_exact = (1 - rho) * selected + rho * mean + exact * sigma
    decoded = exact + .06 * rng.normal(size=(n, d))
    base_decoded = (1 - rho) * selected + rho * mean + decoded * sigma
    truth_p = base_exact[probes] + .1 * rng.normal(size=(p, d))
    cases = {}
    errors = {}
    for name, xx in (("full_rank", x), ("rank_deficient", x.copy())):
        if name == "rank_deficient":
            xx[:, -1] = xx[:, 3] - .7 * xx[:, 5]
        r = (truth_p - base_exact[probes]) / 1.7
        q = ((exact[probes] - decoded[probes]) * sigma) / 1.7
        eta, coefficient, details = choose_eta_joint_press(
            xx[probes], r, q, alpha=alpha)
        a, b = explicit_loo(xx[probes], r, q, alpha)
        brute_eta = float(np.clip(np.sum(a * b) / np.sum(b * b), 0, 1))
        brute_score = float(np.mean((a - brute_eta * b) ** 2))
        errors[name + "_eta_vs_explicit_refits"] = abs(eta - brute_eta)
        errors[name + "_press_vs_explicit_refits"] = abs(details["joint_press_mse"] - brute_score)
        errors[name + "_loo_residual_vs_explicit_refits"] = maxabs(details["joint_loo_residual"] - (a - eta * b))
        assert brute_score <= min(float(np.mean(a * a)), float(np.mean((a-b)**2))) + 1e-14
        direct_r = direct_fit(xx[probes], r, alpha)
        direct_q = direct_fit(xx[probes], q, alpha)
        errors[name + "_combined_coefficient"] = maxabs(coefficient - (direct_r + eta * direct_q))
        errors[name + "_single_readout_identity"] = maxabs(xx @ coefficient - (xx @ direct_r + eta * (xx @ direct_q)))
        # Independent endpoint comparison in physical output units.
        sidecar = base_decoded + 1.7 * xx @ direct_fit(xx[probes], (truth_p-base_exact[probes])/1.7, alpha)
        decoded_ref = base_decoded + 1.7 * xx @ direct_fit(xx[probes], (truth_p-base_decoded[probes])/1.7, alpha)
        for endpoint, expected in ((0.0, sidecar), (1.0, decoded_ref)):
            got = base_decoded + 1.7 * xx @ (details["original_coefficient"] + endpoint * details["codec_coefficient"])
            errors[name + f"_endpoint_{endpoint}"] = maxabs(got - expected)
        out, chosen, info = recover(xx, probes, base_decoded, r, q,
            truth_p=truth_p, scale_r=1.7, alpha=alpha)
        assert np.array_equal(out[probes], truth_p)
        cases[name] = {"eta": chosen, "press_mse": info["joint_press_mse"],
            "sidecar_press_mse": info["sidecar_press_mse"],
            "decoded_press_mse": info["decoded_press_mse"],
            "final_probes_exact": True}

    # Scaling the normalization changes neither eta nor physical output.
    outputs, etas = [], []
    for scale_r in (.17, 1.7, 17.0):
        r = (truth_p-base_exact[probes])/scale_r
        q = ((exact[probes]-decoded[probes])*sigma)/scale_r
        out, eta, _ = recover(x, probes, base_decoded, r, q,
                             truth_p=truth_p, scale_r=scale_r)
        outputs.append(out)
        etas.append(eta)
    errors["scale_r_output_invariance"] = max(maxabs(o-outputs[0]) for o in outputs)
    errors["scale_r_eta_invariance"] = max(abs(e-etas[0]) for e in etas)

    q = x[probes] @ rng.normal(size=(k, d))
    eta, coef, cancellation = choose_eta_joint_press(x[probes], -q, q)
    errors["cancellation_coefficient_zero"] = maxabs(coef)
    assert abs(eta-1) < 1e-13
    cases["opposed_targets"] = {"eta": eta, "joint_press_mse": cancellation["joint_press_mse"],
        "sidecar_press_mse": cancellation["sidecar_press_mse"],
        "decoded_press_mse": cancellation["decoded_press_mse"]}

    # Construct an interior optimum to check the actual continuous solution.
    # This is a mathematical witness, not fitted Wan data.
    xp = x[probes]
    hat = xp @ np.linalg.solve(xp.T @ xp + alpha*np.eye(k), xp.T)
    denominator = 1-np.diag(hat)
    q = rng.normal(size=(p, d))
    eq = (q-hat@q)/denominator[:, None]
    b = q-eq
    intended_eta = .37
    r = np.linalg.solve(np.eye(p)-hat, denominator[:, None]*(intended_eta*b-q))
    eta, _, interior = choose_eta_joint_press(xp, r, q)
    a_brute, b_brute = explicit_loo(xp, r, q, alpha)
    brute_eta = float(np.sum(a_brute*b_brute)/np.sum(b_brute*b_brute))
    errors["interior_eta_vs_intended"] = abs(eta-intended_eta)
    errors["interior_eta_vs_explicit_refits"] = abs(eta-brute_eta)
    errors["interior_loo_zero"] = maxabs(a_brute-eta*b_brute)
    assert interior["joint_press_mse"] < min(interior["sidecar_press_mse"], interior["decoded_press_mse"])
    cases["interior_optimum_witness"] = {"eta": eta,
        "joint_press_mse": interior["joint_press_mse"],
        "sidecar_press_mse": interior["sidecar_press_mse"],
        "decoded_press_mse": interior["decoded_press_mse"]}

    # If no codec correction direction is observable, all eta values are tied.
    eta, coef, degenerate = choose_eta_joint_press(x[probes], q, np.zeros_like(q))
    assert degenerate["degenerate_prediction_direction"] and eta == 1.0
    errors["zero_codec_unchanged_fit"] = maxabs(coef - direct_fit(x[probes], q, alpha))
    cases["zero_codec_direction"] = {"eta": eta, "tie_policy": "retain decoded endpoint", "degenerate": True}

    # Algebraic distinction from beta tuning: a scalar scales all spectral
    # modes equally, while changing beta changes their relative shrinkage.
    xp = x[probes]
    q = rng.normal(size=(p, d))
    ca = direct_fit(xp, q, alpha)
    cb = direct_fit(xp, q, alpha / 4)
    best_scalar = float(np.vdot(ca, cb).real / np.vdot(ca, ca).real)
    spectral_difference = float(np.linalg.norm(cb-best_scalar*ca)/np.linalg.norm(cb))
    assert spectral_difference > .01

    assert max(errors.values()) < 1e-10, errors
    report = {
        "status": "PASS_INDEPENDENT_SYNTHETIC_CPU_CERTIFICATES",
        "evidence_kind": "NUMPY_FLOAT64_NO_WAN_ACTIVATIONS_NO_GPU_NO_VIDEO",
        "seed": 202611291,
        "candidate_sha256": hashlib.sha256((ROOT/"continuous_joint_recovery.py").read_bytes()).hexdigest(),
        "shape": {"tokens": n, "P": p, "features": k, "channels": d},
        "alpha_frozen": alpha,
        "max_identity_error": max(errors.values()), "identity_errors": errors,
        "cases": cases,
        "beta_not_scalar_mixing": {"beta": alpha/4, "best_unconstrained_scalar": best_scalar,
                                   "coefficient_relative_difference": spectral_difference},
        "boundaries": ["PRESS minimum is a selection statistic, not an unbiased new test estimate",
            "P row coverage and native-output metric do not determine H or video ranking",
            "Endpoint and convex-risk identities precede BF16 final output cast",
            "eta in [0,1] does not include weaker-than-alpha spectral penalties",
            "One native P call, one full X readout; extra small RHS and retained exact C_P remain real costs"]}
    (ROOT/"CONTINUOUS_RECOVERY_CERTIFICATES.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
