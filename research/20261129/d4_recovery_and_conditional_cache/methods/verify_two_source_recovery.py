#!/usr/bin/env python3
"""Independent algebraic checks; synthetic tensors, native D4 axis sizes.

These certify identities, costs and a separating construction. They report no
new model video score, observed speedup, or real activation recoverability.
"""
import json
from pathlib import Path

import numpy as np

from two_source_recovery import choose_beta_joint_press, choose_beta_press, fit_two_sources, recover


def maxabs(x):
    return float(np.max(np.abs(x)))


def direct_fit(xp, target, penalty):
    if np.isposinf(penalty):
        return np.zeros((xp.shape[1], target.shape[1]))
    return np.linalg.solve(xp.T @ xp + penalty * np.eye(xp.shape[1]), xp.T @ target)


def main():
    rng = np.random.default_rng(20261129)
    n, p, k, d, r = 512, 64, 32, 128, 64
    probes = np.arange(p)
    nonprobe = np.arange(p, n)
    x = np.column_stack((np.ones(n), .3 * rng.normal(size=(n, k - 1))))
    xp = x[probes]
    selected = rng.normal(size=(n, d))
    rho = rng.uniform(.02, .3, size=(n, 1))
    mean = .2 * rng.normal(size=(1, d))
    sigma = rng.uniform(.2, 2, size=(1, d))
    sigma[0, 0] = 0  # Current inactive channel must remain harmless.
    c = rng.normal(size=(n, d))
    basis = np.linalg.qr(rng.normal(size=(d, r)))[0]
    chat = (c @ basis) @ basis.T
    truth = rng.normal(size=(p, d))
    alpha, scale_r = 6.4, 1.7
    s = (1 - rho) * selected + rho * mean
    base = s + chat * sigma
    fullbase = s + c * sigma
    b_side = direct_fit(xp, (truth - fullbase[probes]) / scale_r, alpha)
    b_dec = direct_fit(xp, (truth - base[probes]) / scale_r, alpha)
    side = base + scale_r * x @ b_side
    dec = base + scale_r * x @ b_dec
    side[probes] = truth
    dec[probes] = truth
    out_a, coeff_a, detail = recover(x, probes, selected, rho, mean, sigma,
        chat, c[probes], truth, scale_r=scale_r, alpha=alpha, beta=alpha)
    out_i, _, _ = recover(x, probes, selected, rho, mean, sigma,
        chat, c[probes], truth, scale_r=scale_r, alpha=alpha, beta=float("inf"))
    k_lift = x @ np.linalg.solve(xp.T @ xp + alpha * np.eye(k), xp.T)
    delta = (c - chat) * sigma
    identity = k_lift @ delta[probes]
    identity[probes] = 0
    errors = {
        "beta_alpha_equals_decoded_max_abs": maxabs(out_a - dec),
        "beta_infinity_equals_sidecar_max_abs": maxabs(out_i - side),
        "decoded_minus_sidecar_identity_max_abs": maxabs(dec - side - identity),
        "final_probe_overwrite_max_abs": maxabs(out_a[probes] - truth),
        "inactive_channel_codec_target_max_abs": maxabs(detail["codec_target"][:, 0]),
        "one_readout_coefficient_addition_max_abs": maxabs(
            x @ coeff_a - (x @ detail["temporal_coefficient"] + x @ detail["codec_coefficient"]))
    }

    # Exact rank-k codec-defect cancellation on the common input, independent
    # of the temporal RHS. alpha remains 6.4; only codec beta is set to zero.
    w = rng.normal(size=(k, d))
    structured = x @ w
    temporal = rng.normal(size=(p, d))
    zero = np.zeros_like(temporal)
    bt = direct_fit(xp, temporal, alpha)
    b0, _ = fit_two_sources(xp, temporal, structured[probes], alpha=alpha, beta=0)
    ba, _ = fit_two_sources(xp, temporal, structured[probes], alpha=alpha, beta=alpha)
    residual_zero = structured - x @ (b0 - bt)
    residual_alpha = structured - x @ (ba - bt)
    shrink_expected = alpha * x @ np.linalg.solve(xp.T @ xp + alpha * np.eye(k), w)
    errors["structured_codec_beta_zero_max_abs"] = maxabs(residual_zero)
    errors["ridge_shrink_identity_max_abs"] = maxabs(residual_alpha - shrink_expected)

    # Independent brute-force LOO comparison. Beta candidates are explicit;
    # this checks the selection algorithm, not real-video performance.
    targets = .03 * rng.normal(size=(p, d)) + .3 * structured[probes]
    betas = [alpha / 16, alpha / 4, alpha, 4 * alpha, 16 * alpha, float("inf")]
    beta, records = choose_beta_press(xp, targets, betas)
    brute = []
    for penalty in betas:
        residual = []
        for row in range(p):
            keep = np.arange(p) != row
            fit = direct_fit(xp[keep], targets[keep], penalty)
            residual.append(targets[row] - xp[row] @ fit)
        brute.append(float(np.mean(np.asarray(residual) ** 2)))
    errors["analytic_press_vs_64_refits_max_abs"] = maxabs(
        np.asarray(brute) - np.asarray([v["press_mse"] for v in records]))

    # The deployment candidate uses joint PRESS, not codec-only PRESS, because
    # native temporal error and codec error can be correlated or cancel.
    joint_beta, joint_records = choose_beta_joint_press(xp, temporal, targets, betas, alpha=alpha)
    joint_brute = []
    for penalty in betas:
        residual = []
        for row in range(p):
            keep = np.arange(p) != row
            fit = (direct_fit(xp[keep], temporal[keep], alpha) +
                   direct_fit(xp[keep], targets[keep], penalty))
            residual.append(temporal[row] + targets[row] - xp[row] @ fit)
        joint_brute.append(float(np.mean(np.asarray(residual) ** 2)))
    errors["joint_press_vs_64_refits_max_abs"] = maxabs(
        np.asarray(joint_brute) - np.asarray([v["joint_press_mse"] for v in joint_records]))
    cancellation_beta, cancellation_records = choose_beta_joint_press(
        xp, -structured[probes], structured[probes], betas, alpha=alpha)
    cancel_coef_a, _ = fit_two_sources(xp, -structured[probes], structured[probes],
                                      alpha=alpha, beta=alpha)
    cancel_coef_0, _ = fit_two_sources(xp, -structured[probes], structured[probes],
                                      alpha=alpha, beta=0)
    errors["joint_press_preserves_exact_cancellation_max_abs"] = maxabs(x @ cancel_coef_a)
    assert cancellation_beta == alpha

    # A channel direction discarded by C64 and invisible to P. Two histories
    # have the same C64 code, sidecar and current observables, yet differ on H.
    v = rng.normal(size=d)
    v = v - basis @ (basis.T @ v)
    v /= np.linalg.norm(v)
    u = rng.normal(size=n)
    u[probes] = 0
    invisible = u[:, None] * v[None, :]
    errors["collision_same_c64_code_max_abs"] = maxabs(invisible @ basis)
    errors["collision_same_probe_history_max_abs"] = maxabs(invisible[probes])
    correction = k_lift @ invisible[probes]
    errors["collision_no_probe_recovery_max_abs"] = maxabs(correction)

    assert all(value < 2e-10 for value in errors.values()), errors
    result = {
        "status": "PASS_ALGEBRA_AND_CPU_REFERENCE",
        "evidence_kind": "SYNTHETIC_NUMERICAL_CERTIFICATE_NOT_MODEL_RUN",
        "seed": 20261129, "dtype": "float64",
        "axes": {"token_rows": n, "probes": p, "features_with_bias": k,
                 "output_channels": d, "c64_channels": r},
        "native_deployment_geometry": {"tokens": 31668, "heads": 40, "layers": 40},
        "alpha": alpha, "scale_r": scale_r, "identity_errors": errors,
        "structured_defect": {
            "beta_zero_residual_relative_l2": float(np.linalg.norm(residual_zero[nonprobe]) /
                                                     np.linalg.norm(structured[nonprobe])),
            "beta_alpha_residual_relative_l2": float(np.linalg.norm(residual_alpha[nonprobe]) /
                                                      np.linalg.norm(structured[nonprobe])),
            "condition": "defect lies in col(X); X_P full column rank; common current input"
        },
        "press": {"selected_beta": beta,
                  "candidates": [{**v, "beta": "infinity" if np.isinf(v["beta"]) else v["beta"]}
                                 for v in records],
                  "scope": "codec defect prediction only; no claim of nonprobe/final-quality guarantee"},
        "joint_press": {"selected_beta_synthetic": joint_beta,
                        "candidates": [{**v, "beta": "infinity" if np.isinf(v["beta"]) else v["beta"]}
                                       for v in joint_records],
                        "selection_scope": "fixed candidate set; total native-output LOO loss; frozen alpha",
                        "nonprobe_and_video_status": "Requires independent H/tail and closed-loop evidence"},
        "temporal_codec_cancellation_witness": {
            "condition": "temporal_target=-codec_target; codec_target=X_P W",
            "joint_press_selects": cancellation_beta,
            "beta_alpha_output_error": float(np.linalg.norm(x @ cancel_coef_a)),
            "beta_zero_output_error": float(np.linalg.norm(x @ cancel_coef_0)),
            "meaning": "Correcting codec error alone can break a useful joint cancellation; joint PRESS preserves it here"
        },
        "rank64_information_collision": {
            "unseen_defect_frobenius": float(np.linalg.norm(invisible[nonprobe])),
            "same_code_and_same_exact_probe_sidecar": True,
            "interpretation": "P recovery cannot distinguish histories differing in this token/channel direction"
        },
        "deployment_status": "CPU_REFERENCE_ONLY_GPU_ROUNDING_KERNEL_TIMING_AND_QUALITY_PENDING"
    }
    out = Path(__file__).with_name("TWO_SOURCE_CERTIFICATES.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "max_identity_error": max(errors.values()),
                      "structured_defect": result["structured_defect"],
                      "selected_beta_synthetic": beta}, indent=2))


if __name__ == "__main__":
    main()
