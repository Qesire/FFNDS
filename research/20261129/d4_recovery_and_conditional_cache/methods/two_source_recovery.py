"""CPU reference for separating temporal drift from a known cache-codec defect.

One head: N token rows, p measured rows, k=32 features, d=128 output
channels. This is a research reference, not a GPU runtime implementation.
The existing recovery penalty is unchanged; codec correction has its own
penalty. All targets are expressed in the existing recovery's output units.
The name temporal_target is shorthand for the ORIGINAL base residual, which
also includes baseline transport/model error; it is not pure temporal drift.
"""
from __future__ import annotations

import numpy as np


def _spectral(xp: np.ndarray):
    xp = np.asarray(xp, dtype=np.float64)
    gram = xp.T @ xp
    eigenvalues, vectors = np.linalg.eigh(gram)
    tolerance = max(gram.shape) * np.finfo(np.float64).eps * max(
        float(eigenvalues[-1]), np.finfo(np.float64).tiny
    )
    return xp, np.maximum(eigenvalues, 0.0), vectors, tolerance


def _inverse(eigenvalues, penalty, tolerance):
    if penalty < 0 or np.isnan(penalty):
        raise ValueError("A nonnegative finite penalty or +infinity is required")
    if np.isposinf(penalty):
        return np.zeros_like(eigenvalues)
    if penalty == 0:
        return np.divide(1.0, eigenvalues, out=np.zeros_like(eigenvalues),
                         where=eigenvalues > tolerance)
    return 1.0 / (eigenvalues + penalty)


def fit_two_sources(xp, temporal_target, codec_target, *, alpha=6.4, beta=6.4):
    """Fit two RHS with different penalties and add their coefficients.

    Inputs temporal_target and codec_target are p x d. Their identities are
    respectively (truth_P - exact_base_P)/scale_r and
    (exact_C_P - decoded_C_P)*current_sigma/scale_r. alpha penalizes every
    coefficient, including the intercept, as in the frozen D4 implementation.
    """
    xp, ev, vectors, tol = _spectral(xp)
    rt = np.asarray(temporal_target, dtype=np.float64)
    rq = np.asarray(codec_target, dtype=np.float64)
    if rt.ndim != 2 or rq.shape != rt.shape or len(rt) != len(xp):
        raise ValueError("Targets must have the same p x d shape")
    projected_x = vectors.T @ xp.T
    bt = vectors @ (_inverse(ev, alpha, tol)[:, None] * (projected_x @ rt))
    bq = vectors @ (_inverse(ev, beta, tol)[:, None] * (projected_x @ rq))
    return bt + bq, {"temporal_coefficient": bt, "codec_coefficient": bq,
                     "gram_eigenvalues": ev, "rank_tolerance": tol}


def choose_beta_press(xp, codec_target, candidates, *, leverage_floor=1e-10):
    """Leave-one-probe-out codec prediction risk, without more native queries.

    This is an observable selection rule, not a guarantee for nonprobe tokens
    or final video quality. The candidates must be fixed before evaluation.
    """
    xp, ev, vectors, tol = _spectral(xp)
    target = np.asarray(codec_target, dtype=np.float64)
    if target.ndim != 2 or len(target) != len(xp):
        raise ValueError("codec_target must be p x d")
    if not candidates:
        raise ValueError("At least one beta is required")
    projected = xp @ vectors
    records = []
    for beta in candidates:
        inv = _inverse(ev, float(beta), tol)
        hat = (projected * inv) @ projected.T
        denominator = 1.0 - np.diag(hat)
        eligible = bool(np.all(denominator > leverage_floor))
        residual = target - hat @ target
        score = (float(np.mean((residual / denominator[:, None]) ** 2))
                 if eligible else float("inf"))
        records.append({"beta": float(beta), "press_mse": score,
                        "max_leverage": float(np.diag(hat).max()),
                        "eligible": eligible})
    index = min(range(len(records)), key=lambda i: (records[i]["press_mse"], i))
    if not np.isfinite(records[index]["press_mse"]):
        raise ValueError("No numerically eligible beta")
    return records[index]["beta"], records


def choose_beta_joint_press(xp, temporal_target, codec_target, candidates,
                           *, alpha=6.4, leverage_floor=1e-10):
    """Choose codec beta from total native-output LOO error, keeping cross terms.

    The temporal component always uses alpha. The two leave-one-out residuals
    are ADDED before squaring; separate minimization of codec error may destroy
    cancellation with temporal error. A held-out probe is treated as a normal
    nonprobe row: decoded base, no exact final overwrite, neither target used
    in fitting that fold. All data come from the existing P64 native call.
    """
    xp, ev, vectors, tol = _spectral(xp)
    rt = np.asarray(temporal_target, dtype=np.float64)
    rq = np.asarray(codec_target, dtype=np.float64)
    if rt.ndim != 2 or rq.shape != rt.shape or len(rt) != len(xp):
        raise ValueError("Targets must have the same p x d shape")
    if not candidates:
        raise ValueError("At least one beta is required")
    projected = xp @ vectors
    hat_t = (projected * _inverse(ev, alpha, tol)) @ projected.T
    den_t = 1.0 - np.diag(hat_t)
    if np.any(den_t <= leverage_floor):
        raise ValueError("Temporal LOO is numerically ineligible")
    loo_t = (rt - hat_t @ rt) / den_t[:, None]
    records = []
    for beta in candidates:
        hat_q = (projected * _inverse(ev, float(beta), tol)) @ projected.T
        den_q = 1.0 - np.diag(hat_q)
        eligible = bool(np.all(den_q > leverage_floor))
        loo_q = (rq - hat_q @ rq) / np.maximum(den_q, leverage_floor)[:, None]
        score = float(np.mean((loo_t + loo_q) ** 2)) if eligible else float("inf")
        records.append({"beta": float(beta), "joint_press_mse": score,
                        "temporal_press_mse": float(np.mean(loo_t ** 2)),
                        "codec_press_mse": float(np.mean(loo_q ** 2)),
                        "cross_term": float(2 * np.mean(loo_t * loo_q)),
                        "max_codec_leverage": float(np.diag(hat_q).max()),
                        "eligible": eligible})
    index = min(range(len(records)), key=lambda i: (records[i]["joint_press_mse"], i))
    if not np.isfinite(records[index]["joint_press_mse"]):
        raise ValueError("No numerically eligible beta")
    return records[index]["beta"], records


def recover(x, probes, selected, rho, mean, sigma, decoded_c, exact_c_p,
            truth_p, *, scale_r=1.0, alpha=6.4, beta=6.4, beta_candidates=None):
    """Reference mass-centered OUT-D readout with exact final P overwrite.

    x=[1, phi_current-A31] is supplied by the frozen feature path. The caller
    retains exact BF16 C_P, not a previously scaled physical-output defect:
    current sigma is only available at the hit. No native outputs beyond
    the existing truth_p are used. Pass a frozen beta_candidates sequence to
    enable joint PRESS selection; otherwise beta is used directly.
    Production should stream decoded_c and reuse the small decomposition.
    """
    if not np.isfinite(scale_r) or not scale_r > 0:
        raise ValueError("scale_r must be finite and positive")
    x = np.asarray(x, dtype=np.float64)
    probes = np.asarray(probes, dtype=np.int64)
    s = (1.0 - rho) * selected + rho * mean
    base = s + decoded_c * sigma
    exact_base_p = s[probes] + exact_c_p * sigma
    temporal = (truth_p - exact_base_p) / scale_r
    defect = (exact_c_p - decoded_c[probes]) * sigma / scale_r
    selection = None
    if beta_candidates is not None:
        beta, selection = choose_beta_joint_press(x[probes], temporal, defect,
                                                  beta_candidates, alpha=alpha)
    coefficient, detail = fit_two_sources(x[probes], temporal, defect,
                                          alpha=alpha, beta=beta)
    prediction = base + scale_r * (x @ coefficient)
    prediction[probes] = truth_p
    return prediction, coefficient, {**detail, "temporal_target": temporal,
                                      "codec_target": defect, "selected_beta": beta,
                                      "joint_press_records": selection}
