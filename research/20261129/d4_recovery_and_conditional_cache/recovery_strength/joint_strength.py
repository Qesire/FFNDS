"""One closed-form strength for cache-defect recovery on the existing P probes.

CPU mathematical reference, one attention head, real float64 arithmetic.
It does not emulate production BF16 casts or claim a new model/video result.
The feature rows and target construction are held fixed throughout LOO;
the penalty alpha is also fixed when one row is removed.
"""
from __future__ import annotations

import numpy as np


def fit_joint_strength(xp, temporal_target, codec_target, *, alpha=6.4,
                       bounds=(0.0, 1.0), leverage_floor=1e-10):
    """Fit two targets with one ridge factorization, then select one strength.

    xp is p x k; both targets are p x d. temporal_target denotes the ORIGINAL
    base residual, including all original modeling/transport error. It is not
    assumed to be independent of codec_target. All coefficients, including
    the intercept, receive the original positive penalty alpha.

    Let H be the original ridge hat matrix, h its diagonal, and
      e_r = (r - H r) / (1-h),
      a   = (H q - h q) / (1-h).
    a is the leave-one-out prediction of the codec target. The total held-out
    error for coefficient Gamma_r + eta Gamma_q is b - eta a, b=e_r+q.
    Its constrained least-squares minimizer is clip(<a,b>/<a,a>, bounds).
    The default interval contains exactly the sidecar/decoded endpoints.
    Explicit wider finite intervals must also contain [0,1]. The guarantee
    that the selected P LOO score is no larger than both endpoints is only
    about this fixed-feature, fixed-target, real-arithmetic objective.

    If a is identically zero, the objective is constant in eta. Return eta=1
    deterministically, matching the decoded-endpoint tie policy in the parallel
    d4_joint_readout_continuation reference. No additional native queries or full-token readout
    are needed. The returned coefficient is ready for a single X contraction.
    """
    xp = np.asarray(xp, dtype=np.float64)
    r = np.asarray(temporal_target, dtype=np.float64)
    q = np.asarray(codec_target, dtype=np.float64)
    if xp.ndim != 2 or r.ndim != 2 or q.shape != r.shape or len(xp) != len(r):
        raise ValueError("xp must be p x k; both targets must be the same p x d")
    if not xp.size or not r.size or not all(np.isfinite(t).all() for t in (xp, r, q)):
        raise ValueError("Finite, nonempty input arrays are required")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    lo, hi = map(float, bounds)
    if not np.isfinite([lo, hi]).all() or not lo <= 0.0 <= 1.0 <= hi:
        raise ValueError("Finite strength bounds must contain [0,1]")

    k, d = xp.shape[1], r.shape[1]
    gram = xp.T @ xp + alpha * np.eye(k)
    factor = np.linalg.cholesky(gram)
    rhs = np.concatenate((xp.T @ r, xp.T @ q, xp.T), axis=1)
    solved = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
    gamma_r, gamma_q, inverse_xt = solved[:, :d], solved[:, d:2*d], solved[:, 2*d:]
    h = np.sum(xp * inverse_xt.T, axis=1)
    den = 1.0 - h
    if np.any(den <= leverage_floor):
        raise ValueError("P leave-one-out denominators are numerically ineligible")
    fitted_r, fitted_q = xp @ gamma_r, xp @ gamma_q
    loo_r = (r - fitted_r) / den[:, None]
    loo_q_prediction = (fitted_q - h[:, None] * q) / den[:, None]
    b = loo_r + q
    aa = float(np.sum(loo_q_prediction * loo_q_prediction))
    ab = float(np.sum(loo_q_prediction * b))
    bb = float(np.sum(b * b))
    degenerate = aa == 0.0
    unconstrained = None if degenerate else ab / aa
    eta = 1.0 if degenerate else float(np.clip(unconstrained, lo, hi))
    coefficient = gamma_r + eta * gamma_q
    residual = b - eta * loo_q_prediction
    score = lambda t: float(np.mean(t * t))
    detail = {
        "eta": eta, "eta_unconstrained": unconstrained,
        "strength_bounds": [lo, hi], "alpha": float(alpha),
        "codec_loo_prediction_zero": degenerate,
        "joint_press_mse": score(residual),
        "sidecar_press_mse": score(b),
        "decoded_press_mse": score(b - loo_q_prediction),
        "max_leverage": float(h.max()),
        "quadratic_sum_aa": aa, "quadratic_sum_ab": ab,
        "quadratic_sum_bb": bb,
        "press_mse_polynomial": {
            "eta_squared": aa / b.size,
            "eta_linear": -2.0 * ab / b.size,
            "constant": bb / b.size,
        },
        "temporal_coefficient": gamma_r, "codec_coefficient": gamma_q,
        "temporal_loo_residual": loo_r,
        "codec_loo_prediction": loo_q_prediction,
        "joint_loo_residual": residual,
    }
    return coefficient, detail


def recover(x, probes, selected, rho, mean, sigma, decoded_c, exact_c_p,
            truth_p, *, scale_r=1.0, alpha=6.4, bounds=(0.0, 1.0)):
    """Real-arithmetic mass-centered readout, with exact final P overwrite.

    Current x=[1,phi-A31], current sigma, frozen alpha and scale_r follow the
    original D4 runtime. exact_c_p is the original BF16 cache at P expressed
    as numbers, not a stored physical defect from an earlier step. The caller
    provides the same existing P64 native teacher as the original method.
    Production must preserve and separately validate all actual cast points.
    """
    if not np.isfinite(scale_r) or scale_r <= 0:
        raise ValueError("scale_r must be finite and positive")
    x = np.asarray(x, dtype=np.float64)
    probes = np.asarray(probes, dtype=np.int64)
    selected = np.asarray(selected, dtype=np.float64)
    decoded_c = np.asarray(decoded_c, dtype=np.float64)
    qbase = (1.0 - rho) * selected + rho * mean
    base = qbase + decoded_c * sigma
    exact_base_p = qbase[probes] + exact_c_p * sigma
    temporal = (truth_p - exact_base_p) / scale_r
    defect = (exact_c_p - decoded_c[probes]) * sigma / scale_r
    coefficient, detail = fit_joint_strength(x[probes], temporal, defect,
                                            alpha=alpha, bounds=bounds)
    prediction = base + scale_r * (x @ coefficient)
    prediction[probes] = truth_p
    return prediction, coefficient, detail
