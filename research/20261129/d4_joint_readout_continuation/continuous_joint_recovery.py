"""Reference for continuous mixing of D4's two observed recovery endpoints.

One head: probe rows p, feature width k, output channels d.  The original
and codec targets are expressed in the same physical or normalized units.
This is NumPy float64 research code, not a production GPU implementation.
"""
from __future__ import annotations

import numpy as np


def _fixed_ridge(xp, original_target, codec_target, alpha):
    x = np.asarray(xp, dtype=np.float64)
    r = np.asarray(original_target, dtype=np.float64)
    q = np.asarray(codec_target, dtype=np.float64)
    if x.ndim != 2 or r.ndim != 2 or r.shape != q.shape or len(x) != len(r):
        raise ValueError("Expected X[p,k] and targets r[p,d], q[p,d]")
    if not all(np.isfinite(z).all() for z in (x, r, q)):
        raise ValueError("All inputs must be finite")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("This reference retains a fixed finite positive alpha")
    gram = x.T @ x + alpha * np.eye(x.shape[1])
    lift = np.linalg.solve(gram, x.T)
    # A production implementation can reuse the frozen Cholesky factor and
    # solve the two RHS together, with no eigenvalue decomposition or beta grid.
    coefficients = lift @ np.concatenate((r, q), axis=1)
    d = r.shape[1]
    cr, cq = coefficients[:, :d], coefficients[:, d:]
    leverage = np.einsum("ik,ki->i", x, lift)
    return x, r, q, cr, cq, leverage


def choose_eta_joint_press(xp, original_target, codec_target, *, alpha=6.4,
                          bounds=(0.0, 1.0), tie_eta=1.0,
                          leverage_floor=1e-10):
    """Minimize total output LOO error on an interval with a closed-form eta.

Gamma(eta) = Gamma_r + eta * Gamma_q.  Both components use frozen alpha.
eta=0 is sidecar and eta=1 is decoded.  A held-out row keeps its physical
codec defect q, even when eta=0; only its P-derived correction is scaled.

Returns eta, the combined k x d coefficient, and observable diagnostics.
The PRESS optimum does not certify held-out nonprobe or downstream quality.
"""
    low, high = map(float, bounds)
    if not (np.isfinite(low) and np.isfinite(high) and low <= high):
        raise ValueError("bounds must be an ordered finite interval")
    if not low <= tie_eta <= high:
        raise ValueError("tie_eta must be inside bounds")
    x, r, q, cr, cq, leverage = _fixed_ridge(
        xp, original_target, codec_target, alpha)
    denominator = 1.0 - leverage
    if np.any(denominator <= leverage_floor):
        raise ValueError("Leave-one-out leverage denominator is ineligible")
    loo_r = (r - x @ cr) / denominator[:, None]
    loo_q = (q - x @ cq) / denominator[:, None]
    # b is the *held-out prediction*, not the codec LOO residual.
    b = q - loo_q
    a = loo_r + q
    numerator = float(np.vdot(a, b).real)
    b_energy = float(np.vdot(b, b).real)
    reference_energy = max(float(np.vdot(q, q).real),
                           float(np.vdot(a, a).real),
                           np.finfo(np.float64).tiny)
    floor = 64 * np.finfo(np.float64).eps ** 2 * reference_energy
    degenerate = b_energy <= floor
    unconstrained = None if degenerate else numerator / b_energy
    eta = float(tie_eta if degenerate else np.clip(unconstrained, low, high))
    coefficient = cr + eta * cq
    details = {
        "eta": eta, "eta_unconstrained": unconstrained,
        "degenerate_prediction_direction": bool(degenerate),
        "codec_loo_prediction_energy": b_energy,
        "numerator": numerator, "max_leverage": float(leverage.max()),
        "joint_press_mse": float(np.mean((a - eta * b) ** 2)),
        "sidecar_press_mse": float(np.mean(a ** 2)),
        "decoded_press_mse": float(np.mean((a - b) ** 2)),
        "original_coefficient": cr, "codec_coefficient": cq,
        "original_loo_residual": loo_r, "codec_loo_residual": loo_q,
        "codec_loo_prediction": b, "joint_loo_residual": a - eta * b,
        "scope": "fixed X, frozen alpha, pre-final-cast native attention output",
    }
    return eta, coefficient, details


def recover(x, probes, base_decoded, original_target, codec_target, *,
            truth_p, scale_r=1.0, alpha=6.4, bounds=(0.0, 1.0)):
    """Read the full token features exactly once after choosing eta on P.

original_target=(truth_P-exact_base_P)/scale_r;
codec_target=(exact_C_P-decoded_C_P)*current_sigma/scale_r.
No extra native attention queries are needed beyond existing truth_P.
"""
    if not np.isfinite(scale_r) or scale_r <= 0:
        raise ValueError("scale_r must be finite and positive")
    x = np.asarray(x, dtype=np.float64)
    probes = np.asarray(probes, dtype=np.int64)
    base = np.asarray(base_decoded, dtype=np.float64)
    truth = np.asarray(truth_p, dtype=np.float64)
    eta, coefficient, details = choose_eta_joint_press(
        x[probes], original_target, codec_target, alpha=alpha, bounds=bounds)
    out = base + scale_r * (x @ coefficient)
    out[probes] = truth
    return out, eta, details
