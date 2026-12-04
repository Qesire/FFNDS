"""Small-statistic diagnostics for fixed-window Native40 response forecasts.

The teacher/oracle quantities are offline diagnostics, never online labels.
All identities describe supplied real-valued arrays before production casts.
The retained response space is Y V_r Sigma_r^{-1}, using the actual truncated
input SVD. The full column space of Y is a different oracle.
"""
from __future__ import annotations

import numpy as np


def multisecant_components(secants, outputs, delta, rank_limit=2, input_rtol=1e-4):
    """Return the exact retained response factor used by truncated multisecant.

    S=secants has shape [input_dim, history_columns]; Y=outputs is
    [output_dim, history_columns]; delta is the current input displacement.
    This NumPy SVD reference reproduces the mathematical truncation; production
    Gram/eigh and tensor casts need their own numerical comparison.
    """
    s, y, delta = (np.asarray(v, dtype=np.float64) for v in (secants, outputs, delta))
    if s.ndim != 2 or y.ndim != 2 or s.shape[1] != y.shape[1] or delta.shape != (s.shape[0],):
        raise ValueError("Expected S[input,k], Y[output,k], delta[input]")
    left, singular, vt = np.linalg.svd(s, full_matrices=False)
    rank = min(rank_limit, int(np.sum(singular > input_rtol*singular[0]))) if singular.size else 0
    transform = vt[:rank].T/singular[:rank]
    response = y@transform
    coefficient = left[:, :rank].T@delta
    return {
        'response': response, 'coefficients': coefficient,
        'increment': response@coefficient, 'rank': rank,
        'input_singular_values': singular.tolist(),
        'input_perpendicular_norm': float(np.linalg.norm(delta-left[:, :rank]@coefficient)),
    }


def _decomposition(rr, dd, rd, span_energy, oracle, rank, dropped_sq,
                   rank_tolerance, spectrum, backend, psd_valid=True):
    candidate_raw = rr+dd-2*rd
    span_miss = rr-span_energy
    if dd > 0:
        eta = rd/dd
        clipped = float(np.clip(eta, 0., 1.))
        directional_energy = rd*rd/dd
        orientation = span_energy-directional_energy
        gain = (1-eta)**2*dd
        cosine = rd/np.sqrt(rr*dd) if rr > 0 else None
    else:
        eta, clipped, orientation, gain, cosine = None, 0., span_energy, 0., None
    tolerance = 256*np.finfo(np.float64).eps*max(len(oracle), 1)*max(rr, dd, abs(span_energy), 1e-300)
    valid = bool(psd_valid and candidate_raw >= -tolerance and span_miss >= -tolerance
                 and orientation >= -tolerance and dropped_sq <= tolerance)
    return {
        'hold_error_sq': rr,
        'candidate_error_sq': max(candidate_raw, 0.),
        'candidate_error_sq_raw': candidate_raw,
        'candidate_minus_hold_error_sq': dd-2*rd,
        'span_miss_sq': span_miss,
        'orientation_miss_sq': orientation,
        'gain_error_sq': gain,
        'oracle_span_error_sq': span_miss,
        'coefficient_choice_error_sq': candidate_raw-span_miss,
        'increment_sq': dd, 'residual_increment_inner_product': rd,
        'increment_residual_cosine': None if cosine is None else float(cosine),
        'eta_unconstrained': None if eta is None else float(eta),
        'eta_clipped': clipped,
        'eta_clipped_error_sq': max(rr+clipped*clipped*dd-2*clipped*rd, 0.),
        'response_rank': rank,
        'response_gram_eigenvalues': spectrum,
        'response_gram_rank_tolerance': rank_tolerance,
        'oracle_coefficients': oracle.tolist(),
        'decomposition_residual': candidate_raw-(span_miss+orientation+gain),
        'decomposition_valid': valid,
        'decomposition_status': 'VALID_RETAINED_SPAN' if valid else 'INVALID_NUMERICAL_SPAN',
        'decomposition_tolerance': tolerance,
        'dropped_increment_sq': dropped_sq,
        'backend': backend,
        'scope': 'fixed-window teacher diagnostic; numerically retained output span; never feed oracle labels back online',
    }


def diagnose_gram(gram, correlation, residual_sq, coefficients, output_rtol=1e-10):
    """Diagnose hold+R c from G=R^T R, b=R^T r, ||r||^2 and c.

    r=teacher-hold. Statistics may be accumulated by output chunks. For a
    linear task readout L, accumulate using L R and L r, without constructing
    a D x D weight matrix. Gram statistics square the conditioning. If the
    actual increment retains a direction dropped by the numerical Gram rank,
    decomposition_valid is false; raw signed terms are preserved, never
    silently clipped into a claimed nonnegative decomposition. Prefer direct
    SVD diagnose_response when the output response is severely ill-conditioned.
    """
    g = np.asarray(gram, dtype=np.float64)
    b = np.asarray(correlation, dtype=np.float64)
    c = np.asarray(coefficients, dtype=np.float64)
    rr = float(residual_sq)
    if g.shape != (len(c), len(c)) or b.shape != c.shape or c.ndim != 1 or rr < 0:
        raise ValueError("Incompatible small statistics")
    g = (g+g.T)/2
    if len(c):
        eigenvalues, vectors = np.linalg.eigh(g)
        scale = max(float(eigenvalues[-1]), 0.0)
        tolerance = max(output_rtol**2, len(c)*np.finfo(np.float64).eps)*scale
        active = eigenvalues > tolerance
        inverse = np.divide(1., eigenvalues, out=np.zeros_like(eigenvalues), where=active)
        oracle = vectors@(inverse*(vectors.T@b))
        rank = int(active.sum())
        discarded_c = vectors[:, ~active].T@c
        dropped_sq = float(np.sum(np.maximum(eigenvalues[~active], 0.)*discarded_c**2))
        psd_valid = bool(eigenvalues[0] >= -max(tolerance, np.finfo(np.float64).tiny))
    else:
        eigenvalues, oracle, tolerance, rank = np.array([]), np.array([]), 0., 0
        dropped_sq, psd_valid = 0., True
    span_energy = float(b@oracle)
    dd, rd = max(float(c@g@c), 0.0), float(c@b)
    return _decomposition(rr, dd, rd, span_energy, oracle, rank, dropped_sq,
                          tolerance, eigenvalues.tolist(), 'small_gram', psd_valid)


def diagnose_response(residual, response, coefficients, output_rtol=1e-10):
    """Convenience wrapper; pass a common linear readout before this call."""
    r, response, c = (np.asarray(v, dtype=np.float64) for v in (residual, response, coefficients))
    if r.ndim != 1 or response.shape != (len(r), len(c)):
        raise ValueError("Expected residual[D], response[D,r], coefficients[r]")
    u, singular, vt = np.linalg.svd(response, full_matrices=False)
    threshold = max(output_rtol, np.finfo(np.float64).eps*max(response.shape))*singular[0] if len(singular) else 0.
    active = singular > threshold
    projected_r = u[:, active].T@r
    oracle = vt[active].T@(projected_r/singular[active])
    discarded = singular[~active]*(vt[~active]@c)
    increment = response@c
    return _decomposition(float(r@r), float(increment@increment), float(r@increment),
                          float(projected_r@projected_r), oracle, int(active.sum()),
                          float(discarded@discarded), threshold**2,
                          (singular**2).tolist(), 'direct_response_svd')


def diagnose_increment(residual, increment):
    """One-direction gain oracle for any candidate relative to the same hold."""
    delta = np.asarray(increment, dtype=np.float64)
    return diagnose_response(residual, delta[:, None], np.ones(1))


class PastStrength:
    """Optional hypothesis: fit a gain using only completed native checkpoints.

    Before a checkpoint's teacher is observed, call strength() for prediction;
    only afterwards call observe(candidate-hold, teacher-hold). Construct a
    new selector at an expert/condition/recipe change. Native outputs/history
    still follow the frozen schedule. This minimizes recorded past one-step
    errors, not future risk or a counterfactual trajectory's total error.
    """
    def __init__(self):
        self.dd = self.rd = 0.0
        self.count = 0

    def strength(self):
        return float(np.clip(self.rd/self.dd, 0., 1.)) if self.dd > 0 else 0.0

    def observe(self, increment, residual):
        d, r = np.asarray(increment, dtype=np.float64), np.asarray(residual, dtype=np.float64)
        self.dd += float(np.sum(d*d))
        self.rd += float(np.sum(r*d))
        self.count += 1
