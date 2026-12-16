"""NumPy reference for fixed-family Wan FFN recovery experiments.

All mathematics uses float64 and row vectors. These routines neither reproduce
native BF16 kernels nor bind to the frozen GPU runtime. They require arrays from
one common current input and preserve the original fixed probe/kernel family.
"""
from dataclasses import dataclass

import numpy as np


TERMINAL_ALPHAS = (0.0, 0.25, 0.5, 1.0)


def _f64(value):
    return np.asarray(value, dtype=np.float64)


def gate_center(rows, gate):
    """Apply the row's output gate, then channel centering; arrays [P,D]."""
    rows, gate = _f64(rows), _f64(gate)
    if rows.ndim != 2 or gate.shape not in ((rows.shape[1],), rows.shape):
        raise ValueError("gate must be [D] or exactly [P,D] for rows [P,D]")
    weighted = rows * gate
    return weighted - weighted.mean(axis=-1, keepdims=True)


@dataclass(frozen=True)
class ProfileFit:
    gain: np.ndarray
    metric: str
    numerical_rank: int
    singular_values: np.ndarray
    loss_before: float
    loss_after: float
    normal_residual_norm: float


def fit_profile_gain(qp, target, basis, h, gain0, *, metric, gate=None):
    """Fit only g; the caller recomputes kernel coefficients from the new g.

    qp [P,r], target=T [P,D], basis=V [r,D], h=H [P,P],
    gain0 [r]. H is the original symmetric positive definite probe system.

    metric='raw':
        min_g || chol(H)^-1 (T - Qp diag(g) V) ||_F^2.
    metric='gate_center':
        E_p(g) = (T_p - sum_a Qp_pa g_a V_a) G_p Pi;
        min_g || chol(H)^-1 E(g) ||_F^2.

    Gating occurs BEFORE correlated row whitening. With a shared gate this
    reduces to the Hadamard Gram formula. Per-row gates do not commute with
    whitening, and this objective does not rederive a new joint kernel fit.

    lstsq on b-D@gain0 changes only the identifiable gain subspace under its
    numerical rank convention, retaining gain0 in the design nullspace. No
    ridge parameter is introduced. This explicit design is an offline oracle,
    not the memory/performance implementation proposed for deployment.
    """
    qp, target, basis, h, gain0 = map(_f64, (qp, target, basis, h, gain0))
    p, rank = qp.shape
    if (target.ndim != 2 or target.shape[0] != p
            or basis.shape != (rank, target.shape[1])
            or h.shape != (p, p) or gain0.shape != (rank,)):
        raise ValueError("incompatible profile arrays")
    if not np.allclose(h, h.T, rtol=1e-12, atol=1e-14):
        raise ValueError("H must be symmetric")
    chol = np.linalg.cholesky(h)
    if metric == "raw":
        if gate is not None:
            raise ValueError("raw profile has no gate transform")
        transform = lambda rows: rows
    elif metric == "gate_center":
        if gate is None:
            raise ValueError("gate_center requires the actual output gate")
        transform = lambda rows: gate_center(rows, gate)
    else:
        raise ValueError("metric must be raw or gate_center")

    def measure(rows):
        return np.linalg.solve(chol, transform(rows)).reshape(-1)

    design = np.column_stack([
        measure(qp[:, a, None] * basis[a]) for a in range(rank)
    ])
    truth = measure(target)
    old_residual = truth - design @ gain0
    increment, _, numerical_rank, singular_values = np.linalg.lstsq(
        design, old_residual, rcond=None
    )
    gain = gain0 + increment
    residual = truth - design @ gain
    return ProfileFit(
        gain=gain, metric=metric, numerical_rank=int(numerical_rank),
        singular_values=singular_values,
        loss_before=float(old_residual @ old_residual),
        loss_after=float(residual @ residual),
        normal_residual_norm=float(np.linalg.norm(design.T @ residual)),
    )


def kernel_coefficients(qp, target, basis, h, gain):
    """C(g)=H^-1[T-Qp diag(g)V], before the fixed eta multiplier."""
    qp, target, basis, h, gain = map(_f64, (qp, target, basis, h, gain))
    return np.linalg.solve(h, target - (qp * gain) @ basis)


def gain_line_delta(q, k, qp, h, gain_difference, basis_fit,
                    basis_emit=None, *, eta=0.5):
    """Linked real output change, also allowing distinct fit/emit bases.

    A common basis gives (Q-eta*K*H^-1*Qp) diag(dg) V. The actual
    runtime stores vd/vv for fitting and v for emission; equality must be
    verified from a capture, not inferred from the field names. This more
    general expression still has 16 adjustable scalars, while its matrix
    rank need not be 16. The caller handles final protected-row overwrite.
    """
    q, k, qp, h, dg, vf = map(
        _f64, (q, k, qp, h, gain_difference, basis_fit)
    )
    ve = vf if basis_emit is None else _f64(basis_emit)
    return (q * dg) @ ve - eta * k @ np.linalg.solve(h, (qp * dg) @ vf)


@dataclass(frozen=True)
class GainFamily:
    constant: np.ndarray       # [N,D]
    features: np.ndarray       # [N,r], protected rows already zero
    basis: np.ndarray          # [r,D]
    eta: float

    def evaluate(self, gain):
        return self.constant + (self.features * _f64(gain)) @ self.basis

    def delta(self, gain_difference):
        return (self.features * _f64(gain_difference)) @ self.basis


def build_gain_family(base, q, k, qp, target, basis, h, *,
                      eta=0.5, protected_rows=(), observed=None):
    """Eliminate linked kernel coefficients; optionally retain exact P rows.

    Qp must be the actual probe fitting features. K is N-by-P, not N-by-N.
    The returned family is exact for these fixed real arrays and fixed eta.
    It does not reproduce later gain/coeff casts or the final BF16 copy.
    """
    base, q, k, qp, target, basis, h = map(
        _f64, (base, q, k, qp, target, basis, h)
    )
    constant = base + eta * (k @ np.linalg.solve(h, target))
    features = q - eta * (k @ np.linalg.solve(h, qp))
    rows = np.asarray(protected_rows)
    if rows.size:
        if rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= len(base)):
            raise ValueError("protected_rows must be valid integer row indices")
        truth = _f64(observed)
        if truth.shape != (len(rows), base.shape[1]):
            raise ValueError("observed must contain the exact protected rows")
        constant[rows] = truth
        features[rows] = 0
    return GainFamily(constant, features, basis, float(eta))


@dataclass(frozen=True)
class TerminalLineGram:
    norm: np.ndarray           # [n_observers,2,2]
    head: np.ndarray           # [n_observers,2,2]
    cross: np.ndarray          # [n_observers,2]
    constant: np.ndarray       # [n_observers]
    width: int
    epsilon: float

    def loss(self, alpha):
        """Finite-LN SSE per observer, shape [H] or [n_alpha,H].

        Floating-point cancellation can give a tiny negative value near zero;
        it is retained for numerical diagnostics, not clipped into a claim.
        """
        alpha = _f64(alpha)
        scalar = alpha.ndim == 0
        if alpha.ndim > 1:
            raise ValueError("alpha must be scalar or a one-dimensional list")
        c = np.column_stack((np.ones(alpha.size), alpha.reshape(-1)))
        variance = (
            self.epsilon
            + np.einsum("ca,hab,cb->ch", c, self.norm, c) / self.width
        )
        if np.any(variance <= 0):
            raise FloatingPointError("nonpositive finite-LN variance; inspect the supplied basis")
        sigma = np.sqrt(variance)
        loss = (
            np.einsum("ca,hab,cb->ch", c, self.head, c) / variance
            - 2 * np.einsum("ca,ha->ch", c, self.cross) / sigma
            + self.constant[None, :]
        )
        return loss[0] if scalar else loss


def terminal_line_gram(state0, state_direction, head_scale, head_shift,
                       head_weight, head_bias, truth, epsilon):
    """Build 2-by-2 Grams for z(alpha)=state0+alpha*state_direction.

    state0 and state_direction: [H,D], after the FFN outer gate and residual.
    direction corresponds to the FULL linked gain change g_G - g_0.
    head_scale/head_shift: [D] or [H,D], fixed affine after centered LN.
    head_weight: [O,D], the storage convention of a PyTorch Linear weight.
    head_bias: [O]; truth: [H,O], native same-input terminal velocity rows.

    The function represented is
      ((center(z)/sqrt(mean(center(z)^2)+eps))*scale + shift) @ W.T + bias.
    It includes finite LN, the original fixed affine, and the linear head.
    Head LN affine, if any, must already be composed into scale and shift.
    """
    state0, direction, scale, shift, weight, bias, truth = map(
        _f64, (state0, state_direction, head_scale, head_shift,
               head_weight, head_bias, truth)
    )
    if state0.ndim != 2 or len(state0) == 0 or direction.shape != state0.shape:
        raise ValueError("terminal observers require nonempty state and direction [H,D]")
    if epsilon <= 0:
        raise ValueError("use the original positive LayerNorm epsilon")
    n, width = state0.shape
    scale = np.broadcast_to(scale, (n, width))
    shift = np.broadcast_to(shift, (n, width))
    directions = np.stack((state0, direction), axis=1)
    directions = directions - directions.mean(axis=-1, keepdims=True)
    head_directions = (directions * scale[:, None, :]) @ weight.T
    fixed_bias = shift @ weight.T + bias
    target = truth - fixed_bias
    return TerminalLineGram(
        norm=directions @ directions.transpose(0, 2, 1),
        head=head_directions @ head_directions.transpose(0, 2, 1),
        cross=np.einsum("hao,ho->ha", head_directions, target),
        constant=np.sum(target * target, axis=-1),
        width=width, epsilon=float(epsilon),
    )


@dataclass(frozen=True)
class TerminalChoice:
    alpha: float
    index: int
    train_mean_losses: np.ndarray


def select_terminal_alpha(train_gram):
    """Select on H_train only. Exact ties choose the smallest fixed alpha.

    H_heldout is intentionally not an input; evaluate its Gram afterwards.
    Production alpha=0 must reuse the original baseline execution/output.
    Rebuilding baseline values in float64 is not native bitwise identity.
    """
    losses = train_gram.loss(TERMINAL_ALPHAS).mean(axis=1)
    if not np.all(np.isfinite(losses)):
        raise FloatingPointError("nonfinite training loss")
    index = int(np.argmin(losses))
    return TerminalChoice(TERMINAL_ALPHAS[index], index, losses)


def history_delta(epsilon, a0, jmap, gain, basis, *, protected_rows=()):
    """Isolated u0-only real error, common input and exact probe sidecar.

    epsilon = decoded_anchor_input - original_anchor_input.
    All other caches, gain and linked coefficients stay fixed.
    """
    epsilon, a0, jmap, gain, basis = map(
        _f64, (epsilon, a0, jmap, gain, basis)
    )
    out = -(epsilon @ a0) + ((epsilon @ jmap) * gain) @ basis
    if len(protected_rows):
        out[np.asarray(protected_rows, dtype=np.int64)] = 0
    return out


def history_delta_from_operands(delta_du_fp32, delta_dub, a0, jmap,
                                gain, basis, *, protected_rows=()):
    """Attribute the two actual difference streams before GEMM/copy rounding.

    delta_du_fp32 = compressed du - baseline du;
    delta_dub = compressed BF16 difference operand - baseline BF16 operand,
    both represented as float64 values. Later GEMM, feature, coefficient,
    readout and final-copy rounding are not simulated by this identity.
    """
    du, dub, a0, jmap, gain, basis = map(
        _f64, (delta_du_fp32, delta_dub, a0, jmap, gain, basis)
    )
    out = dub @ a0 - ((du @ jmap) * gain) @ basis
    if len(protected_rows):
        out[np.asarray(protected_rows, dtype=np.int64)] = 0
    return out
