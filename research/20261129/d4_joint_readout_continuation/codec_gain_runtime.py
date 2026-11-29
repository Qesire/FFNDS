"""Explicit opt-in adapter for a scalar codec-recovery gain.

This file is an implementation candidate. It has not been run with PyTorch
or the Wan GPU runtime in the current environment. See EXECUTION_REVIEW.md.
The existing four D4 families and defaults are untouched.

Install this context OUTSIDE run_d4.patch_state; the D4 anchor must encode
with sidecar=True. A production runner must identify the resulting method
as a new family rather than retain an old sidecar family label.
"""
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps

import torch


def fit_joint_gain(xp, exact_target, decoded_target, alpha, *, scope="head",
                   fixed_eta=None):
    """All inputs are FP32 H,P,K / H,P,D; every coefficient is penalized.

    Targets are computed directly from each deployment base. This preserves
    their physical meaning when finite-precision r+q differs from d.
    Returns one H,K,D coefficient and small device-resident diagnostics.
    FP32 fixed-penalty algebra follows frozen schur_fit: build R first, then
    R @ each target. No held-out fold rescales alpha from 64 to 63 probes.
    """
    if scope not in ("head", "layer"):
        raise ValueError("scope must be head or layer")
    if alpha <= 0:
        raise ValueError("This implementation requires the frozen positive ridge")
    if fixed_eta is not None and not 0.0 <= fixed_eta <= 1.0:
        raise ValueError("fixed_eta must be in [0,1]")
    if xp.dtype != torch.float32 or exact_target.dtype != torch.float32 or decoded_target.dtype != torch.float32:
        raise ValueError("Frozen recovery inputs must be FP32")
    if xp.ndim != 3 or exact_target.shape != decoded_target.shape or xp.shape[:2] != exact_target.shape[:2]:
        raise ValueError("Expected H,P,K and matching H,P,D targets")
    xt = xp.transpose(-2, -1)
    eye = torch.eye(xp.shape[-1], dtype=xp.dtype, device=xp.device)
    factor = torch.linalg.cholesky(xt @ xp + alpha * eye)
    reader = torch.cholesky_solve(xt, factor)
    gamma_side = reader @ exact_target
    gamma_decoded = reader @ decoded_target
    leverage = (xp * reader.transpose(-2, -1)).sum(-1)
    denominator = 1.0 - leverage
    torch._assert_async((denominator > 0).all(), "Nonpositive LOO denominator")

    fit_side = xp @ gamma_side
    # Apply the small coefficient difference directly. Subtracting two
    # full probe predictions would add avoidable cancellation for INT8.
    gamma_gap = gamma_decoded - gamma_side
    fit_gap = xp @ gamma_gap
    # The direct codec defect remains in the actual deployed target. Scaling
    # this target by eta would optimize a different problem.
    q = decoded_target - exact_target
    side_loo_prediction = (fit_side - leverage[..., None] * exact_target) / denominator[..., None]
    gap_loo_prediction = (fit_gap - leverage[..., None] * q) / denominator[..., None]
    a = decoded_target - side_loo_prediction
    b = gap_loo_prediction
    axes = (-2, -1) if scope == "head" else (-3, -2, -1)
    numerator = (a * b).sum(axes, keepdim=True)
    energy = b.square().sum(axes, keepdim=True)
    if fixed_eta is None:
        # All eta values are tied when b=0; choose the decoded endpoint.
        eta = torch.where(energy > 0, numerator / energy.clamp_min(torch.finfo(xp.dtype).tiny),
                          torch.ones_like(energy)).clamp(0.0, 1.0)
    else:
        eta = torch.full_like(energy, float(fixed_eta))
    gamma = gamma_side + eta * gamma_gap
    # Preserve direct endpoint coefficients instead of cancellation-prone
    # interpolation when eta has selected an endpoint.
    gamma = torch.where(eta == 0, gamma_side, torch.where(eta == 1, gamma_decoded, gamma))
    errors = {"sidecar": a, "decoded": a - b, "selected": a - eta * b}
    diagnostics = dict(eta=eta.detach(), min_loo_denominator=denominator.amin().detach(),
                       press_sse={k: v.square().sum(axes, keepdim=True).detach() for k, v in errors.items()})
    return gamma, diagnostics


@contextmanager
def bind_joint_gain(online, *, scope="head", fixed_eta=None):
    """Wrap frozen low OUT-D only; high OUT-ABS delegates unchanged.

    Capture the original tensor decoder before the existing D4 codec wrapper
    installs its EncodedHistory decoder. The gain adapter performs raw decode
    without overwriting P, but retains the exact C_P sidecar for fitting.
    """
    original = online.approximate
    tensor_decode = online.decode_base
    diagnostics = []

    @wraps(original)
    def approximate(q, k, v, cache, arm):
        if arm != "OUT-D":
            return original(q, k, v, cache, arm)
        route, rho, history, anchor_design, unused = cache
        if unused is not None or history.probe_history is None:
            raise ValueError("Joint gain requires encoded C plus exact BF16 C_P")
        matrices, lambdas, scale_r, _ = online.fits["low"]
        selected, _, _ = online.selected(q, k, v, route, False)
        selected = selected.float()
        diff = ((selected @ online.pv) @ matrices["out_delta"]["basis"]).bfloat16().float() - anchor_design.float()
        x = torch.cat((torch.ones_like(diff[..., :1]), diff), dim=-1)
        xp = x.index_select(1, online.probes)
        truth = online.teacher(q.index_select(0, online.probes), k, v)
        mean, scale, _ = online.get_moments(v)
        # dataclasses.replace reuses code/scales/basis storage, it does not
        # duplicate their full tensors. decode retains the BF16 C boundary.
        raw_history = replace(history, probe_history=None)
        decoded = raw_history.decode(online.probes)
        base = tensor_decode(selected, rho, decoded, mean, scale)
        exact_base_p = tensor_decode(selected.index_select(1, online.probes),
                                     rho.index_select(1, online.probes),
                                     history.probe_history, mean, scale)
        exact_target = (truth.float() - exact_base_p) / scale_r
        decoded_target = (truth.float() - base.index_select(1, online.probes)) / scale_r
        gamma, detail = fit_joint_gain(xp, exact_target, decoded_target,
                                       len(online.probes) * lambdas[arm],
                                       scope=scope, fixed_eta=fixed_eta)
        estimate = base + (x @ gamma) * scale_r
        predicted = estimate.transpose(0, 1).to(q.dtype).contiguous()
        predicted.index_copy_(0, online.probes, truth.transpose(0, 1))
        diagnostics.append(detail)
        return predicted, truth, selected

    online.approximate = approximate
    try:
        yield diagnostics
    finally:
        online.approximate = original
