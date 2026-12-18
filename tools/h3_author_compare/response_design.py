"""Quadrature for one role's pilot responses, independent of the teacher.

The caller partitions positions before calibration. Inputs contain only the
design pool and the prespecified pilot actions. For uniform mean squared
responses, reader i contributes weight w_i (row scaling sqrt(w_i)).
"""

import math

import torch


def _grams(deltas):
    """Return per-position action Grams without copying a whole [N,J,D] tensor."""
    j, n, d = deltas.shape
    grams = torch.empty((n, j, j), device=deltas.device, dtype=torch.float64)
    chunk = max(1, (4 << 20) // (j * d))  # <=16 MiB FP32 staging for typical H3 menus
    with torch.autocast(device_type=deltas.device.type, enabled=False):
        for start in range(0, n, chunk):
            x = deltas[:, start : start + chunk].transpose(0, 1).contiguous()
            grams[start : start + chunk] = torch.bmm(x, x.transpose(1, 2))
            del x
    return grams.flatten(1)


def _exchange(features, indices, weights):
    """Two cyclic sweeps. Optimize each position and its mass jointly.

    With the other readers renormalized to mean r, replacing a slot by x
    gives residual r + w(x-r). Its minimizer on [0,1] is a scalar projection.
    All candidates share r, so one matrix-vector product scores the pool.
    """
    width = len(indices)
    norms = features.square().sum(1)
    if width == 1:
        best = norms.argmin().view(1)
        return torch.where(norms[best] < norms[indices], best, indices), weights

    slots = torch.arange(width, device=features.device)
    for _ in range(2):
        for k in range(width):
            rest = slots != k
            others = weights * rest
            # A previous exchange may have concentrated all mass in this slot.
            others = torch.where(others.sum() > 0, others, rest.double())
            others = others / others.sum()
            r = others @ features[indices]
            rr = r.dot(r)
            xr = features @ r
            distance = (norms + rr - 2 * xr).clamp_min(0)
            mass = torch.where(distance > 0, (rr - xr) / distance, weights[k]).clamp(0, 1)
            cost = rr + mass * (2 * (xr - rr) + mass * distance)
            old = indices[k : k + 1]
            keep = cost[old]
            cost[indices] = torch.inf
            best = cost.argmin().view(1)
            chosen = torch.where(cost[best] < keep, best, old)
            w = mass[chosen]
            indices[k : k + 1] = chosen
            weights = (1 - w) * others + w * (~rest)
    return indices, weights


@torch.no_grad()
def design(deltas, visibility, width=8):
    """Choose distinct pool-local readers and nonnegative unit-sum weights.

    deltas[j,i] is pilot j's FP32 response relative to the same anchor at
    position i. visibility[i,g] is the visible head fraction for actor g.
    Match the full mean action Gram (including signed cross terms), with
    0.01 times the mean squared visibility mismatch as a secondary penalty.
    Retain the evenly spaced baseline if relative Gram error would increase.
    """
    if deltas.ndim != 3 or deltas.dtype != torch.float32 or not deltas.numel():
        raise ValueError("expected nonempty FP32 deltas [J,N,D]")
    n = deltas.shape[1]
    if visibility.ndim != 2 or visibility.shape[0] != n or not visibility.shape[1]:
        raise ValueError("expected visibility [N,G] for the same role")
    if type(width) is not int or not 1 <= width <= n:
        raise ValueError("width must be an integer in [1,N]")
    vis = visibility.to(device=deltas.device, dtype=torch.float64)
    if not ((vis >= 0) & (vis <= 1)).all():
        raise ValueError("visible head fractions must be in [0,1]")

    gram = _grams(deltas)
    target = gram.mean(0)
    if not torch.isfinite(target).all():
        raise ValueError("nonfinite response Gram")
    # A zero mean of PSD matrices implies all are zero. Only visibility
    # distinguishes readers in that case.
    gram.sub_(target).div_(target.norm().clamp_min(torch.finfo(gram.dtype).tiny))
    vis = vis - vis.mean(0)
    features = torch.cat((gram, vis * (0.1 / math.sqrt(vis.shape[1]))), dim=1)
    uniform = ((2 * torch.arange(width, device=deltas.device) + 1) * n) // (2 * width)
    equal = gram.new_full((width,), 1 / width)
    idx, weights = _exchange(features, uniform.clone(), equal)

    def errors(rows, w):
        w = w / w.sum()  # Report averages after rounding the weights to FP32.
        return (w @ gram[rows]).norm(), (w @ vis[rows]).square().mean().sqrt()

    base, base_vis = errors(uniform, equal)
    weights = weights.float()
    error, vis_error = errors(idx, weights.double())
    fallback = error > base + 1e-12
    if fallback:
        idx, weights = uniform, equal.float()
        error, vis_error = errors(idx, weights.double())
    info = {
        "pool_size": n,
        "pilot_count": deltas.shape[0],
        "relative_gram_error": error.item(),
        "uniform_relative_gram_error": base.item(),
        "visibility_rmse": vis_error.item(),
        "uniform_visibility_rmse": base_vis.item(),
        "effective_readers": weights.double().square().sum().reciprocal().item(),
        "uniform_fallback": bool(fallback),
    }
    return idx, weights, info
