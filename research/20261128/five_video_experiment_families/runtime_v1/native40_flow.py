"""Four-native-pair guided predictors for the Native40 S18 comparison."""
from collections import deque
import math

import torch


EPS = 1e-12


def eigenspace(matrix, limit):
    eigenvalues, right = torch.linalg.eigh(matrix.T @ matrix)
    eigenvalues = eigenvalues.flip(0).clamp_min(0)
    singular = eigenvalues.sqrt()
    rank = min(limit, int((singular > 1e-4 * singular[0]).sum()))
    return singular, right.flip(1)[:, :rank]


def forecast(kind, states, values, times, current, time, rank_limit=2):
    """Consume logical [4,D] observations with descending model times."""
    n = values.shape[1]
    previous = values[-1]
    info = dict(time_span=float(times[0] - times[-1]), rank=None, coefficients_l2=None,
                perpendicular_relative_l2=None, fallback=None, affine_error=None)
    if kind == "hold":
        return previous, info
    if kind == "vgen":
        q = torch.cat((values.T / math.sqrt(n), torch.ones_like(times)[None]), dim=0)
        dt = times.diff()
        assert (dt.abs() >= EPS).all()
        pre = q[:, :3]
        singular, vectors = eigenspace(pre, 3)
        rank = vectors.size(1)
        info.update(rank=rank, singular_values=singular.tolist())
        if rank == 0:
            info["fallback"] = "ZERO_GENERATOR_RANK"
            return previous, info
        transform = vectors / singular[:rank]
        a = (q.diff(dim=1) / dt) @ transform
        b = (pre @ transform).T
        delta = time - times[-1]
        block = torch.zeros((2 * rank, 2 * rank), device=q.device, dtype=torch.float64)
        block[:rank, :rank] = delta * (b @ a)
        block[:rank, rank:] = delta * torch.eye(rank, device=q.device, dtype=torch.float64)
        weights = torch.linalg.matrix_exp(block)[:rank, rank:] @ (b @ q[:, -1])
        predicted = q[:, -1] + a @ weights
        info.update(affine_error=float((predicted[-1] - 1).abs()), coefficients_l2=float(weights.norm()))
        return predicted[:-1] * math.sqrt(n), info
    xi = torch.cat((states / math.sqrt(n), times[:, None]), dim=1)
    dxi = torch.cat(((current / math.sqrt(n)), torch.tensor([time], device=current.device, dtype=torch.float64))) - xi[-1]
    if kind == "scalar":
        if float(times[0] - times[-1]) < EPS:
            info["fallback"] = "TIME_SPAN"
            return previous, info
        u = (times - times[-1]) / (times[0] - times[-1])
        t = (time - times[-1]) / (times[0] - times[-1])
        design = torch.stack((torch.ones_like(u), u, u.square()), dim=1)
        singular = torch.linalg.svdvals(design)
        if int((singular > EPS * singular[0]).sum()) < 3:
            info["fallback"] = "TEMPORAL_FIT_RANK_DEFICIENT"
            return previous, info
        weights = torch.stack((torch.zeros_like(t), t, t.square())) @ torch.linalg.pinv(design, rtol=EPS)
        direction = weights @ values
        direction_norm = direction.norm()
        denominator = (xi[-1] - xi[-2]).norm()
        if min(float(denominator), float(direction_norm)) < EPS:
            info["fallback"] = "DEGENERATE_MAGNITUDE_OR_DIRECTION"
            return previous, info
        magnitude = (values[-1] - values[-2]).norm() * dxi.norm() / denominator
        info["coefficients_l2"] = float(weights.norm())
        return previous + (magnitude / direction_norm) * direction, info
    assert kind == "ms"
    secants = (xi[:3] - xi[-1]).T
    outputs = (values[:3] - previous).T
    singular, right = eigenspace(secants, rank_limit)
    rank = right.size(1)
    info.update(rank=rank, singular_values=singular.tolist())
    if rank == 0:
        info["fallback"] = "ZERO_SECANT_RANK"
        return previous, info
    transform = right / singular[:rank]
    left = secants @ transform
    projection = left.T @ dxi
    coeff = transform @ projection
    info.update(coefficients_l2=float(coeff.norm()),
                perpendicular_relative_l2=float((dxi - left @ projection).norm() / dxi.norm().clamp_min(EPS)))
    return previous + outputs @ coeff, info


class GuidedHistory:
    def __init__(self, kind, rank_limit):
        self.kind, self.rank_limit = kind, rank_limit
        self.records = deque(maxlen=4)
        self.expert = self.dtype = None

    def select(self, expert):
        if expert != self.expert:
            self.records.clear()
            self.expert, self.dtype = expert, None

    def observe(self, time, z, flow):
        assert not self.records or self.records[-1][0] > time
        assert self.dtype in (None, flow.dtype)
        self.dtype = flow.dtype
        self.records.append((time, z.detach().float().clone(), flow.detach().float().clone()))

    def predict(self, time, z):
        if len(self.records) < 4:
            return None, dict(fallback="COLD_START")
        times, states, values = zip(*self.records, strict=True)
        assert times[-1] > time
        if self.kind == "hold":
            return values[-1].to(self.dtype), dict(fallback=None)
        times = torch.tensor(times, device=z.device, dtype=torch.float64)
        states = torch.stack(states).flatten(1).double()
        values = torch.stack(values).flatten(1).double()
        pred, info = forecast(self.kind, states, values, times, z.flatten().double(), time, self.rank_limit)
        cast = pred.reshape_as(z).to(self.dtype)
        assert torch.isfinite(cast).all(), "nonfinite guided forecast"
        return cast, info


def verify_device(builder_dir, device):
    import sys
    import numpy as np
    sys.path.insert(0, str(builder_dir))
    try:
        from verify_native40_algebra import generator_factors, generator_action, multisecant_increment, scalar_prediction
    finally:
        sys.path.pop(0)
    rng = np.random.default_rng(17)
    z, values, current = rng.normal(size=(4, 37)), rng.normal(size=(4, 37)), rng.normal(size=37)
    times = np.array([.999, .994, .989, .983])
    target_time = .952
    xi = np.c_[z / math.sqrt(37), times]
    target = np.r_[current / math.sqrt(37), target_time]
    q = np.r_[values.T / math.sqrt(37), np.ones((1, 4))]
    a, b = generator_factors(q, times)
    oracle = dict(hold=values[-1],
                  vgen=generator_action(a, b, q[:, -1], target_time - times[-1])[:-1] * math.sqrt(37),
                  scalar=scalar_prediction(xi, values, times, target, target_time),
                  ms=values[-1] + multisecant_increment((xi[:3] - xi[-1]).T, (values[:3] - values[-1]).T, target - xi[-1]))
    tensors = [torch.as_tensor(x, device=device) for x in (z, values, times, current)]
    errors = {}
    for kind, expected in oracle.items():
        proposed, _ = forecast(kind, *tensors, target_time)
        errors[kind] = float(np.max(np.abs(expected - proposed.cpu().numpy())))
        assert errors[kind] < 1e-10
    return errors
