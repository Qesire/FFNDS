"""Signed terminal-response models for a frozen panel, one output role at a time.

The additive model uses only single-group suffixes. Both corrections regress
the same signed *vector residuals* on the same prespecified joint labels.
Neither the reference error nor any test label enters the regression.
"""

import math

import torch


# Bound temporary FP64 panels, even for packed video outputs. Model weights
# live in action space, so all terminal dimensions can be streamed separately.
_BLOCK_ELEMENTS = 1 << 20


def _blocks(x):
    """Yield [actions, features] panels in logical flattening order."""
    n = len(x)
    if x.numel() <= _BLOCK_ELEMENTS:
        yield x.reshape(n, -1).double()
    elif x.is_contiguous():
        for part in x.view(n, -1).split(max(1, _BLOCK_ELEMENTS // n), 1):
            yield part.double()
    else:
        # Avoid copying an entire strided tensor just to flatten it.
        step = max(1, _BLOCK_ELEMENTS // (x.numel() // x.size(1)))
        for part in x.split(step, 1):
            yield from _blocks(part.squeeze(1) if part.size(1) == 1 else part)


def _panel(actions, fit_ids, test_ids, device):
    a = torch.as_tensor(actions, device="cpu")
    if a.ndim != 2 or not a.numel() or a.dtype not in (torch.int32, torch.int64) or (a < 0).any():
        raise ValueError("expected nonnegative integer action codes [N,G]")
    if a[0].any() or len(a.unique(dim=0)) != len(a):
        raise ValueError("need distinct actions with identity first")
    count = (a != 0).sum(1)
    singles = torch.where(count == 1)[0]
    groups = a[singles].argmax(1)
    incidence = a[:, groups] == a[singles, groups]
    if not len(singles) or not torch.equal(incidence.sum(1), count):
        raise ValueError("missing single-group action")

    labelled = count <= 1
    parts = []
    for ids in (fit_ids, test_ids):
        ids = torch.as_tensor(ids, device="cpu")
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("expected one-dimensional integer row indices")
        ids = ids.long()
        if (
            (ids < 0).any()
            or (ids >= len(a)).any()
            or len(ids.unique()) != len(ids)
            or labelled[ids].any()
        ):
            raise ValueError("fit and test must be disjoint sets of joint actions")
        labelled[ids] = True
        parts.append(ids)
    return (
        singles.to(device),
        incidence.to(device, torch.float64),
        parts[0].to(device),
        labelled.to(device),
    )


def _dual_weights(cross, fit, ridge):
    """X X_fit^T (X_fit X_fit^T + lambda I)^-1 with no intercept.

    Scale lambda by the fit-only mean squared feature norm. With an entirely
    silent fit panel, return the additive prediction even for active tests.
    """
    gram = cross[fit]
    scale = gram.diagonal().mean()
    if not torch.isfinite(cross).all():
        raise ValueError("nonfinite feature Gram")
    if scale == 0:
        return torch.zeros_like(cross)
    gram.diagonal().add_(ridge * scale)
    return torch.linalg.solve(gram, cross.T).T


def _weights(reader, singles, incidence, fit, ridge):
    cross = incidence.new_zeros((len(incidence), len(fit)))
    if not len(fit):
        return cross, cross
    # Inner product of unordered active pairs of (group, option) indicators.
    # Two actions sharing c nonzero coordinates share c*(c-1)/2 pairs.
    c = incidence @ incidence[fit].T
    action = _dual_weights(c * (c - 1) / 2, fit, ridge)
    for feature in _blocks(reader):
        change = feature - feature[:1]
        joint = change - incidence @ change[singles]
        cross.addmm_(joint, joint[fit].T)
    return action, _dual_weights(cross, fit, ridge)


@torch.no_grad()
def fit_terminal(actions, fit_ids, test_ids, reader, delta, error, *, ridge=1e-3, return_delta=True):
    """Fit and score one role using the same fixed reader rows for every action.

    actions[0] is identity. Include one isolated action for each active option.
    fit_ids and test_ids index distinct joint rows. Other joint rows may have
    unknown terminal values (e.g. NaN). reader[N,R,D] holds full local outputs.
    delta[N,...] holds signed velocity changes relative to identity. error is
    identity velocity minus the chosen reference, flattened in the same order.

    Returns actual, add, action (pair features) and reader (exact interactions).
    Each gives FP64 per-action norm2, sse, gain and rel_l2 on delta.device.
    Positive gain = identity SSE minus predicted SSE, before normalization.
    rel_l2 compares signed prediction to true change. It is zero for two zero
    responses and infinite for spurious motion on a silent target. Unlabelled
    rows have NaN truth and relative error but fully available predictions.
    Set return_delta=False to omit full FP64 vector outputs.
    """
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("need positive finite relative ridge")
    if not all(t.is_floating_point() and t.numel() for t in (reader, delta, error)):
        raise ValueError("expected nonempty floating-point tensors")
    if reader.ndim < 2 or delta.ndim < 2 or len(actions) != len(delta) or len(reader) != len(delta):
        raise ValueError("one reader and terminal tensor required per action")
    if error.numel() != delta[0].numel() or not torch.isfinite(error).all():
        raise ValueError("invalid reference error")
    if torch.count_nonzero(delta[0]):
        raise ValueError("terminal changes must be relative to identity")
    dev = delta.device
    singles, incidence, fit, labelled = _panel(actions, fit_ids, test_ids, dev)
    if reader.device != dev:
        raise ValueError("reader and terminal tensors must share a device")
    action_w, reader_w = _weights(reader, singles, incidence, fit, ridge)

    n = len(delta)
    result = {}
    for name in ("actual", "add", "action", "reader"):
        row = {k: incidence.new_zeros(n) for k in ("norm2", "sse", "gain", "rel_l2")}
        if return_delta:
            row["delta"] = incidence.new_empty(delta.shape)
        result[name] = row

    ref = error.reshape(-1).to(dev, torch.float64)
    start = 0
    for truth in _blocks(delta):
        end = start + truth.size(1)
        e = ref[start:end]
        add = incidence @ truth[singles]
        residual = truth[fit] - add[fit]
        for name, pred in (
            ("actual", truth),
            ("add", add),
            ("action", add + action_w @ residual),
            ("reader", add + reader_w @ residual),
        ):
            row = result[name]
            if return_delta:
                row["delta"].view(n, -1)[:, start:end] = pred
            sq = pred.square().sum(1)
            row["norm2"] += sq
            row["sse"] += (e + pred).square().sum(1)
            row["gain"] -= 2 * (pred * e).sum(1) + sq
            row["rel_l2"] += (pred - truth).square().sum(1)
        start = end

    for value in result["actual"].values():
        value[~labelled] = torch.nan
    energy = result["actual"]["norm2"]
    for name, row in result.items():
        for key in ("norm2", "gain", "sse"):
            value = row[key][labelled] if name == "actual" else row[key]
            if not torch.isfinite(value).all():
                raise ValueError("nonfinite labelled terminal response or prediction")
        diff = row["rel_l2"]
        row["rel_l2"] = torch.where((energy == 0) & (diff == 0), 0.0, diff / energy).sqrt()
    return result
