"""Fixed-query readback for disjoint finite actions in the successor block.

All positions are original sequence coordinates. Only reader x key rectangles
are materialized. This diagnostic uses FP32, not the deployed BF16 reduction.
"""

import torch


def compose(base, z, key, value):
    """Combine one state per group, normalized to the same base partition.

    base [H,R,D], z [G,H,R], key/value [G,H,R,D]. Changes of K and V
    describe a telescoping path through (K',V) and then (K',V'). Additive
    comparison sums the independently normalized single-group displacements.
    """
    if (
        base.ndim != 3 or z.ndim != 3 or not len(z) or z.shape[1:] != base.shape[:2]
        or key.shape != (len(z), *base.shape) or value.shape != key.shape
    ):
        raise ValueError("incompatible reader and group tables")
    t = key + value
    den = 1 + z.sum(0)
    # The base and every counterfactual MUST have nonempty support. A rounded
    # nonpositive ratio is a numerical failure, not an invitation to clip it.
    if not ((den > 0).all() & (z > -1).all() & torch.isfinite(den).all()):
        raise FloatingPointError("unsafe ratio of attention partition functions")
    return dict(
        base=base, z=z, key=key, value=value, t=t,
        joint=t.sum(0) / den[..., None],
        add=(t / (1 + z)[..., None]).sum(0),
        key_only=key.sum(0) / den[..., None],
        value_only=value.sum(0) / den[..., None],
        bound=torch.linalg.vector_norm(t, dim=-1).sum(0) / den,
    )


def _indices(x):
    x = torch.as_tensor(x)
    if x.ndim != 1 or x.is_floating_point() or x.dtype == torch.bool or x.is_complex():
        raise ValueError("expected a vector of integer positions")
    return x.to(dtype=torch.long, device="cpu")


@torch.no_grad()
def readback(q, k, v, k_new, v_new, mask, ids, readers, group_ids, *, groups=4, chunk=8):
    """Build normalized Z/U changes and audit against direct masked attention.

    Q/K/V and new K/V are [H,N,D]. Caller separately checks identical reader
    queries. mask [H,B,B] is the actual fixed successor support. ids maps N
    rows to blocks. group_ids maps each row to an actor group or -1 for frozen
    background. Only rows assigned to a group may differ between K/V variants.
    """
    if (
        q.ndim != 3 or not all(q.shape) or chunk < 1 or groups < 1
        or any(x.shape != q.shape or x.device != q.device or not x.is_floating_point()
               for x in (q, k, v, k_new, v_new))
        or mask.ndim != 3 or mask.dtype != torch.bool
        or mask.size(0) != q.size(0) or mask.size(1) != mask.size(2)
    ):
        raise ValueError("invalid projections or visibility mask")
    h, n, d = q.shape
    ids, readers, labels = map(_indices, (ids, readers, group_ids))
    if (
        len(ids) != n or len(labels) != n or ids.min() < 0 or ids.max() >= mask.size(1)
        or not len(readers) or readers.min() < 0 or readers.max() >= n
        or readers.unique().numel() != len(readers) or labels.min() < -1
        or labels.max() >= groups or (labels[readers] != -1).any()
    ):
        raise ValueError("invalid layout, groups or protected readers")
    if q.is_cuda and torch.get_float32_matmul_precision() != "highest":
        raise ValueError("FP32 identity audit requires highest matmul precision")
    dev = q.device
    rb = ids[readers].to(mask.device)
    indices = [torch.where(labels == g)[0].to(dev) for g in range(groups)]
    frozen = (labels == -1).to(dev)
    readers, ids = readers.to(dev), ids.to(dev)
    base = torch.empty((h, len(readers), d), device=dev, dtype=torch.float32)
    direct = torch.empty_like(base)
    key = base.new_zeros((groups, *base.shape))
    value = torch.zeros_like(key)
    z = base.new_zeros(key.shape[:-1])
    unchanged = torch.ones((), dtype=torch.bool, device=dev)
    with torch.autocast(device_type=dev.type, enabled=False):
        for start in range(0, h, chunk):
            sl = slice(start, start + chunk)
            query = q[sl].index_select(1, readers).float()
            visible = mask[sl].index_select(1, rb).to(dev).index_select(2, ids)

            def logits(keys):
                x = query @ keys[sl].float().transpose(1, 2)
                return x.mul_(d ** -0.5).masked_fill_(~visible, -torch.inf)

            a, b = logits(k), logits(k_new)
            old, new = v[sl].float(), v_new[sl].float()
            for x, y in ((k, k_new), (v, v_new)):
                unchanged &= ~((x[sl] != y[sl]).any(-1) & frozen).any()
            # Independent reconstruction, with a different stable normalizer.
            direct[sl] = b.softmax(-1) @ new
            shift = torch.maximum(a.amax(-1, keepdim=True), b.amax(-1, keepdim=True))
            a.sub_(shift).exp_()
            b.sub_(shift).exp_()
            den0 = a.sum(-1, keepdim=True)
            a.div_(den0)
            b.div_(den0)
            base[sl] = a @ old
            dp = b - a
            for g, idx in enumerate(indices):
                if not len(idx):
                    continue
                diff = dp.index_select(2, idx)
                v0 = old.index_select(1, idx)
                z[g, sl] = diff.sum(-1)
                key[g, sl] = diff @ v0 - z[g, sl, :, None] * base[sl]
                value[g, sl] = b.index_select(2, idx) @ (new.index_select(1, idx) - v0)
    if not unchanged:
        raise ValueError("frozen background K/V changed")
    result = compose(base, z, key, value)
    residual = direct - (base + result["joint"])
    error = residual.abs().amax()
    if not torch.isfinite(error):
        raise FloatingPointError("nonfinite attention reconstruction")
    result.update(direct=direct, max_abs=error)
    return result


def scores(result, reader_roles):
    """Relative squared head errors by role, before output projection and FFN.

    Roles select positions along the reader axis R, not absolute token IDs.
    The bound uses the triangle inequality within each fixed query/head.
    """
    base = result["base"]
    energy = base.square().sum((0, 2))
    losses = {
        name: result[name].square().sum((0, 2))
        for name in ("joint", "add", "key_only", "value_only")
    }
    losses["bound"] = result["bound"].square().sum(0)
    if "direct" in result:
        losses["direct"] = (result["direct"] - base).square().sum((0, 2))
    out = {name: {} for name in losses}
    for role, selected in reader_roles.items():
        pos = torch.as_tensor(selected)
        if pos.dtype == torch.bool:
            if pos.shape != energy.shape:
                raise ValueError("expected a reader-length role mask")
            pos = torch.where(pos)[0]
        pos = _indices(pos)
        if not len(pos) or pos.min() < 0 or pos.max() >= len(energy) or pos.unique().numel() != len(pos):
            raise ValueError("invalid role positions")
        pos = pos.to(base.device)
        den = energy[pos].sum()
        if not (torch.isfinite(den) & (den > 0)):
            raise FloatingPointError("undefined relative head score")
        for name, loss in losses.items():
            out[name][role] = loss[pos].sum() / den
    return out
