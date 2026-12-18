"""P2 estimator for the pinned, bias-free H3 SwiGLU.

Create a SharedProjectionCache inside one call to _calibrate. Pass it to
shared_tail_estimate for each actor, then release it before offload. The
actor's current heads may change, but the block weights and time embedding
must be immutable. Always check shortlisted actions on the native path:
composing the projections changes BF16 rounding.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class SharedProjectionCache:
    """Tables keyed by actual AdaLN index, head and head width, never index % 3."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.block = self.context = self.modulation = None
        self.tables = {}

    def bind(self, block, context, dtype):
        if self.modulation is None:
            _, _, ga, beta, scale, gf = block.adaln_proj(context.temb)
            gamma = block.norm2.weight.to(dtype) * (1 + scale.to(dtype))
            self.modulation = ga, beta, gamma, gf
            self.block, self.context = block, context
        elif self.block is not block or self.context is not context:
            raise ValueError("P2 cache belongs to another block or context; clear before reuse")
        return self.modulation

    @property
    def nbytes(self):
        tensors = list(self.tables.values()) + list(self.modulation or ())
        return sum(t.numel() * t.element_size() for t in tensors)


@torch.no_grad()
def shared_tail_estimate(block, context, rows, heads_b, head, candidate_heads, *,
                         rank_rtol, span_rtol, cache=None, reference_preactivations=None):
    """Single-head [R,M,I] alternatives for heads_b [H,M,I] in rows order.

    Like finite_tail_estimate, returns a list of [1,M,D] states and a report.
    The two rank tolerances are API-compatible only. There is no truncation.
    Optional unactivated fused projection p0 [M,2F] must be from the same
    base heads and rows. Otherwise project the base once and count that work.
    """
    count = len(candidate_heads)
    info = dict(used=False, candidate_count=count, estimator="shared_T")
    if not count:
        return None, dict(info, reason="no_candidates")
    if not hasattr(block.ff, "net") or not hasattr(block.ff.net[0], "proj"):
        return None, dict(info, reason="not_pinned_swiglu")
    fused, down = block.ff.net[0].proj, block.ff.net[2]
    wo, dropout = block.attn.to_out[:2]
    if (fused.bias is not None or down.bias is not None or not hasattr(wo, "weight")
            or getattr(dropout, "training", False) and getattr(dropout, "p", 0)):
        return None, dict(info, reason="unsupported_tail")
    nh, n, width = heads_b.shape
    if (not 0 <= head < nh or not n or len(rows) != n
            or candidate_heads.shape != (count, n, width) or nh * width != wo.weight.shape[1]):
        raise ValueError("expected nonempty rows and single-head [R,M,I] actions")
    out, dim = fused.weight.shape
    dtype = torch.float64 if fused.weight.dtype == torch.float64 else torch.float32
    if cache is None:
        cache = SharedProjectionCache()
    ga, beta, gamma, gf = cache.bind(block, context, dtype)
    ids = context.indices.index_select(0, rows)
    positions = {}
    for i, idx in enumerate(ids.tolist()):
        positions.setdefault(idx, []).append(i)

    # The WO bias is in z0 only. Each entry concatenates p_beta and T^T
    # into one projection. Do not promote the full [2F,D] weight to FP32.
    wh = wo.weight[:, head * width:(head + 1) * width].to(dtype)
    misses = 0
    terms = []
    for idx, row_ids in positions.items():
        key = (idx, head, width)
        if key not in cache.tables:
            design = wh.T * (gamma[idx] * ga[idx].to(dtype))
            inputs = torch.cat((beta[idx:idx+1].to(dtype), design))
            cache.tables[key] = fused(inputs.to(fused.weight.dtype)).to(dtype)
            misses += 1
        loc = None if len(positions) == 1 else torch.tensor(row_ids, device=rows.device)
        terms.append((loc, cache.tables[key]))

    merge = heads_b.transpose(0, 1).flatten(1)
    gate_a = ga.index_select(0, ids)
    z0 = context.hidden[0].index_select(0, rows) + gate_a * dropout(wo(merge))
    z = z0.to(dtype)
    gate_f = gf.index_select(0, ids).to(dtype)
    eps = block.norm2.eps
    if eps is None:
        eps = torch.finfo(z0.dtype).eps
    if reference_preactivations is None:
        # sigma0*(p0 - p_beta) = W_ug Gamma z0. Direct evaluation avoids
        # subtracting two separately rounded projections of the shift.
        radial = fused((gamma.index_select(0, ids) * z).to(fused.weight.dtype)).to(dtype)
    else:
        if reference_preactivations.shape != (n, out):
            raise ValueError("reference_preactivations must be [M,2F]")
        sigma0 = (z.square().mean(-1, keepdim=True) + eps).sqrt()
        shifts = terms[0][1][0]
        if len(terms) > 1:
            shifts = torch.empty(n, out, dtype=dtype, device=z.device)
            for loc, table in terms:
                shifts.index_copy_(0, loc, table[0].expand(len(loc), -1))
        radial = sigma0 * (reference_preactivations.to(dtype) - shifts)

    # Recompute the true row RMS even for a nearly cancelling head change.
    # Limit temporary fused activations to about 16M elements per batch.
    batch = max(1, (16 << 20) // (n * out))
    states = []
    for actions in candidate_heads.split(batch):
        do = actions.to(dtype) - heads_b[head].to(dtype)
        za = z + gate_a.to(dtype) * F.linear(do, wh)
        inv = torch.rsqrt(za.square().mean(-1, keepdim=True) + eps)
        if len(terms) == 1:
            table = terms[0][1]
            pre = do @ table[1:]
            pre.add_(radial).mul_(inv).add_(table[0])
        else:
            pre = torch.empty(len(actions), n, out, dtype=dtype, device=z.device)
            for loc, table in terms:
                part = do.index_select(1, loc) @ table[1:]
                part.add_(radial.index_select(0, loc)).mul_(inv.index_select(1, loc)).add_(table[0])
                pre.index_copy_(1, loc, part)
        up, gate = pre.chunk(2, -1)
        y = down((up * F.silu(gate)).to(down.weight.dtype)).to(dtype)
        states.extend((za + gate_f * y).to(z0.dtype).split(1))

    base_rows = n if reference_preactivations is None else 0
    build = (misses * (width + 1) + base_rows) * dim * out
    actions = count * n * (width * out + dim * (out // 2))
    direct = count * n * dim * (out + out // 2)
    info.update(used=True, groups=len(terms), cache_hits=len(terms) - misses,
                cache_misses=misses, cache_bytes=cache.nbytes, base_projection_rows=base_rows,
                projection_mac_ratio=(build + actions) / direct,
                mac_scope="FFN only, includes uncached T, shift and reference projections")
    return states, info
