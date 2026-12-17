"""Runtime estimators for protected functional routing (training-free).

All statistics use the original post-norm/post-RoPE token identities.  Bounds
are real-arithmetic bounds with a floating-point safety margin; they are not a
certificate for BF16 probability rounding. The native whole-block teacher
remains the acceptance authority. No held-out reader is used in selection.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .math_ops import ScaledZU, merge_zu, scaled_zu, zu_output


@dataclass
class KeyMoments:
    mean: torch.Tensor       # [tiles, d]
    radius: torch.Tensor     # maximum centered key norm
    factor: torch.Tensor     # [tiles, r, d], orthonormal token-probe projection
    residual_trace: torch.Tensor
    counts: torch.Tensor


@torch.no_grad()
def key_moments(k, ids, tiles, rank=2):
    """PSD covariance lower factor from disjoint, centered token samples.

    Each selected standard basis vector in token space is orthonormal.
    The omitted covariance is PSD; its trace bounds any missing direction.
    This is cheaper than a per-tile covariance eigendecomposition.
    """
    k = k.float()
    ids = ids.to(k.device)
    counts = torch.bincount(ids, minlength=tiles)
    if not bool((counts > 0).all()):
        raise ValueError("every logical tile must contain a token")
    mean = torch.zeros((tiles, k.shape[-1]), device=k.device).index_add_(0, ids, k)
    mean = mean / counts[:, None]
    centered = k - mean[ids]
    energy = centered.square().sum(-1)
    trace = torch.zeros(tiles, device=k.device).index_add_(0, ids, energy) / counts
    radius2 = torch.zeros_like(trace).scatter_reduce_(0, ids, energy, reduce="amax", include_self=True)
    order = torch.argsort(ids, stable=True)
    start = counts.cumsum(0) - counts
    r = min(rank, int(counts.max().item()))
    if r:
        # Evenly spaced distinct positions if size >= r; invalid slots are zero.
        slot = torch.arange(r, device=k.device)[None, :]
        valid = slot < counts[:, None]
        offsets = (slot * counts[:, None] // r).clamp_max(counts[:, None] - 1)
        offsets = torch.where(counts[:, None] < r, slot.clamp_max(counts[:, None] - 1), offsets)
        index = order[start[:, None] + offsets]
        factor = centered[index] * valid[..., None] / counts.sqrt()[:, None, None]
    else:
        factor = k.new_zeros((tiles, 0, k.shape[-1]))
    residual = (trace - factor.square().sum(dim=(-1, -2))).clamp_min(0)
    # Conservative FP32 allowance for the moment computation; not interval FP.
    residual = residual + 32 * torch.finfo(torch.float32).eps * trace
    return KeyMoments(mean, radius2.sqrt(), factor, residual, counts)


def log_mass_intervals(q, moments: KeyMoments, *, margin=2e-5):
    """Per-query log-partition intervals for the original key tiles.

    log E exp(x) lies between log(1+beta_- Var x) and
    log(1+beta_+ Var x). For large xi use the integral upper bound
    beta_+ <= exp(xi)/2. Include the trivial psi <= xi upper bound.
    """
    q = q.float()
    d = q.shape[-1]
    mu = q @ moments.mean.T / math.sqrt(d)
    xi = q.norm(dim=-1, keepdim=True) * moments.radius[None] / math.sqrt(d)
    q2 = q.square().sum(-1, keepdim=True)
    lower_var = torch.einsum("qd,trd->qtr", q, moments.factor).square().sum(-1) / d
    lower_var = (lower_var * (1 - 32 * torch.finfo(q.dtype).eps)).clamp_min(0)
    upper_var = torch.minimum(lower_var + q2 * moments.residual_trace[None] / d, xi.square())
    upper_var = torch.maximum(upper_var, lower_var)
    x = xi.clamp_min(1e-3)
    small = xi < 1e-3
    beta_lo = (torch.expm1(-x) + x) / x.square()
    beta_lo = torch.where(small, 0.5 * torch.exp(-xi), beta_lo)
    lo = torch.log1p(beta_lo.clamp_min(0) * lower_var)
    # log beta upper without overflow
    safe = x.clamp_max(40)
    beta_hi = (torch.expm1(safe) - safe) / safe.square()
    log_beta_hi = torch.where(x <= 40, beta_hi.clamp_min(1e-20).log(), xi - math.log(2))
    log_beta_hi = torch.where(small, xi - math.log(2), log_beta_hi)
    hi = torch.minimum(xi, F.softplus(log_beta_hi + upper_var.clamp_min(1e-38).log()))
    hi = torch.maximum(lo, hi)
    base = mu + moments.counts.float().log()[None]
    pad = margin * (1 + base.abs() + xi)
    return base + lo - pad, base + hi + pad


def probability_bounds(lo, hi):
    """Bounds for each row's normalized block probabilities, then mean rows."""
    if lo.shape != hi.shape:
        raise ValueError("interval shape mismatch")
    lower = (lo - torch.logsumexp(hi, -1, keepdim=True)).exp()
    upper = (hi - torch.logsumexp(lo, -1, keepdim=True)).exp().clamp_max(1)
    return lower.mean(0), upper.mean(0)


def exact_block_mass(logits, ids, tiles):
    p = logits.float().softmax(-1).mean(0)
    return torch.zeros(tiles, device=p.device).index_add_(0, ids.to(p.device), p)


def interval_boundary(q, k, ids, keep, protected, sizes, query_block, limit, moments):
    """Certified shortlist of the lowest retained/highest omitted mass blocks.

    Eliminate blocks whose intervals cannot enter the first 'limit' in their
    size class. If interval ordering is undecided, refine with exact FP32
    scores (including the common denominator). Report interval effectiveness.
    """
    lo, hi = log_mass_intervals(q, moments)
    lower, upper = probability_bounds(lo, hi)
    keep, protected, sizes = (x.to(lower.device) for x in (keep, protected, sizes))
    drop = keep & ~protected
    drop[query_block] = False
    add = ~keep & ~protected
    possible_drop = torch.zeros_like(drop)
    possible_add = torch.zeros_like(add)
    for size in sorted(set(sizes[drop].tolist()) & set(sizes[add].tolist())):
        di = torch.where(drop & (sizes == size))[0]
        ai = torch.where(add & (sizes == size))[0]
        dcut = upper[di].sort().values[min(limit, len(di)) - 1]
        acut = lower[ai].sort(descending=True).values[min(limit, len(ai)) - 1]
        possible_drop[di[lower[di] <= dcut]] = True
        possible_add[ai[upper[ai] >= acut]] = True
    # Exact mass is needed for candidate ordering and modality constraints.
    # Shortlisting reduces the candidate set, not the cost of this normalization.
    logits = q.float() @ k.float().T * q.shape[-1] ** -0.5
    mass = exact_block_mass(logits, ids, len(sizes))
    # Use the same denominator as the native proposal statistics, then
    # certify only the pair-enumeration shortlist. Full logits are also reused
    # by modality competition and finite Z/U; their cost is counted once.
    guard = bool(((mass < lower - 2e-6) | (mass > upper + 2e-6)).any())
    info = {"possible_drop": int(possible_drop.sum()), "possible_add": int(possible_add.sum()),
            "eligible_drop": int(drop.sum()), "eligible_add": int(add.sum()),
            "max_interval_width": float((upper - lower).max()),
            "retained_mass_lower": float(lower[keep].sum().clamp_max(1)),
            "retained_mass_upper": float(upper[keep].sum().clamp_max(1)),
            "exact_boundary_guard_fallback": guard,
            "exact_mass_refinement": True}
    # Floating-point guard: exact boundary ordering has authority.
    return mass, logits, possible_drop, possible_add, info


def _competition_from_mass(dense, retained, floor=1e-12):
    total = retained.sum(-1, keepdim=True)
    if bool((total <= 0).any()):
        raise ValueError("empty retained support")
    selected = retained / total
    lost = (dense > floor) & (selected <= 0)
    kl = (dense * (dense.clamp_min(floor).log() - selected.clamp_min(floor).log())).sum(-1)
    return float(kl.clamp_min(0).mean()), lost


class ModalMassTable:
    """One full row softmax, small block/source statistics for every swap.

    The candidate normalizer and source numerators change jointly. The
    missing-group identity is preserved, not merely its cardinality.
    """
    def __init__(self, logits, block_ids, block_source):
        p = logits.float().softmax(-1)
        ids = block_ids.to(p.device).expand_as(p)
        self.source = block_source.to(p.device)
        self.groups = int(self.source.max().item()) + 1
        self.blocks = p.new_zeros((p.shape[0], len(self.source))).scatter_add_(1, ids, p)
        self.source_indices = self.source.expand_as(self.blocks)
        self.dense = p.new_zeros((p.shape[0], self.groups)).scatter_add_(
            1, self.source_indices, self.blocks)

    def retained(self, keep):
        return self.dense.new_zeros(self.dense.shape).scatter_add_(
            1, self.source_indices, self.blocks * keep.to(self.blocks.device))

    def score(self, retained):
        kl, lost = _competition_from_mass(self.dense, retained)
        return kl, int(lost.sum()), lost

    def swapped(self, keep, retained, drop, add):
        # Direct source recomposition avoids cancellation when the last
        # selected block of a source is removed.
        updated = retained.clone()
        sd, sa = int(self.source[drop]), int(self.source[add])
        new_keep = keep.clone()
        new_keep[drop], new_keep[add] = False, True
        for group in set((sd, sa)):
            chosen = new_keep & (self.source == group)
            updated[:, group] = self.blocks[:, chosen].sum(-1)
        return self.score(updated)


def modal_competition(logits, token_source, token_keep, *, floor=1e-12, return_missing=False):
    """D_KL(dense source shares || masked source shares), averaged over rows.

    A clipped diagnostic (floor specified) for zero-source mass, plus an
    explicit count of lost source groups. This uses the carrier/source labels,
    not the assumption that hidden content is purely unimodal.
    """
    p = logits.float().softmax(-1)
    groups = int(token_source.max().item()) + 1
    token_source = token_source.to(p.device)
    indices = token_source.expand_as(p)
    dense = p.new_zeros((p.shape[0], groups)).scatter_add_(1, indices, p)
    retained = p * token_keep.to(p.device)
    group_mass = p.new_zeros(dense.shape).scatter_add_(1, indices, retained)
    kl, lost = _competition_from_mass(dense, group_mass, floor)
    return (kl, int(lost.sum()), lost) if return_missing else (kl, int(lost.sum()))


def _zu_from_logits(logits, values):
    logits = logits.float()
    if logits.shape[-1] == 0:
        return ScaledZU(logits.new_full(logits.shape[:-1], -math.inf),
                        logits.new_zeros(logits.shape[:-1]),
                        logits.new_zeros((*logits.shape[:-1], values.shape[-1])))
    scale = logits.amax(-1)
    exp = (logits - scale[..., None]).exp()
    return ScaledZU(scale, exp.sum(-1), exp @ values.float())


def finite_head_outputs(logits, values, block_ids, keep, swaps):
    """Unrounded candidate attention from one fixed complement + variable atoms.

    No repeated full-key QK/PV per action. Every atom is a genuine original
    key block. Returns R x query_rows x head_dim in FP32. The native
    per-probability rounding is rechecked before a mask is accepted.
    """
    atoms = sorted(set(x for pair in swaps for x in pair))
    atom_ids = torch.tensor(atoms, device=block_ids.device)
    keep_list = keep.cpu().tolist()
    stable = keep[block_ids] & ~torch.isin(block_ids, atom_ids)
    common = _zu_from_logits(logits[:, stable], values[stable])
    terms = {}
    for atom in atoms:
        rows = block_ids == atom
        terms[atom] = _zu_from_logits(logits[:, rows], values[rows])
    output = []
    for drop, add in swaps:
        parts = [common] + [terms[i] for i in atoms if i != drop and (keep_list[i] or i == add)]
        output.append(zu_output(merge_zu(parts)))
    return torch.stack(output)


def next_reader_partition(q, k, v, rows):
    """One complement for all candidates of an actor, including all its heads."""
    complement = torch.ones(k.shape[1], dtype=torch.bool, device=k.device)
    complement[rows] = False
    return scaled_zu(q, k[:, complement], v[:, complement])


class ReaderPartitionTable:
    """Request-local positive Z/U table for the disjoint actor row blocks.

    Initialize with one full-key pass partitioned into fixed background and
    actors. Subsequent complements merge cached contributions, and a committed
    actor replaces only its own term. No total-minus-old subtraction.
    """
    def __init__(self, q, k, v, actors):
        self.q = q
        stable = torch.ones(k.shape[1], dtype=torch.bool, device=k.device)
        self.terms = {}
        for block, rows in actors.items():
            if not bool(stable[rows].all()):
                raise ValueError("actor row partitions overlap")
            stable[rows] = False
            self.terms[block] = scaled_zu(q, k[:, rows], v[:, rows])
        self.fixed = scaled_zu(q, k[:, stable], v[:, stable])

    def complement(self, block):
        return merge_zu([self.fixed] + [x for b, x in self.terms.items() if b != block])

    def replace(self, block, kb, vb):
        self.terms[block] = scaled_zu(self.q, kb, vb)


def next_reader_replace(q, complement, kb, vb):
    return zu_output(merge_zu([complement, scaled_zu(q, kb, vb)])).to(q.dtype)


def finite_tail_estimate(block, context, rows, heads_b, head, candidate_heads, *, rank_rtol, span_rtol):
    """RMS/Ada closure in the finite action span, with native weight projections.

    Candidate current-head outputs are unrounded Z/U. Use the original WO
    slice, gate and residual to form the affine family. Compute the measured
    rank before paying for gate/up basis projections. Native weight projection
    avoids converting the full H3 FFN to FP32. Native exact finalists are
    mandatory: BF16 arithmetic is not an exact real-valued linear map.
    """
    report = {"used": False, "candidate_count": len(candidate_heads)}
    if len(candidate_heads) < 4:
        report["reason"] = "too_few_candidates"
        return None, report
    if not hasattr(block.ff, "net") or not hasattr(block.ff.net[0], "proj"):
        report["reason"] = "not_pinned_swiglu"
        return None, report
    fused, down = block.ff.net[0].proj, block.ff.net[2]
    wo = block.attn.to_out[0]
    if fused.bias is not None or down.bias is not None or not hasattr(wo, "weight"):
        report["reason"] = "unsupported_tail"
        return None, report
    indices = context.indices.index_select(0, rows)
    _, _, ga, shift, scale, gf = block.adaln_proj(context.temb)
    ga, shift, scale, gf = (t.index_select(0, indices) for t in (ga, shift, scale, gf))
    merged = heads_b.transpose(0, 1).flatten(1, 2)
    z0 = context.hidden[0, rows] + ga * block.attn.to_out[1](wo(merged))
    dim, n = z0.shape[-1], len(rows)
    count = len(candidate_heads)
    width = heads_b.shape[-1]
    # WO's bias cancels in the difference. All other current heads fixed.
    delta_heads = candidate_heads.float() - heads_b[head].float()[None]
    delta = ga.float()[None] * F.linear(delta_heads, wo.weight[:, head*width:(head+1)*width].float())
    _, singular, vh = torch.linalg.svd(delta.transpose(0, 1), full_matrices=False)
    ranks = (singular > rank_rtol * singular[:, :1]).sum(-1)
    r = int(ranks.max())
    basis = vh[:, :r].transpose(-1, -2)
    coords = torch.einsum("rmd,mds->rms", delta, basis)
    recon = torch.einsum("mds,rms->rmd", basis, coords)
    rel = (delta - recon).norm(dim=-1) / delta.norm(dim=-1).clamp_min(1e-20)
    span_error = float(rel.max())
    s = r + 1
    # Include the extra reference gate/up projection; baseline residual known.
    ratio = (2*s + count + 2 + 2*count*s/dim) / (3*count)
    report.update(rank=r, span_relative_error=span_error, projection_mac_ratio=ratio)
    if span_error > span_rtol or ratio >= 1:
        report["reason"] = "span_or_cost_gate"
        return None, report
    z = z0.float()
    a = block.norm2.weight.float() * (1 + scale.float())
    sh, gate = shift.float(), gf.float()
    eps = float(block.norm2.eps)
    gram = basis.transpose(-1, -2) @ basis
    bz = torch.einsum("mds,md->ms", basis, z)
    norm2 = (z.square().sum(-1)[None] + 2*torch.einsum("rms,ms->rm", coords, bz)
             + torch.einsum("rmi,mij,rmj->rm", coords, gram, coords)) / dim
    direct = (z[None] + recon).square().mean(-1)
    norm2 = torch.where(norm2 <= 1e-5 * direct.clamp_min(eps), direct, norm2)
    rho = (norm2 + eps).sqrt()
    rho0 = (z.square().mean(-1) + eps).sqrt()
    c = torch.cat((coords/rho[..., None], (1/rho - 1/rho0)[..., None]), -1)
    design = torch.cat((a[..., None]*basis, (a*z)[..., None]), -1)
    # Pinned Diffusers SwiGLU: first half linear, second half SiLU gate.
    w_dtype = fused.weight.dtype
    projected = F.linear(design.transpose(-1, -2).to(w_dtype), fused.weight).float()
    ref = fused((a*z/rho0[:, None] + sh).to(w_dtype)).float()
    states = []
    # Chunk over candidates; do not materialize [R, M, 2F].
    for i in range(count):
        pre = ref + torch.einsum("ms,msf->mf", c[i], projected)
        up, gate_pre = pre.chunk(2, -1)
        y = down((up*F.silu(gate_pre)).to(down.weight.dtype)).float()
        states.append((z + recon[i] + gate*y).to(z0.dtype)[None])
    report["used"] = True
    return states, report


def drift_probe(logits, old_logits, keep, old_mass, *, mass_drop, absolute_floor):
    """Sampled-row coverage certificate and exact current coverage.

    The logit span bound applies only to the provided query rows. A failed
    bound is an uncertainty signal, not a proof of lost coverage.
    """
    delta = logits.float() - old_logits.to(logits.device).float()
    span = delta.amax(-1) - delta.amin(-1)
    a = old_mass.to(logits.device).clamp(1e-8, 1 - 1e-7)
    target = torch.minimum(a - mass_drop, torch.full_like(a, absolute_floor)).clamp_min(0)
    guaranteed = torch.sigmoid(torch.logit(a) - span)
    actual = (logits.float().softmax(-1) * keep.to(logits.device)).sum(-1)
    failed = (actual + 1e-6 < target)
    return {"min_certificate": float(guaranteed.min()), "min_actual": float(actual.min()),
            "min_target": float(target.min()), "max_span": float(span.max()),
            "uncertified_rows": int((guaranteed < target).sum()),
            "failed_rows": int(failed.sum())}, actual
