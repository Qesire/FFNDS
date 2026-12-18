"""Disjoint condition-row interventions for offline support scaling tests."""

from dataclasses import dataclass

import torch

from .deployed import check_mask


def pooled_scores(q, k, ids, sizes):
    """Rank only. This is a block proxy, not a bound on attention mass."""
    # The packed sequence need not be sorted. Reduce each block in its
    # original order, avoiding atomics and cancellation across blocks.
    ids = ids.long()
    order = torch.argsort(ids, stable=True)
    offset = sizes.cumsum(0) - sizes
    j = torch.arange(int(sizes.max()))
    valid = j[None] < sizes[:, None]
    positions = order[(offset[:, None] + j).masked_fill(~valid, 0)].to(q.device)
    valid = valid.to(q.device)
    lengths = sizes.float().to(q.device)

    def pool(x):
        a = x[:, positions].float().masked_fill_(~valid[None, :, :, None], 0)
        return a.sum(2) / lengths[:, None]

    return (pool(q) @ pool(k).transpose(1, 2)) * q.size(-1) ** -0.5 + lengths.log()


@dataclass
class SupportMenu:
    original: torch.Tensor
    groups: tuple
    # [head, writable condition block, key]. 1..4 = first deletion
    # quartile, 5 = never removed. Zero always means the original support.
    first: torch.Tensor

    def apply(self, action):
        if len(action) != len(self.groups) or any(type(i) is not int or not 0 <= i <= 4 for i in action):
            raise ValueError("one integer quartile per group required")
        result = self.original.clone()
        start = 0
        for ids, level in zip(self.groups, action, strict=True):
            end = start + len(ids)
            if level:
                result[:, ids] = self.original[:, ids] & (self.first[:, start:end] > level)
            start = end
        return result


def build_menu(mask, protected, source, target, scores, count=4):
    """Maximal deletions subject to structural guards and per-head source coverage.

    No change to target rows even when the upstream mask leaves them writable.
    Within each touched head and query, reserve one highest-scoring visible key
    per source only when no protected key or diagonal already covers it.
    """
    check_mask(mask, protected)
    if mask.shape != scores.shape or mask.shape[1:] != (len(source), len(source)):
        raise ValueError("mask and score shape mismatch")
    writable = torch.where(~(protected | target))[0]
    if count < 1 or len(writable) < count:
        raise ValueError("insufficient disjoint groups")
    # Stable source order, then round robin over the concatenation. Small
    # sources therefore do not overload the first group.
    ordered = writable[source[writable].argsort(stable=True)]
    groups = tuple(ordered[g::count] for g in range(count))
    rows = torch.cat(groups)
    dev = scores.device
    weights = scores.index_select(1, rows.to(dev))
    if not torch.isfinite(weights).all():
        raise ValueError("nonfinite ranking scores")
    seen = mask[:, rows].to(dev)
    fixed = protected[None] | (rows[:, None] == torch.arange(len(source)))
    removable = seen & ~fixed.to(dev)
    for s in source.unique():
        here = (source == s).to(dev)
        visible = seen & here
        anchor = (visible & ~removable).any(-1)
        # In the absence of a visible key no reservation is required.
        best = weights.masked_fill(~visible, -torch.inf).argmax(-1)
        reserve = visible.any(-1) & ~anchor
        removable.scatter_(-1, best[..., None], removable.gather(-1, best[..., None]) & ~reserve[..., None])
    order = weights.masked_fill(~removable, torch.inf).argsort(dim=-1, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(len(source), device=dev).expand_as(order))
    # Exactly floor(level * n / 4) deletions for n removable keys.
    n = removable.sum(-1, keepdim=True).clamp_min_(1)
    first = (4 * (rank + 1) + n - 1) // n
    return SupportMenu(mask, groups, first.masked_fill_(~removable, 5).byte().cpu())


def verify_ceiling(menu, protected, source, target):
    """Independent check of endpoint guards, coverage and maximum tile count."""
    base = menu.original
    endpoint = menu.apply([4] * len(menu.groups))
    check_mask(endpoint, protected)
    if (endpoint & ~base).any() or not torch.equal(endpoint[:, target], base[:, target]):
        raise RuntimeError("support is not nested or target rows changed")
    fixed = protected[None] | (target | protected)[:, None] | torch.eye(len(source), dtype=torch.bool)
    for s in source.unique():
        keep = source == s
        original = base[:, :, keep]
        floor = (original & fixed[:, keep]).sum(-1).maximum(original.any(-1).long())
        if not torch.equal(endpoint[:, :, keep].sum(-1), floor):
            raise RuntimeError("source coverage or maximum deletion count differs")
