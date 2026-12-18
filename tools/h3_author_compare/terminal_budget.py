"""E3. Four disjoint M5 interventions at equal tile and valid-pair costs.

The sparse baseline and row order are preserved. All nonzero alternatives
delete the same histogram of key lengths within each (head, query block).
Only the stored M5 mask and the original Q/K determine the menu.
"""

from dataclasses import dataclass
from itertools import combinations

import torch

from .deploy_m5 import measure_masks
from .joint_runtime import _budget, _now
from .support_menu import build_menu
from .support_replay import timing_budget


def _scores(q, k, ids, sizes):
    """Block mean mass proxy and a log-mass proxy including diagonal variance."""
    order = torch.argsort(ids, stable=True)
    start = sizes.cumsum(0) - sizes
    offsets = torch.arange(int(sizes.max()))
    valid = offsets[None, :] < sizes[:, None]
    rows = order[(start[:, None] + offsets).masked_fill(~valid, 0)].to(q.device)
    valid = valid.to(q.device)
    n = sizes.float().to(q.device)

    def moments(x):
        # Gather in original order, avoiding atomics on repeated block IDs.
        data = x[:, rows].float().masked_fill_(~valid[None, :, :, None], 0)
        mean = data.sum(2) / n[:, None]
        second = data.square_().sum(2) / n[:, None]
        return mean, second, (second - mean.square()).clamp_min_(0)

    # For Q,K sampled independently from their blocks, approximate the
    # variance of Q.K by dropping off-diagonal feature covariances. Add
    # half the scaled variance as a second-cumulant correction to log mass.
    raw, corrected = [], []
    d = q.size(-1)
    for a, b in zip(q.split(8), k.split(8), strict=True):
        mq, _, vq = moments(a)
        mk, sk, vk = moments(b)
        s = (mq @ mk.transpose(1, 2)) * d**-0.5 + n.log()
        variance = vq @ sk.transpose(1, 2) + mq.square() @ vk.transpose(1, 2)
        raw.append(s)
        corrected.append(s + variance / (2 * d))
    return torch.cat(raw), torch.cat(corrected)


def _lowest(scores, removable, count):
    order = scores.masked_fill(~removable, torch.inf).argsort(dim=-1, stable=True)
    chosen = torch.arange(order.size(-1), device=order.device) < count[..., None]
    return torch.zeros_like(removable).scatter_(-1, order, chosen)


def _matched(scores, removable, primary, sizes):
    """Keep the actual per-row length histogram, including all partial tiles."""
    result = torch.zeros_like(primary)
    for length in sizes.unique():
        ids = torch.where(sizes == length)[0].to(scores.device)
        count = primary.index_select(2, ids).sum(-1)
        selected = _lowest(scores.index_select(2, ids), removable.index_select(2, ids), count)
        result.index_copy_(2, ids, selected)
    return result


@dataclass
class BudgetMenu:
    original: torch.Tensor
    ids: torch.Tensor
    groups: tuple
    rows: tuple
    drops: tuple
    stats: dict

    def mask_at(self, action):
        if len(action) != 4 or any(type(a) is not int or not 0 <= a <= 3 for a in action):
            raise ValueError("expected four states from 0 to 3")
        mask = self.original.clone()
        for state, blocks, drops in zip(action, self.groups, self.drops, strict=True):
            if state:
                mask[:, blocks] = self.original[:, blocks] & ~drops[state - 1]
        return mask


def _audit(drops, eligible, sizes, source, seen, groups):
    # Eligibility excludes targets, protected rows and columns, the diagonal,
    # and one anchor for every otherwise unprotected visible source.
    if (drops & ~eligible).any():
        raise RuntimeError("ineligible deletion")
    if not torch.equal(drops[0].sum(-1), eligible.sum(-1) // 16):
        raise RuntimeError("mass route quota changed")
    for length in sizes.unique():
        hist = drops[:, :, :, sizes == length].sum(-1)
        if (hist != hist[0]).any():
            raise RuntimeError("key length or cost mismatch")
    for s in source.unique():
        cols = source == s
        original = seen[:, :, cols]
        if ((original & ~drops[:, :, :, cols]).any(-1) != original.any(-1)).any():
            raise RuntimeError("source coverage changed")
    groups_info = []
    for blocks, part in zip(groups, drops.split([len(g) for g in groups], dim=2), strict=True):
        changes = [int((a ^ b).sum()) for a, b in combinations(part.unbind(), 2)]
        if not min(changes) or not part[0].any():
            raise ValueError("degenerate support menu, cannot compare three routes per group")
        groups_info.append(
            dict(
                blocks=len(blocks),
                rows=int(sizes[blocks].sum()),
                saved_tiles=int(part[0].sum()),
                min_changed_tiles=min(changes),
                heads=int(part[0].any(-1).any(-1).sum()),
            )
        )
    return groups_info


def build(base, protected, layout, q, k):
    """Return an offline menu. Masks, block groups and original row indices are on CPU."""
    t0 = _now(q.device)
    ids = layout.block_id.long().cpu()
    source = layout.block_source.cpu()
    base, protected = base.cpu(), protected.cpu()
    sizes = torch.bincount(ids)
    if (
        q.shape != k.shape
        or q.ndim != 3
        or q.shape[:2] != (len(base), len(ids))
        or len(sizes) != len(source)
        or not sizes.all()
    ):
        raise ValueError("Q/K and packed layout differ")
    target = (source == 5) | (source == 6)
    scores, corrected = _scores(q, k, ids, sizes)
    structural = build_menu(base, protected, source, target, scores)
    groups = structural.groups
    rows = tuple(torch.where(torch.isin(ids, g))[0] for g in groups)
    blocks = torch.cat(groups)
    eligible = structural.first <= 4
    seen = base[:, blocks]
    visible = seen.to(q.device)
    removable = eligible.to(q.device)
    s = scores[:, blocks.to(q.device)]
    corrected = corrected[:, blocks.to(q.device)]
    primary = _lowest(s, removable, removable.sum(-1) // 16)
    conditional = s.clone()
    # Normalize by the whole visible mass of each source, including fixed
    # anchors. This ranking protects relatively important keys in weak sources.
    for label in source.unique():
        cols = torch.where(source == label)[0].to(q.device)
        local = s.index_select(2, cols)
        total = local.masked_fill(~visible.index_select(2, cols), -torch.inf).logsumexp(-1, keepdim=True)
        conditional.index_copy_(2, cols, local - total.masked_fill(total == -torch.inf, 0))
    if not torch.isfinite(corrected).all() or not torch.isfinite(conditional).all():
        raise ValueError("nonfinite score")
    drops = torch.stack(
        (
            primary,
            _matched(conditional, removable, primary, sizes),
            _matched(corrected, removable, primary, sizes),
        )
    ).cpu()
    pieces = drops.split([len(g) for g in groups], dim=2)
    ms = 1000 * (_now(q.device) - t0)
    groups_info = _audit(drops, eligible, sizes, source, seen, groups)
    original = _budget(base, sizes)
    menu = BudgetMenu(base, ids, groups, rows, pieces, {})
    remaining = _budget(menu.mask_at((1, 1, 1, 1)), sizes)
    saved = {k: original[k] - remaining[k] for k in original}
    menu.stats.update(
        base=original,
        saved=saved,
        remaining=remaining,
        groups=groups_info,
        fraction={k: saved[k] / original[k] for k in original},
        menu_ms=ms,
        scope="one synchronized construction given Q/K, excluding offline audit and materialization",
        rule="floor(removable / 16) per head and query; fixed key-length histogram across states 1..3",
        states=["M5", "pooled mass", "within-source mass", "diagonal second-cumulant mass"],
    )
    return menu


def measure(menu, qkv, actions=(), chunk=8):
    """Time prebuilt attention for M5, 1111 and the requested finalists."""
    masks = {"m5": menu.original}
    for action in [(1, 1, 1, 1), *actions]:
        label = "".join(map(str, action))
        if label not in masks:
            masks[label] = menu.mask_at(action)
    timing = measure_masks(qkv, menu.ids, masks, chunk)
    timing["paired"] = timing_budget(timing["ms"], menu.stats["menu_ms"])
    return timing
