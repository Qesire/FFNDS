"""Nested removal doses for a fixed query support.

The base can be any legal block support. Frozen rows and columns freeze
existing edges only. A single length-aware pooled Q/K ranking supplies all
three doses. Preparation, scoring, CPU materialization and audit are distinct.
"""

from dataclasses import dataclass

import torch


@dataclass
class Menu:
    plan: object
    first: torch.Tensor  # [H, writable blocks in group order, all keys], CPU

    @property
    def original(self):
        return self.plan.original

    @property
    def ids(self):
        return self.plan.ids

    @property
    def groups(self):
        return self.plan.groups

    @property
    def rows(self):
        return self.plan.rows

    def mask_at(self, action):
        """Doses 0, 1, 2, 3 denote no deletion, 1/32, 1/16, 1/8."""
        if len(action) != 4 or any(type(x) is not int or not 0 <= x <= 3 for x in action):
            raise ValueError("one integer dose in [0,3] per group required")
        out = self.original.clone()
        offset = 0
        for a, group in zip(action, self.groups, strict=True):
            end = offset + len(group)
            if a:
                out[:, group] = out[:, group] & (self.first[:, offset:end] > a)
            offset = end
        return out

    def audit(self):
        """Independent quota, source coverage, support and nesting checks."""
        p = self.plan
        fixed = (p.protected | p.target)[:, None] | p.columns[None] | torch.eye(len(p.source), dtype=torch.bool)
        movable = self.original & ~fixed
        quota = movable.sum(-1)
        for s in p.source.unique():
            cols = p.source == s
            seen = self.original[:, :, cols]
            quota -= (seen.any(-1) & ~(seen & fixed[:, cols]).any(-1)).long()
        prev = self.original
        for dose, den in enumerate((32, 16, 8), start=1):
            mask = self.mask_at([dose] * 4)
            dropped = self.original ^ mask
            if (mask & ~prev).any() or (dropped & fixed).any():
                raise RuntimeError("non-nested deletion or fixed edge changed")
            if not torch.equal(dropped.sum(-1), quota // den):
                raise RuntimeError("deletion quota mismatch")
            for s in p.source.unique():
                cols = p.source == s
                if not torch.equal(mask[:, :, cols].any(-1), self.original[:, :, cols].any(-1)):
                    raise RuntimeError("source coverage changed")
            prev = mask
        return True

    def check_reference(self, q, k):
        """Offline parity with historical 1111 on the same symmetric M5 guards."""
        from .support_menu import build_menu
        from .terminal_budget import _lowest, _scores

        p = self.plan
        if not torch.equal(p.protected, p.columns) or not torch.equal(p.target, (p.source == 5) | (p.source == 6)):
            raise ValueError("historical comparison requires symmetric guards and original targets")
        scores, _ = _scores(q, k, p.ids, p.sizes)
        ref = build_menu(self.original, p.protected, p.source, p.target, scores)
        eligible = (ref.first <= 4).to(q.device)
        blocks = torch.cat(ref.groups)
        primary = _lowest(scores[:, blocks.to(q.device)], eligible, eligible.sum(-1) // 16)
        expected = self.original.clone()
        expected[:, blocks] = expected[:, blocks] & ~primary.cpu()
        if not torch.equal(expected, self.mask_at((2,) * 4)):
            raise RuntimeError("1/16 support differs from terminal_budget 1111")
        return True


class Plan:
    """Immutable support-specific metadata. Rebuild on any layout/guard/mask change."""

    def __init__(self, base, protected, layout, device, *, protected_cols=None, target=None, stage_base=False):
        self.ids = ids = layout.block_id.long().cpu()
        self.source = src = layout.block_source.cpu()
        self.original = base = base.cpu()
        self.protected = protected = protected.cpu()
        self.columns = protected if protected_cols is None else protected_cols.cpu()
        self.target = (src == 5) | (src == 6) if target is None else target.cpu()
        b = len(src)
        if (
            src.ndim != 1 or not b or ids.ndim != 1 or not len(ids)
            or int(ids.min()) < 0 or int(ids.max()) >= b
            or base.ndim != 3 or not len(base) or base.shape[1:] != (b, b)
            or base.dtype != torch.bool or not base.diagonal(dim1=1, dim2=2).all()
            or any(x.shape != (b,) or x.dtype != torch.bool for x in (protected, self.columns, self.target))
        ):
            raise ValueError("invalid packed layout, guards or diagonal")
        self.sizes = sizes = torch.bincount(ids, minlength=b)
        if not sizes.all():
            raise ValueError("empty packed block")
        writable = torch.where(~(protected | self.target))[0]
        if len(writable) < 4:
            raise ValueError("four disjoint writable blocks required")
        ordered = writable[src[writable].argsort(stable=True)]
        self.groups = tuple(ordered[i::4] for i in range(4))
        self.rows = tuple(torch.where(torch.isin(ids, g))[0] for g in self.groups)
        blocks = torch.cat(self.groups)
        fixed = self.columns[None] | (blocks[:, None] == torch.arange(b))
        offsets = torch.arange(int(sizes.max()))
        valid = offsets[None] < sizes[:, None]
        indices = (sizes.cumsum(0) - sizes)[:, None] + offsets
        pos = ids.argsort(stable=True)[indices.masked_fill_(~valid, 0)]
        self.pos = pos.to(device)
        self.pad = (~valid).to(device)[None, :, :, None]
        self.n = sizes.float().to(device)
        self.log_n = self.n.log()
        self.blocks = blocks.to(device)
        self.staged = base.to(device) if stage_base else None
        self.seen = (self.staged.index_select(1,self.blocks) if stage_base
                     else base.index_select(1, blocks).to(device))
        self.lock = (self.seen & fixed.to(device))
        self.keys = tuple(torch.where(src == s)[0].to(device) for s in src.unique())
        self.rank = torch.arange(b // 8, device=device)

    def _means(self, x):
        # Match the old FP32 sum and original token order, including partial blocks.
        data = x[:, self.pos].float().masked_fill_(self.pad, 0)
        return data.sum(2) / self.n[:, None]

    def device_levels(self, q, k):
        """One asynchronous ranking. Return compact doses and a finite-score flag."""
        if (
            q.ndim != 3 or q.shape != k.shape or q.shape[:2] != (len(self.original), len(self.ids))
            or not q.size(-1) or q.device != self.pos.device or k.device != q.device
        ):
            raise ValueError("Q/K and prepared layout differ")
        chunks = []
        for x, y in zip(q.split(8), k.split(8), strict=True):
            raw = self._means(x) @ self._means(y).transpose(1, 2)
            chunks.append((raw * q.size(-1) ** -0.5 + self.log_n).index_select(1, self.blocks))
        scores = torch.cat(chunks)
        finite = torch.isfinite(scores).all()
        # A visible fixed key wins its source outright. Otherwise retain the
        # first visible maximum. An invisible source nominates a non-edge.
        marked = scores.masked_fill(~self.seen, -torch.inf).masked_fill_(self.lock, torch.inf)
        eligible = self.seen & ~self.lock
        for keys in self.keys:
            col = marked.index_select(-1, keys).argmax(-1, keepdim=True)
            eligible.scatter_(-1, keys[col], False)
        n = eligible.sum(-1, keepdim=True)
        order = scores.masked_fill_(~eligible, torch.inf).argsort(dim=-1, stable=True)
        prefix = order[..., : len(self.rank)]
        dose = (self.rank >= n // 32).byte() + (self.rank >= n // 16).byte()
        dose.add_((self.rank >= n // 8).byte()).add_(1)
        first = torch.full_like(eligible, 4, dtype=torch.uint8).scatter_(-1, prefix, dose)
        return first, finite

    def build(self, q, k):
        first, finite = self.device_levels(q, k)
        host = first.cpu()
        if not finite.item():
            raise ValueError("nonfinite pooled mass")
        return Menu(self, host)


def prepare(base, protected, layout, device, *, protected_cols=None, target=None, stage_base=False):
    return Plan(base, protected, layout, device, protected_cols=protected_cols, target=target,
                stage_base=stage_base)


def build(base, protected, layout, q, k, *, protected_cols=None, target=None):
    return prepare(base, protected, layout, q.device, protected_cols=protected_cols, target=target).build(q, k)
