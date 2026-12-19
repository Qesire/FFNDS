"""Compile chain_menu device doses to the existing ordered CSR contract."""

from itertools import product

import torch

from .kernels import SparsePlan


class Packer:
    """Reuse immutable geometry and a fixed base. No mask copy back to CPU."""

    def __init__(self, p, chunk=8):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("positive integer chunk required")
        h, b, _ = p.original.shape
        if p.pos.size(1) > 64:
            raise ValueError("CSR requires 1..64 tokens per block")
        self.plan, self.chunk = p, chunk
        device = p.pos.device
        self.base = p.original.to(device) if p.staged is None else p.staged
        self.max_tiles = int(p.original.sum() if p.staged is None else self.base.sum())
        # prepare_plan pads with the last real row of each block. The gather
        # used for pooled scores instead pads with a common placeholder.
        counts = p.sizes.to(device)
        offsets = torch.arange(64, device=device)
        self.rows = p.pos.gather(1, torch.minimum(offsets, counts[:, None] - 1))
        self.counts = counts.int()
        self.area = self.counts[:, None] * self.counts
        self.slices = tuple(slice(i, i + chunk) for i in range(0, h, chunk))
        self.ends = torch.arange(1, len(self.slices) + 1, device=device).mul_(chunk).clamp_max_(h)
        actions = torch.tensor(list(product(range(4), repeat=4)), dtype=torch.uint8)
        group_ids = torch.cat([torch.full((len(g),), i, dtype=torch.long) for i, g in enumerate(p.groups)])
        self.choices = actions.index_select(1, group_ids).to(device)
        self.invalid_drop = p.lock | ~p.seen

    def pack(self, first, action):
        """Return sorted CSR plans and host counters. Check the score flag separately."""
        p = self.plan
        if len(action) != 4 or any(type(x) is not int or not 0 <= x <= 3 for x in action):
            raise ValueError("expected four integer doses in [0,3]")
        if (
            not isinstance(first, torch.Tensor) or first.shape != p.seen.shape
            or first.device != self.base.device or first.dtype != torch.uint8
        ):
            raise ValueError("expected device byte levels matching this plan")
        index = sum(a * w for a, w in zip(action, (64, 16, 4, 1), strict=True))
        invalid = (first.sub(1) > 3).any() | ((first < 4) & self.invalid_drop).any()
        keep = first > self.choices[index, :, None]
        mask = self.base.clone()
        mask.index_copy_(1, p.blocks, p.seen & keep)
        h, b, _ = mask.shape
        lengths = mask.sum(-1, dtype=torch.int64)
        ptr = torch.cat((lengths.new_zeros(1), lengths.flatten().cumsum(0)))
        pairs = (mask * self.area).sum((1, 2), dtype=torch.int64).cumsum(0)
        # Static upper bound avoids the dynamic-size CUDA nonzero host sync.
        # Older PyTorch builds may only provide dynamic nonzero.
        flat = mask.flatten()
        if hasattr(torch, "nonzero_static"):
            positions = torch.nonzero_static(flat, size=self.max_tiles).flatten()
        else:
            positions = flat.nonzero().flatten()
        # Exactly one small explicit transfer for all chunk ends and checks.
        summary = torch.cat((ptr[self.ends * b], pairs[self.ends - 1], invalid.long().view(1))).cpu().tolist()
        if summary[-1]:
            raise ValueError("invalid dose or deletion outside mutable support")
        n = len(self.slices)
        columns = positions[:summary[n - 1]].remainder(b).int()
        plans = []
        start, prev_pairs = 0, 0
        for i, sl in enumerate(self.slices):
            stop, total = summary[i], summary[n + i]
            end = min(h, sl.stop)
            sub = SparsePlan(
                self.rows, self.counts, ptr[sl.start * b:end * b + 1] - start, columns[start:stop],
                len(p.ids), end - sl.start, b, total - prev_pairs, stop - start,
            )
            plans.append((sl, sub))
            start, prev_pairs = stop, total
        return plans
