"""Pack only readers that share exactly the same CSR support across heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Routes:
    rows: torch.Tensor
    counts: torch.Tensor
    qids: torch.Tensor
    ptr: torch.Tensor
    cols: torch.Tensor
    owner: torch.Tensor
    cuts: torch.Tensor

    def edge_counts(self, actions):
        """Work units are key tile iterations of one reader CTA."""
        a = torch.as_tensor(actions, dtype=torch.long)
        if a.ndim != 2 or a.shape[1] != self.cuts.shape[1]:
            raise ValueError("expected [batch, groups]")
        end = self.ptr[1:]
        start = torch.where(a[:, None, :] != 0, self.cuts, end[:, None]).amin(-1)
        return dict(
            full=len(actions) * len(self.cols), resumed=int((end - start).sum()), build=len(self.cols)
        )


def background_order(tiles, actors):
    """Stable partition of *key* tiles. Keep original IDs, rows and RoPE."""
    if not actors or len(set(actors)) != len(actors) or min(actors) < 0 or max(actors) >= tiles:
        raise ValueError("need distinct actor blocks in range")
    variable = torch.zeros(tiles, dtype=torch.bool)
    variable[list(actors)] = True
    return torch.cat((torch.where(~variable)[0], torch.where(variable)[0]))


def routes(block_id, mask, readers, actors, *, width=16, background_first=False):
    if width not in (16, 32, 64):
        raise ValueError("query tile width must be 16, 32 or 64")
    ids = torch.as_tensor(block_id, device="cpu")
    r = torch.as_tensor(readers, device="cpu")
    if (
        mask.ndim != 3
        or mask.dtype != torch.bool
        or mask.shape[1] != mask.shape[2]
        or not mask.size(0)
        or not mask.size(1)
        or ids.ndim != 1
        or not len(ids)
        or ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected integer block ids and bool [heads, blocks, blocks]")
    t = mask.size(-1)
    if ids.min() < 0 or ids.max() >= t:
        raise ValueError("invalid block ids")
    counts = torch.bincount(ids, minlength=t)
    if counts.min() < 1 or counts.max() > 64:
        raise ValueError("expected 1 to 64 tokens in each tile")
    if (
        r.ndim != 1
        or r.dtype not in (torch.int32, torch.int64)
        or not len(r)
        or r.unique().numel() != len(r)
        or r.min() < 0
        or r.max() >= len(ids)
    ):
        raise ValueError("expected distinct original reader positions")
    if (
        not actors
        or len(set(actors)) != len(actors)
        or min(actors) < 0
        or max(actors) >= t
        or torch.isin(ids[r], torch.tensor(actors)).any()
    ):
        raise ValueError("actors must be distinct, in range and disjoint from queries")
    order = torch.argsort(ids, stable=True)
    pos = torch.minimum(torch.arange(64)[None], counts[:, None] - 1)
    rows = order[(counts.cumsum(0) - counts)[:, None] + pos]
    owner = torch.full((t,), len(actors), dtype=torch.int32)
    owner[list(actors)] = torch.arange(len(actors), dtype=torch.int32)
    # Exact byte equality, no hashing approximation. Each query occurs once.
    supports = mask.cpu()[:, ids[r]].transpose(0, 1).contiguous()
    buckets = {}
    for index, support in enumerate(supports.numpy()):
        buckets.setdefault(support.tobytes(), []).append(index)
    chunks = [values[i : i + width] for values in buckets.values() for i in range(0, len(values), width)]
    qids = torch.tensor([c + [-1] * (width - len(c)) for c in chunks], dtype=torch.int32)
    live = supports[qids[:, 0].long()].transpose(0, 1).reshape(-1, t)
    if not live.any(-1).all():
        raise ValueError("empty reader support")
    ptr = F.pad(live.sum(-1).cumsum(0), (1, 0))
    if background_first:
        order = background_order(t, actors)
        ordered = live.index_select(1, order)
        cols = order[ordered.nonzero()[:, 1]]
        rank = ordered.cumsum(-1)[:, order.argsort()[list(actors)]]
    else:
        cols = live.nonzero()[:, 1].contiguous()
        rank = live.cumsum(-1)[:, actors]
    at = rank - 1 + ptr[:-1, None]
    cuts = torch.where(live[:, actors], at, ptr[1:, None])
    if int(ptr[-1]) >= 2**31:
        raise OverflowError("reader CSR exceeds int32")
    return Routes(rows.int(), counts.int(), qids, ptr.int(), cols.int(), owner, cuts.int())


class ReaderKernel:
    """Single-window K/V table and optional FP32 deployment checkpoints.

    All K/V heads of an actor tile are replaced together. Modifying a tensor,
    changing the mask or advancing to another layer/step requires a new plan.
    """

    def __init__(self, q, k, v, ids, mask, readers, actors, groups, *, width=None, background_first=False):
        if (
            q.ndim != 3
            or q.shape != k.shape
            or k.shape != v.shape
            or q.shape[:2] != (mask.size(0), len(ids))
            or q.size(2) not in (64, 128)
            or q.dtype not in (torch.bfloat16, torch.float16)
            or any(x.dtype != q.dtype or x.device != q.device or x.requires_grad for x in (q, k, v))
            or q.device.type != "cuda"
        ):
            raise ValueError("expected matching detached CUDA BF16/FP16 Q/K/V in original layout")
        # The narrow CTA is validated for H3 BF16 d=128. At FP16 d=64 it
        # can change the reduction order even without any checkpoint reuse.
        narrow = (
            q.dtype == torch.bfloat16
            and q.size(-1) == 128
            and torch.cuda.get_device_capability(q.device) == (8, 0)
        )
        if width is None:
            width = 16 if narrow else 64
        if width != 64 and not (width == 16 and narrow):
            raise ValueError("use deployment width 64 outside the BF16 d=128 profile")
        self.meta = meta = routes(
            ids, mask, readers, actors, width=width, background_first=background_first
        )
        dev = q.device
        for name, cpu in vars(meta).items():
            setattr(self, name, cpu.to(dev))
        self.sizes = tuple(len(states) + 1 for _, states in groups)
        self.q = q.index_select(1, readers.to(device=dev, dtype=torch.long)).contiguous()
        h, r, d = self.q.shape
        starts = torch.zeros_like(meta.counts)
        keys, values = [k], [v]
        offset = k.size(1)
        for b, (rows, states) in zip(actors, groups, strict=True):
            count = int(meta.counts[b])
            if not torch.equal(rows.cpu(), meta.rows[b, :count].long()):
                raise ValueError("replacement rows must match full tile in original order")
            starts[b] = offset
            for kv in states:
                if len(kv) != 2:
                    raise ValueError("need candidate K/V")
                for dest, x in zip((keys, values), kv):
                    if x.shape != (h, count, d) or x.device != dev or x.dtype != q.dtype or x.requires_grad:
                        raise ValueError("replacement must include all heads in native precision")
                    dest.append(F.pad(x, (0, 0, 0, 64 - count)) if count != 64 else x)
                offset += 64
        if h * offset >= 2**31 or (len(actors) + 1) * h * r * d >= 2**31:
            raise OverflowError("reader table exceeds int32 indexing")
        self.alt = starts.to(dev)
        self.k, self.v = torch.cat(keys, 1).contiguous(), torch.cat(values, 1).contiguous()
        self.mass = self.numerator = self.q
        self.ready = False

    def build(self):
        from ._reader_triton import launch

        h, r, d = self.q.shape
        shape = (len(self.sizes) + 1, h, r)
        self.mass = torch.empty((*shape, 2), device=self.q.device, dtype=torch.float32)
        self.numerator = torch.empty((*shape, d), device=self.q.device, dtype=torch.float32)
        zero = torch.zeros((1, len(self.sizes) + 1), dtype=torch.int32, device=self.q.device)
        base = launch(self, zero, 1)
        self.ready = True
        return base

    def __call__(self, actions, *, resume=True):
        from ._reader_triton import launch

        if resume and not self.ready:
            raise RuntimeError("build the fixed prefix before replay")
        if not actions or any(
            len(a) != len(self.sizes)
            or any(type(j) is not int or not 0 <= j < n for j, n in zip(a, self.sizes))
            for a in actions
        ):
            raise ValueError("invalid finite action")
        if len(actions) > 65535 or len(actions) * self.q.numel() >= 2**31:
            raise OverflowError("split the reader batch")
        # Final sentinel column is read only by non-actor tiles.
        packed = torch.tensor([(*a, 0) for a in actions], dtype=torch.int32, device=self.q.device)
        return launch(self, packed, 2 if resume else 0)
