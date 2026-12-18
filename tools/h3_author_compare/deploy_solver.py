"""Deployment-shaped finite action table and on-demand evaluation.

No historic loss, saved action choice or held-out label enters this module.
"""

from __future__ import annotations

import torch

from .calibrator import _project, _shadow_block
from .deployed import _padded, shape_rows
from .joint_runtime import _now
from .kernels import prepare_plan, sparse_attention
from .kernels.reader import ReaderKernel
from .lazy_search import lazy_search


def alternate_heads(w):
    """Evaluate only changed query tiles, batching alternatives of one head."""
    q, k, v = w.qkv
    by_head = {}
    records = []
    for group, rows in zip(w.menus, w.rows, strict=True):
        h, b = group["head"], group["block"]
        hb = w.heads[:, rows]
        changes = [hb[h]] + [None] * (len(group["options"]) - 1)
        records.append((rows, hb, h, changes))
        for j, opt in enumerate(group["options"][1:], 1):
            by_head.setdefault(h, []).append((b, rows, j, opt, changes))
    for h, requests in by_head.items():
        m = len(requests)
        mask = torch.zeros((m, *w.mask.shape[1:]), dtype=torch.bool)
        for i, (b, _, _, opt, _) in enumerate(requests):
            row = mask[i, b]
            row.copy_(w.mask[h, b])
            row[opt["drop"]] = False
            if opt["add"] is not None:
                row[opt["add"]] = True
        plan = prepare_plan(w.ids, mask, device=w.dev)
        projected = [x[h : h + 1].expand(m, -1, -1) for x in (q, k, v)]
        result = sparse_attention(*projected, plan)
        for i, (_, rows, j, _, changes) in enumerate(requests):
            changes[j] = result[i, rows]
    return [(r, hb, h, torch.stack(changes)) for r, hb, h, changes in records]


def packed_groups(w, records, *, full=True):
    """One call for all *nonzero* states, keeping the original Ada/RoPE indices."""
    pieces, original, locs = [], [], []
    groups = [(r, []) for r, _, _, _ in records]
    for (_, states), (rows, base, h, changes) in zip(groups, records):
        for alt in changes[1:]:
            heads = base.clone()
            heads[h] = alt
            pieces.append(heads)
            original.append(rows)
            locs.append((len(rows), states))
    if not pieces:
        return groups
    rows = torch.cat(original)
    n = shape_rows(full, len(rows), w.y.size(1))
    idx = _padded(rows, n)
    heads = torch.cat(pieces, 1)
    if n != len(rows):
        heads = torch.nn.functional.pad(heads, (0, 0, 0, n - len(rows)))
    y = _shadow_block(w.block, w.ctx, heads, rows=idx)
    _, k, v = _project(w.nxt, y, w.ctx, w.rotary, rows=idx, need_query=True)
    offset = 0
    for size, states in locs:
        sl = slice(offset, offset + size)
        states.append((k[:, sl].contiguous(), v[:, sl].contiguous()))
        offset += size
    return groups


def kernel_for(w, groups, width=None, *, train_only=False):
    readers = w.reader[: len(w.reader) // 3] if train_only else w.reader
    return ReaderKernel(w.rq, w.k, w.v, w.ids, w.next_mask, readers, w.actors, groups, width=width)


class Objective:
    """Only newly requested actions reach the kernel and full FFN."""

    def __init__(self, w, kernel, *, resume=True, full=True, chunk=256, train_only=False):
        self.w, self.kernel = w, kernel
        self.resume, self.full = resume, full
        self.train_only = train_only
        self.rows = len(w.reader) // 3 if train_only else len(w.reader)
        self.chunk = min(chunk, len(w.ids) // self.rows) if full else chunk
        if self.chunk < 1:
            raise ValueError("batch must fit the reader tail")
        self.batches = []
        self.scores = {}

    def __call__(self, actions):
        if not actions or len(set(actions)) != len(actions) or any(a in self.scores for a in actions):
            raise ValueError("each action must be requested exactly once")
        columns = {}
        for start in range(0, len(actions), self.chunk):
            batch = actions[start : start + self.chunk]
            heads = self.kernel(batch, resume=self.resume)
            losses = self.w.batch_score(heads, full=self.full, train_only=self.train_only)
            names = list(losses)
            values = torch.stack([losses[key] for key in names], -1).tolist()
            for a, numbers in zip(batch, values, strict=True):
                self.scores[a] = dict(zip(names, numbers, strict=True))
                for key in ("train", "train_audio", "train_video"):
                    columns.setdefault(key, []).append(self.scores[a][key])
            self.batches.append(len(batch))
        return columns

    def solve(self, *, guard_roles=False, pair_deltas=None):
        t0 = _now(self.w.dev)
        result = lazy_search(self.kernel.sizes, self, guard_roles=guard_roles, pair_deltas=pair_deltas)
        result["seconds"] = _now(self.w.dev) - t0
        result["gpu_batches"] = self.batches.copy()
        result["readers_per_action"] = self.rows
        result["tail_rows"] = sum(
            shape_rows(self.full, b * self.rows, len(self.w.ids)) for b in self.batches
        )
        result["edges"] = self.kernel.meta.edge_counts(list(self.scores))
        result["final"] = self.scores[tuple(result["pair"]["action"])]
        return result
