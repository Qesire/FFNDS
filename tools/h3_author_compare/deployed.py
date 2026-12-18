"""Finite H3 state construction and reader scoring at deployment shapes.

No lookup into a saved loss table. Multiple counterfactuals can occupy the
same GEMM because _shadow_block's attention is already supplied. Assign every
row its original residual, AdaLN and RoPE indices. Validate arithmetic anew
when changing precision, kernels, hardware, model version or packing shape.
"""

from __future__ import annotations

from itertools import product

import torch

from .calibrator import _BlockInput, _project, _shadow_block
from .joint_runtime import _apply, _budget, _run, _score
from .kernels import prepare_plan, sparse_attention


def _padded(rows, n):
    if not 0 < rows.numel() <= n:
        raise ValueError("selected rows must fit one nonempty block call")
    if len(rows) == n:
        return rows
    return torch.cat((rows, rows.new_zeros(n - len(rows))))


def _flatten(heads, n):
    b, h, r, d = heads.shape
    active = b * r
    if active == n:
        return heads.transpose(0, 1).reshape(h, active, d)
    out = heads.new_zeros((h, n, d))
    out[:, :active].view(h, b, r, d).copy_(heads.transpose(0, 1))
    return out


def shape_rows(full, active, native):
    if full is True:
        return native
    if full is False:
        return active
    if type(full) is int and active <= full <= native:
        return full
    if full == "bucket":
        # Empirical A100 widths, not an algebraic guarantee. Every width used
        # by the online policy is rechecked against the native FFN in replay.
        return min(next((n for n in (512, 1024, 3072, 4096, 12288) if n >= active), native), native)
    raise ValueError("invalid row shape")


def tail(block, ctx, rows, batch, *, full):
    """Return [B,R,D]. Padding rows have no influence on any active row."""
    b, _, r, _ = batch.shape
    if r != len(rows) or not b:
        raise ValueError("reader shape mismatch")
    n = shape_rows(full, b * r, ctx.hidden.size(1))
    ids = _padded(rows.repeat(b), n)
    y = _shadow_block(block, ctx, _flatten(batch, n), rows=ids)
    return y[0, : b * r].reshape(b, r, -1)


def actions_of(groups):
    return list(product(*(range(1 + len(states)) for _, states in groups)))


def check_mask(mask, protected):
    if (
        mask.dtype != torch.bool
        or not mask[:, protected].all()
        or not mask[:, :, protected].all()
        or not mask.diagonal(dim1=1, dim2=2).all()
    ):
        raise ValueError("invalid mask, diagonal or protected support")


class Window:
    """A single fixed layer input, next mask, disjoint actors and readers."""

    def __init__(
        self, block, nxt, ctx, rotary, layout, mask, next_mask, menus, readers, *, chunk=8, qkv=None
    ):
        self.block, self.nxt, self.ctx, self.rotary = block, nxt, ctx, rotary
        self.layout, self.mask, self.next_mask = layout, mask, next_mask
        self.menus, self.chunk = menus, chunk
        self.dev = dev = ctx.hidden.device
        ids = self.ids = layout.block_id.long().cpu()
        self.sizes = torch.bincount(ids)
        self.budget = _budget(mask, self.sizes)
        self.reader = readers.to(dev)
        self.rb = ids[readers.cpu()]
        self.actors = [g["block"] for g in menus]
        if (
            len(set(self.actors)) != len(menus)
            or not menus
            or not len(readers)
            or len(readers) % 6
            or readers.unique().numel() != len(readers)
            or torch.isin(self.rb, torch.tensor(self.actors)).any()
        ):
            raise ValueError("need distinct actors and disjoint split/role readers")
        self.rows = [torch.where(ids == b)[0].to(dev) for b in self.actors]
        self.qkv = qkv if qkv is not None else _project(block, ctx.hidden, ctx, rotary, need_query=True)
        self.heads = _run(*self.qkv, layout, mask, chunk)
        self.y, (self.rq, self.k, self.v) = self.project(self.heads)
        self.ctx2 = _BlockInput(self.y, ctx.temb, ctx.indices, ctx.rope)
        selected = torch.zeros_like(next_mask)
        selected[:, self.rb.unique()] = next_mask[:, self.rb.unique()]
        self.plans = [
            (slice(i, i + chunk), prepare_plan(ids, selected[i : i + chunk], device=dev))
            for i in range(0, mask.size(0), chunk)
        ]
        dense = torch.zeros_like(mask)
        dense[:, self.actors] = True
        alt = self.heads.clone()
        union = torch.cat(self.rows)
        alt[:, union] = _run(*self.qkv, layout, dense, chunk)[:, union]
        ty, (tq, tk, tv) = self.project(alt)
        self.check_fixed(ty, tq)
        self.teacher = self.complete(tk, tv)
        self.identity = self.complete(self.k, self.v)
        self.baseline = self.metrics(self.identity)

    def project(self, heads):
        y = _shadow_block(self.block, self.ctx, heads)
        return y, _project(self.nxt, y, self.ctx, self.rotary, need_query=True)

    def check_fixed(self, y, q):
        r = self.reader
        if not torch.equal(y[:, r], self.y[:, r]) or not torch.equal(q[:, r], self.rq[:, r]):
            raise RuntimeError("reader query or residual changed")

    def attend(self, k, v):
        out = torch.empty_like(v)
        for sl, plan in self.plans:
            out[sl] = sparse_attention(self.rq[sl], k[sl], v[sl], plan)
        return out

    def complete(self, k, v):
        return _shadow_block(self.nxt, self.ctx2, self.attend(k, v))[0, self.reader]

    def metrics(self, state):
        return {name: float(x) for name, x in _score(state, self.teacher).items()}

    def recheck(self, mask):
        """Independent whole-package execution. No reused attention states."""
        y, (q, k, v) = self.project(_run(*self.qkv, self.layout, mask, self.chunk))
        self.check_fixed(y, q)
        ctx2 = _BlockInput(y, self.ctx.temb, self.ctx.indices, self.ctx.rope)
        heads = _run(q, k, v, self.layout, self.next_mask, self.chunk)
        return self.metrics(_shadow_block(self.nxt, ctx2, heads)[0, self.reader])

    def original_table(self, *, allow_drop=False):
        """Independent full-shape actor states, same construction as joint_replay."""
        groups = [(r, []) for r in self.rows]
        data = [
            (r, self.heads[:, r], g["head"], [self.heads[g["head"], r]])
            for r, g in zip(self.rows, self.menus)
        ]
        fixed = (~torch.isin(self.ids, torch.tensor(self.actors))).to(self.dev)
        for j in range(1, max(len(g["options"]) for g in self.menus)):
            a = [j if j < len(g["options"]) else 0 for g in self.menus]
            mask = _apply(self.mask, self.menus, a)
            if _budget(mask, self.sizes) != self.budget and not allow_drop:
                raise ValueError("expected equal-cost reference swaps")
            heads = _run(*self.qkv, self.layout, mask, self.chunk)
            y, (q, k, v) = self.project(heads)
            self.check_fixed(y, q)
            if not torch.equal(y[:, fixed], self.y[:, fixed]):
                raise RuntimeError("unchanged actor state mismatch")
            for step, (rows, states), (_, _, h, ah) in zip(a, groups, data):
                if step:
                    states.append((k[:, rows], v[:, rows]))
                    ah.append(heads[h, rows])
            del heads, y, q, k, v
        return groups, [(r, hb, h, torch.stack(ah)) for r, hb, h, ah in data]

    def original_heads(self, groups, actions):
        """Offline only. Iterate actual CSR operator on full native K/V."""
        k, v = self.k.clone(), self.v.clone()
        entries = [[(self.k[:, rows], self.v[:, rows]), *states] for rows, states in groups]
        result = []
        for a in actions:
            for j, (rows, _), options in zip(a, groups, entries, strict=True):
                k[:, rows], v[:, rows] = options[j]
            result.append(self.attend(k, v)[:, self.reader])
        return torch.stack(result)

    def batch_score(self, batch, *, full=True, native_reduce=True, train_only=False):
        readers = self.reader[: len(self.reader) // 3] if train_only else self.reader
        y = tail(self.nxt, self.ctx2, readers, batch, full=full)
        if not native_reduce:
            if train_only:
                raise ValueError("historical scoring requires all three splits")
            return _score(y, self.teacher)
        # The original oracle calls torch.sum on [3,2,R*D] for EACH
        # configuration. A larger outer dimension can change its reduction.
        teacher = self.teacher[: len(readers)].float()
        sq = (y.float() - teacher).square()
        if train_only:
            # Padding only the loss buffers keeps the original sum geometry.
            # No confirm/audit queries or labels enter the search.
            sq = torch.nn.functional.pad(sq, (0, 0, 0, 2 * len(readers)))
            teacher = torch.nn.functional.pad(teacher, (0, 0, 0, 2 * len(readers)))
        denom = teacher.reshape(3, 2, -1).square().sum(-1).clamp_min(1e-20)
        sq = sq.reshape(len(y), 3, 2, -1)
        ratios = torch.stack([x.sum(-1) for x in sq.unbind(0)]) / denom
        out = {}
        splits = ("train",) if train_only else ("train", "confirm", "audit")
        for i, key in enumerate(splits):
            out[key] = ratios[:, i].mean(-1)
            out[key + "_audio"] = ratios[:, i, 0]
            out[key + "_video"] = ratios[:, i, 1]
        return out

    def score_table(self, heads, *, full=True, chunk=16, native_reduce=True):
        limit = self.y.size(1) // len(self.reader) if full else chunk
        if type(full) is int:
            limit = full // len(self.reader)
        scores = [
            self.batch_score(batch, full=full, native_reduce=native_reduce) for batch in heads.split(limit)
        ]
        return {key: torch.cat([s[key] for s in scores]).tolist() for key in scores[0]}
