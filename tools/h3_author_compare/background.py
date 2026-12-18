"""Single-window successor CSR contracts and calibration from a paid forward.

Only the successor changes its key order. A captured forward, all candidate
K/V and its prefix checkpoints belong to one frozen input and one contract.
"""

from dataclasses import replace

import torch

from .calibrator import _BlockInput, _project, _shadow_block
from .deploy_solver import Objective, alternate_heads, packed_groups
from .deployed import Window, tail
from .joint_runtime import _apply, _budget, _now, _run
from .kernels import prepare_plan, sparse_attention
from .kernels.reader import ReaderKernel, background_order
from .lazy_search import lazy_search


def successor_plan(ids, mask, actors, *, background_first, device=None):
    """Same support, real pair counts and token indices, including ragged tiles."""
    plan = prepare_plan(ids, mask, device="cpu")
    if background_first:
        order = background_order(plan.n_blocks, actors)
        # Reorder columns only. Permuting the mask before prepare_plan would
        # miscount pairs when a source and its new slot have different sizes.
        positions = mask.cpu().index_select(2, order).nonzero()[:, 2]
        plan = replace(plan, col_indices=order[positions].int())
    return plan.to(mask.device if device is None else device)


class Captured(Window):
    """Frozen-window harness. The initializer only prepares the replay inputs.

    The two complete blocks run once in forward(). No teacher, baseline
    shadow or alternative projection is needed to capture the normal path.
    """

    def __init__(
        self, block, nxt, ctx, rotary, layout, mask, next_mask, menus, readers, *, background_first, chunk=8
    ):
        self.block, self.nxt, self.ctx, self.rotary = block, nxt, ctx, rotary
        self.layout, self.mask, self.next_mask = layout, mask, next_mask
        self.menus, self.chunk = menus, chunk
        self.background_first = background_first
        self.dev = dev = ctx.hidden.device
        self.ids = ids = layout.block_id.long().cpu()
        self.sizes = torch.bincount(ids)
        self.budget = _budget(mask, self.sizes)
        self.reader = readers.to(dev)
        self.rb = ids[readers.cpu()]
        self.actors = [g["block"] for g in menus]
        if (
            not menus
            or len(set(self.actors)) != len(menus)
            or not len(readers)
            or len(readers) % 6
            or readers.unique().numel() != len(readers)
            or torch.isin(self.rb, torch.tensor(self.actors)).any()
        ):
            raise ValueError("need independent actors and split/role readers")
        self.rows = [torch.where(ids == b)[0].to(dev) for b in self.actors]
        self.plans = self.successor_plans(next_mask)
        self.current_plans = [(sl, prepare_plan(ids, mask[sl], device=dev)) for sl, _ in self.plans]

    def successor_plans(self, mask):
        plans = []
        for start in range(0, len(mask), self.chunk):
            sl = slice(start, start + self.chunk)
            plan = successor_plan(
                self.ids, mask[sl], self.actors, background_first=self.background_first, device=self.dev
            )
            plans.append((sl, plan))
        return plans

    def forward(self):
        self.qkv = _project(self.block, self.ctx.hidden, self.ctx, self.rotary, need_query=True)
        q, k, v = self.qkv
        self.heads = torch.empty_like(v)
        for sl, plan in self.current_plans:
            self.heads[sl] = sparse_attention(q[sl], k[sl], v[sl], plan)
        self.y, (self.rq, self.k, self.v) = self.project(self.heads)
        self.ctx2 = _BlockInput(self.y, self.ctx.temb, self.ctx.indices, self.ctx.rope)
        self.next_heads = self.attend(self.k, self.v)
        self.readout = _shadow_block(self.nxt, self.ctx2, self.next_heads)
        self.identity = self.readout[0, self.reader]

    def recheck(self, mask):
        """Recompute both blocks and all tokens under this successor contract."""
        qkv = _project(self.block, self.ctx.hidden, self.ctx, self.rotary, need_query=True)
        y, (q, k, v) = self.project(_run(*qkv, self.layout, mask, self.chunk))
        self.check_fixed(y, q)
        ctx = _BlockInput(y, self.ctx.temb, self.ctx.indices, self.ctx.rope)
        heads = torch.empty_like(v)
        for sl, plan in self.plans:
            heads[sl] = sparse_attention(q[sl], k[sl], v[sl], plan)
        return self.metrics(_shadow_block(self.nxt, ctx, heads)[0, self.reader])


def table(w):
    """Pack nonzero options and one non-searchable dense teacher per actor."""
    records = alternate_heads(w)
    dense = torch.zeros_like(w.mask)
    dense[:, w.actors] = True
    teacher_heads = _run(*w.qkv, w.layout, dense, w.chunk)
    # A separate record supplies all heads for these rows. Option zero is
    # skipped by packed_groups. Teacher and menu share the same native bucket.
    extra = [
        (rows, teacher_heads[:, rows], h, teacher_heads[h, rows].expand(2, -1, -1))
        for rows, _, h, _ in records
    ]
    packed = packed_groups(w, records + extra, full="bucket")
    menus = packed[: len(records)]
    for (_, states), (_, (teacher,)) in zip(menus, packed[len(records) :], strict=True):
        states.append(teacher)
    return menus


def calibrate(w, *, policy=lazy_search):
    """New tables, prefix build, teacher and actual lazy solve on every call.

    All splits are scored. Only training losses can affect the search.
    The cached forward supplies identity without another reader tail call.
    """
    t0 = _now(w.dev)
    groups = table(w)
    t1 = _now(w.dev)
    kernel = ReaderKernel(
        w.rq, w.k, w.v, w.ids, w.next_mask, w.reader, w.actors, groups, background_first=w.background_first
    )
    sizes = tuple(len(g["options"]) for g in w.menus)
    if kernel.sizes != tuple(n + 1 for n in sizes):
        raise RuntimeError("expected one additional teacher per actor")
    base = kernel.build()[0]
    if not torch.equal(base, w.next_heads[:, w.reader]):
        raise RuntimeError("checkpoint builder differs from full successor")
    t2 = _now(w.dev)
    w.teacher = tail(w.nxt, w.ctx2, w.reader, kernel([sizes]), full="bucket")[0]
    w.baseline = w.metrics(w.identity)
    t3 = _now(w.dev)
    obj = Objective(w, kernel, full="bucket")
    zero = (0,) * len(sizes)

    def evaluate(batch):
        if batch == [zero]:
            obj.scores[zero] = w.baseline
            return {"train": [w.baseline["train"]]}
        return obj(batch)

    result = policy(sizes, evaluate)
    winner = tuple(result["pair"]["action"])
    result["final"] = obj.scores[winner]
    result["gpu_batches"] = obj.batches
    result["edges"] = kernel.meta.edge_counts([a for a in obj.scores if a != zero])
    result["teacher_edges"] = kernel.meta.edge_counts([sizes])["resumed"]
    chosen = _apply(w.mask, w.menus, winner)
    if _budget(chosen, w.sizes) != w.budget:
        raise RuntimeError("menu must preserve the original budget")
    t4 = _now(w.dev)
    times = dict(
        actor_teacher_ms=(t1 - t0) * 1000,
        plan_prefix_ms=(t2 - t1) * 1000,
        targets_ms=(t3 - t2) * 1000,
        search_ms=(t4 - t3) * 1000,
        incremental_ms=(t4 - t0) * 1000,
    )
    return times, result, obj, groups
