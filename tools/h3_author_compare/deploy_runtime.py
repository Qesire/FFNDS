"""Opt-in replacement for the legacy calibration search, retaining its lifecycle."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .calibrator import _reader_split, _require_resident
from .deploy_solver import Objective, alternate_heads, kernel_for, packed_groups
from .deployed import Window, check_mask
from .joint_runtime import _menus, _now, _readers
from .role_policy import gate, legal_costs, proposal, with_drop


def _selection_equal(a, b):
    return all(math.isfinite(a[k]) and a[k] == b[k] for k in a if not k.startswith("audit"))


def solve_window(w, protected, *, allow_drop=False, bucket=False):
    """Frozen M5 input. Train, then one confirmation, then log the audit."""
    t0 = _now(w.dev)
    deltas = legal_costs(w.mask, w.sizes, protected, w.menus)
    if not allow_drop and any(d for row in deltas for d in row):
        raise ValueError("deletion not enabled")
    records = alternate_heads(w)
    use_buckets = (
        bucket
        and w.dev.type == "cuda"
        and w.rq.dtype == torch.bfloat16
        and w.rq.size(-1) == 128
        and torch.cuda.get_device_capability(w.dev) == (8, 0)
    )
    shape = "bucket" if use_buckets else True
    groups = packed_groups(w, records, full=shape)
    t1 = _now(w.dev)
    kernel = kernel_for(w, groups, train_only=True)
    kernel.build()
    t2 = _now(w.dev)
    obj = Objective(w, kernel, full=shape, train_only=True)
    result = obj.solve(guard_roles=True, pair_deltas=deltas if allow_drop else None)
    a = result["pair"]["action"]
    proposed, budget, drops = proposal(w.mask, w.sizes, protected, w.menus, a, allow_drop=allow_drop)
    before = _now(w.dev)
    verified = w.recheck(proposed) if any(a) else w.baseline
    failed = gate(w.baseline, verified, saving=bool(drops))
    if not _selection_equal(obj.scores[(0,) * len(a)], w.baseline):
        failed.append("identity_mismatch")
    if not _selection_equal(result["final"], verified):
        failed.append("final_mismatch")
    commit = bool(any(a) and not failed)
    info = dict(
        baseline=w.baseline,
        verified=verified,
        result=result,
        commit=commit,
        failed=failed,
        allow_drop=allow_drop,
        bucket=use_buckets,
        budget=w.budget,
        proposed_budget=budget,
        final_budget=budget if commit else w.budget,
        accepted_swaps=sum(bool(j) for j in a) - drops if commit else 0,
        accepted_drops=drops if commit else 0,
        drop_options=sum(x < 0 for row in deltas for x in row),
        native_recheck=any(a),
        protected_query_equal=True,
        table_s=t1 - t0,
        kernel_setup_s=t2 - t1,
        replay_s=_now(w.dev) - before,
    )
    return (proposed if commit else w.mask), info


def prepare(inst, layer, ctx, query):
    layout = inst.sparse.tiling_of()
    if layout is None or len(layout.block_id) != query.shape[1]:
        raise ValueError("tiling and incoming H3 sequence disagree")
    protected = inst._protected_blocks(layout, inst.sparse.config.short_segment_tokens).cpu()
    packed = {
        s: inst.sparse.recorded[layer, s].copy() for s in range(0, query.size(2), inst.sparse.head_group)
    }
    actors = inst._actor_blocks(packed, layout, protected)
    # Preserve the exact exclusion set of the previous experiment without
    # ever invoking the older optimizer or reading its losses.
    train, held = _reader_split(
        torch.where(protected[layout.block_id])[0], ctx.indices.cpu().remainder(3), inst.config
    )
    return dict(
        layer=layer,
        next_layer=layer + 1,
        record_step=inst.tracker.step,
        actor_block_ids=actors,
        excluded_ids=train.tolist() + held.tolist(),
        status="prepared",
        accepted_swaps=0,
        accepted_drops=0,
        wall_seconds=0.0,
        legacy_search=False,
        solver="deployed_prefix_lazy_pair",
        deferred_probes=inst.tracker.step == inst.config.record_step,
    )


def mask_at(inst, layer, heads):
    layout = inst.sparse.tiling_of()
    return torch.cat(
        [
            inst._unpack(inst.sparse.recorded[layer, i], layout.num_blocks, "cpu")
            for i in range(0, heads, inst.sparse.head_group)
        ]
    )


def execute(inst, layer, ctx, query, key, value, window, opts):
    block, nxt = inst.transformer.transformer_blocks[layer : layer + 2]
    _require_resident(block, query.device, layer)
    _require_resident(nxt, query.device, layer + 1)
    layout, chunk = inst.sparse.tiling_of(), inst.sparse.head_group
    protected = inst._protected_blocks(layout, inst.sparse.config.short_segment_tokens).cpu()
    q, k, v = (x[0].transpose(0, 1) for x in (query, key, value))
    mask = mask_at(inst, layer, len(q))
    next_mask = mask_at(inst, layer + 1, len(q))
    for x in (mask, next_mask):
        check_mask(x, protected)
    menus = _menus(inst, layout, protected, q, k, mask, window["actor_block_ids"])
    if len(menus) != 4:
        window.update(status="insufficient_legal_condition_groups", selection_status="unchanged")
        return
    if opts["allow_drop"]:
        menus = with_drop(menus, mask, layout, protected, q, k, inst.config)
    actors = [m["block"] for m in menus]
    window["actor_block_ids"] = list(dict.fromkeys(window["actor_block_ids"] + actors))
    readers = _readers(layout, opts["readers_per_role_split"], window["excluded_ids"])
    window.update(reader_ids=readers.tolist(), menus=menus)
    w = Window(
        block,
        nxt,
        ctx,
        inst._apply_rope,
        layout,
        mask,
        next_mask,
        menus,
        readers,
        chunk=chunk,
        qkv=(q, k, v),
    )
    chosen, info = solve_window(w, protected, allow_drop=opts["allow_drop"], bucket=opts["bucket"])
    if inst.tracker.step != window["record_step"]:
        raise RuntimeError("step changed during calibration")
    if info["commit"]:
        if not torch.equal(mask_at(inst, layer, len(q)), mask) or not torch.equal(
            mask_at(inst, layer + 1, len(q)), next_mask
        ):
            raise RuntimeError("stale router state")
        updates = {
            (layer, s): np.packbits(chosen[s : s + chunk].numpy(), axis=-1) for s in range(0, len(q), chunk)
        }
        inst.sparse.recorded.update(updates)
    window.update(
        deployed=info,
        status="completed",
        accepted_swaps=info["accepted_swaps"],
        accepted_drops=info["accepted_drops"],
        deployment_token_pair_delta=info["final_budget"]["pairs"] - info["budget"]["pairs"],
        selection_status="verified" if info["commit"] else "unchanged",
    )
    return w


def attach(inst, folder, opts):
    """Intercept calibration, keeping the M5 processor, hooks and probe logic.

    On the record step only, wait until the next block has recorded its mask.
    During refresh the mask is already available before sparse execution.
    """
    layers = set(inst.config.layers)
    if any(i + 1 in layers for i in layers):
        raise ValueError("next-layer routing must stay fixed")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    pending = {}

    @torch.no_grad()
    def finish(args, window):
        layer, _, query, key, _ = args
        if window["record_step"] != inst.tracker.step:
            raise RuntimeError("stale deferred window")
        t = _now(query.device)
        execute(inst, *args, window, opts)
        if window["deferred_probes"] and inst.config.refresh_check_every:
            inst._remember_probes(layer, query, key, window)
        window["wall_seconds"] += _now(query.device) - t
        path = folder / ("s%d-l%d.json" % (inst.tracker.step, layer))
        path.write_text(json.dumps(window, allow_nan=False), encoding="utf-8")

    def calibrate(*args):
        layer, ctx, query, _, _ = args
        t = _now(query.device)
        window = prepare(inst, layer, ctx, query)
        window["wall_seconds"] = _now(query.device) - t
        if window["deferred_probes"]:
            if layer in pending:
                raise RuntimeError("repeated deferred calibration")
            pending[layer] = args, window
        else:
            finish(args, window)
        return window

    def after(layer):
        def observer(module, args, output):
            if layer in pending:
                finish(*pending.pop(layer))

        return observer

    for layer in layers:
        inst._handles.append(
            inst.transformer.transformer_blocks[layer + 1].register_forward_hook(after(layer))
        )
    inst._calibrate = calibrate
    finalize = inst.finalize

    def checked():
        if pending or any(w["status"] == "prepared" for w in inst._completed.values()):
            raise RuntimeError("missing actual successor mask")
        return finalize()

    inst.finalize = checked
