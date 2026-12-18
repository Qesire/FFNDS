"""Real H3 finite actions. The ordinary Functional optimizer runs first.

Use the recorded next-layer route, even at warmup (defer to its post-hook).
Never invoke an author processor, route tracker or scheduler in shadow work.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .calibrator import (_equal_size_swaps, _project, _require_resident,
                         _shadow_block)
from .functional_runtime import ModalMassTable, finite_tail_estimate
from .joint_solver import solve_joint
from .kernels import prepare_plan, sparse_attention
from .shared_projection import SharedProjectionCache, shared_tail_estimate


def _now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _run(q, k, v, layout, masks, chunk):
    out = torch.empty_like(v)
    for start in range(0, q.size(0), chunk):
        sl = slice(start, start + chunk)
        plan = prepare_plan(layout.block_id, masks[sl], device=q.device)
        out[sl] = sparse_attention(q[sl], k[sl], v[sl], plan)
    return out


def _readers(layout, width, exclude=()):
    """Split by source and interleave positions, independent of objective."""
    pieces = []
    for source in ("tgt_aud", "tgt_vid"):
        ids = torch.where(layout.source_mask(source)[layout.block_id])[0]
        ids = ids[~torch.isin(ids, torch.as_tensor(exclude, dtype=torch.long))]
        if ids.numel() < width * 3:
            raise ValueError("too few target rows for independent reader splits")
        pieces.append(ids[torch.arange(3 * width) * len(ids) // (3 * width)].view(width, 3).T)
    return torch.stack(pieces, dim=1).reshape(-1)


def _score(y, teacher):
    # All reductions have shape [...,split,role]. Scale by fixed teacher energy.
    a = y.float().reshape(*y.shape[:-2], 3, 2, -1)
    b = teacher.float().reshape(3, 2, -1)
    losses = (a - b).square().sum(-1) / b.square().sum(-1).clamp_min(1e-20)
    out = {}
    for i, key in enumerate(("train", "confirm", "audit")):
        out[key] = losses[..., i, :].mean(-1)
        out[key+"_audio"] = losses[..., i, 0]
        out[key+"_video"] = losses[..., i, 1]
    return out


def _menus(inst, layout, protected, q, k, masks, actors):
    """Four condition query groups. Up to three distinct legal swaps per group.

    Choose groups and swaps before reading any teacher or reader loss.
    Use one common head when possible to expose T reuse across groups.
    """
    cfg = inst.config
    candidates = torch.where(~protected & ~layout.source_mask("tgt_aud", "tgt_vid"))[0].tolist()
    sizes = layout.block_sizes().cpu()
    ids = layout.block_id.to(q.device)
    order = list(dict.fromkeys([b for b in actors if b in candidates] + candidates))
    menus = []
    for b in order:
        rows = torch.where(ids == b)[0]
        for h in cfg.actor_heads:
            keep = masks[h, b]
            logits = q[h, rows].float() @ k[h].float().T * q.size(-1)**-0.5
            table = ModalMassTable(logits, ids, layout.block_source)
            mass = table.blocks.mean(0)
            proposals = _equal_size_swaps(keep, mass, sizes, protected, b, cfg.candidate_swaps)
            if not proposals:
                continue
            kg = keep.to(q.device)
            retained = table.retained(kg)
            kl, _, missing = table.score(retained)
            native = ModalMassTable(((q[h, rows] @ k[h].T) * q.size(-1)**-0.5).float(),
                                    ids, layout.block_source)
            nr = native.retained(kg)
            nkl, _, nm = native.score(nr)
            options = [dict(drop=None, add=None, mass_delta=0., kl=kl, native_kl=nkl)]
            for drop, add in proposals:
                val, _, miss = table.swapped(kg, retained, drop, add)
                nval, _, nmiss = native.swapped(kg, nr, drop, add)
                if (val > kl + cfg.modal_kl_slack or nval > nkl + cfg.modal_kl_slack
                        or (miss & ~missing).any() or (nmiss & ~nm).any()):
                    continue
                if (sizes[drop] != sizes[add] or protected[drop] or protected[add]
                        or drop == b or not keep[drop] or keep[add]):
                    raise RuntimeError("illegal swap")
                options.append(dict(drop=drop, add=add, mass_delta=float(mass[add]-mass[drop]),
                                    kl=val, native_kl=nval, key_rows=int(sizes[drop])))
                if len(options) == 4:
                    break
            if len(options) == 4:
                menus.append(dict(block=b, head=h, rows=len(rows), options=options))
                break
        if len(menus) == 4:
            break
    return menus


def _apply(masks, menus, action):
    result = masks.clone()
    for group, j in zip(menus, action, strict=True):
        if j:
            row = result[group["head"], group["block"]]
            a = group["options"][j]
            row[a["drop"]] = False
            if a["add"] is not None:
                row[a["add"]] = True
    return result


def _budget(mask, sizes):
    s = sizes.long()
    return dict(tiles=int(mask.sum()), pairs=int((mask.long().sum(0) @ s) @ s))


def _panel(inst, layer, ctx, query, key, value, window, folder, opts):
    """One true window. Commit only after an independent whole-package replay."""
    q, k, v = (x[0].transpose(0, 1) for x in (query, key, value))
    dev = q.device
    t0 = _now(dev)
    layout = inst.sparse.tiling_of()
    cfg, chunk = inst.config, inst.sparse.head_group
    protected = inst._protected_blocks(layout, inst.sparse.config.short_segment_tokens).cpu()
    block, nxt = (inst.transformer.transformer_blocks[i] for i in (layer, layer+1))
    _require_resident(block, dev, layer)
    _require_resident(nxt, dev, layer+1)

    def mask_at(i):
        return torch.cat([inst._unpack(inst.sparse.recorded[i, start], layout.num_blocks, "cpu")
                          for start in range(0, q.size(0), chunk)])

    base, next_mask = mask_at(layer), mask_at(layer+1)
    for mask in (base, next_mask):
        if not (mask[:, protected].all() and mask[:, :, protected].all()
                and mask.diagonal(dim1=1, dim2=2).all()):
            raise ValueError("broken protection or diagonal")
    menus = _menus(inst, layout, protected, q, k, base, window["actor_block_ids"])
    log = dict(step=inst.tracker.step, layer=layer, menus=menus, commit=False,
               background="post_functional", teacher="dense_actor_union_actual_next_mask",
               budget=_budget(base, layout.block_sizes()), backend="triton",
               projection_selection="diagnostic_only")
    if len(menus) != 4:
        log.update(status="insufficient_legal_condition_groups", seconds=_now(dev)-t0)
        return log

    actors = [g["block"] for g in menus]
    readers = _readers(layout, opts["readers_per_role_split"],
                       window["train_reader_ids"] + window["heldout_reader_ids"])
    rb = layout.block_id[readers]
    if torch.isin(rb, torch.tensor(actors)).any():
        raise ValueError("reader and actor blocks overlap")
    keep = next_mask[:, rb].to(dev).index_select(2, layout.block_id.long().to(dev))
    r = readers.to(dev)
    log.update(reader_ids=readers.tolist(), reader_order="split(train,confirm,audit)/role(audio,video)/position",
               visible_head_reader_pairs=next_mask[:, rb][:, :, actors].sum((0, 1)).tolist(),
               reader_support_fraction=float(keep.float().mean()))
    if [inst.tracker.step, layer] in opts["snapshot_windows"]:
        # Private per-window input, recoverable given the exact pinned checkpoint.
        path = folder / ("s%d-l%d.pt" % (inst.tracker.step, layer))
        torch.save(dict(hidden=ctx.hidden.cpu(), temb=ctx.temb.cpu(), indices=ctx.indices.cpu(),
                        rope=tuple(x.cpu() for x in ctx.rope), block_id=layout.block_id,
                        block_source=layout.block_source, protected=protected,
                        current_mask=base, next_mask=next_mask, readers=readers, menus=menus), path)
        log["snapshot"] = path.name

    def project(y):
        return _project(nxt, y, ctx, inst._apply_rope, need_query=True)

    def deploy(heads):
        y = _shadow_block(block, ctx, heads)
        qq, kk, vv = project(y)
        out = _run(qq, kk, vv, layout, next_mask, chunk)
        z = _shadow_block(nxt, type(ctx)(y, ctx.temb, ctx.indices, ctx.rope), out)
        return z[0, r], y[:, r], qq[:, r], kk, vv

    heads = _run(q, k, v, layout, base, chunk)
    identity, fixed, reader_q, nk, nv = deploy(heads)
    dense = base.clone()
    dense[:, actors] = True
    teacher_heads = _run(q, k, v, layout, dense, chunk)
    teacher, fixed_t, tq, tk, tv = deploy(teacher_heads)
    if not torch.equal(fixed_t, fixed) or not torch.equal(tq, reader_q):
        raise RuntimeError("conditional teacher changed fixed query")
    del tk, tv, fixed_t, tq
    rt = _now(dev)
    log["setup_seconds"] = rt-t0
    next_ctx = type(ctx)(fixed, ctx.temb, ctx.indices, ctx.rope)

    def score_batch(batch):
        b, h, p, d = batch.shape
        flat = batch.transpose(0, 1).reshape(h, b*p, d).to(q.dtype)
        states = _shadow_block(nxt, next_ctx, flat, rows=r.repeat(b),
                               hidden=fixed.repeat(1, b, 1))[0].reshape(b, p, -1)
        return _score(states, teacher)

    def metrics(y):
        return {name: float(val) for name, val in _score(y, teacher).items()}

    log["baseline"] = metrics(identity)
    groups, approx, projection = [], [], []
    cache = SharedProjectionCache()
    for g in menus:
        b, h = g["block"], g["head"]
        rows = torch.where(layout.block_id == b)[0].to(dev)
        hb = heads[:, rows]
        ah = [hb[h]]
        for option in g["options"][1:]:
            m = torch.zeros_like(base[h:h+1])
            m[0, b] = base[h, b]
            m[0, b, option["drop"]], m[0, b, option["add"]] = False, True
            ah.append(_run(q[h:h+1], k[h:h+1], v[h:h+1], layout, m, 1)[0, rows])
        candidates = torch.stack(ah)
        args = (block, ctx, rows, hb, h, candidates)
        kw = dict(rank_rtol=cfg.rank_rtol, span_rtol=cfg.span_rtol)
        t = _now(dev)
        ys = []
        for a in candidates:
            changed = hb.clone()
            changed[h] = a
            ys.append(_shadow_block(block, ctx, changed, rows=rows))
        t1 = _now(dev)
        old, old_info = finite_tail_estimate(*args, **kw)
        t2 = _now(dev)
        approx_y, info = shared_tail_estimate(*args, **kw, cache=cache)
        t3 = _now(dev)
        def error(states):
            if states is None:
                return None
            x, y = torch.cat(states).float(), torch.cat(ys).float()
            return dict(max_abs=float((x-y).abs().max()), relative_l2=float((x-y).norm()/y.norm().clamp_min(1e-20)))
        projection.append(dict(native_s=t1-t, basis_attempt_s=t2-t1, shared_s=t3-t2,
                               shared=info, basis=old_info, shared_error=error(approx_y), basis_error=error(old)))
        dense_y = _shadow_block(block, ctx, teacher_heads[:, rows], rows=rows)
        for item, y in zip(g["options"], ys, strict=True):
            item["current_error"] = float((y.float()-dense_y.float()).square().sum())
        def group_kv(states):
            return (rows, [_project(nxt, y, ctx, inst._apply_rope, rows=rows)[1:] for y in states[1:]])
        groups.append(group_kv(ys))
        if approx_y is not None:
            approx.append(group_kv(approx_y))

    del teacher_heads, cache
    log.update(projection=projection, construction_seconds=_now(dev)-rt)
    panel = solve_joint(reader_q, nk, nv, keep, groups, score_batch, chunk=16)
    log["panel"] = panel
    if len(approx) == len(groups):
        alt = solve_joint(reader_q, nk, nv, keep, approx, score_batch, chunk=16)
        log["p2_panel"] = dict(action=alt["exhaustive"]["action"], train=alt["losses"]["train"],
                               agreement=alt["exhaustive"]["action"] == panel["exhaustive"]["action"])
    for key in ("mass_delta", "current_error"):
        a = [min(range(4), key=lambda j: (-1 if key == "mass_delta" else 1)*g["options"][j][key])
             for g in menus]
        i = panel["actions"].index(a)
        panel[key] = dict(action=a, index=i, train=panel["losses"]["train"][i])
    selection = panel["exhaustive"]["action"]
    log["replay"] = {}
    start = _now(dev)
    chosen = None
    for method in ("coordinate", "pair", "exhaustive"):
        action = panel[method]["action"]
        key_name = "".join(map(str, action))
        if key_name in log["replay"]:
            continue
        proposed = _apply(base, menus, action)
        if _budget(proposed, layout.block_sizes()) != log["budget"]:
            raise RuntimeError("tile/pair count mismatch")
        if any(action):
            state, f, rq, pk, pv = deploy(_run(q, k, v, layout, proposed, chunk))
            if not torch.equal(f, fixed) or not torch.equal(rq, reader_q):
                raise RuntimeError("whole-package replay changed reader query")
            check = metrics(state)
            del pk, pv
        else:
            check = log["baseline"]
        log["replay"][key_name] = check
        if action == selection:
            chosen = proposed
    verified = log["replay"]["".join(map(str, selection))]
    log["verified"] = verified
    log["replay_seconds"] = _now(dev)-start
    log["commit"] = bool(verified["train"] < log["baseline"]["train"] and
                         verified["confirm"] <= log["baseline"]["confirm"])
    if log["commit"]:
        if chosen is None or not torch.equal(mask_at(layer+1), next_mask):
            raise RuntimeError("stale next route")
        updates = {(layer, s): np.packbits(chosen[s:s+chunk].numpy(), axis=-1)
                   for s in range(0, q.size(0), chunk)}
        inst.sparse.recorded.update(updates)
    log.update(status="completed", protected_query_equal=True, seconds=_now(dev)-t0)
    return log


def attach(inst, folder, opts):
    """Install before any forward, after installing the base Functional hooks."""
    layers = set(inst.config.layers)
    if any(layer+1 in layers for layer in layers):
        raise ValueError("next mask must be frozen across a window")
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    original = inst._calibrate
    pending = {}

    @torch.no_grad()
    def run(args, window, deferred):
        layer, ctx, query, key, value = args
        step = inst.tracker.step
        before = _now(query.device)
        stats = _panel(inst, *args, window, folder, opts)
        stats["deferred"] = deferred
        if inst.tracker.step != step:
            raise RuntimeError("unexpected step change in shadow")
        if deferred and stats["commit"] and inst.config.refresh_check_every:
            inst._remember_probes(layer, query, key, window)
        path = folder / ("s%d-l%d.json" % (step, layer))
        path.write_text(json.dumps(stats, allow_nan=False))
        window["joint"] = stats
        window["wall_seconds"] += _now(query.device)-before
        print("P1", step, layer, stats["status"], stats["commit"], stats["seconds"], flush=True)

    def calibrate(*args):
        window = original(*args)
        layer = args[0]
        if inst.tracker.step == inst.config.record_step:
            pending[layer] = (args, window)
        else:
            run(args, window, False)
        return window

    def after(layer):
        def observer(_module, _args, _output):
            if layer in pending:
                args, window = pending.pop(layer)
                run(args, window, True)
        return observer

    for layer in layers:
        mod = inst.transformer.transformer_blocks[layer+1]
        inst._handles.append(mod.register_forward_hook(after(layer)))
    inst._calibrate = calibrate
    finalize = inst.finalize

    def checked():
        if pending or any("joint" not in w for w in inst._completed.values()):
            raise RuntimeError("missed successor mask observation")
        return finalize()
    inst.finalize = checked
