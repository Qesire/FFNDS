"""Frozen Functional-M5 snapshot comparisons. No online generation or route update."""

from copy import copy
from statistics import median

import torch

from .background import Captured, calibrate
from .decision_metrics import compare
from .deploy_check import errors
from .deploy_replay import parser, run, verify_reference
from .deploy_solver import Objective, alternate_heads, kernel_for, packed_groups
from .deployed import Window, actions_of
from .joint_runtime import _apply, _now, _run


def drift(new, old):
    """Report relative norm and differences on exactly the same tensor positions."""
    delta = new.float() - old.float()
    return dict(
        elements=old.numel(),
        unequal=int(torch.count_nonzero(delta)),
        max_abs=float(delta.abs().max()),
        rel_l2=float(delta.norm() / old.float().norm().clamp_min(1e-30)),
    )


def offline(w, native, actions, result, obj, packed, *, old_teacher):
    """Independent native attention for every action and two full blocks for the winner."""
    groups = [(rows, states[:-1]) for rows, states in packed]
    if errors(native, groups):
        raise RuntimeError("bucketed actors differ from native K/V")
    dense = torch.zeros_like(w.mask)
    dense[:, w.actors] = True
    alt = w.heads.clone()
    rows = torch.cat(w.rows)
    alt[:, rows] = _run(*w.qkv, w.layout, dense, w.chunk)[:, rows]
    y, (q, k, v) = w.project(alt)
    w.check_fixed(y, q)
    for rows, states in packed:
        kt, vt = states[-1]
        if not torch.equal(kt, k[:, rows]) or not torch.equal(vt, v[:, rows]):
            raise RuntimeError("bucketed teacher differs from native K/V")
    if not torch.equal(w.teacher, w.complete(k, v)):
        raise RuntimeError("conditional target differs from full successor")
    if w.recheck(_apply(w.mask, w.menus, result["pair"]["action"])) != result["final"]:
        raise RuntimeError("full selected two-block result differs")

    # Score all 256 with the unmodified production attention kernel, omitting
    # query tiles with no readers. Reuse neither prefix nor alt K/V packing.
    subset = copy(w)
    mask = torch.zeros_like(w.next_mask)
    mask[:, w.rb.unique()] = w.next_mask[:, w.rb.unique()]
    subset.plans = w.successor_plans(mask)
    heads = subset.original_heads(native, actions)
    if not torch.equal(heads, obj.kernel(actions)) or not torch.equal(
        heads, obj.kernel(actions, resume=False)
    ):
        raise RuntimeError("resumed or fresh reader heads differ from deployment")
    losses = w.score_table(heads)
    if w.score_table(heads, full="bucket") != losses:
        raise RuntimeError("bucketed reader scores differ from full shape")
    if len(obj.scores) != 1 + sum(obj.batches):
        raise RuntimeError("expected exactly one cached identity")
    for i, (action, columns) in zip(result["visited"], obj.scores.items(), strict=True):
        if action != actions[i] or columns != {key: values[i] for key, values in losses.items()}:
            raise RuntimeError("visited scores differ from full shape")
    result["exhaustive_min"] = min(losses["train"])
    result["optimal"] = result["pair"]["train"] == result["exhaustive_min"]
    result["identity_scores"] = w.baseline
    result["exact"] = dict(
        all_heads=heads.numel(),
        all_losses=len(actions) * len(losses),
        visited=len(obj.scores),
        full_winner=True,
        native_teacher=True,
        native_actors=True,
    )
    result["panel_edges"] = obj.kernel.meta.edge_counts(actions)
    if w.background_first:
        visible = int((obj.kernel.meta.cuts < obj.kernel.meta.ptr[1:, None]).sum())
        result["variable_edges_per_action_bound"] = visible
        if result["panel_edges"]["resumed"] > visible * len(actions):
            raise RuntimeError("fixed keys leaked into replay suffix")
    subset.teacher = old_teacher
    common = subset.score_table(heads) if w.background_first else losses
    return heads, losses, common


def repeated_shadow(inputs, w):
    """Original order control with the same menu, search and all 48 readers.

    As on the captured path, input QKV are supplied. Includes the original
    Window teacher and a whole-package rerun. No precomputed action scores.
    """
    t0 = _now(w.dev)
    ref = Window(*inputs, qkv=w.qkv)
    groups = packed_groups(ref, alternate_heads(ref), full="bucket")
    kernel = kernel_for(ref, groups)
    kernel.build()
    obj = Objective(ref, kernel, full="bucket")
    result = obj.solve()
    t1 = _now(w.dev)
    final = ref.recheck(_apply(w.mask, w.menus, result["pair"]["action"]))
    t2 = _now(w.dev)
    if final != result["final"]:
        raise RuntimeError("shadow winner differs")
    return dict(shadow_ms=(t1 - t0) * 1000, recheck_ms=(t2 - t1) * 1000, total_ms=(t2 - t0) * 1000), result


def profile(inputs, log, oracle, protected):
    windows = {
        name: Captured(*inputs, background_first=name == "background")
        for name in ("original", "background")
    }
    old, new = windows.values()
    samples = {key: [] for key in (*windows, "legacy")}
    per_order, selected = {}, {}
    # Alternate contract order. Each call captures new tensors, builds a new
    # table and checkpoints, and solves afresh. No panel lookup or stale prefix.
    for i in range(8):
        for key in list(windows)[:: (-1 if i % 2 else 1)]:
            w = windows[key]
            t0 = _now(w.dev)
            w.forward()
            elapsed = (_now(w.dev) - t0) * 1000
            times, result, obj, packed = calibrate(w)
            if key in selected and selected[key] != result:
                raise RuntimeError("unstable search or final scores")
            selected[key] = result
            if i >= 2:
                samples[key].append(dict(forward_ms=elapsed, **times))
            if i == 7:
                per_order[key] = result, obj, packed
            del obj, packed
        if i < 5:
            times, legacy = repeated_shadow(inputs, old)
            if any(legacy[k] != selected["original"][k] for k in ("final", "visited", "pair")):
                raise RuntimeError("captured-state solve differs from repeated shadow")
            if i >= 2:
                samples["legacy"].append(times)
    for name in ("heads", "y", "rq", "k", "v"):
        if not torch.equal(getattr(old, name), getattr(new, name)):
            raise RuntimeError("different inputs before successor attention")

    native, _ = old.original_table()
    actions = actions_of(native)
    verify_reference(old, log, oracle, actions)
    old_heads, actual, _ = offline(old, native, actions, *per_order["original"], old_teacher=old.teacher)
    if actual != oracle["losses"]:
        raise RuntimeError("original deployment panel differs")
    new_heads, alt, common = offline(
        new, native, actions, *per_order["background"], old_teacher=old.teacher
    )
    difference = dict(
        next_heads=drift(new.next_heads, old.next_heads),
        readout=drift(new.readout, old.readout),
        teacher=drift(new.teacher, old.teacher),
        reader_heads=drift(new_heads, old_heads),
    )
    # Isolate attention launch time on the identical complete action list.
    # Excludes prefix construction here only. Incremental totals include it.
    for i in range(8):
        for key in list(windows)[:: (-1 if i % 2 else 1)]:
            kernel = per_order[key][1].kernel
            t0 = _now(old.dev)
            heads = kernel(actions)
            dt = (_now(old.dev) - t0) * 1000
            if i >= 2:
                samples[key][i - 2]["panel_attention_ms"] = dt
            del heads
    medians = {key: {k: median(s[k] for s in series) for k in series[0]} for key, series in samples.items()}
    print("background-first medians", medians, flush=True)
    return dict(
        scope="Frozen post-Functional M5 input, fixed equal-cost menu. No generation, refresh or adoption.",
        timing="Synchronized wall ms, 2 warmups. Cached full plans. Incremental excludes two-block "
        "forward, menu construction and offline verification. All 48 rows scored, train only selects. "
        "Legacy includes duplicate shadow and native recheck, with current QKV supplied. "
        "Panel attention uses existing prefix and excludes reader tails.",
        actions=len(actions),
        budget=old.budget,
        original_oracle_equal=True,
        samples=samples,
        median_ms=medians,
        drift=difference,
        **selected,
        new_vs_original=compare(alt["train"], actual["train"], actions),
        fixed_teacher_vs_original=compare(common["train"], actual["train"], actions),
        cross_scores={
            key: {
                name: {k: values[result["pair"]["index"]] for k, values in scores.items()}
                for name, scores in (("original", actual), ("background", alt), ("common", common))
            }
            for key, result in selected.items()
        },
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), profile)
