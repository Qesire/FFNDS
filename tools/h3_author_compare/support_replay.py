"""P1-C. Offline work and response curves, no deployment or reader-based fitting.

Run with the same --prefix, --oracle and --output as deploy_m5. The oracle
is only hashed for provenance. All arms start at the restored record-step M5.
"""

from statistics import median
from types import SimpleNamespace

import torch

from . import cli
from .calibrator import CalibrationConfig, _BlockInput, _project, _shadow_block
from .deploy_m5 import FrozenLayout, measure_masks, restore
from .deploy_replay import parser, run
from .joint_runtime import _budget, _menus, _now, _run
from .role_policy import legal_costs, with_drop
from .support_menu import build_menu, pooled_scores, verify_ceiling


def costs(base, mask, sizes, original):
    if (mask & ~base).any():
        raise RuntimeError("not a deletion-only action")
    actual = _budget(mask, sizes)
    delta = base & ~mask
    saved = _budget(delta, sizes)
    if any(original[k] != actual[k] + saved[k] for k in original):
        raise RuntimeError("inconsistent integer budget")
    return dict(
        remaining=actual,
        saved=saved,
        fraction={k: saved[k] / original[k] for k in original},
        changed_heads=int(delta.any(-1).any(-1).sum()),
        changed_query_blocks=int(delta.any(0).any(-1).sum()),
        changed_key_blocks=int(delta.any(0).any(0).sum()),
    )


def timing_budget(samples, menu_ms):
    """Signed paired differences, not a fitted speed model or a confidence bound."""
    result = {}
    for name, values in samples.items():
        if name == "m5":
            continue
        diff = [old - new for old, new in zip(samples["m5"], values, strict=True)]
        d = median(diff)
        result[name] = dict(
            saved_ms=d,
            mad_ms=median(abs(x - d) for x in diff),
            faster_pairs=sum(x > 0 for x in diff),
            # Optimistic budgets assume this same saving persists and no
            # other overheads (including plan creation or refresh) are paid.
            break_even_ms={str(n): n * d for n in (22, 23)},
            after_menu_ms={str(n): n * d - menu_ms for n in (22, 23)},
        )
    return result


def response(y, ref, roles):
    result = {}
    for role, rows in roles.items():
        a, b = y[0, rows].float(), ref[0, rows].float()
        energy = b.square().sum()
        if not len(rows) or not energy.isfinite() or energy <= 0:
            raise ValueError("invalid reference")
        err = (a - b).square().sum() / energy
        result[role] = dict(
            relative_sse=float(err), relative_l2=float(err.sqrt()), changed_rows=int((a != b).any(-1).sum())
        )
    return result


def replay(inputs, log, previous, protected):
    block, nxt, ctx, rotary, snapshot, post, next_mask, _, _ = inputs
    layout = FrozenLayout(snapshot)
    recipe = cli.read_json(cli.DEFAULT_CONFIG.with_name("protected_deployed_triton.json"))
    cli.validate_recipe(recipe, "block_offload")
    cfg = CalibrationConfig(**recipe["functional"])
    if (previous["layer"], previous["record_step"]) != (log["layer"], log["step"]) or (
        log["step"] != cfg.record_step or previous["joint"]["baseline"] != log["baseline"]
    ):
        raise RuntimeError("wrong calibration window")
    chunk = recipe["author"]["head_group"]
    sizes, ids, source = layout.block_sizes(), layout.block_id.long(), layout.block_source
    base = restore(post, previous, protected, sizes)
    original = _budget(base, sizes)
    qkv = _project(block, ctx.hidden, ctx, rotary, need_query=True)
    q, k, _ = qkv
    dev = q.device
    # Reconstruct the old P3 menu on this M5 mask, not on the saved post mask.
    small = _menus(SimpleNamespace(config=cfg), layout, protected, q, k, base, previous["actor_block_ids"])
    if len(small) != 4:
        raise RuntimeError("old M5 menus unavailable")
    small = with_drop(small, base, layout, protected, q, k, cfg)
    changes = legal_costs(base, sizes, protected, small)
    old_max = dict(tiles=sum(min(d) < 0 for d in changes), pairs=-sum(min(d) for d in changes))
    target = layout.source_mask("tgt_aud", "tgt_vid")
    roles = {
        key: torch.where(layout.source_mask(name)[ids])[0].to(dev)
        for key, name in (("audio", "tgt_aud"), ("video", "tgt_vid"))
    }
    invariant = torch.where((target | protected)[ids])[0].to(dev)

    def construct():
        t = _now(dev)
        menu = build_menu(base, protected, source, target, pooled_scores(q, k, ids, sizes))
        return menu, 1000 * (_now(dev) - t)

    menu, cold = construct()
    verify_ceiling(menu, protected, source, target)
    warm = []
    for _ in range(3):
        repeat, ms = construct()
        if not torch.equal(menu.first, repeat.first):
            raise RuntimeError("unstable support ranking")
        warm.append(ms)
    groups = menu.groups
    masks = {"m5": base}
    for level in (1, 2, 4):
        masks[f"q{level}"] = menu.apply([level] * len(groups))
    timing = measure_masks(qkv, ids, masks, chunk)
    timing["paired"] = timing_budget(timing["ms"], median(warm))

    def forward(mask, baseline=None):
        h = _shadow_block(block, ctx, _run(*qkv, layout, mask, chunk))
        q2, k2, v2 = _project(nxt, h, ctx, rotary, need_query=True)
        if baseline is not None and (
            not torch.equal(h[:, invariant], baseline[0][:, invariant])
            or not torch.equal(q2[:, invariant], baseline[1][:, invariant])
        ):
            raise RuntimeError("protected or target states changed")
        ctx2 = _BlockInput(h, ctx.temb, ctx.indices, ctx.rope)
        out = _shadow_block(nxt, ctx2, _run(q2, k2, v2, layout, next_mask, chunk))
        return h, q2, out

    baseline = forward(base)
    teacher_mask = base.clone()
    teacher_mask[:, torch.cat(groups)] = True
    teacher = forward(teacher_mask, baseline)[2]
    stats = {}
    assembled = baseline[0].clone()

    def evaluate(key, mask, copy_rows=None):
        h, _, output = forward(mask, baseline)
        if copy_rows is not None:
            assembled[:, copy_rows] = h[:, copy_rows]
        elif key == "q2" and not torch.equal(h, assembled):
            raise RuntimeError("four disjoint actor groups do not compose")
        stats[key] = dict(
            **costs(base, mask, sizes, original),
            vs_m5=response(output, baseline[2], roles),
            vs_dense_condition=response(output, teacher, roles),
        )
        print(key, stats[key]["saved"], stats[key]["vs_m5"], flush=True)

    for g, group in enumerate(groups):
        rows = torch.where(torch.isin(ids, group))[0].to(dev)
        evaluate(f"group{g}_q2", menu.apply([2 * int(i == g) for i in range(len(groups))]), rows)
    for key, mask in masks.items():
        if key != "m5":
            evaluate(key, mask)
    for unit in original:
        if (
            sum(stats[f"group{g}_q2"]["saved"][unit] for g in range(len(groups)))
            != stats["q2"]["saved"][unit]
        ):
            raise RuntimeError("non-additive group costs")
    return dict(
        scope="offline structural stress test, no modal KL gate, selection, writes, generation or refresh",
        response="full next block output, fixed next CSR, all target tokens by role",
        teacher="all writable condition query blocks dense at current layer, remaining rows M5",
        rank="Q/K block-mean scaled dot plus log key size; quartiles of structurally removable tiles",
        base=original,
        old_equal_max_saved=dict(tiles=0, pairs=0),
        old_drop_max_saved=old_max,
        groups=[dict(blocks=len(g), rows=int(sizes[g].sum())) for g in groups],
        role_tokens={k: len(r) for k, r in roles.items()},
        m5_vs_dense_condition=response(baseline[2], teacher, roles),
        menu_cold_ms=cold,
        menu_warm_ms=warm,
        attention=timing,
        actions=stats,
        target_and_protected_queries_equal=True,
        q2_composed_exactly=True,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), replay, receipt=True)
