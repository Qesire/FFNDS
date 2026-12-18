"""Replace the original calibration on frozen record-step inputs, without generation.

Undo ONLY original whole-package accepted swaps. Check the round trip by
rerunning the old estimator as a separate control. Run the regular replacement
code on copies of both recorded masks and inspect the actual committed bytes.
"""

from __future__ import annotations

from types import SimpleNamespace
from statistics import median
from pathlib import Path

import numpy as np
import torch

from . import cli
from .calibrator import CalibrationConfig, InstalledCalibrator, _project
from .deployed import actions_of, check_mask
from .deploy_replay import parser, run
from .deploy_runtime import execute, mask_at, prepare
from .joint_runtime import _budget, _now
from .role_policy import legal_costs


def restore(post, receipt, protected, sizes):
    """A rejected joint package has no accepted writes, even if coordinates won."""
    count = receipt["accepted_swaps"]
    check_mask(post, protected)
    if count == 0:
        return post.clone()
    changes = [
        (item["head"], item["query_block"], item["accepted"])
        for item in receipt["coordinates"]
        if item["accepted"] is not None
    ]
    if (
        count != len(changes)
        or receipt["selection_status"] != "modified_and_whole_block_verified"
        or receipt["deployment_token_pair_delta"] != 0
    ):
        raise ValueError("legacy acceptance record is ambiguous")
    base = post.clone()
    for h, b, move in reversed(changes):
        row = base[h, b]
        x, y = move["drop"], move["add"]
        if (
            row[x]
            or not row[y]
            or sizes[x] != sizes[y]
            or x == b
            or y == b
            or protected[x]
            or protected[y]
            or protected[b]
        ):
            raise ValueError("cannot reverse legacy write")
        row[x], row[y] = True, False
    check_mask(base, protected)
    if _budget(post, sizes) != _budget(base, sizes):
        raise RuntimeError("M5 cost changed")
    return base


class FrozenLayout:
    """Use only fields preserved in the snapshot, not inferred sub-blocks."""

    def __init__(self, layout):
        self.block_id, self.block_source = layout.block_id, layout.block_source
        self.num_blocks = len(self.block_source)

    def block_sizes(self):
        return torch.bincount(self.block_id)

    def source_mask(self, *names):
        sources = {"tgt_aud": 5, "tgt_vid": 6}
        return torch.isin(self.block_source, torch.tensor([sources[name] for name in names]))


class FrozenRoute(InstalledCalibrator):
    """Two original blocks, fresh copies of the same recorded routes per arm."""

    def __init__(self, inputs, protected, cfg, step, layer, base, chunk):
        from h3attn.sparse import masked_attention

        block, nxt, _, rotary, layout, _, next_mask, _, _ = inputs
        self.transformer = SimpleNamespace(transformer_blocks=[None] * layer + [block, nxt])
        self.config, self.tracker = cfg, SimpleNamespace(step=step)
        self._apply_rope, self._masked_attention = rotary, masked_attention
        self._protected_blocks = lambda *_: protected
        layout = FrozenLayout(layout)
        recorded = {
            (i, start): np.packbits(x[start : start + chunk].numpy(), axis=-1)
            for i, x in ((layer, base), (layer + 1, next_mask))
            for start in range(0, len(x), chunk)
        }
        self.sparse = SimpleNamespace(
            tiling_of=lambda: layout,
            head_group=chunk,
            config=SimpleNamespace(short_segment_tokens=1024),
            row_chunk=2048,
            recorded=recorded,
        )


def measure_masks(qkv, ids, masks, chunk):
    """Time only the same layer's preplanned CSR attention at the fixed input."""
    from .kernels import prepare_plan, sparse_attention

    q, k, v = qkv
    plans = {
        key: [
            (slice(i, i + chunk), prepare_plan(ids, mask[i : i + chunk], device=q.device))
            for i in range(0, len(q), chunk)
        ]
        for key, mask in masks.items()
    }
    samples = {k: [] for k in masks}
    keys = list(masks)
    events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    buf = torch.empty_like(v, memory_format=torch.contiguous_format)
    for sample in range(14):
        order = keys[sample % len(keys) :] + keys[: sample % len(keys)]
        for key in order:
            events[0].record()
            for sl, plan in plans[key]:
                sparse_attention(q[sl], k[sl], v[sl], plan, out=buf[sl])
            events[1].record()
            events[1].synchronize()
            if sample >= 2:
                samples[key].append(events[0].elapsed_time(events[1]))
    return dict(
        ms=samples,
        median_ms={k: median(v) for k, v in samples.items()},
        scope="only one current layer, prebuilt route, CUDA events, 2 warmups and 12 samples",
    )


def opportunity(w, protected, info):
    """Offline only, after all writes. Never select on the audit readers."""
    groups, _ = w.original_table(allow_drop=info["allow_drop"])
    actions = actions_of(groups)
    losses = w.score_table(w.original_heads(groups, actions))
    costs = legal_costs(w.mask, w.sizes, protected, w.menus)
    deltas = [sum(row[j] for row, j in zip(costs, a)) for a in actions]
    chosen = info["result"]["pair"]["index"]
    for i, state in ((0, w.baseline), (chosen, info["verified"])):
        if any(losses[k][i] != v for k, v in state.items()):
            raise RuntimeError("independent full-shape comparison failed")

    def passed(i, split):
        return all(losses[k][i] <= losses[k][0] for k in (split + "_audio", split + "_video"))

    train = [
        i
        for i in range(1, len(actions))
        if passed(i, "train") and (deltas[i] < 0 or losses["train"][i] < losses["train"][0])
    ]
    confirm = [i for i in train if passed(i, "confirm")]
    audit = [i for i in confirm if passed(i, "audit")]
    best = min([0, *train], key=lambda i: (deltas[i], losses["train"][i]))
    return dict(
        nonzero=len(actions) - 1,
        feasible_train=len(train),
        feasible_confirm=len(confirm),
        feasible_audit=len(audit),
        cheaper_train=sum(deltas[i] < 0 for i in train),
        cheaper_confirm=sum(deltas[i] < 0 for i in confirm),
        cheaper_audit=sum(deltas[i] < 0 for i in audit),
        matched_constrained_optimum=(deltas[chosen], losses["train"][chosen])
        == (deltas[best], losses["train"][best]),
    )


def replacement(inputs, log, previous, protected):
    _, _, ctx, rotary, layout, post, next_mask, _, readers = inputs
    recipe = cli.read_json(
        Path(__file__).resolve().parents[2] / "configs/h3_author_compare/protected_deployed_triton.json"
    )
    cli.validate_recipe(recipe, "block_offload")
    cfg = CalibrationConfig(**recipe["functional"])
    chunk = recipe["author"]["head_group"]
    layer, step = log["layer"], log["step"]
    if (
        previous["record_step"] != step
        or step != cfg.record_step
        or previous["joint"]["baseline"] != log["baseline"]
        or previous["layer"] != layer
    ):
        raise RuntimeError("original receipt/window mismatch")
    sizes = torch.bincount(layout.block_id)
    base = restore(post, previous, protected, sizes)
    qkv = _project(inputs[0], ctx.hidden, ctx, rotary, need_query=True)
    query, key, value = (x.transpose(0, 1)[None] for x in qkv)
    args = layer, ctx, query, key, value

    def fresh():
        return FrozenRoute(inputs, protected, cfg, step, layer, base, chunk)

    arms, masks = {}, {"m5": base}
    for arm in ("equal", "drop"):
        inst = fresh()
        opts = dict(recipe["deployed"], allow_drop=arm == "drop")
        t = _now(query.device)
        window = prepare(inst, layer, ctx, query)
        if window["actor_block_ids"] != previous["actor_block_ids"]:
            raise RuntimeError("source-stratified starting pool differs")
        w = execute(inst, *args, window, opts)
        elapsed = _now(query.device) - t
        info = window["deployed"]
        if window["reader_ids"] != readers.tolist():
            raise RuntimeError("reader mismatch")
        if not torch.equal(mask_at(inst, layer + 1, len(base)), next_mask):
            raise RuntimeError("modified the next mask")
        final = mask_at(inst, layer, len(base))
        if _budget(final, sizes) != info["final_budget"] or torch.equal(final, base) == info["commit"]:
            raise RuntimeError("route write mismatch")
        if any(x.endswith("_mismatch") for x in info["failed"]):
            raise RuntimeError("solver and deployment scores differ")
        if info["commit"]:
            masks[arm] = final
        info["fit_s"] = elapsed
        info["same_reader_rows"] = True
        info["legacy_search"] = window["legacy_search"]
        arms[arm] = info
        print(
            arm,
            "fit",
            elapsed,
            "accepted",
            info["commit"],
            "failures",
            info["failed"],
            "delta",
            window["deployment_token_pair_delta"],
            flush=True,
        )
        if arms["equal"]["baseline"] != info["baseline"]:
            raise RuntimeError("deletion and exchange control have different teachers")
        info["offline"] = opportunity(w, protected, info)
        print("post-hoc coverage", info["offline"], flush=True)
        del w

    # Repeat real replacement fits from the original route, including recipe
    # preparation and whole-package verification. No loss table is passed in.
    for i in range(4):
        for arm in ("equal", "drop") if i % 2 == 0 else ("drop", "equal"):
            inst = fresh()
            opts = dict(recipe["deployed"], allow_drop=arm == "drop")
            t = _now(query.device)
            window = prepare(inst, layer, ctx, query)
            execute(inst, *args, window, opts)
            elapsed = _now(query.device) - t
            info = window["deployed"]
            old_info = arms[arm]
            if (
                info["result"]["pair"] != old_info["result"]["pair"]
                or info["verified"] != old_info["verified"]
                or info["commit"] != old_info["commit"]
                or not torch.equal(mask_at(inst, layer, len(base)), masks.get(arm, base))
            ):
                raise RuntimeError("unstable replacement decision")
            old_info.setdefault("warm_fit_s", []).append(elapsed)

    # Separate paired control. Never supply this result to either new solver.
    old = fresh()
    start = _now(query.device)
    prior = old._calibrate(*args)
    old_s = _now(query.device) - start
    matched = (
        torch.equal(mask_at(old, layer, len(base)), post)
        and prior["accepted_swaps"] == previous["accepted_swaps"]
    )
    print("old estimator replay", old_s, "route matched", matched, flush=True)
    if not matched:
        raise RuntimeError("reverse-and-refit control failed")
    attention = measure_masks(qkv, layout.block_id, masks, chunk)
    return dict(
        arms=arms,
        attention=attention,
        legacy_fit_s=old_s,
        legacy_reproduced=matched,
        reversed_swaps=previous["accepted_swaps"],
        next_mask_frozen=True,
        scope="single frozen record-step, no refresh or generation",
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), replacement, receipt=True)
