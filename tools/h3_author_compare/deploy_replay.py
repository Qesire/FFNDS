"""Run paired numerical diagnostics on already frozen H3 windows, offline only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from . import cli
from .calibrator import _project, _shadow_block, _BlockInput
from .decision_metrics import compare
from .deployed import Window, actions_of, check_mask, tail
from .role_policy import legal_costs
from .joint_replay import load_block
from .joint_runtime import _now
from .joint_solver import _gather, _partitions, merge_zu, zu_output
from .shared_projection import SharedProjectionCache, shared_tail_estimate


def load_window(prefix, block, nxt, rotary):
    s = torch.load(prefix.with_suffix(".pt"), weights_only=True, map_location="cpu")
    log = cli.read_json(prefix.with_suffix(".json"))
    for g in log["menus"]:
        for option in g["options"]:
            option.pop("current_error", None)
    if s["menus"] != log["menus"] or s["readers"].tolist() != log["reader_ids"]:
        raise RuntimeError("snapshot and log differ")
    check_mask(s["next_mask"], s["protected"])
    deltas = legal_costs(s["current_mask"], torch.bincount(s["block_id"]), s["protected"], s["menus"])
    if len(deltas) != 4 or any(row != [0] * 4 for row in deltas):
        raise ValueError("expected four menus of four equal-cost actions")
    ctx = _BlockInput(
        *(s[k].cuda() for k in ("hidden", "temb", "indices")), tuple(x.cuda() for x in s["rope"])
    )
    layout = SimpleNamespace(block_id=s["block_id"], block_source=s["block_source"])
    return (
        (block, nxt, ctx, rotary, layout, s["current_mask"], s["next_mask"], s["menus"], s["readers"]),
        log,
        s["protected"],
    )


def zu_heads(w, groups, actions, *, fp32=False):
    """Preserve both the original Z/U reduction and original batch size."""
    q, k, v = w.rq[:, w.reader], w.k, w.v
    if fp32:
        q, k, v = q.float(), k.float(), v.float()
        groups = [(r, [(a.float(), b.float()) for a, b in s]) for r, s in groups]
    keep = w.next_mask[:, w.rb].to(w.dev).index_select(2, w.ids.to(w.dev))
    fixed, tables = _partitions(q, k, v, keep, groups)
    result = []
    for batch in torch.tensor(actions, dtype=torch.long, device=w.dev).split(16):
        selected = [_gather(t, batch[:, j]) for j, t in enumerate(tables)]
        out = zu_output(merge_zu([fixed, *selected])).to(w.rq.dtype)
        result.append(out.reshape(len(batch), *q.shape))
    return torch.cat(result)


def local_states(w, records, mode):
    cache = SharedProjectionCache()
    out = []
    for rows, hb, h, ah in records:
        if mode == "shared":
            states, info = shared_tail_estimate(
                w.block, w.ctx, rows, hb, h, ah, cache=cache, rank_rtol=1e-4, span_rtol=5e-4
            )
            if not info.get("used"):
                raise RuntimeError("shared projection not applicable")
        elif mode == "batched":
            heads = hb.expand(len(ah), -1, -1, -1).clone()
            heads[:, h] = ah
            states = tail(w.block, w.ctx, rows, heads, full=False).split(1)
        elif mode == "serial":
            states = []
            for a in ah:
                heads = hb.clone()
                heads[h] = a
                states.append(_shadow_block(w.block, w.ctx, heads, rows=rows))
        else:
            raise ValueError(mode)
        out.append((rows, states))
    return out


def local_table(w, states):
    # Keep state zero exactly native in every branch, including the P2 check.
    return [
        (rows, [_project(w.nxt, y, w.ctx, w.rotary, rows=rows)[1:] for y in ys[1:]]) for rows, ys in states
    ]


def benchmark(w, records):
    methods = ["serial", "batched", "shared"]
    times = {k: [] for k in methods}
    groups, errors = {}, {}
    for i in range(14):
        order = methods[i % 3 :] + methods[: i % 3]
        for key in order:
            t0 = _now(w.dev)
            outputs = local_states(w, records, key)
            t1 = _now(w.dev)
            if i >= 2:
                times[key].append((t1 - t0) * 1e3)
            if i == 0:
                y = torch.cat([x for _, states in outputs for x in states], 1).float()
                if key == "serial":
                    ref = y
                errors[key] = float((y - ref).norm() / ref.norm().clamp_min(1e-30))
                groups[key] = local_table(w, outputs)
            del outputs
    return groups, dict(
        samples_ms=times,
        median_ms={k: median(t) for k, t in times.items()},
        rel_l2_to_serial=errors,
        warmups=2,
        rounds=12,
        scope="4x4 actor tails including identity, fresh T, no K/V or search",
    )


def verify_reference(w, log, oracle, actions):
    if (
        w.baseline != log["baseline"]
        or w.budget != log["budget"]
        or [list(x) for x in actions] != oracle["actions"]
        or oracle["actions"] != log["panel"]["actions"]
        or any(x[0] != w.baseline[k] for k, x in oracle["losses"].items())
    ):
        raise RuntimeError("baseline, menu order or cost mismatch")


def isolate(inputs, log, oracle, protected):
    w = Window(*inputs)
    groups, records = w.original_table()
    actions = actions_of(groups)
    verify_reference(w, log, oracle, actions)
    tables, bench = benchmark(w, records)
    actual = oracle["losses"]
    summary = {}

    def record(key, losses):
        stats = compare(losses["train"], actual["train"], actions)
        stats["all_columns_equal"] = losses == actual
        summary[key] = stats
        print(key, stats["identity_ratio"], stats["spearman"], stats["regret_rel"], flush=True)
        return losses

    def cross(key, heads):
        full = record(key + "_full", w.score_table(heads))
        record(key + "_small", w.score_table(heads, full=False))
        small = record(key + "_online", w.score_table(heads, full=False, native_reduce=False))
        if key == "deploy_csr":
            record(key + "_batch_loss", w.score_table(heads, native_reduce=False))
        return full, small

    full, _ = cross("deploy_csr", w.original_heads(groups, actions))
    if full != actual:
        print(
            "different scores", {k: sum(x != y for x, y in zip(col, actual[k])) for k, col in full.items()}
        )
        print(
            "max differences",
            {k: max(abs(x - y) for x, y in zip(col, actual[k])) for k, col in full.items()},
        )
        raise RuntimeError("packed full width reconstruction failed")
    cross("deploy_zu", zu_heads(w, groups, actions))
    _, fp = cross("deploy_fp32", zu_heads(w, groups, actions, fp32=True))
    if fp != oracle["fp32"]["losses"]:
        raise RuntimeError("FP32 control differs from prior replay")
    _, old = cross("serial_zu", zu_heads(w, tables["serial"], actions))
    if old != log["panel"]["losses"]:
        raise RuntimeError("historical online control not reproduced")
    previous = w.score_table(zu_heads(w, tables["shared"], actions), full=False, native_reduce=False)[
        "train"
    ]
    if previous != log["p2_panel"]["train"]:
        raise RuntimeError("historical P2 control not reproduced")
    for key, table in tables.items():
        record(key + "_csr_full", w.score_table(w.original_heads(table, actions)))
    return dict(
        comparisons=summary,
        bench=bench,
        matched_reference=True,
        matched_fp32=True,
        matched_online=True,
        matched_p2=True,
    )


def run(args, method, *, receipt=False):
    args.output.mkdir(exist_ok=True, parents=True)
    recipe = cli.read_json(Path(os.environ["H3_CONFIG"]))
    author = Path(os.environ["H3_UPSTREAM_DIR"])
    cli.validate_upstream(author, recipe)
    _, pipeline, _ = cli.import_author(author, recipe)
    model = Path(os.environ["H3_MODEL_PATH"]) / "transformer_ref"
    for prefix in args.prefix:
        name = prefix.parents[3].name + "-" + prefix.name
        layer = cli.read_json(prefix.with_suffix(".json"))["layer"]
        path = args.oracle / (name + ".json")
        inputs, log, protected = load_window(
            prefix, load_block(model, layer), load_block(model, layer + 1), pipeline._apply_rotary_emb
        )
        t0 = _now(inputs[2].hidden.device)
        if receipt:
            original = prefix.parent.parent / "gen_functional_m5.receipt.json"
            saved = cli.read_json(original)
            (window,) = [w for w in saved["calibration"]["windows"] if w["layer"] == layer]
            result = method(inputs, log, window, protected)
            result["receipt_sha256"] = cli.digest_file(original)
        else:
            result = method(inputs, log, cli.read_json(path), protected)
        result.update(
            job=os.environ.get("SLURM_JOB_ID"),
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            layer=layer,
            step=log["step"],
            case=prefix.parents[3].name,
            oracle_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            elapsed_s=_now(inputs[2].hidden.device) - t0,
        )
        json.dumps(result, allow_nan=False)
        cli.write_json(args.output / (name + ".json"), result)
        print(name, result["elapsed_s"], flush=True)
        del inputs


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", nargs="+", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    return p


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), isolate)
