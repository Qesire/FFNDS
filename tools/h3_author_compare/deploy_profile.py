"""Cost and correctness of a shape-bucketed search on the same frozen windows."""

from statistics import median

import torch

from .calibrator import _project
from .decision_metrics import compare
from .deploy_check import check_search, errors, mismatches
from .deploy_replay import local_states, parser, run, verify_reference
from .deploy_solver import Objective, alternate_heads, kernel_for, packed_groups
from .deployed import Window, _padded, actions_of, tail
from .joint_runtime import _apply, _now


def shape_check(w, heads):
    ref = tail(w.nxt, w.ctx2, w.reader, heads, full=True)
    diffs = {}
    for width in (512, 1024, 3072, 4096, 12288):
        parts = [tail(w.nxt, w.ctx2, w.reader, x, full=width) for x in heads.split(width // len(w.reader))]
        diffs[str(width)] = mismatches(torch.cat(parts), ref)
    if any(diffs.values()):
        raise RuntimeError(f"reader shape mismatch {diffs}")
    return dict(differences=diffs, elements=ref.numel())


def native_kv(w, states):
    """Hold next-layer projection shape fixed when varying just the actor tail."""
    ids, outputs = [], []
    groups = [(rows, []) for rows, _ in states]
    for rows, ys in states:
        for y in ys[1:]:
            ids.append(rows)
            outputs.append(y)
    index = _padded(torch.cat(ids), w.y.size(1))
    y = torch.cat(outputs, 1)
    padded = torch.nn.functional.pad(y, (0, 0, 0, len(index) - y.size(1)))
    _, k, v = _project(w.nxt, padded, w.ctx, w.rotary, rows=index, need_query=True)
    offset = 0
    for (_, ys), (rows, table) in zip(states, groups):
        for _ in ys[1:]:
            sl = slice(offset, offset + len(rows))
            table.append((k[:, sl], v[:, sl]))
            offset += len(rows)
    return groups


def actor_control(w, records, actions, actual):
    results = {}
    for mode in ("serial", "batched", "shared"):
        groups = native_kv(w, local_states(w, records, mode))
        kernel = kernel_for(w, groups)
        kernel.build()
        heads = kernel(actions)
        scores = w.score_table(heads)
        results[mode] = compare(scores["train"], actual["train"], actions)
    return results


def timed(w, records, groups, actions, kernel, *, train_only=False):
    """Rotated within-window warm timings. Include prefix build where used."""

    def call(name):
        if name == "actor_full":
            return packed_groups(w, records)
        if name == "actor_bucket":
            return packed_groups(w, records, full="bucket")
        if name == "plan":
            return kernel_for(w, groups, train_only=train_only)
        if name == "build":
            return kernel.build()
        cached = not name.endswith("_plain")
        obj = Objective(w, kernel, full="bucket", resume=cached, train_only=train_only)
        if cached:
            kernel.build()
        if name.startswith("lazy"):
            return obj.solve()
        obj(actions)
        return min(obj.scores, key=lambda a: obj.scores[a]["train"])

    names = [
        "actor_full",
        "actor_bucket",
        "plan",
        "build",
        "lazy",
        "exhaustive",
        "lazy_plain",
        "exhaustive_plain",
    ]
    ms = {k: [] for k in names}
    for i in range(len(names) + 2):
        for key in names[i % len(names) :] + names[: i % len(names)]:
            t = _now(w.dev)
            result = call(key)
            dt = _now(w.dev) - t
            if i >= 2:
                ms[key].append(1e3 * dt)
            del result
    return dict(
        ms=ms,
        median_ms={k: median(v) for k, v in ms.items()},
        train_only=train_only,
        scope="cached variants include new prefix; same existing K/V and plan. "
        "Search includes scored readers, host decisions, GPU sync. "
        "actor_* includes nonzero tails and next K/V. Rotated, 2 warmups, 8 samples.",
    )


def profile(inputs, log, oracle, protected):
    w = Window(*inputs)
    records = alternate_heads(w)
    groups = packed_groups(w, records, full="bucket")
    kernel = kernel_for(w, groups)
    kernel.build()
    obj = Objective(w, kernel, full="bucket")
    result = obj.solve()
    train = kernel_for(w, groups, train_only=True)
    train.build()
    train_obj = Objective(w, train, full="bucket", train_only=True)
    train_result = train_obj.solve()
    # Offline controls follow the independent search.
    actions = actions_of(groups)
    verify_reference(w, log, oracle, actions)
    native, _ = w.original_table()
    differences = {
        str(width): errors(native, packed_groups(w, records, full=width)) for width in (1024, 3072)
    }
    print("K/V differences", differences, flush=True)
    if errors(native, groups):
        raise RuntimeError("bucket actor table differs")
    check_search(oracle, obj, result)
    check_search(oracle, train_obj, train_result)
    chosen = _apply(w.mask, w.menus, result["pair"]["action"])
    if w.recheck(chosen) != result["final"]:
        raise RuntimeError("full replay differs")
    heads = kernel(actions)
    if w.score_table(heads, full="bucket") != oracle["losses"]:
        raise RuntimeError("bucket full menu differs")
    if not torch.equal(heads, kernel(actions, resume=False)):
        raise RuntimeError("prefix changed attention")
    if not torch.equal(heads[:, :, : len(w.reader) // 3], train(actions)):
        raise RuntimeError("training-only attention differs")
    training = Objective(w, train, full="bucket", train_only=True)(actions)
    if training != {k: v for k, v in oracle["losses"].items() if k.startswith("train")}:
        raise RuntimeError("training-only score differs")
    shapes = shape_check(w, heads)
    print("shape validation", shapes, flush=True)
    bench = timed(w, records, groups, actions, kernel)
    print(bench["median_ms"], flush=True)
    train_bench = timed(w, records, groups, actions, train, train_only=True)
    print("train only", train_bench["median_ms"], flush=True)
    actors = actor_control(w, records, actions, oracle["losses"])
    return dict(
        lazy=result,
        all_visited_equal=True,
        direct_final_equal=True,
        actions=len(actions),
        optimal=result["pair"]["train"] == oracle["exhaustive"]["train"],
        kv_diff=differences,
        exact_all_columns=True,
        shape_check=shapes,
        bench=bench,
        actor_only=actors,
        lazy_train=train_result,
        train_bench=train_bench,
        checkpoint_bytes=4 * (kernel.numerator.numel() + kernel.mass.numel()),
        train_checkpoint_bytes=4 * (train.numerator.numel() + train.mass.numel()),
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), profile)
