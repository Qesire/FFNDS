"""Offline checks and synchronized timings. No saved losses supplied to search."""

from statistics import median

import torch

from .deploy_replay import run, parser, verify_reference
from .deploy_solver import Objective, alternate_heads, kernel_for, packed_groups
from .deployed import Window, actions_of
from .joint_runtime import _apply, _now
from .calibrator import _shadow_block
from .deployed import _flatten, _padded


def mismatches(a, b):
    return int(torch.count_nonzero(a != b))


def errors(groups, other):
    count = 0
    for (r, a), (s, b) in zip(groups, other, strict=True):
        if not torch.equal(r, s):
            raise RuntimeError("row mismatch")
        for x, y in zip(a, b, strict=True):
            count += sum(mismatches(k, v) for k, v in zip(x, y, strict=True))
    return count


def probe_tail(w, batch):
    """Check progressively larger microbatches on identical native reader rows."""
    rows = w.reader
    n = w.y.shape[1]

    def run_padded(size, b):
        ids = _padded(rows.repeat(b), size)
        heads = _flatten(batch[:b], size)
        return _shadow_block(w.nxt, w.ctx2, heads, rows=ids)[0, : b * len(rows)]

    reference = run_padded(n, len(batch))
    counts = {}
    for size in (
        48,
        96,
        144,
        192,
        240,
        256,
        384,
        512,
        768,
        1024,
        1536,
        2048,
        2304,
        3072,
        4096,
        4608,
        6144,
        8192,
        12288,
        16384,
    ):
        b = min(size // len(rows), len(batch))
        if 0 < b and size <= n:
            counts[str(size)] = mismatches(run_padded(size, b), reference[: b * len(rows)])
    return counts


def check_search(oracle, obj, result):
    for key in ("identity", "coordinate", "coordinate_local", "pair"):
        for field in ("action", "index", "evaluations", "path_indices", "train"):
            if oracle[key][field] != result[key][field]:
                raise RuntimeError(
                    f"search mismatch {key} {field} {oracle[key][field]} {result[key][field]}"
                )
    if sum(obj.batches) != len(obj.scores) or len(obj.scores) != result["pair"]["evaluations"]:
        raise RuntimeError("hidden evaluations")
    for i, values in zip(result["visited"], obj.scores.values(), strict=True):
        expected = {
            key: col[i]
            for key, col in oracle["losses"].items()
            if not obj.train_only or key.startswith("train")
        }
        if values != expected:
            raise RuntimeError(f"visited score mismatch at {i}")


def bench(w, kernel, actions, full):
    """Measure separate real searches and offline full enumeration on identical inputs."""
    methods = ["lazy", "exhaustive", "no_prefix"]
    ms = {k: [] for k in methods}
    for i in range(7):
        for name in methods[i % 3 :] + methods[: i % 3]:
            obj = Objective(w, kernel, resume=name != "no_prefix", full=full)
            start = _now(w.dev)
            if name == "exhaustive":
                obj(actions)
            else:
                obj.solve()
            elapsed = _now(w.dev) - start
            if i:
                ms[name].append(elapsed * 1000)
    return dict(
        ms=ms,
        median_ms={k: median(v) for k, v in ms.items()},
        scope="reader attention, FFN, scoring, GPU sync, host and lazy search. Shared inputs prebuilt.",
    )


def verify(inputs, log, oracle, protected):
    dev = inputs[2].hidden.device
    t0 = _now(dev)
    w = Window(*inputs)
    t1 = _now(dev)
    records = alternate_heads(w)
    groups = packed_groups(w, records)
    t2 = _now(dev)
    kernel = kernel_for(w, groups)
    base = kernel.build()
    t3 = _now(dev)
    print("identity head mismatches", mismatches(base[0], w.attend(w.k, w.v)[:, w.reader]), flush=True)
    obj = Objective(w, kernel)
    result = obj.solve()
    print("lazy full", result["pair"], result["seconds"], flush=True)
    # Everything below this line is an independent check on this search.
    actions = actions_of(groups)
    verify_reference(w, log, oracle, actions)
    native, data = w.original_table()
    kv_diff = errors(groups, native)
    packed_short = errors(packed_groups(w, records, full=False), native)
    head_diff = sum(mismatches(a[-1], b[-1]) for a, b in zip(records, data, strict=True))
    print("K/V differences full, small, heads", kv_diff, packed_short, head_diff, flush=True)
    if head_diff or kv_diff:
        raise RuntimeError("actor pack disagrees")
    reference = w.original_heads(native, actions)
    direct = kernel(actions, resume=False)
    resumed = kernel(actions)
    diff = dict(
        base=mismatches(base, reference[:1]),
        direct=mismatches(direct, reference),
        resumed=mismatches(resumed, reference),
        against_direct=mismatches(direct, resumed),
    )
    print("head differences", diff, flush=True)
    sizes = probe_tail(w, reference[:16])
    print("shape check", sizes, flush=True)
    if any(diff.values()):
        raise RuntimeError("reader kernel mismatch")
    if w.score_table(resumed) != oracle["losses"]:
        raise RuntimeError("packed deployment loss mismatch")
    check_search(oracle, obj, result)
    selected = _apply(w.mask, w.menus, result["pair"]["action"])
    if w.recheck(selected) != result["final"]:
        raise RuntimeError("independent two-block check differs")
    short = {}
    for size in (1, 3, 16, 64, 256):
        losses = w.score_table(resumed, full=False, chunk=size)
        short[str(size)] = sum(
            a != b for k, x in losses.items() for a, b in zip(x, oracle["losses"][k], strict=True)
        )
    print("reader tail differences", short, flush=True)
    matched = not any(short.values())
    fast = None
    if matched:
        small = Objective(w, kernel, full=False)
        fast = small.solve()
        check_search(oracle, small, fast)
    ms = bench(w, kernel, actions, full=not matched)
    print(ms["median_ms"], flush=True)
    return dict(
        setup_s=t1 - t0,
        packed_s=t2 - t1,
        plan_and_build_cold_s=t3 - t2,
        kv_diff=kv_diff,
        kv_diff_small=packed_short,
        head_diff=head_diff,
        reader_diff=diff,
        full_exact=True,
        small_mismatches=short,
        shape_check=sizes,
        all_visited_equal=True,
        direct_final_equal=True,
        lazy_full=result,
        lazy_short=fast,
        bench=ms,
        full_for_bench=not matched,
        head_elements=reference.numel(),
        actions=len(actions),
        optimal=result["pair"]["train"] == oracle["exhaustive"]["train"],
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), verify)
