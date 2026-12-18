"""Paired frozen-window lazy vs complete search in the background-first contract."""

from itertools import product
from math import isfinite
from statistics import median

import torch

from .background import Captured, calibrate
from .background_replay import offline
from .deploy_replay import parser, run
from .deployed import actions_of, shape_rows
from .joint_runtime import _apply
from .lazy_search import lazy_search


def exhaustive(sizes, evaluate):
    """Identity is captured. One request for all other actions, training scores only."""
    actions = list(product(*(range(n) for n in sizes)))
    if len(actions) < 2:
        raise ValueError("expected a nontrivial menu")
    scores = []
    for batch in (actions[:1], actions[1:]):
        values = evaluate(batch)["train"]
        if len(values) != len(batch) or not all(map(isfinite, values)):
            raise ValueError("expected a finite training score for each action")
        scores.extend(values)
    i = min(range(len(scores)), key=scores.__getitem__)
    # Keep calibrate's common winner field internally. Expose it as winner
    # in the receipt so the complete search is not labeled as a pair move.
    return dict(
        pair=dict(action=list(actions[i]), index=i, train=scores[i], evaluations=len(scores)),
        visited=list(range(len(actions))),
        menu_size=len(actions),
    )


def check_scores(result, obj, actions, losses, *, full):
    visited = result["visited"]
    if (
        len(visited) != len(obj.scores)
        or len(visited) != 1 + sum(obj.batches)
        or len(visited) != result["pair"]["evaluations"]
        or len(losses) != 9
        or visited[0] != 0
        or (full and visited != list(range(len(actions))))
    ):
        raise RuntimeError("inconsistent evaluation counts")
    for i, (action, values) in zip(visited, obj.scores.items(), strict=True):
        if actions[i] != action or values != {k: v[i] for k, v in losses.items()}:
            raise RuntimeError("visited action differs from native nine-column reference")
    best = min(losses["train"])
    winner = result.pop("pair")
    regret = winner["train"] - best
    if full and (regret or winner["index"] != losses["train"].index(best)):
        raise RuntimeError("exhaustive winner differs from native minimum")
    result.update(
        winner=winner,
        optimal=regret == 0,
        regret=regret,
        regret_rel=regret / losses["train"][0] if losses["train"][0] else None,
        native_equal_values=9 * len(visited),
        cached_identity=1,
        evaluated_nonzero=sum(obj.batches),
        tail_buckets=[shape_rows("bucket", b * obj.rows, len(obj.w.ids)) for b in obj.batches],
    )


def profile(inputs, log, oracle, protected):
    w = Captured(*inputs, background_first=True)
    policies = dict(lazy=lazy_search, exhaustive=exhaustive)
    samples = {k: [] for k in policies}
    results, last = {}, {}
    for i in range(8):
        w.forward()
        for key in list(policies)[:: (-1 if i % 2 else 1)]:
            times, result, obj, packed = calibrate(w, policy=policies[key])
            if key in results and results[key] != result:
                raise RuntimeError("unstable decision across repetitions")
            results[key] = result
            if i >= 2:
                samples[key].append(times)
            if i == 7:
                last[key] = obj, packed, w.teacher
            del obj, packed
    # Independent post-search verification in the new contract. The original
    # oracle only authenticates the action order, never supplies target losses.
    native, _ = w.original_table()
    actions = actions_of(native)
    if (
        [list(a) for a in actions] != oracle["actions"]
        or oracle["actions"] != log["panel"]["actions"]
        or log["budget"] != w.budget
    ):
        raise RuntimeError("frozen action panel or budget changed")
    if not torch.equal(last["lazy"][2], last["exhaustive"][2]):
        raise RuntimeError("teachers differ")
    obj, packed, teacher = last["exhaustive"]
    _, losses, _ = offline(w, native, actions, results["exhaustive"], obj, packed, old_teacher=teacher)
    lazy = results["lazy"]
    if w.recheck(_apply(w.mask, w.menus, lazy["pair"]["action"])) != lazy["final"]:
        raise RuntimeError("lazy full winner replay differs")
    for key in policies:
        check_scores(results[key], last[key][0], actions, losses, full=key == "exhaustive")
    medians = {
        k: {name: median(s[name] for s in series) for name in series[0]} for k, series in samples.items()
    }
    print("background lazy vs exhaustive", medians, flush=True)
    return dict(
        scope="Frozen background-first successor. Same captured forward per pair. "
        "All readers scored, training only selects. No route adoption or generation.",
        timing="Synchronized ms, two warmups, six alternating pairs. Incremental includes fresh "
        "actor/teacher states, reader plan, prefix, scoring, selection and budget check. "
        "Excludes captured forward, full plans, menu construction, offline rechecks and refresh.",
        actions=len(actions),
        readers=len(w.reader),
        samples=samples,
        median_ms=medians,
        native_min=min(losses["train"]),
        native_all_columns_equal=True,
        both_winners_rechecked=True,
        identity_scores=w.baseline,
        **results,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), profile)
