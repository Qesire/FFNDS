"""Ordered coordinate descent followed by best pair moves, with actual lazy calls."""

from __future__ import annotations

from itertools import combinations, product
from math import isfinite, prod


def flat_index(action, sizes):
    index = 0
    for digit, size in zip(action, sizes, strict=True):
        if not 0 <= digit < size:
            raise ValueError("invalid state index")
        index = index * size + digit
    return index


def lazy_search(sizes, evaluate, *, guard_roles=False, pair_deltas=None):
    """Evaluate each fresh batch once. Access training columns only.

    evaluate(list_of_tuples) returns a mapping of equal-length sequences of
    floats with 'train' and, when guarded, 'train_audio' and 'train_video'.
    A role cannot exceed its own identity loss when guard_roles is enabled.
    Optional integer per-option token-pair deltas (relative to identity)
    order feasible actions by cost, then loss. No weighted role trade-off.
    Confirmation and audit values must never affect training selection.
    """
    sizes = tuple(sizes)
    if not sizes or not all(type(s) is int and s > 0 for s in sizes):
        raise ValueError("expected positive menu sizes")
    keys = ("train", "train_audio", "train_video") if guard_roles else ("train",)
    if pair_deltas is not None:
        if (
            not guard_roles
            or len(pair_deltas) != len(sizes)
            or any(
                len(row) != n or row[0] != 0 or any(type(v) is not int or v > 0 for v in row)
                for row, n in zip(pair_deltas, sizes)
            )
        ):
            raise ValueError("cost minimization requires guarded, nonincreasing integer pair deltas")
    seen, batches, path = {}, [], []
    zero = (0,) * len(sizes)

    def fetch(neighbors):
        missing = list(dict.fromkeys(a for a in neighbors if a not in seen))
        if not missing:
            return
        values = evaluate(missing)
        if any(k not in values or len(values[k]) != len(missing) for k in keys):
            raise ValueError("one score per requested action and training column required")
        for i, a in enumerate(missing):
            scores = tuple(float(values[k][i]) for k in keys)
            if not all(map(isfinite, scores)):
                raise FloatingPointError("nonfinite score")
            seen[a] = scores
        batches.append(len(missing))

    def eligible(a):
        return all(x <= y for x, y in zip(seen[a][1:], seen[zero][1:]))

    def order(a):
        cost = sum(row[j] for row, j in zip(pair_deltas, a)) if pair_deltas is not None else 0
        return cost, seen[a][0]

    def record(a):
        return dict(
            action=list(a),
            index=flat_index(a, sizes),
            train=seen[a][0],
            evaluations=len(seen),
            path_indices=path.copy(),
        )

    def move(start, neighborhoods):
        neighbors = []
        for axes in neighborhoods:
            for states in product(*(range(sizes[j]) for j in axes)):
                a = list(start)
                for axis, digit in zip(axes, states):
                    a[axis] = digit
                neighbors.append(tuple(a))
        fetch(neighbors)
        best = start
        for a in neighbors:
            if eligible(a) and order(a) < order(best):
                best = a
        if best != start:
            path.append(flat_index(best, sizes))
        return best

    here = zero
    fetch([zero])
    path.append(0)
    result = {"identity": record(zero)}
    while True:
        prev = here
        for j in range(len(sizes)):
            here = move(here, [(j,)])
        if "coordinate" not in result:
            result["coordinate"] = record(here)
        if here == prev:
            break
    result["coordinate_local"] = record(here)
    while True:
        prev = here
        here = move(here, combinations(range(len(sizes)), 2))
        if here == prev:
            break
    result["pair"] = record(here)
    result.update(
        batches=batches,
        visited=[flat_index(a, sizes) for a in seen],
        feasible_seen=sum(map(eligible, seen)),
        menu_size=prod(sizes),
    )
    return result
