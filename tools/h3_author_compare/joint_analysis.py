"""One row per real H3 window. Standard library only.

Gains are reductions of losses, positive for an improvement. A gap is the
excess over the minimum on the same training table. Relative values are
fractions, with None for an undefined ratio. Traps and witnesses use strict
training comparisons at stored precision. They are diagnostics of this table,
not declarations of statistical significance or native deployment quality.
"""
from itertools import combinations
from math import fsum, sqrt


def _ratio(x, y):
    return x / y if y else None


def _code(action):
    return "".join(map(str, action))


def _ranks(values):
    """One-based average ranks, preserving ties in both BF16-derived tables."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [None] * len(order)
    lo = 0
    while lo < len(order):
        hi = lo + 1
        while hi < len(order) and values[order[hi]] == values[order[lo]]:
            hi += 1
        for i in order[lo:hi]:
            ranks[i] = (lo + hi + 1) / 2
        lo = hi
    return ranks


def _spearman(x, y):
    center = (len(x) + 1) / 2
    a, b = ([r - center for r in _ranks(seq)] for seq in (x, y))
    return _ratio(fsum(u * v for u, v in zip(a, b, strict=True)),
                  sqrt(fsum(u * u for u in a) * fsum(v * v for v in b)))


def _projection(row, window, train, actions):
    groups = window["projection"]
    for field in ("native_s", "basis_attempt_s", "shared_s"):
        row[field] = fsum(g[field] for g in groups)
    for method in ("basis", "shared"):
        row[method + "_used"] = sum(g[method]["used"] for g in groups)
        errors = [g[method + "_error"] for g in groups if g[method + "_error"] is not None]
        for field in ("max_abs", "relative_l2"):
            row[method + "_" + field] = max((e[field] for e in errors), default=None)
    row["basis_with_fallback_s"] = row["basis_attempt_s"] + fsum(
        g["native_s"] for g in groups if not g["basis"]["used"])
    row["basis_rank_max"] = max((g["basis"].get("rank", 0) for g in groups), default=None)
    row["p2_agreement"] = row["p2_spearman"] = row["p2_regret"] = None
    if row["shared_used"] == len(groups) and groups:
        # Each group's direct projection work is proportional to rows * states.
        weights = [m["rows"] * len(m["options"]) for m in window["menus"]]
        row["shared_mac_ratio"] = fsum(
            w * g["shared"]["projection_mac_ratio"]
            for w, g in zip(weights, groups, strict=True)) / sum(weights)
        row["shared_cache_bytes"] = max(g["shared"]["cache_bytes"] for g in groups)
        for field in ("cache_hits", "cache_misses"):
            row["shared_" + field] = sum(g["shared"][field] for g in groups)
        row["tail_speedup"] = _ratio(row["native_s"], row["shared_s"])
    if "p2_panel" in window:
        alt = window["p2_panel"]
        y = alt["train"]
        errors = [abs(a - b) for a, b in zip(train, y, strict=True)]
        idx = actions.index(tuple(alt["action"]))
        if y[idx] != min(y):
            raise ValueError("P2 action and training table disagree")
        row.update(p2_action=_code(actions[idx]), p2_agreement=alt["agreement"],
                   p2_regret=train[idx] - min(train), p2_spearman=_spearman(train, y),
                   p2_train_max_abs=max(errors), p2_train_mae=fsum(errors)/len(errors),
                   p2_native_rank=_ranks(train)[idx])


def _landscape(row, panel, actions, train):
    """Test Hamming balls directly, independently of the search trajectories."""
    lookup = dict(zip(actions, train, strict=True))
    zero = (0,) * len(actions[0])
    baseline = lookup[zero]
    optimum = min(train)
    for method, radius in (("identity", 1), ("coordinate", 1),
                           ("coordinate_local", 1), ("pair", 2)):
        start = tuple(panel[method]["action"])
        near = [value for a, value in lookup.items() if a != start and
                sum(i != j for i, j in zip(a, start)) <= radius]
        # A trap means strict descent stops. Equal neighbors may allow a
        # plateau walk. The strict subset requires every neighbor to be worse.
        margin = min(near) - lookup[start] if near else None
        row[method + "_move_margin"] = margin
        row[method + "_trap"] = bool(near and margin >= 0 and lookup[start] > optimum)
        row[method + "_strict_trap"] = bool(near and margin > 0 and lookup[start] > optimum)

    # A witness improves on identity although NONE of its constituent swaps
    # improves alone. Unrelated singletons elsewhere in the menu may still help.
    witnesses, minimal = [], []
    for action, value in lookup.items():
        active = [j for j, state in enumerate(action) if state]
        if len(active) < 2 or value >= baseline:
            continue

        def subset_loss(axes):
            return lookup[tuple(s if j in axes else 0 for j, s in enumerate(action))]

        if all(subset_loss((j,)) >= baseline for j in active):
            witnesses.append(action)
            if all(subset_loss(subset) >= baseline for n in range(2, len(active))
                   for subset in combinations(active, n)):
                minimal.append(action)
    best = min(witnesses, key=lookup.get, default=None)
    row.update(witness_count=len(witnesses), minimal_witness_count=len(minimal),
               witness_action=_code(best) if best else None,
               witness_gain=baseline - lookup[best] if best else None,
               exhaustive_is_witness=tuple(panel["exhaustive"]["action"]) in witnesses)


def summarize(window):
    """Flatten a joint_runtime JSON record, including skipped-window metadata."""
    row = {k: window.get(k) for k in (
        "step", "layer", "status", "commit", "deferred", "backend", "background",
        "teacher", "snapshot", "protected_query_equal", "reader_support_fraction",
        "setup_seconds", "construction_seconds", "replay_seconds", "seconds")}
    row.update(groups=len(window["menus"]), **window["budget"])
    if window["status"] != "completed":
        return row
    panel, base = window["panel"], window["baseline"]
    actions = list(map(tuple, panel["actions"]))
    losses = panel["losses"]
    train = losses["train"]
    identity = panel["identity"]["index"]
    if (any(actions[identity]) or len(set(actions)) != len(actions)
            or train[panel["exhaustive"]["index"]] != min(train)):
        raise ValueError("invalid identity, repeated action or inconsistent minimum")
    row.update({k: panel[k] for k in (
        "table_terms", "table_seconds", "evaluation_seconds", "search_seconds")})
    row.update(combinations=len(actions), min_visibility=min(window["visible_head_reader_pairs"]),
               reader_count=len(window["reader_ids"]), replay_count=len(window["replay"]),
               identity_bias=train[identity] - base["train"],
               identity_bias_rel=_ratio(train[identity] - base["train"], base["train"]))
    for method in ("identity", "mass_delta", "current_error", "coordinate",
                   "coordinate_local", "pair", "exhaustive"):
        result = panel[method]
        i = result["index"]
        gap = train[i] - min(train)
        row[method + "_action"] = _code(actions[i])
        row[method + "_train"] = train[i]
        row[method + "_gain"] = train[identity] - train[i]
        row[method + "_gap"] = gap
        row[method + "_gap_rel"] = _ratio(gap, train[identity])
        if "evaluations" in result:
            row[method + "_evaluations"] = result["evaluations"]
        for split in ("confirm", "audit"):
            row[method + "_" + split + "_gain"] = losses[split][identity] - losses[split][i]
    _landscape(row, panel, actions, train)
    _projection(row, window, train, actions)

    # Replay is deduplicated by action, so equal solutions share one measurement.
    # The deployed identity and the partition identity have different rounding.
    replays = {m: window["replay"][row[m + "_action"]]
               for m in ("coordinate", "pair", "exhaustive")}
    chosen = replays["exhaustive"]
    for key, ref in base.items():
        row["deploy_identity_" + key] = ref
        for method, scores in replays.items():
            row[f"deploy_{method}_{key}_gain"] = ref - scores[key]
        row["deploy_vs_coordinate_" + key + "_gain"] = replays["coordinate"][key] - chosen[key]
        row["deploy_vs_pair_" + key + "_gain"] = replays["pair"][key] - chosen[key]
        row["committed_" + key + "_gain"] = (ref - chosen[key]) if window["commit"] else 0.
    for method, scores in replays.items():
        row["deploy_" + method + "_train_gain_rel"] = _ratio(
            base["train"] - scores["train"], base["train"])
        row[method + "_gain_bias"] = row[method + "_gain"] - row["deploy_" + method + "_train_gain"]
    return row
