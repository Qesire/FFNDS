"""Join the second successor with archived H3 outcomes. Export only aggregates."""
import argparse
from itertools import product
import json
from pathlib import Path

from .chain_envelope import reachable, shared_choices
from .chain_summary import ROLES, check, label, mean_loss, span, summary, verify


def scores(rows):
    """Local state only. No terminal labels, fitted scales or per-window weights."""
    first = [mean_loss(x["first"]) for x in rows]
    second = {arm: [mean_loss(x[arm]) for x in rows] for arm in ("cut", "free")}
    return {"first": first, **{
        arm: [a + b for a, b in zip(first, values, strict=True)]
        for arm, values in second.items()
    }}, second


def improves(x, y):
    return all(x[r] < y[r] for r in ROLES)


def gains(outcomes, choices, reference):
    a = [v[i] for v, i in zip(outcomes, choices, strict=True)]
    b = [v[i] for v, i in zip(outcomes, reference, strict=True)]
    data = summary(a, b)
    data["both_worse"] = sum(improves(y, x) for x, y in zip(a, b))
    data["changed"] = sum(i != j for i, j in zip(choices, reference))
    data["average_sse"] = {r: sum(x[r] for x in a) / len(a) for r in ROLES}
    return data


def shared_bound(local, extra, arm, outcomes, first):
    """Retrospective comparison only. No fitted weights go into the policies."""
    possible = shared_choices([(s["first"], d[arm]) for s, d in zip(local, extra, strict=True)])
    options = [gains(outcomes, ids, first) for ids in sorted(possible)]
    safe = [g for g in options if all(g["pooled"][r] >= 0 for r in ROLES)]
    def best(group):
        return max(group, key=lambda g: g["pooled"]["mean"])["pooled"]
    return dict(distinct=len(options), video_worse=sum(g["pooled"]["video"] < 0 for g in options),
                best_pooled=best(options), best_without_pooled_regression=best(safe),
                max_joint_wins=max(g["both"] for g in options),
                max_joint_wins_without_pooled_regression=max(g["both"] for g in safe))


def opportunity(outcomes, first, sets):
    """Optimistic ceiling. Can keep first or use a reachable strict joint improvement."""
    counts, recoverable = [], []
    for v, f, available in zip(outcomes, first, sets, strict=True):
        possible = [j for j in available if improves(v[j], v[f])]
        counts.append(len(possible))
        recoverable.append(max([0.] + [mean_loss(v[f]) - mean_loss(v[j]) for j in possible]))
    loss = sum(mean_loss(v[i]) for v, i in zip(outcomes, first))
    return dict(windows=sum(n > 0 for n in counts), actions=sum(counts),
                fraction=sum(recoverable) / loss, eligible=sum(map(len, sets)))


def flips(outcomes, local, arm):
    """Only count strict order reversals. No independence assumption on action pairs."""
    result = {"corrected": 0, "broken": 0, "both_better": 0, "both_worse": 0, "ties": 0}
    for v, s in zip(outcomes, local, strict=True):
        for i, j in product(range(len(v)), repeat=2):
            if s["first"][i] < s["first"][j] and s[arm][i] > s[arm][j]:
                d = mean_loss(v[j]) - mean_loss(v[i])
                result["corrected" if d < 0 else "broken" if d > 0 else "ties"] += 1
                result["both_better"] += improves(v[j], v[i])
                result["both_worse"] += improves(v[i], v[j])
    return result


def match(archive, probes):
    def key(x):
        return (x["case"], x["seed"], x["layer"])
    expected = set(product(("image_audio", "dancer_audio"), (0, 1), (24, 36)))
    index = {key(x): x for x in probes}
    check(len(archive) == len(probes) == 8 and set(map(key, archive)) == set(index) == expected,
          "incomplete or duplicate panel")
    paired = [index[key(x)] for x in archive]
    for old, obs in zip(archive, paired):
        verify(old)
        check(all(obs[k] == old[k] for k in ("step", "route_sha", "source_sha", "device")),
              "unpaired snapshot")
        check(len(obs["rows"]) == 16 and obs["baseline_ms"] > 0, "missing probe")
        for c, row in zip(old["candidates"], obs["rows"], strict=True):
            check(row["first"] == c["block"], "first successor changed")
            check(row["cost"] == old["costs"]["mass"], "different effective budget")
            check(0 <= row["free_changed"] <= sum(obs["targets"].values()), "invalid query count")
            for arm in ("cut", "free"):
                check(row[arm + "_ms"] > 0, "invalid time")
            for r in ROLES:
                check(all(row[k][r] >= 0 for k in ("first", "cut", "free", "carry")), "negative SSE")
                gap = row["carry"][r] + row["cut"][r] + row["cross"][r] - row["free"][r]
                check(abs(gap) <= 2e-5 * max(row["free"][r], 1e-30), "decomposition failed")
    json.dumps(paired, allow_nan=False)
    return paired


def frontier(values):
    """Undominated points under all coordinates, allowing identical records."""
    return {i for i, x in enumerate(values) if not any(
        x != y and all(a <= b for a, b in zip(y, x, strict=True)) for y in values)}


def role_bounds(paired, outcomes, first):
    """Can a route correcting both terminal modalities ever win locally?"""
    result = {}
    for arm in ("first", "cut", "free"):
        groups = ("first",) if arm == "first" else ("first", arm)
        points = [[[x[k][r] for k in groups for r in ROLES] for x in p["rows"]] for p in paired]
        ids = [frontier(x) for x in points]
        result[arm] = opportunity(outcomes, first, ids)
        result[arm]["strictly_worse_than_first"] = sum(
            improves(v[j], v[f]) and all(a < b for a, b in zip(x[f], x[j]))
            for v, f, x in zip(outcomes, first, points) for j in range(len(v)))
    return result


def build(archive, probes):
    paired = match(archive, probes)
    local, extra = zip(*(scores(p["rows"]) for p in paired))
    choices = {k: [x["choices"][k] for x in archive] for k in ("mass", "write", "joint")}
    for key in ("first", "cut", "free"):
        choices[key] = [min(range(16), key=s[key].__getitem__) for s in local]
    first = choices["first"]
    check(first == [x["choices"]["block"] for x in archive], "different first optimum")
    outcomes = [[x["actual"][label(i)] for i in range(16)] for x in archive]
    all_rows = [r for p in paired for r in p["rows"]]
    target = paired[0]["targets"]
    check(all(p["targets"] == target for p in paired), "target count changed")
    report = dict(
        schema=1, sources=2, windows=8, step=5, actions=len(all_rows), targets=target,
        devices=sorted({p["device"] for p in paired}),
        scope="Retrospective. Frozen route. Ranges are min/median/max. Gains are fractions of pooled normalized squared velocity loss. Distinct windows share sources.",
        vs_mass={k: gains(outcomes, ids, choices["mass"]) for k, ids in choices.items()},
        vs_first={k: gains(outcomes, choices[k], first) for k in ("cut", "free", "write")},
        cut_vs_write=gains(outcomes, choices["cut"], choices["write"]),
        cut_vs_free=gains(outcomes, choices["cut"], choices["free"]),
        free_changed_rows=span(r["free_changed"] for r in all_rows),
        all_opportunity=opportunity(outcomes, first, [range(16)] * len(first)),
        separate_role_ceiling=role_bounds(paired, outcomes, first),
        by_arm={}, decomposition={},
    )
    for role in ROLES:
        report["decomposition"][role] = {
            "relative_identity_gap": max(abs(x["carry"][role] + x["cut"][role] +
                                              x["cross"][role] - x["free"][role]) /
                                         max(x["free"][role], 1e-30) for x in all_rows),
            "cross_negative": sum(x["cross"][role] < 0 for x in all_rows),
            "cross_over_sum": span(x["cross"][role] / max(x["carry"][role] + x["cut"][role], 1e-30)
                                   for x in all_rows),
            "delayed_over_first": span(x["cut"][role] / max(x["first"][role], 1e-30)
                                       for x in all_rows),
        }
    for arm in ("cut", "free"):
        undominated, envelope = [], []
        for s, d in zip(local, extra):
            x, y = s["first"], d[arm]
            undominated.append(frontier(list(zip(x, y))))
            envelope.append(reachable(x, y))
        panel_ms = [p["baseline_ms"] + sum(x[arm + "_ms"] for x in p["rows"]) for p in paired]
        report["by_arm"][arm] = dict(
            order_flips=flips(outcomes, local, arm),
            linear_ceiling=opportunity(outcomes, first, envelope),
            shared=shared_bound(local, extra, arm, outcomes, first),
            increasing_ceiling=opportunity(outcomes, first, undominated),
            extra_action_ms=span(x[arm + "_ms"] for x in all_rows),
            extra_panel_with_baseline_ms=span(panel_ms),
            ratio_to_22_mass_savings=span(
                ms / (22 * x["timing"]["vs_base_ms"]["mass"])
                for ms, x in zip(panel_ms, archive) if x["timing"]["vs_base_ms"]["mass"] > 0),
            old_mass_savings_22_ms=span(22 * x["timing"]["vs_base_ms"]["mass"] for x in archive),
        )
    return report


def read(folders):
    return [json.loads(p.read_bytes()) for folder in folders
            for p in sorted(folder.glob("*-[01]-[23][46].json"))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", nargs="+", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(read(args.archive), read([args.probes])), allow_nan=False, indent=2))
