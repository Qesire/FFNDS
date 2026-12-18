"""Statistics for the frozen, equal-cost H3 panel. No online decision path."""

from math import isfinite
from .joint_analysis import _spearman

ROLES = ("audio", "video")
TEACHERS = ("all", "ctrl", "dense", "m5")
READERS = ("original", "uniform", "design")
SCOPES = (*READERS, "audit", "unseen", "full")
TERMS = ("all_alignment", "ctrl_alignment", "dense_alignment")


def pilots(actions):
    """Fixed before reading any loss. Include all swaps and two interactions."""
    ids = [
        i
        for i, a in enumerate(actions)
        if sum(bool(x) for x in a) == 1 or tuple(a) in ((1, 2, 3, 1), (3, 1, 2, 3))
    ]
    if len(actions) != 256 or any(actions[0]) or len(ids) != 14:
        raise ValueError("expected the frozen four-by-four menu")
    return ids


def mean_loss(table):
    return [(a + v) / 2 for a, v in zip(table["audio"], table["video"], strict=True)]


def winner(series):
    if not all(isfinite(x) for x in series):
        raise ValueError("nonfinite loss")
    return min(range(len(series)), key=series.__getitem__)


def compare_panel(proxy, target, hold):
    chosen = winner(proxy)
    low, high = min(target), max(target)
    regret = target[chosen] - low
    return dict(
        rank=1 + sum(x < target[chosen] for x in target),
        regret=regret,
        range_regret=regret / (high - low) if high > low else None,
        gain=target[0] - target[chosen],
        optimal=target[chosen] == low,
        rho=_spearman(proxy, target),
        rho_joint=_spearman([proxy[i] for i in hold], [target[i] for i in hold]),
    )


def summarize(scores, pilot):
    """All comparisons use the same exhaustive panel and stable index ties."""
    hold = [i for i in range(1, 256) if i not in pilot]
    if len(hold) != 241:
        raise ValueError("invalid action split")
    out, winners = {}, {"base": 0}
    for name in (*TEACHERS, "motion", *TERMS):
        panel = scores[name]
        t = {s: mean_loss(panel[s]) for s in SCOPES}
        if name in ("all", "ctrl", "dense"):
            for s in (*READERS, "full"):
                winners[name + "_" + s] = winner(t[s])
        comparisons = {}
        for s in READERS:
            comparisons[s] = {
                ref: compare_panel(t[s], t[ref], hold) for ref in ("audit", "unseen", "full")
            }
            for r in ROLES:
                comparisons[s]["unseen_" + r] = compare_panel(t[s], panel["unseen"][r], hold)
        out[name] = comparisons
    teachers = {}
    for scope in (*READERS, "full"):
        by = {key: mean_loss(scores[key][scope]) for key in TEACHERS}
        a, c = by["all"], by["ctrl"]
        teachers[scope] = dict(
            all_vs_ctrl=compare_panel(a, c, hold),
            ctrl_vs_all=compare_panel(c, a, hold),
            same_winner=winner(a) == winner(c),
            opposite_gain=sum((u - a[0]) * (v - c[0]) < 0 for u, v in zip(a, c, strict=True)),
            vs_dense={k: compare_panel(by[k], by["dense"], hold) for k in ("all", "ctrl", "m5")},
        )
    return dict(readers=out, teachers=teachers, selections=winners, held_actions=len(hold))


def suffix_diagnostics(scores, selections, result):
    """Report held paths honestly. The chosen subset is NOT a random panel."""
    errors = result["relative_sse"]
    selected = {}
    for label, idx in selections.items():
        key = "base" if idx == 0 else str(idx)
        selected[label] = {}
        for role in ROLES:
            v0 = errors["dense"]["base"][role]
            item = {
                f"{t}_gain": scores[t]["full"][role][0] - scores[t]["full"][role][idx] for t in TEACHERS
            }
            item.update(
                velocity_gain=v0 - errors["dense"][key][role],
                velocity_gain_rel=(v0 - errors["dense"][key][role]) / v0 if v0 else None,
                velocity_vs_m5=errors["m5"][key][role],
            )
            selected[label][role] = item
    ids = sorted(set(selections.values()))
    ranking = {}
    for role in ROLES:
        y = [errors["dense"]["base" if i == 0 else str(i)][role] for i in ids]
        ranking[role] = {}
        for name in TEACHERS:
            x = [scores[name]["full"][role][i] for i in ids]
            ranking[role][name] = dict(
                rho=_spearman(x, y),
                agreement=sum((a - x[0]) * (b - y[0]) > 0 for a, b in zip(x, y, strict=True)),
                opposed=sum((a - x[0]) * (b - y[0]) < 0 for a, b in zip(x, y, strict=True)),
            )
    return dict(selected=selected, ranking=ranking, unique_including_base=len(ids))
