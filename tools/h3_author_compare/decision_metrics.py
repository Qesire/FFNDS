"""Decision-level comparisons on the same finite menu, using Python floats."""

from itertools import combinations
from math import isfinite
from statistics import median

from .joint_analysis import _spearman


def perturbation(estimated, actual, pairs):
    """Compare pairwise score perturbation to the absolute deployed margin."""
    ratios = []
    inversions = ties = collapsed = broken = 0
    for i, j in pairs:
        delta = actual[i] - actual[j]
        observed = estimated[i] - estimated[j]
        if not delta:
            ties += 1
            broken += int(bool(observed))
            continue
        ratios.append(abs(observed - delta) / abs(delta))
        inversions += int((observed < 0) != (delta < 0) and observed != 0)
        collapsed += int(not observed)
    n = len(ratios)
    return dict(
        non_ties=n,
        ties=ties,
        ties_broken=broken,
        collapsed=collapsed,
        inversions=inversions,
        inversion_fraction=inversions / n if n else None,
        median_noise_to_gap=median(ratios) if n else None,
        noise_gt_gap=sum(x > 1 for x in ratios),
    )


def compare(estimated, actual, actions):
    if (
        not actions
        or len(estimated) != len(actual)
        or len(actual) != len(actions)
        or any(actions[0])
        or not all(isfinite(x) for series in (estimated, actual) for x in series)
    ):
        raise ValueError("need matching finite losses with identity first")
    order = sorted(range(len(actual)), key=estimated.__getitem__)
    choice = order[0]
    best = min(actual)
    winner = actual.index(best)
    regret = actual[choice] - best

    def relative(x):
        return x / actual[0] if actual[0] else None

    return dict(
        identity_ratio=relative(estimated[0]),
        identity=estimated[0],
        max_abs=max(abs(a - b) for a, b in zip(estimated, actual)),
        spearman=_spearman(estimated, actual),
        choice=list(actions[choice]),
        optimal_choice=list(actions[winner]),
        deployed_loss=actual[choice],
        winner_rank=1 + sum(v < estimated[winner] for v in estimated),
        deployed_rank=1 + sum(v < actual[choice] for v in actual),
        regret=regret,
        regret_rel=relative(regret),
        optimal=regret == 0,
        regret_rel_after_recheck={
            str(k): relative(min(actual[i] for i in order[:k]) - best) for k in (1, 2, 4, 8, 16)
        },
        all_pairs=perturbation(estimated, actual, combinations(range(len(actual)), 2)),
        single_from_zero=perturbation(
            estimated, actual, ((0, i) for i, a in enumerate(actions) if sum(bool(x) for x in a) == 1)
        ),
    )
