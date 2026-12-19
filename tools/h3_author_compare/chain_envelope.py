"""Optimistic reachability under a convex combination of two local scores."""
from fractions import Fraction
from itertools import combinations
from numbers import Number


def reachable(first, second) -> set[int]:
    """Return all possible minimizers, including ties and both pure scores."""
    if not len(first) or len(first) != len(second):
        raise ValueError("expected two nonempty score lists of equal length")

    def exact(x):
        if not isinstance(x, Number):
            raise ValueError("expected a finite real score")
        try:
            return Fraction(x)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("expected a finite real score") from exc

    points = list(zip(map(exact, first), map(exact, second)))
    winners = set()
    for i, (a, b) in enumerate(points):
        lo, hi = Fraction(0), Fraction(1)
        for c, d in points:
            # (1-t)*a + t*b <= (1-t)*c + t*d restricts the interval of t.
            slope = (b - a) - (d - c)
            if slope > 0:
                hi = min(hi, (c - a) / slope)
            elif slope < 0:
                lo = max(lo, (c - a) / slope)
            elif a > c:
                break
            if lo > hi:
                break
        else:
            winners.add(i)
    return winners


def shared_choices(panels):
    """Enumerate whole-panel decisions at a single common weight, including ties.

    Every change is at an intersection of two potentially winning lines.
    Evaluate the vertices themselves and one point in each open interval.
    """
    if not panels:
        raise ValueError("empty panel")
    cuts = {Fraction(0), Fraction(1)}
    lines = []
    for first, second in panels:
        eligible = sorted(reachable(first, second))
        group = [(Fraction(first[i]), Fraction(second[i]) - Fraction(first[i]), i)
                 for i in eligible]
        lines.append(group)
        for (a, b, _), (c, d, _) in combinations(group, 2):
            if b != d:
                t = (c - a) / (b - d)
                if 0 < t < 1:
                    cuts.add(t)
    ordered = sorted(cuts)
    cuts.update((a + b) / 2 for a, b in zip(ordered, ordered[1:]))
    return {tuple(min((a + b * t, i) for a, b, i in group)[1] for group in lines)
            for t in cuts}
