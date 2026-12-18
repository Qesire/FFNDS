"""Fixed-budget terminal model comparisons on one frozen window and suffix.

The ranking panel contains only prespecified joint tests. The two roles
always share the chosen action. Each loss divides by the corresponding
teacher energy before equal averaging. Positive gains mean lower SSE.
"""

from math import fsum, isfinite, sqrt

import torch

from .joint_analysis import _spearman
from .terminal_fit import _panel, fit_terminal

ROLES = ("audio", "video")
LIMITS = {"tight": (0.02, 0.01), "middle": (0.04, 0.02), "wide": (0.06, 0.03)}


def budget_gate(scores, tests):
    """Two possible costs. Ties at the lower cost prefer lower predicted loss.

    Limits are sensitivity probes on relative velocity L2, not quality
    tolerances inferred from video ratings. The all-zero M5 action is free of
    drift. Negative scalar SSE estimates are clipped to zero for gating.
    """
    result = {}
    for name, bounds in LIMITS.items():

        def allowed(table, i):
            return all(max(0, table[r][i]) <= b * b for r, b in zip(ROLES, bounds, strict=True))

        by = {}
        for key, pred in scores.items():
            if pred is None or key == "local":
                continue
            choices = [i for i in tests if allowed(pred, i)]
            idx = min(choices, key=lambda i: sum(max(0, pred[r][i]) for r in ROLES)) if choices else 0
            by[key] = dict(index=idx, selected=bool(idx), valid=allowed(scores["oracle"], idx))
        result[name] = by
    return result


def _relative(x, y):
    return x / y if y else None


def _pair(table):
    a, v = table["audio"], table["video"]
    return dict(audio=a, video=v, mean=[(x + y) / 2 for x, y in zip(a, v, strict=True)])


def _point(table, i):
    return {r: v[i] for r, v in table.items()}


def _selection(index, candidates, truth, reference):
    losses = [truth["mean"][i] for i in candidates]
    low, high = min(losses), max(losses)
    selected = _point(truth, index)
    regret = selected["mean"] - low
    gain = {r: truth[r][reference] - loss for r, loss in selected.items()}
    return dict(
        index=index,
        rank=1 + sum(x < selected["mean"] for x in losses),
        regret=regret,
        range_regret=_relative(regret, high - low),
        optimal=regret == 0,
        loss=selected,
        gain=gain,
        gain_rel={r: _relative(g, truth[r][reference]) for r, g in gain.items()},
        both=all(gain[r] > 0 for r in ROLES),
    )


def _compare(pred, truth, tests, reference, repair, vector):
    # A mass route is a single prescribed decision without a ranking.
    index = min(tests, key=pred["mean"].__getitem__) if pred is not None else reference
    result = _selection(index, tests, truth, reference)

    def rho(role):
        if pred is None:
            return None
        return _spearman([pred[role][i] for i in tests], [truth[role][i] for i in tests])

    result.update(
        rho=rho("mean"),
        rho_role={r: rho(r) for r in ROLES},
        vector_rel_l2=vector,
        guarded=None,
        role_guarded=None,
    )
    if repair:
        # Both controls compare against the same unconstrained oracle on
        # identity + tests. Only predicted values can admit or choose actions.
        panel = [0, *tests]
        eligible = [i for i in tests if all(pred[r][i] < pred[r][0] for r in ROLES)]
        for key, choices in (("guarded", panel), ("role_guarded", [0, *eligible])):
            chosen = min(choices, key=pred["mean"].__getitem__)
            result[key] = _selection(chosen, panel, truth, reference)
    return result


def _vector_error(pred, true, tests):
    """Relative norm over all held-out vector components, including silent rows."""
    sq = true["norm2"][tests]
    error = torch.where(sq > 0, sq * pred["rel_l2"][tests].square(), pred["norm2"][tests])
    return float((error.sum() / sq.sum()).sqrt()) if sq.sum() else None


def _directions(pred, truth, singles):
    table = {}
    for role in truth:
        actual = [truth[role][0] - truth[role][i] for i in singles]
        predicted = [pred[role][0] - pred[role][i] for i in singles]
        pairs = list(zip(actual, predicted, strict=True))
        table[role] = dict(
            rho=_spearman(predicted, actual),
            sign_agree=sum(x * y > 0 for x, y in pairs),
            sign_opposed=sum(x * y < 0 for x, y in pairs),
            sign_ties=sum(x == 0 or y == 0 for x, y in pairs),
            rel_l2=_relative(
                sqrt(fsum((x - y) ** 2 for x, y in pairs)), sqrt(fsum(x * x for x in actual))
            ),
        )
    return table


@torch.no_grad()
def analyze(actions, fit_ids, test_ids, reader, velocity, teacher, local, *, mode, adjoint=None):
    """Compare predictions on 16 held-out joint actions, separately per suffix.

    Inputs are absolute reader and velocity states, role-specific reference
    velocities, and normalized local squared losses. The optional adjoint
    passes unnormalized *increases* in squared loss for singles in row order.
    Repair uses identity as reference. Preservation compares with 1111,
    which must be tested at the same budget. Test ties keep declared order.
    """
    if mode not in ("repair", "preserve"):
        raise ValueError("unknown terminal objective")
    n, dev = len(actions), reader.device
    single, incidence, _, _ = _panel(actions, fit_ids, test_ids, dev)
    tests = torch.as_tensor(test_ids).tolist()
    if n != 37 or len(single) != 12 or len(fit_ids) != 8 or len(tests) != 16:
        raise ValueError("need twelve isolated actions, eight joint fits and sixteen tests")
    repair = mode == "repair"
    reference = 0
    if not repair:
        codes = torch.as_tensor(actions, device="cpu")
        matches = [i for i in tests if codes[i].tolist() == [1, 1, 1, 1]]
        if not matches or (codes[tests] == 0).any():
            raise ValueError("need mass route 1111 and four active groups on every preservation test")
        reference = matches[0]
    if any(set(x) != set(ROLES) for x in (velocity, teacher, local)):
        raise ValueError("need both audio and video")
    methods = ("add", "action", "reader")
    vectors = {k: {} for k in methods}
    costs = {k: {} for k in ("oracle", "local", *methods)}
    if adjoint is not None:
        costs["adjoint"] = {}
    net = []
    for r in ROLES:
        v, t = velocity[r], teacher[r]
        if (
            len(v) != n
            or v.shape[1:] != t.shape
            or not v.is_floating_point()
            or not t.is_floating_point()
        ):
            raise ValueError("need one complete terminal response per action")
        ref = t.to(dev, torch.float64)
        energy = ref.square().sum()
        if not energy.isfinite() or energy <= 0:
            raise ValueError("invalid teacher energy")
        base = v[0].to(dev, torch.float64)
        if not repair and not torch.equal(base, ref):
            raise ValueError("preservation requires the actual M5 zero-action teacher")
        delta = v.to(device=dev, dtype=torch.float64, copy=True).sub_(base)
        fit = fit_terminal(actions, fit_ids, tests, reader, delta, base - ref, return_delta=False)
        del delta
        actual = fit["actual"]
        costs["oracle"][r] = (actual["sse"] / energy).tolist()
        costs["local"][r] = torch.as_tensor(local[r], dtype=torch.float64).tolist()
        net.append(actual["gain"] / energy)
        for key in methods:
            costs[key][r] = (fit[key]["sse"] / energy).tolist()
            vectors[key][r] = _vector_error(fit[key], actual, tests)
        if adjoint is not None:
            values = torch.as_tensor(adjoint["linear_change"][r], device=dev, dtype=torch.float64)
            if values.shape == (n,):
                values = values[single]
            if values.shape != (len(single),) or not torch.isfinite(values).all():
                raise ValueError("one signed loss increment per isolated action required")
            costs["adjoint"][r] = (incidence @ values / energy).tolist()

    # Direct scalar supervision. Same fit labels and both kernels, with the
    # response vector replaced by two normalized signed net gains. Negate
    # those scores for minimization. No role weights are tuned on test data.
    gains = torch.stack(net, dim=-1)
    scalar = fit_terminal(actions, fit_ids, tests, reader, gains, gains[0])
    for key in methods:
        costs["net_" + key] = {r: (-scalar[key]["delta"][:, j]).tolist() for j, r in enumerate(ROLES)}
    for pred in costs.values():
        for values in pred.values():
            if len(values) != n or not all(map(isfinite, values)):
                raise ValueError("need finite panel scores")
    scores = {k: _pair(v) for k, v in costs.items()}
    truth = scores["oracle"]
    if not repair:
        scores["mass"] = None
    return dict(
        mode=mode,
        n_single=len(single),
        n_fit=len(fit_ids),
        n_test=len(tests),
        budgets=None if repair else budget_gate(scores, tests),
        reference_index=reference,
        reference_loss=_point(truth, reference),
        true_both_count=sum(all(truth[r][i] < truth[r][reference] for r in ROLES) for i in tests),
        methods={
            k: _compare(p, truth, tests, reference, repair, vectors.get(k)) for k, p in scores.items()
        },
        adjoint_singles=_directions(scores["adjoint"], truth, single.tolist())
        if adjoint is not None
        else None,
    )
