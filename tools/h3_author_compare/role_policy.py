"""Per-role functional budgets and optional one-tile deletions."""

from __future__ import annotations

import math

import torch

from .functional_runtime import ModalMassTable
from .joint_runtime import _apply, _budget
from .deployed import check_mask


def gate(base, new, *, saving=False):
    """No audit access. Equal-cost proposals need strict training improvement."""
    failures = []
    for split in ("train", "confirm"):
        for role in ("audio", "video"):
            k = split + "_" + role
            if not (math.isfinite(base[k]) and math.isfinite(new[k]) and 0 <= new[k] <= base[k]):
                failures.append(k)
    if not saving and not new["train"] < base["train"]:
        failures.append("no_strict_train_gain")
    return failures


def legal_costs(mask, sizes, protected, menus):
    check_mask(mask, protected)
    rows = set()
    result = []
    for group in menus:
        b, h = group["block"], group["head"]
        if (
            not 0 <= b < len(sizes)
            or not 0 <= h < mask.size(0)
            or b in rows
            or protected[b]
            or int(sizes[b]) != group["rows"]
        ):
            raise ValueError("invalid actor")
        rows.add(b)
        options = group["options"]
        if not options or options[0]["drop"] is not None or options[0]["add"] is not None:
            raise ValueError("state zero must preserve original route")
        deltas = [0]
        for option in options[1:]:
            drop, add = option["drop"], option["add"]
            if (
                not isinstance(drop, int)
                or not 0 <= drop < len(sizes)
                or not mask[h, b, drop]
                or protected[drop]
                or drop == b
            ):
                raise ValueError("illegal removal")
            if add is not None and (
                not 0 <= add < len(sizes) or mask[h, b, add] or protected[add] or sizes[drop] != sizes[add]
            ):
                raise ValueError("illegal replacement")
            deltas.append(0 if add is not None else -int(sizes[b]) * int(sizes[drop]))
        result.append(deltas)
    return result


def proposal(mask, sizes, protected, menus, action, *, allow_drop):
    deltas = legal_costs(mask, sizes, protected, menus)
    chosen = _apply(mask, menus, action)
    check_mask(chosen, protected)
    before, after = _budget(mask, sizes), _budget(chosen, sizes)
    delta = sum(d[j] for d, j in zip(deltas, action, strict=True))
    drops = sum(d[j] < 0 for d, j in zip(deltas, action, strict=True))
    if (
        (drops and not allow_drop)
        or after["pairs"] - before["pairs"] != delta
        or after["tiles"] - before["tiles"] != -drops
    ):
        raise RuntimeError("integer attention budget mismatch")
    return chosen, after, drops


def with_drop(menus, mask, layout, protected, q, k, cfg):
    """Keep cardinality fixed. Replace only the last swap with a legal deletion.

    Select the least-mass admissible tile in the bounded proposal pool.
    Check true missing-source identities and KL under BOTH QK precisions.
    No reader losses are available during this construction.
    """
    result = []
    ids = layout.block_id.to(q.device)
    for group in menus:
        b, h = group["block"], group["head"]
        rows = torch.where(ids == b)[0]
        logits = (q[h, rows].float() @ k[h].float().T) * q.size(-1) ** -0.5
        native = ((q[h, rows] @ k[h].T) * q.size(-1) ** -0.5).float()
        tables = [ModalMassTable(x, ids, layout.block_source) for x in (logits, native)]
        keep = mask[h, b].to(q.device)
        base = [t.score(t.retained(keep)) for t in tables]
        valid = mask[h, b] & ~protected
        valid[b] = False
        mass = tables[0].blocks.mean(0).cpu()
        choices = sorted(torch.where(valid)[0].tolist(), key=lambda j: (float(mass[j]), j))
        options = group["options"].copy()
        for drop in choices[: cfg.candidate_swaps]:
            test = keep.clone()
            test[drop] = False
            trial = [t.score(t.retained(test)) for t in tables]
            if all(
                value <= ref + cfg.modal_kl_slack and not (lost & ~prior).any()
                for (value, _, lost), (ref, _, prior) in zip(trial, base)
            ):
                options[-1] = dict(
                    drop=drop,
                    add=None,
                    mass_delta=-float(mass[drop]),
                    kl=trial[0][0],
                    native_kl=trial[1][0],
                    key_rows=int((layout.block_id == drop).sum()),
                )
                break
        result.append(dict(group, options=options))
    return result
