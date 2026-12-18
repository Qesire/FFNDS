"""Small-menu reference solver for protected H3 readers.

Each choice replaces *all* next K/V heads of one disjoint actor row group.
The caller constructs legal equal-cost candidates at the original positions,
keeps Q and the deployed next mask fixed and verifies finalists by native replay.
The exact minimum here is over the supplied finite menu and the Z/U objective.
In particular, native BF16 probability rounding is outside this oracle.
"""
from __future__ import annotations

from itertools import combinations, product
import math
import time

import torch

from .math_ops import ScaledZU, merge_zu, scaled_zu, zu_output


def _search(actions, sizes, losses):
    """Replay several searches on *one* training loss table.

    Evaluations count distinct configurations inspected with memoization.
    No held-out columns are accessible to the search.
    """
    index = {a: i for i, a in enumerate(actions)}
    seen = set()
    path = []

    def score(a):
        seen.add(a)
        return losses[index[a]]

    def record(a):
        return {"action": list(a), "index": index[a], "train": score(a),
                "evaluations": len(seen), "path_indices": path.copy()}

    here = actions[0]
    path.append(0)
    result = {"identity": record(here)}

    def best_move(start, neighborhoods):
        # All moves in one neighborhood are scored relative to the same
        # current package. Strict improvement preserves the incumbent on ties.
        best = start
        for axes in neighborhoods:
            for states in product(*(range(sizes[j]) for j in axes)):
                step = list(start)
                for j, state in zip(axes, states):
                    step[j] = state
                candidate = tuple(step)
                if score(candidate) < score(best):
                    best = candidate
        if best != start:
            path.append(index[best])
        return best

    # The original ordered sweep and a stronger coordinate-descent control.
    while True:
        previous = here
        for j in range(len(sizes)):
            here = best_move(here, [(j,)])
        if "coordinate" not in result:
            result["coordinate"] = record(here)
        if previous == here:
            break
    result["coordinate_local"] = record(here)

    # A pair can retain either of its two incumbent states. Subsequent
    # sweeps therefore detect any new beneficial singleton moves as well.
    while True:
        previous = here
        here = best_move(here, combinations(range(len(sizes)), 2))
        if previous == here:
            break
    result["pair"] = record(here)
    path.clear()
    optimum = min(actions, key=score)
    path.append(index[optimum])
    result["exhaustive"] = record(optimum)
    for row in result.values():
        row["gap"] = row["train"] - result["exhaustive"]["train"]
    return result


def _partitions(q, k, v, keep, groups):
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or k.shape[:2] != v.shape[:2]:
        raise ValueError("expected q [H,P,d], k [H,N,d], v [H,N,dv]")
    if q.shape[0] != k.shape[0] or not all(q.shape) or not all(k.shape):
        raise ValueError("expected nonempty dimensions with the same head count")
    if not torch.is_tensor(keep) or keep.dtype != torch.bool:
        raise TypeError("an explicit boolean next-reader token mask is required")
    keep = torch.broadcast_to(keep.to(q.device), (*q.shape[:2], k.shape[1]))
    if not bool(keep.any(-1).all()):
        raise ValueError("each next reader must retain at least one key per head")
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    stable = torch.ones(k.shape[1], dtype=torch.bool, device=q.device)
    tables = []
    for rows, states in groups:
        rows = torch.as_tensor(rows, device=q.device)
        if rows.ndim != 1 or not rows.numel() or rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("actor rows must be a nonempty vector of integer token indices")
        if (rows.unique().numel() != rows.numel() or
                bool(((rows < 0) | (rows >= k.shape[1])).any()) or
                not bool(stable[rows].all())):
            raise ValueError("actor rows must be distinct, disjoint and in range")
        stable[rows] = False
        kb, vb = k[:, rows], v[:, rows]
        keys, values = [kb], [vb]
        for kc, vc in states:
            if (kc.shape != kb.shape or vc.shape != vb.shape or
                    kc.dtype != kb.dtype or vc.dtype != vb.dtype or
                    kc.device != kb.device or vc.device != vb.device):
                raise ValueError("candidate must replace the entire K/V group in native layout")
            keys.append(kc)
            values.append(vc)
        tables.append(scaled_zu(q, torch.stack(keys), torch.stack(values),
                                keep[..., rows], accum_dtype=dtype))
    fixed = scaled_zu(q, k[:, stable], v[:, stable], keep[..., stable], accum_dtype=dtype)
    return fixed, tables


def _gather(table, states):
    return ScaledZU(table.log_scale.index_select(0, states),
                    table.mass.index_select(0, states),
                    table.value_sum.index_select(0, states))


@torch.no_grad()
def solve_joint(q, k, v, keep, groups, score_batch, *, chunk=16):
    """Enumerate a Cartesian product of finite actor menus in bounded batches.

    q [H,P,d], k/v [H,N,d], keep bool broadcastable to [H,P,N].
    Each group is (rows, [(k1,v1), ...]) with K/V tensors [H,len(rows),d].
    State zero is taken from the original k/v, so pass only alternatives.
    score_batch receives native-dtype heads [B,H,P,d] and runs the complete
    reader tail. Return a dict of [B] loss tensors including 'train'. Additional
    columns such as held-out or per-modality errors are only logged.

    The returned JSON-compatible columns follow lexicographic product order.
    Table and evaluation times include GPU synchronization. Search time is a
    CPU replay over the same table, not a latency estimate for a sparse policy.
    """
    if not isinstance(chunk, int) or chunk < 1:
        raise ValueError("chunk must be a positive integer")

    def stamp():
        if q.is_cuda:
            torch.cuda.synchronize(q.device)
        return time.perf_counter()

    start = stamp()
    fixed, tables = _partitions(q, k, v, keep, groups)
    sizes = [t.mass.shape[0] for t in tables]
    table_done = stamp()
    actions = list(product(*(range(n) for n in sizes)))
    indices = torch.tensor(actions, dtype=torch.long, device=q.device)
    columns = {}
    for i in range(0, len(actions), chunk):
        batch = indices[i:i + chunk]
        parts = [_gather(t, batch[:, j]) for j, t in enumerate(tables)]
        merged = merge_zu([fixed, *parts])
        heads = zu_output(merged).to(q.dtype).reshape(len(batch), *q.shape[:2], v.shape[-1])
        metrics = score_batch(heads)
        if "train" not in metrics or (columns and columns.keys() != metrics.keys()):
            raise ValueError("score_batch must return consistent columns including 'train'")
        for name, values in metrics.items():
            if not torch.is_tensor(values) or values.shape != (len(batch),):
                raise ValueError(f"expected a vector of {len(batch)} {name} losses")
            columns.setdefault(name, []).append(values.detach().clone())
    losses = {name: torch.cat(parts).tolist() for name, parts in columns.items()}
    if not all(math.isfinite(x) for col in losses.values() for x in col):
        raise FloatingPointError("nonfinite reader loss")
    evaluated = stamp()
    result = _search(actions, sizes, losses["train"])
    result.update(actions=[list(a) for a in actions], losses=losses, state_counts=sizes,
                  table_terms=1 + sum(sizes), chunk=chunk,
                  table_seconds=table_done - start, evaluation_seconds=evaluated - table_done,
                  search_seconds=time.perf_counter() - evaluated)
    return result
