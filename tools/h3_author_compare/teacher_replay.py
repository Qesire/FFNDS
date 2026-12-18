"""Offline H3 teacher/reader panel and real same-step dense suffix."""

import os
from pathlib import Path

import torch

from . import cli
from .calibrator import _BlockInput, _shadow_block
from .deploy_m5 import restore
from .deploy_replay import parser, run, verify_reference
from .deployed import Window, actions_of
from .joint_runtime import _apply, _run, _score
from .kernels import prepare_plan, sparse_attention
from .response_analysis import ROLES, TEACHERS, SCOPES, TERMS, pilots, summarize, suffix_diagnostics
from .response_design import design
from .velocity import run_suffix


def targets_of(w):
    source = w.layout.block_source[w.ids]
    targets = {r: torch.where(source == i)[0].to(w.dev) for r, i in zip(ROLES, (5, 6))}
    rows = torch.cat(list(targets.values()))
    if torch.isin(rows, torch.cat(w.rows)).any():
        raise ValueError("target queries overlap actors")
    if not all(
        torch.isin(w.reader.reshape(3, 2, -1)[:, i], targets[r]).all() for i, r in enumerate(ROLES)
    ):
        raise ValueError("reader layout mismatch")
    return targets, rows


def teacher_masks(w):
    ctrl, all_heads = w.mask.clone(), w.mask.clone()
    for g in w.menus:
        ctrl[g["head"], g["block"]] = True
        all_heads[:, g["block"]] = True
    return ctrl, all_heads


def whole(w, mask, rows):
    """All rows including changed actors are needed for the true suffix."""
    y, (q, k, v) = w.project(_run(*w.qkv, w.layout, mask, w.chunk))
    if rows is not None and (
        not torch.equal(q[:, rows], w.rq[:, rows]) or not torch.equal(y[:, rows], w.y[:, rows])
    ):
        raise RuntimeError("target query or residual changed")
    context = _BlockInput(y, w.ctx.temb, w.ctx.indices, w.ctx.rope)
    return _shadow_block(w.nxt, context, _run(q, k, v, w.layout, w.next_mask, w.chunk))


def dense_pair(w):
    args = w.ctx.temb, w.ctx.indices, w.ctx.rope
    return w.nxt(w.block(w.ctx.hidden, *args), *args)


class Panel:
    """Exact successor targets only, on the original deployment CSR order."""

    def __init__(self, w, groups, rows):
        self.w, self.rows = w, rows
        self.k, self.v = w.k.clone(), w.v.clone()
        self.entries = [(r, [(w.k[:, r], w.v[:, r]), *opts]) for r, opts in groups]
        mask = torch.zeros_like(w.next_mask)
        blocks = w.ids[rows.cpu()].unique()
        mask[:, blocks] = w.next_mask[:, blocks]
        self.plans = []
        for i in range(0, len(mask), w.chunk):
            sl = slice(i, i + w.chunk)
            self.plans.append((sl, prepare_plan(w.ids, mask[sl], device=w.dev)))

    def __call__(self, action):
        for (rows, states), j in zip(self.entries, action, strict=True):
            self.k[:, rows], self.v[:, rows] = states[j]
        heads = torch.empty_like(self.v)
        for sl, plan in self.plans:
            heads[sl] = sparse_attention(self.w.rq[sl], self.k[sl], self.v[sl], plan)
        z = _shadow_block(self.w.nxt, self.w.ctx2, heads)
        return z[0].index_select(0, self.rows)


def make_scopes(w, targets, anchor, pilot_states, previous):
    """Hold out every fourth eligible token BEFORE inspecting any response."""
    offset, info, scopes = 0, {}, {}
    old = w.reader.cpu().reshape(3, 2, -1)
    excluded = torch.cat(
        (
            old.flatten(),
            *(
                torch.as_tensor(previous[k], dtype=torch.long).flatten()
                for k in ("train_reader_ids", "heldout_reader_ids")
            ),
        )
    )
    width = old.shape[2]
    vis = w.next_mask[:, :, w.actors].float().mean(0)
    for role_idx, (role, rows) in enumerate(targets.items()):
        tokens = rows.cpu()
        eligible = torch.where(~torch.isin(tokens, excluded))[0]
        held = torch.arange(len(eligible)) % 4 == 1
        pool, unseen = eligible[~held], eligible[held]
        ids = (pool + offset).to(w.dev)
        responses = torch.empty(
            (len(pilot_states), len(pool), anchor.shape[-1]), dtype=torch.float32, device=w.dev
        )
        for i, state in enumerate(pilot_states):
            responses[i] = state[ids].float() - anchor[ids].float()
        pos, weights, diag = design(responses, vis[w.ids[tokens[pool]]], width)
        del responses
        mids = (2 * torch.arange(width) + 1) * len(pool) // (2 * width)
        selected = pool[pos.cpu()]
        if not len(unseen):
            raise ValueError("empty nonreader target set")
        partitions = dict(
            original=torch.searchsorted(tokens, old[0, role_idx]),
            audit=torch.searchsorted(tokens, old[2, role_idx]),
            uniform=pool[mids],
            design=selected,
            unseen=unseen,
            full=torch.arange(len(rows)),
        )
        diag.update(unseen=len(unseen), total=len(rows))
        info[role] = diag
        scopes[role] = {
            k: ((v + offset).to(w.dev), weights.double() if k == "design" else None)
            for k, v in partitions.items()
        }
        offset += len(rows)
    return scopes, info


def energy(x):
    return x.double().square().sum(-1)


def checks(anchor, changed, teachers):
    """Per-token unnormalised gain differences. Check the sign independently."""
    x = anchor.double()
    d = changed.double() - x
    a, c = teachers["all"].double(), teachers["ctrl"].double()
    observed = (energy(a - x) - energy(a - x - d)) - (energy(c - x) - energy(c - x - d))
    predicted = 2 * ((a - c) * d).sum(-1)
    return torch.stack((observed, predicted))


def gains_check(anchor, changed, teachers, lens):
    # Gain is L(0)-L(a). Each teacher has its own normalizer.
    diff = checks(anchor, changed, teachers)
    diagnostics = []
    delta = changed.double() - anchor.double()
    for j, (base, d) in enumerate(zip(anchor.split(lens), delta.split(lens), strict=True)):
        obs, pred = diff.split(lens, -1)[j].sum(-1)
        normalized = []
        for name in ("all", "ctrl"):
            t = teachers[name].split(lens)[j].double()
            e = t - base.double()
            v = energy(t).sum()
            measured = (energy(e).sum() - energy(e - d).sum()) / v
            expected = (2 * (e * d).sum() - energy(d).sum()) / v
            normalized.append((measured - expected).abs())
        diagnostics.append(torch.stack(((obs - pred).abs(), pred.abs(), *normalized)))
    return torch.stack(diagnostics)


def reduce_panel(states, scopes, teachers, anchor, oracle, old_slots):
    """Accumulate token SSE, not the mean of per-token relative errors."""
    refs = dict(teachers, motion=anchor)
    denom = torch.stack([energy(x) for x in refs.values()])
    lens = [len(scopes[r]["full"][0]) for r in ROLES]
    all_checks, rows, old = [], [], []
    for i, x in states:
        errors = torch.stack([energy(x.double() - t.double()) for t in refs.values()])
        rows.append(errors)
        old.append(_score(x[old_slots], teachers["all"][old_slots]))
        all_checks.append(gains_check(anchor, x, teachers, lens))
        if len(rows) != i + 1:
            raise RuntimeError("unexpected action order")
        if i % 64 == 63:
            print("panel", i + 1, flush=True)
    for k, values in oracle["losses"].items():
        if torch.stack([m[k] for m in old]).tolist() != values:
            raise RuntimeError("historical reader mismatch " + k)
    stats = torch.stack(all_checks).amax(0).cpu().tolist()
    for error, scale, a, c in stats:
        if error > 1e-8 * max(1, scale) or max(a, c) > 1e-14:
            raise RuntimeError("teacher gain identity failed")
    num = torch.stack(rows)
    scores = {name: {s: {} for s in SCOPES} for name in (*refs, *TERMS)}
    for role, partitions in scopes.items():
        for scope, (ids, weights) in partitions.items():
            e, b = num.index_select(2, ids), denom.index_select(1, ids)
            if weights is not None:
                e, b = e * weights, b * weights
            sse = e.sum(-1)
            ratio = sse / b.sum(-1)
            if not torch.isfinite(ratio).all():
                raise ValueError("ill-defined target energy")
            for k, values in zip(refs, ratio.T.tolist(), strict=True):
                scores[k][scope][role] = values
            # Negative alignment (a loss term). Compare its ranking separately
            # from the quadratic motion captured by the response Gram.
            for term in TERMS:
                j = TEACHERS.index(term.split("_")[0])
                aligned = (sse[:, j] - sse[0, j] - sse[:, -1]) / b[j].sum()
                scores[term][scope][role] = aligned.tolist()
    return scores, stats


def replay(inputs, log, previous, protected, oracle):
    if log["step"] != 5 or previous["joint"]["baseline"] != log["baseline"]:
        raise RuntimeError("expected the original record-step window")
    w = Window(*inputs)
    targets, rows = targets_of(w)
    old_slots = torch.searchsorted(rows, w.reader) if (rows[1:] > rows[:-1]).all() else None
    if old_slots is None:
        loc = torch.full_like(w.ids, -1)
        loc[rows.cpu()] = torch.arange(len(rows))
        old_slots = loc[w.reader.cpu()].to(w.dev)
    if not torch.equal(rows[old_slots], w.reader):
        raise RuntimeError("reader positions missing")
    m5 = restore(w.mask, previous, protected, w.sizes)
    ctrl, all_heads = teacher_masks(w)
    groups, _ = w.original_table()
    actions = actions_of(groups)
    verify_reference(w, log, oracle, actions)
    pilot = pilots(actions)
    cases = {
        k: whole(w, mask, rows)
        for k, mask in (("base", w.mask), ("ctrl", ctrl), ("all", all_heads), ("repeat", w.mask))
    }
    # Reversing legacy writes may change target queries. This independent
    # reference is never composed from states of the four-actor menu.
    cases["m5"] = whole(w, m5, None)
    cases["dense"] = dense_pair(w)
    anchor = cases["base"][0, rows]
    teachers = {k: cases[k][0, rows] for k in TEACHERS}
    if not torch.equal(w.teacher, teachers["all"][old_slots]) or not torch.equal(
        w.identity, anchor[old_slots]
    ):
        raise RuntimeError("historical teacher or identity changed")
    panel = Panel(w, groups, rows)
    if not torch.equal(anchor, panel(actions[0])):
        raise RuntimeError("anchor mismatch")
    cache = {i: panel(actions[i]) for i in pilot}
    scopes, design_info = make_scopes(w, targets, anchor, list(cache.values()), previous)
    print("design", design_info, flush=True)
    states = ((i, cache.pop(i) if i in cache else panel(a)) for i, a in enumerate(actions))
    scores, stats = reduce_panel(states, scopes, teachers, anchor, oracle, old_slots)
    summary = summarize(scores, pilot)
    print("selected", summary["selections"], flush=True)
    for i in sorted(set(summary["selections"].values()) - {0}):
        out = whole(w, _apply(w.mask, w.menus, actions[i]), rows)
        if not torch.equal(out[0, rows], panel(actions[i])):
            raise RuntimeError("selected target outputs differ from whole model")
        cases[str(i)] = out
    del panel, groups, teachers, anchor
    print("max allocated GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)
    model = Path(os.environ["H3_MODEL_PATH"]) / "transformer_ref"
    suffix = run_suffix(model, log["layer"], w.ctx, targets, cases)
    if any(suffix["relative_sse"]["base"]["repeat"].values()):
        raise RuntimeError("same-path suffix control differs")
    return dict(
        design=design_info,
        panel=summary,
        suffix=suffix,
        diagnostics=suffix_diagnostics(scores, summary["selections"], suffix),
        teacher_residuals=stats,
        historical_exact=9 * len(actions),
        pilot=pilot,
        m5_changed_tiles=int((m5 != w.mask).sum()),
        scores=scores,
    )


if __name__ == "__main__":
    args = parser().parse_args()
    names = iter(p.parents[3].name + "-" + p.name for p in args.prefix)

    def with_oracle(inputs, log, previous, protected):
        oracle = cli.read_json(args.oracle / (next(names) + ".json"))
        return replay(inputs, log, previous, protected, oracle)

    with torch.inference_mode():
        run(args, with_oracle, receipt=True)
