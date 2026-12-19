"""Protected-query finite actions, paired causal cuts, and a real H3 suffix.

Labels never enter the selector. Runs on private captures only. The control
support comes from the capture; chain_read itself has no M5 dependency.
"""
import os
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from . import chain_menu, chain_read, cli, terminal_budget
from .calibrator import _BlockInput, _project, _shadow_block
from .deploy_m5 import measure_masks
from .deploy_replay import load_window
from .deployed import check_mask
from .joint_replay import load_block
from .joint_runtime import _budget, _now
from .terminal_capture import original_mask, original_prefix
from .terminal_protocol import plan
from .terminal_run import attend, filename, input_path, parser, prepare, suffix

ROLES = ("audio", "video")
ACTIONS, _, HOLD = plan("preserve")
PANEL = [ACTIONS[i] for i in HOLD]


def load(args, layer):
    """No Functional update and no dependence on the old calibration succeeding again."""
    cfg = cli.read_json(Path(os.environ["H3_CONFIG"]))
    author = Path(os.environ["H3_UPSTREAM_DIR"])
    cli.validate_recipe(cfg, "block_offload")
    cli.validate_upstream(author, cfg)
    _, pipeline, _ = cli.import_author(author, cfg)
    model = cli.model_identity(os.environ["H3_MODEL_PATH"])[0] / "transformer_ref"
    folder = args.capture / f"{args.case}-{args.seed}"
    meta = cli.read_json(folder / "receipt.json")
    if (meta["seed"], meta["case"], meta["model"], meta["step"]) != (
        args.seed, args.case, model.parent.name, 5
    ):
        raise ValueError("unmatched capture")
    for name, digest in meta["files"].items():
        if cli.digest_file(folder / name) != digest:
            raise ValueError("capture changed")
    routes = torch.load(folder / "routes.pt", map_location="cpu", weights_only=True)
    if set(routes) != set(range(24, 50)):
        raise ValueError("incomplete suffix")
    prefix = original_prefix(args.original, args.case, layer)
    inputs, _, guarded = load_window(
        prefix, load_block(model, layer), load_block(model, layer + 1), pipeline._apply_rotary_emb
    )
    block, nxt, ctx, rotary, layout, _, next_mask, _, _ = inputs
    for mask in routes.values():
        check_mask(mask, guarded)
    state = torch.load(input_path(args, layer), map_location="cpu", weights_only=True)
    if args.seed == 0:
        if (not meta["matched_original"] or not torch.equal(routes[layer], original_mask(prefix, state, layer))
                or not torch.equal(routes[layer + 1], next_mask)):
            raise ValueError("old masks changed")
    else:
        if torch.equal(state["hidden"], ctx.hidden.cpu()):
            raise ValueError("same hidden state in new seed")
        ctx = _BlockInput(*(state[k].cuda() for k in ("hidden", "temb", "indices")),
                          tuple(x.cuda() for x in state["rope"]))
    ids = layout.block_id.long().cpu()
    sources = layout.block_source[ids]
    targets = {role: torch.where(sources == src)[0].cuda() for role, src in zip(ROLES, (5, 6))}
    # Fixed before seeing any action or response. Same 24 positions per role for every arm.
    r = torch.stack([x[torch.arange(24, device=x.device) * len(x) // 24] for x in targets.values()])
    w = SimpleNamespace(block=block, nxt=nxt, ctx=ctx, rotary=rotary, layout=layout,
                        ids=ids, chunk=8, dev=ctx.hidden.device, targets=targets, reader=r.flatten(),
                        next_mask=routes[layer + 1], sizes=torch.bincount(ids))
    w.qkv = _project(block, ctx.hidden, ctx, rotary, need_query=True)
    return w, routes, model, guarded, meta["files"]["routes.pt"]


def energy(x, y):
    return float((x.float() - y.float()).square().sum() / y.float().square().sum().clamp_min(1e-30))


def pair_delta(ms1, ms2):
    return median(a-b for a, b in zip(ms1, ms2, strict=True))


def path_stats(full, left, right):
    """All three are signed velocity shifts from the same output."""
    f, a, b = (x.flatten().double() for x in (full, left, right))
    n = f.norm().clamp_min(1e-30)
    def cos(x, y):
        den = x.norm()*y.norm()
        return float((x @ y)/den) if den else None
    return dict(left_ratio=float(a.norm()/n), right_ratio=float(b.norm()/n),
                left_cos=cos(a, f), right_cos=cos(b, f), cross_cos=cos(a, b),
                interaction=float((f-a-b).norm()/n),
                restore_left=float((f-b).norm()/n), restore_right=float((f-a).norm()/n))


def select(rows):
    """All costs matched within a window. Index zero is pooled mass, not no deletion."""
    ref = rows[0]
    if len(rows) != 16:
        raise ValueError("predeclared panel requires 16 actions")
    keys = ["write", "actor", "key_only", "value_only", "joint", "add", "bound", "chain", "block"]
    def score(row, key):
        if key in ("actor", "write"):
            return row[key]
        if key == "chain":
            # One shared decision, no division by terminal labels or cross-case fit.
            return max(row["actor"]/max(ref["actor"], 1e-30),
                       *(row["joint"][r]/max(ref["joint"][r], 1e-30) for r in ROLES))
        return sum(row[key].values()) / 2
    choices = {"mass": 0}
    for key in keys:
        choices[key] = min(range(16), key=lambda i: score(rows[i], key))
    return choices


def project(w, mask):
    heads = attend(*w.qkv, prepare(w, mask))
    y = _shadow_block(w.block, w.ctx, heads)
    q, k, v = _project(w.nxt, y, w.ctx, w.rotary, need_query=True)
    return heads, y, q, k, v


def second(w, y, q, k, v, plans):
    heads = attend(q, k, v, plans)
    ctx = _BlockInput(y, w.ctx.temb, w.ctx.indices, w.ctx.rope)
    return _shadow_block(w.nxt, ctx, heads), heads


def timed_menu(w, base, guarded):
    q, k, _ = w.qkv
    t0 = _now(w.dev)
    p = chain_menu.prepare(base, guarded, w.layout, w.dev)
    prep = (_now(w.dev)-t0)*1000
    times = []
    for _ in range(7):
        start = _now(w.dev)
        menu = p.build(q, k)
        ranked = _now(w.dev)
        mask = menu.mask_at((2,)*4)
        built = _now(w.dev)
        plans = prepare(w, mask)
        stop = _now(w.dev)
        times.append([(ranked-start)*1000, (built-ranked)*1000, (stop-built)*1000, (stop-start)*1000])
        del plans
    menu.audit()
    start = _now(w.dev)
    old = terminal_budget.build(base, guarded, w.layout, q, k)
    if not torch.equal(old.mask_at((1,)*4), mask) or any(
            not torch.equal(x, y) for x, y in zip(old.rows, menu.rows, strict=True)):
        raise ValueError("1/16 mass or actor layout changed")
    full = (_now(w.dev)-start)*1000
    times = dict(zip(("rank_ms","mask_ms","plan_ms","total_ms"),
                     (median(x) for x in zip(*times[2:])), strict=True))
    times.update(setup_ms=prep, original_three_ms=old.stats["menu_ms"], original_audited_ms=full)
    return menu, old, times


def splice(zbase, z, targets):
    """Isolate target return and all remaining row changes at the block exit."""
    ret, rest = zbase.clone(), z.clone()
    ret[:, targets] = z[:, targets]
    rest[:, targets] = zbase[:, targets]
    return ret, rest


def replay(args, layer):
    torch.cuda.reset_peak_memory_stats()
    w, routes, model, protected, route_sha = load(args, layer)
    base = routes[layer]
    q, k, _ = w.qkv
    target = torch.cat(list(w.targets.values()))
    menu, old, timing = timed_menu(w, base, protected)
    open_cols = chain_menu.build(base, protected, w.layout, q, k, protected_cols=torch.zeros_like(protected))
    open_cols.audit()
    masks = {"base": base, "light": menu.mask_at((1,)*4), "mass": menu.mask_at((2,)*4),
             "heavy": menu.mask_at((3,)*4), "open": open_cols.mask_at((2,)*4)}
    gids = torch.full((len(w.ids),), -1, dtype=torch.long)
    for g, rows in enumerate(menu.rows):
        gids[rows] = g
    active = torch.where(gids >= 0)[0].to(w.dev)
    frozen = torch.where(gids == -1)[0].to(w.dev)
    roles = {r: torch.arange(24*i, 24*(i+1)) for i, r in enumerate(ROLES)}
    plans = prepare(w, w.next_mask)
    start = _now(w.dev)
    h0, y0, q0, k0, v0 = project(w, base)
    z0, head0 = second(w, y0, q0, k0, v0, plans)
    timing["baseline_two_ms"] = (_now(w.dev)-start)*1000
    cases = {"base": z0}
    banks, writes, actors = [], [], []
    identity, splitting, denom = [], [], []
    head_gap = []
    t0 = _now(w.dev)
    for j in range(1,4):
        heads, y, q1, k1, v1 = project(w, old.mask_at((j,)*4))
        if not torch.equal(y[:, frozen], y0[:, frozen]) or not torch.equal(q1[:, frozen], q0[:, frozen]):
            raise RuntimeError("unmodified residual or protected queries changed")
        writes.append([float((heads[:, r].float()-h0[:, r].float()).square().sum()) for r in menu.rows])
        actors.append([float((y[:, r].float()-y0[:, r].float()).square().sum()) for r in menu.rows])
        bank = chain_read.readback(q0, k0, v0, k1, v1, w.next_mask, w.ids, w.reader, gids)
        identity.append(float(bank["max_abs"]))
        splitting.append(float((bank["key_only"]+bank["value_only"]-bank["joint"]).abs().max()))
        denom.append(float((1+bank["z"].sum(0)).amin()))
        banks.append(bank)
        if j==1:
            z, heads2 = second(w, y, q1, k1, v1, plans)
            cases["mass"] = z
            # Exact split at block 2. These interventions are diagnostics, not candidate routes.
            cases["return"], cases["other"] = splice(z0, z, target)
            cases["self"], _ = second(w, y, q1, k0, v0, plans)
            cases["kv"], _ = second(w, y0, q0, k1, v1, plans)
            if not (torch.equal(cases["self"][:, frozen], z0[:, frozen])
                    and torch.equal(cases["kv"][:, frozen], z[:, frozen])):
                raise RuntimeError("causal cut touched a frozen query")
            cases["key"], _ = second(w, y0, q0, k1, v0, plans)
            cases["value"], _ = second(w, y0, q0, k0, v1, plans)
            native = heads2[:, w.reader].float()-head0[:, w.reader].float()
            head_gap.append(float((native-bank["joint"]).norm()/native.norm().clamp_min(1e-30)))
            del heads2, native
        del heads, y, q1, k1, v1
    timing["diagnostic_with_cuts_ms"] = (_now(w.dev)-t0)*1000
    if max(identity)>1e-3:
        raise RuntimeError(f"inaccurate FP32 reduction: {identity}")
    rows = []
    start = _now(w.dev)
    for a in PANEL:
        pieces = [torch.stack([banks[j-1][key][i] for i,j in enumerate(a)]) for key in ("z","key","value")]
        table = chain_read.compose(banks[0]["base"], *pieces)
        cost = chain_read.scores(table, roles)
        loss = {key:{r:float(t) for r,t in val.items()} for key,val in cost.items()}
        loss.update(write=sum(writes[j-1][i] for i,j in enumerate(a)),
                    actor=sum(actors[j-1][i] for i,j in enumerate(a)))
        rows.append(loss)
    timing["joint_scoring_ms"] = (_now(w.dev)-start)*1000
    print("constructed", layer, timing, identity, flush=True)
    # Deployed complete successor block as an independent scoring control.
    # No choices depend on suffix labels. Evaluate all held actions in the same run.
    start = _now(w.dev)
    for i, a in enumerate(PANEL):
        if i:
            _, y, q1, k1, v1 = project(w, old.mask_at(a))
            if not torch.equal(q1[:, target], q0[:, target]):
                raise RuntimeError("changed protected query on joint action")
            z, heads2 = second(w, y, q1, k1, v1, plans)
            cases["a"+str(i)] = z
            del y, q1, k1, v1, heads2
        else:
            z = cases["mass"]
        rows[i]["block"] = {r:energy(z[0,t], z0[0,t]) for r,t in w.targets.items()}
    timing["block_control_ms"] = (_now(w.dev)-start)*1000
    choices = select(rows)
    for name in ("light", "heavy", "open"):
        _, y, q1, k1, v1 = project(w, masks[name])
        if not torch.equal(q1[:, frozen], q0[:, frozen]) or not torch.equal(y[:, frozen], y0[:, frozen]):
            raise RuntimeError("fixed rows changed in a dose arm")
        cases[name], _ = second(w, y, q1, k1, v1, plans)
        del y, q1, k1, v1
    for name in ("joint", "chain"):
        masks[name] = old.mask_at(PANEL[choices[name]])
    costs = {n:_budget(m,w.sizes) for n,m in masks.items()}
    if not costs["mass"]==costs["joint"]==costs["chain"]:
        raise ValueError("unequal action budget")
    budget = measure_masks(w.qkv, w.ids, masks, w.chunk)["ms"]
    timing["kernel_ms"] = {k:median(v) for k,v in budget.items()}
    timing["vs_base_ms"] = {k:pair_delta(budget["base"],v) for k,v in budget.items()}
    timing["vs_mass_ms"] = {k:pair_delta(budget["mass"],v) for k,v in budget.items()}
    timing["after_rank_plan_22_ms"] = 22*timing["vs_base_ms"]["mass"]-timing["total_ms"]-timing["setup_ms"]
    result = dict(case=args.case, seed=args.seed, step=5, layer=layer, route_sha=route_sha,
                  source_sha=cli.digest_file(input_path(args,layer)), device=torch.cuda.get_device_name(),
                  timing=timing, candidates=rows, choices=choices, costs=costs,
                  open_removed_guard_tiles=int((base & ~masks["open"])[:,:,protected].sum()),
                  fp32_max=max(identity), key_value_gap=max(splitting), den_min=min(denom),
                  native_delta_relative_gap=head_gap[0], reader_count=24, actions=len(PANEL))
    del h0, y0, q0, k0, v0, head0, banks, plans
    print("decisions", choices, len(cases), flush=True)
    prefix = args.output/filename(args, layer)
    def save(name, doc):
        with (prefix.with_suffix(name)).open("x", encoding="utf8") as f:
            json.dump(doc,f,allow_nan=False)
    save(".local.json", result)
    values, elapsed = suffix(w,[*cases.values(),z0], routes, model, layer, w.targets, True)
    timing["suffix_s"] = elapsed
    names = list(cases)
    result["paths"] = {}
    result["actual"] = {n:{} for n in names}
    for r in ROLES:
        v = values[r].double()
        d = {n:v[i]-v[0] for i,n in enumerate(names)}
        norm = v[0].square().sum()
        for n in names:
            result["actual"][n][r] = float(d[n].square().sum()/norm)
        result["paths"][r] = {
            "return_other":path_stats(d["mass"],d["return"],d["other"]),
            "self_kv":path_stats(d["mass"],d["self"],d["kv"]),
            "key_value":path_stats(d["kv"],d["key"],d["value"]),
        }
    result["peak_gb"] = torch.cuda.max_memory_allocated()/1e9
    save(".json",result)
    print("completed", layer, result["peak_gb"],elapsed, flush=True)


if __name__ == "__main__":
    args = parser().parse_args()
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        for layer in args.layers:
            replay(args,layer)
