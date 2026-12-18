"""Original CSR plus two true suffixes on prespecified H3 interventions.

Every .pt artifact is private. Serve only aggregate metrics from this replay.
"""

import argparse
from itertools import product
import os
from pathlib import Path

import torch

from . import cli, terminal_budget
from .calibrator import CalibrationConfig, _BlockInput, _project, _shadow_block
from .deploy_m5 import FrozenLayout, FrozenRoute
from .deploy_replay import load_window
from .deploy_runtime import mask_at
from .deploy_solver import kernel_for
from .deployed import Window, check_mask, tail
from .joint_replay import load_block
from .joint_runtime import _apply, _menus, _now, _readers, _run
from .role_policy import legal_costs
from .teacher_replay import dense_pair, targets_of, whole
from .terminal_capture import original_mask, original_prefix
from .terminal_protocol import plan
from .velocity import output_heads, project_velocity


def input_path(args, layer):
    if args.seed == 0:
        return original_prefix(args.original, args.case, layer).with_suffix(".pt")
    return args.capture / f"{args.case}-{args.seed}" / f"input-{layer}.pt"


def load_inputs(args, layer):
    cfg = cli.read_json(Path(os.environ["H3_CONFIG"]))
    source = Path(os.environ["H3_UPSTREAM_DIR"])
    cli.validate_recipe(cfg, "block_offload")
    cli.validate_upstream(source, cfg)
    _, pipeline, _ = cli.import_author(source, cfg)
    model = cli.model_identity(os.environ["H3_MODEL_PATH"])[0] / "transformer_ref"
    folder = args.capture / f"{args.case}-{args.seed}"
    meta = cli.read_json(folder / "receipt.json")
    if (meta["seed"], meta["case"], meta["model"], meta["step"]) != (
        args.seed,
        args.case,
        model.parent.name,
        5,
    ):
        raise ValueError("unmatched route capture")
    for name, digest in meta["files"].items():
        if cli.digest_file(folder / name) != digest:
            raise ValueError("capture changed")
    routes = torch.load(folder / "routes.pt", map_location="cpu", weights_only=True)
    if set(routes) != set(range(24, 50)):
        raise ValueError("incomplete M5 suffix")
    prefix = original_prefix(args.original, args.case, layer)
    inputs, log, protected = load_window(
        prefix, load_block(model, layer), load_block(model, layer + 1), pipeline._apply_rotary_emb
    )
    for mask in routes.values():
        check_mask(mask, protected)
    block, nxt, ctx, rotary, layout, post, next_mask, menus, readers = inputs
    if args.seed == 0:
        old = torch.load(prefix.with_suffix(".pt"), map_location="cpu", weights_only=True)
        if (
            not meta["matched_original"]
            or not torch.equal(original_mask(prefix, old, layer), routes[layer])
            or not torch.equal(next_mask, routes[layer + 1])
        ):
            raise ValueError("original masks not reproduced")
    else:
        # Refit the old pre-panel calibration on a new input, never reuse old actions.
        state = torch.load(input_path(args, layer), map_location="cpu", weights_only=True)
        if torch.equal(state["hidden"], ctx.hidden.cpu()):
            raise ValueError("same input in both seeds")
        ctx = _BlockInput(
            *(state[k].cuda() for k in ("hidden", "temb", "indices")),
            tuple(x.cuda() for x in state["rope"]),
        )
        next_mask = routes[layer + 1]
        cfg = CalibrationConfig(**cfg["functional"])
        fresh = (block, nxt, ctx, rotary, layout, routes[layer], next_mask, None, None)
        route = FrozenRoute(fresh, protected, cfg, 5, layer, routes[layer], 8)
        q, k, v = _project(block, ctx.hidden, ctx, rotary, need_query=True)
        prior = route._calibrate(layer, ctx, *(x.transpose(0, 1)[None] for x in (q, k, v)))
        post = mask_at(route, layer, len(post))
        layout = FrozenLayout(layout)
        menus = _menus(route, layout, protected, q, k, post, prior["actor_block_ids"])
        readers = _readers(layout, 8, prior["train_reader_ids"] + prior["heldout_reader_ids"])
        if legal_costs(post, layout.block_sizes(), protected, menus) != [[0] * 4 for _ in range(4)]:
            raise ValueError("incomplete new equal-cost menu")
        inputs = block, nxt, ctx, rotary, layout, post, next_mask, menus, readers
    w = Window(*inputs)
    if args.seed == 0 and w.baseline != log["baseline"]:
        raise ValueError("original zero action drifted")
    return w, routes, model, protected, meta["files"]["routes.pt"]


def sparse_layer(block, x, w, plans):
    ctx = _BlockInput(x, w.ctx.temb, w.ctx.indices, w.ctx.rope)
    q, k, v = _project(block, x, ctx, w.rotary, need_query=True)
    return _shadow_block(block, ctx, attend(q, k, v, plans))


def prepare(w, mask):
    from .kernels import prepare_plan

    return [
        (slice(i, i + w.chunk), prepare_plan(w.ids, mask[i : i + w.chunk], device=w.dev))
        for i in range(0, len(mask), w.chunk)
    ]


def attend(q, k, v, plans):
    from .kernels import sparse_attention

    out = torch.empty_like(v)
    for sl, csr in plans:
        out[sl] = sparse_attention(q[sl], k[sl], v[sl], csr)
    return out


def suffix(w, initial, routes, root, layer, targets, sparse):
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM

    cases = list(initial)
    start = _now(w.dev)
    label = "m5" if sparse else "dense"
    for i in range(layer + 2, 50):
        block = load_block(root, i)
        plans = prepare(w, routes[i]) if sparse else None
        for j in range(len(cases)):
            if sparse:
                cases[j] = sparse_layer(block, cases[j], w, plans)
            else:
                cases[j] = block(cases[j], w.ctx.temb, w.ctx.indices, w.ctx.rope)
        if i % 5 == 0 or i in (layer + 2, 49):
            print(label, layer, i, len(cases), round(_now(w.dev) - start, 2), flush=True)
        del block, plans
    heads = output_heads(root, cli.read_json(root / "config.json"))
    values = [project_velocity(heads, x, w.ctx, targets, MINIMAX_H3_MODALITY_NUM) for x in cases]
    result = {r: torch.stack([v[r] for v in values]) for r in targets}
    if not all(torch.isfinite(t).all() and torch.equal(t[0], t[-1]) for t in result.values()):
        raise RuntimeError("nonfinite velocity or nonrepeatable zero action")
    return result, _now(w.dev) - start


def hidden_loss(state, ref, targets):
    out = {}
    for r, tokens in targets.items():
        t = ref[0, tokens].double()
        out[r] = (state[0, tokens].double() - t).square().sum() / t.square().sum()
    return out


def local_panel(w, mode, base, groups, mask_at_action, targets, dense):
    """Build four actual states per row group. Reassemble complete sequences."""
    actions, fit, test = plan(mode)
    all_rows = torch.cat(list(targets.values()))
    active = torch.cat(groups)
    if active.unique().numel() != len(active) or torch.isin(active, all_rows).any():
        raise ValueError("expected disjoint condition groups")
    rows = ~torch.isin(torch.arange(len(w.ids), device=w.dev), active)

    def current(mask):
        return _shadow_block(w.block, w.ctx, _run(*w.qkv, w.layout, mask, w.chunk))

    start = _now(w.dev)
    states = [current(mask_at_action((i,) * 4)) for i in range(4)]
    if not torch.equal(base, mask_at_action(actions[0])) or any(
        not torch.equal(y[:, rows], states[0][:, rows]) for y in states[1:]
    ):
        raise RuntimeError("fixed residual changed")
    actor_deltas = []
    if mode == "repair":
        for a in actions[1:13]:
            g = next(j for j, i in enumerate(a) if i)
            r = groups[g]
            actor_deltas.append((r.cpu(), (states[a[g]][0, r].float() - states[0][0, r].float()).cpu()))
    plans = prepare(w, w.next_mask)
    cases, values, local = [], [], []
    for idx, a in enumerate(actions):
        y = states[0].clone()
        for j, r in zip(a, groups, strict=True):
            if j:
                y[:, r] = states[j][:, r]
        q, k, v = _project(w.nxt, y, w.ctx, w.rotary, need_query=True)
        if not torch.equal(q[:, all_rows], w.rq[:, all_rows]) and mode == "repair":
            raise RuntimeError("query invariant violated")
        if idx == 0:
            fixed = q[:, all_rows]
        elif not torch.equal(q[:, all_rows], fixed):
            raise RuntimeError("non-constant target queries")
        ctx = _BlockInput(y, w.ctx.temb, w.ctx.indices, w.ctx.rope)
        z = _shadow_block(w.nxt, ctx, attend(q, k, v, plans))
        if idx in (0, 1, 13, 21, 36):
            if not torch.equal(z, whole(w, mask_at_action(a), None)):
                raise RuntimeError("full two-layer verification failed")
        cases.append(z)
        values.append(z[0, w.reader])
        local.append(hidden_loss(z, dense if mode == "repair" else cases[0], targets))
    reader = torch.stack(values)
    info = dict(
        actions=actions,
        fit=fit,
        test=test,
        reader=reader.cpu(),
        actor_deltas=actor_deltas,
        local={r: torch.stack([v[r] for v in local]).cpu() for r in targets},
        local_s=_now(w.dev) - start,
    )
    if mode == "repair":
        table, _ = w.original_table()
        kernel = kernel_for(w, table)
        kernel.build()
        all_actions = list(product(range(4), repeat=4))
        exhaust = tail(w.nxt, w.ctx2, w.reader, kernel(all_actions), full="bucket")
        if not torch.equal(reader, exhaust[[all_actions.index(a) for a in actions]]):
            raise RuntimeError("packed deployment reader differs")
        info["all_readers"] = exhaust.cpu()
    return cases, info


def replay(args, layer):
    w, routes, model, protected, route_sha = load_inputs(args, layer)
    targets, _ = targets_of(w)
    full = dense_pair(w)
    data = dict(
        seed=args.seed,
        layer=layer,
        case=args.case,
        route_sha=route_sha,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        step=5,
        source_sha=cli.digest_file(input_path(args, layer)),
    )
    menu = terminal_budget.build(routes[layer], protected, w.layout, *w.qkv[:2])
    actions, _, test = plan("preserve")
    data["budget"] = menu.stats
    data["timing"] = terminal_budget.measure(menu, w.qkv, [actions[i] for i in test])
    windows = []
    for mode in ("repair", "preserve"):
        if mode == "repair":
            base, groups, choice = w.mask, w.rows, lambda a: _apply(w.mask, w.menus, a)
        else:
            base, groups, choice = routes[layer], [r.to(w.dev) for r in menu.rows], menu.mask_at
        cases, info = local_panel(w, mode, base, groups, choice, targets, full)
        data[mode] = info
        windows.extend(cases)
        print("panel", layer, mode, info["local_s"], flush=True)
        del cases
    # In both contracts, the teacher for repair is the native all-dense
    # continuation. Preservation uses the zero-action M5 output of that contract.
    n = len(data["repair"]["actions"])
    for label in ("dense", "m5"):
        tensors, elapsed = suffix(
            w, [*windows, full, windows[0]], routes, model, layer, targets, label == "m5"
        )
        data[label + "_suffix_s"] = elapsed
        for mode, sl in (("repair", slice(0, n)), ("preserve", slice(n, 2 * n))):
            data[mode][label] = {
                r: dict(base=x[sl][0].cpu(), delta=(x[sl] - x[sl][0]).cpu()) for r, x in tensors.items()
            }
        if label == "dense":
            data["dense_teacher"] = {r: x[-2].cpu() for r, x in tensors.items()}
        del tensors
    data["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return data


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--seed", type=int, choices=(0, 1), required=True)
    p.add_argument("--layers", nargs="+", type=int, choices=(24, 36), required=True)
    p.add_argument("--output", type=Path, required=True)
    return p


def filename(args, layer):
    return f"{args.case}-{args.seed}-{layer}"


if __name__ == "__main__":
    args = parser().parse_args()
    with torch.inference_mode():
        for layer in args.layers:
            data = replay(args, layer)
            path = args.output / (filename(args, layer) + ".pt")
            torch.save(data, path)
            print("signed panel", layer, cli.digest_file(path), data["peak_gb"], flush=True)
            del data
