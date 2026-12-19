"""One extra successor under either restored or freely evolving targets.

No terminal labels are loaded. All scores use the complete target rows.
"""
import json
from pathlib import Path

import torch

from . import cli, terminal_budget
from .calibrator import _BlockInput, _project, _shadow_block
from .chain_run import PANEL, energy, load, project, second
from .joint_replay import load_block
from .joint_runtime import _budget, _now
from .terminal_run import attend, filename, input_path, parser, prepare


def run(args, layer):
    w, routes, model, protected, route_sha = load(args, layer)
    base = routes[layer]
    menu = terminal_budget.build(base, protected, w.layout, *w.qkv[:2])
    target = torch.cat(list(w.targets.values()))
    first_csr = prepare(w, routes[layer + 1])
    second_csr = prepare(w, routes[layer + 2])
    block = load_block(model, layer + 2)

    def first(mask):
        _, y, q, k, v = project(w, mask)
        z = second(w, y, q, k, v, first_csr)[0]
        return z, q[:, target]

    def advance(x):
        ctx = _BlockInput(x, w.ctx.temb, w.ctx.indices, w.ctx.rope)
        q, k, v = _project(block, x, ctx, w.rotary, need_query=True)
        return _shadow_block(block, ctx, attend(q, k, v, second_csr)), q

    def scores(x, y):
        return {r: energy(x[0, t], y[0, t]) for r, t in w.targets.items()}

    z0, first_q = first(base)
    advance(z0)
    begin = _now(w.dev)
    b, q0 = advance(z0)
    baseline_ms = 1000 * (_now(w.dev) - begin)
    ref = q0[:, target]
    del q0
    rows = []
    for i, a in enumerate(PANEL):
        mask = menu.mask_at(a)
        cost = _budget(mask, w.sizes)
        if rows and cost != rows[0]["cost"]:
            raise RuntimeError("tile or pair budget changed")
        z, q = first(mask)
        if not torch.equal(q, first_q):
            raise RuntimeError("first target queries changed")
        data = dict(first=scores(z, z0), cost=cost)
        states = {}
        for arm in (("cut", "free") if i % 2 == 0 else ("free", "cut")):
            start = _now(w.dev)
            x = z
            if arm == "cut":
                x = z.clone()
                x[:, target] = z0[:, target]
            out, query = advance(x)
            data[arm] = scores(out, b)
            data[arm + "_ms"] = 1000 * (_now(w.dev) - start)
            if arm == "cut":
                if not torch.equal(query[:, target], ref):
                    raise RuntimeError("restored target queries changed")
            else:
                data["free_changed"] = int((query[:, target] != ref).any(-1).any(0).sum())
            states[arm] = out
            del query, x, out
        # Conditional contribution at a common depth. The difference is
        # evaluated at the changed non-target state, not in isolation.
        data["carry"] = {}
        data["cross"] = {}
        for role, ids in w.targets.items():
            cut, free = (states[j][0, ids].float() for j in ("cut", "free"))
            origin = b[0, ids].float()
            carry, delayed = free - cut, cut - origin
            scale = origin.square().sum().clamp_min(1e-30)
            data["carry"][role] = float(carry.square().sum() / scale)
            data["cross"][role] = float(2 * (carry * delayed).sum() / scale)
        rows.append(data)
        del states, z, q
    record = dict(case=args.case, seed=args.seed, layer=layer, step=5, route_sha=route_sha,
                  source_sha=cli.digest_file(input_path(args, layer)), device=torch.cuda.get_device_name(),
                  targets={r: len(t) for r, t in w.targets.items()}, baseline_ms=baseline_ms,
                  rows=rows)
    with (args.output / (filename(args, layer) + ".json")).open("x", encoding="utf8") as f:
        json.dump(record, f, allow_nan=False)
    print("completed", args.case, args.seed, layer, baseline_ms, flush=True)


if __name__ == "__main__":
    options = parser()
    options.add_argument("--second-capture", type=Path, required=True)
    args = options.parse_args()
    if args.case != "image_audio" or args.seed != 0:
        raise ValueError("expected the paired sweep starting with image_audio seed 0")
    torch.set_float32_matmul_precision("highest")
    cases = (("image_audio", args.capture), ("dancer_audio", args.second_capture))
    with torch.inference_mode():
        for args.seed in (0, 1):
            for args.case, args.capture in cases:
                for layer in args.layers:
                    run(args, layer)
