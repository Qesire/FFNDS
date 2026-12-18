"""Paired velocity checks for CSR order, a dense-backend control and large supports.

All search decisions are recomputed before the suffix. No choice uses a
velocity label. Each path replays every row of both intervened blocks.
"""

import os
from copy import copy
from pathlib import Path

import torch

from .background import Captured, calibrate
from .calibrator import _BlockInput, _shadow_block
from .deploy_m5 import restore
from .deploy_replay import parser, run
from .joint_runtime import _apply, _budget, _run
from .kernels import sparse_attention
from .support_menu import build_menu, pooled_scores, verify_ceiling
from .teacher_replay import dense_pair, targets_of, whole
from .velocity import run_suffix


def replay(inputs, log, previous, protected):
    if log["step"] != 5 or previous["joint"]["baseline"] != log["baseline"]:
        raise RuntimeError("expected the frozen post-Functional window")
    w, bg = (Captured(*inputs, background_first=flag) for flag in (False, True))
    targets, rows = targets_of(w)
    routes = {"base": w.mask}
    controls = {}
    for name, window in (("old", w), ("new", bg)):
        window.forward()
        result = calibrate(window)[1]
        routes[name] = _apply(w.mask, w.menus, result["pair"]["action"])
        controls[name] = dict(index=result["pair"]["index"], final=result["final"])

    def pair(mask):
        y, (q, k, v) = w.project(_run(*w.qkv, w.layout, mask, w.chunk))
        if not torch.equal(q[:, rows], w.rq[:, rows]) or not torch.equal(y[:, rows], w.y[:, rows]):
            raise RuntimeError("target changed before the successor")
        context = _BlockInput(y, w.ctx.temb, w.ctx.indices, w.ctx.rope)

        def successor(window):
            z = torch.empty_like(v)
            for sl, plan in window.plans:
                z[sl] = sparse_attention(q[sl], k[sl], v[sl], plan)
            return _shadow_block(w.nxt, context, z)

        return successor(w), successor(bg)

    cases = {}
    for name, mask in routes.items():
        cases[name], cases["bg_" + name] = pair(mask)
    if not torch.equal(cases["base"], w.readout) or not torch.equal(cases["bg_base"], bg.readout):
        raise RuntimeError("same-order recheck failed")
    for name, window, key in (("old", w, "old"), ("new", bg, "bg_new")):
        if window.metrics(cases[key][0, w.reader]) != controls[name]["final"]:
            raise RuntimeError("selected train/confirm/audit columns changed")
    cases["dense"] = dense_pair(w)
    # Full support evaluated using the same deployment kernel for both layers.
    dense = copy(w)
    dense.next_mask = torch.ones_like(w.next_mask)
    cases["dense_csr"] = whole(dense, torch.ones_like(w.mask), None)

    base = restore(w.mask, previous, protected, w.sizes)
    cases["m5"] = whole(w, base, None)
    source = w.layout.block_source
    target = (source == 5) | (source == 6)
    menu = build_menu(base, protected, source, target, pooled_scores(*w.qkv[:2], w.ids, w.sizes))
    verify_ceiling(menu, protected, source, target)
    budgets = {}
    for level in (1, 2, 4):
        mask = menu.apply([level] * 4)
        key = f"q{level}"
        budgets[key] = _budget(mask, w.sizes)
        cases[key] = whole(w, mask, None)
    print("paired controls ready", flush=True)
    root = Path(os.environ["H3_MODEL_PATH"]) / "transformer_ref"
    suffix = run_suffix(root, log["layer"], w.ctx, targets, cases)
    return dict(controls=controls, budgets=budgets, suffix=suffix)


if __name__ == "__main__":
    with torch.inference_mode():
        run(parser().parse_args(), replay, receipt=True)
