"""Replay saved H3 windows independently with the deployment Triton operator.

Load only adjacent transformer blocks, never the text/vision encoders.
Produce a full reader-tail loss table. This is a diagnostic, not generation.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import time

import torch

from . import cli
from .calibrator import _BlockInput, _project, _shadow_block
from .functional_runtime import finite_tail_estimate
from .joint_runtime import _apply, _budget, _now, _run, _score
from .joint_solver import _search, solve_joint
from .kernels import prepare_plan, sparse_attention
from .shared_projection import shared_tail_estimate, SharedProjectionCache


def load_block(root, layer):
    from safetensors import safe_open
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock
    config = cli.read_json(root / "config.json")
    index = cli.read_json(root / "diffusion_pytorch_model.safetensors.index.json")["weight_map"]
    prefix = f"transformer_blocks.{layer}."
    kwargs = {k: config[k] for k in ("hidden_size", "num_attention_heads", "attention_head_dim",
                                     "ffn_dim", "time_embed_dim", "norm_eps", "qk_norm_eps")}
    with torch.device("meta"):
        mod = MiniMaxH3TransformerBlock(**kwargs)
    state = {}
    for shard in sorted({v for k,v in index.items() if k.startswith(prefix)}):
        with safe_open(root/shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = f.get_tensor(k).to(device="cuda", dtype=torch.bfloat16)
    mod.load_state_dict(state, strict=True, assign=True)
    return mod.eval()


def bench(block, ctx, records):
    """Identical four states including identity, fresh cache on each sweep."""
    dev = ctx.hidden.device
    kw = dict(rank_rtol=1.e-4, span_rtol=5.e-4)
    def run(method):
        cache = SharedProjectionCache()
        result, stats = [], []
        for rows, hb, h, ah in records:
            args = block, ctx, rows, hb, h, ah
            if method == "shared":
                states, info = shared_tail_estimate(*args, cache=cache, **kw)
            elif method == "basis":
                states, info = finite_tail_estimate(*args, **kw)
            else:
                states, info = None, {}
            if states is None:
                states = []
                for change in ah:
                    heads = hb.clone()
                    heads[h] = change
                    states.append(_shadow_block(block, ctx, heads, rows=rows))
            result.extend(states)
            stats.append(info)
        return result, stats
    names = ["native", "basis", "shared"]
    times = {k: [] for k in names}
    check = {}
    for i in range(7):
        for method in names[i%3:]+names[:i%3]:
            t = _now(dev)
            y, stats = run(method)
            dt = _now(dev)-t
            if i:
                times[method].append(1000*dt)
            else:
                x = torch.cat(y, dim=1).float()
                if method == "native":
                    ref = x
                check[method] = dict(stats=stats, max_abs=float((x-ref).abs().max()),
                                     rel_l2=float((x-ref).norm()/ref.norm().clamp_min(1e-30)))
            del y
    return dict(times_ms=times, median_ms={k:median(v) for k,v in times.items()}, check=check,
                scope="4x4 current row tail only. Fresh T, synchronized, six rotated rounds after warmup, native fallback included.")


def verify(prefix, block, nxt, rotary):
    device = torch.device("cuda")
    t0 = _now(device)
    snapshot = torch.load(prefix.with_suffix(".pt"), weights_only=True, map_location="cpu")
    logged = cli.read_json(prefix.with_suffix(".json"))
    ctx = _BlockInput(*(snapshot[k].to(device) for k in ("hidden","temb","indices")),
                      tuple(x.to(device) for x in snapshot["rope"]))
    layout = SimpleNamespace(block_id=snapshot["block_id"])
    base, next_mask = snapshot["current_mask"], snapshot["next_mask"]
    menus = snapshot["menus"]
    # Current-layer error is measured after freezing the menu and snapshot.
    for group in logged["menus"]:
        for option in group["options"]:
            option.pop("current_error", None)
    if len(menus)!=4 or menus != logged["menus"]:
        raise RuntimeError("menu mismatch")
    sizes = torch.bincount(layout.block_id)
    actors = [g["block"] for g in menus]
    reader = snapshot["readers"].to(device)
    rb = layout.block_id[snapshot["readers"]]
    if torch.isin(rb, torch.tensor(actors)).any():
        raise ValueError("overlapping query groups")
    q,k,v = _project(block, ctx.hidden, ctx, rotary, need_query=True)
    # Each call produces full-shape Q/K/V. For each state j, put every
    # actor into state j simultaneously. Row locality makes these independent.
    def current(mask):
        heads = _run(q,k,v,layout,mask,8)
        y = _shadow_block(block, ctx, heads)
        return heads, y, _project(nxt, y, ctx, rotary, need_query=True)

    heads, y, (rq, nk, nv) = current(base)
    ctx2 = _BlockInput(y, ctx.temb, ctx.indices, ctx.rope)
    reader_only = torch.zeros_like(next_mask)
    reader_only[:, rb.unique()] = next_mask[:, rb.unique()]
    plans = [(slice(i,i+8), prepare_plan(layout.block_id, reader_only[i:i+8],device=device))
             for i in range(0, q.size(0), 8)]
    def next_state(kk,vv):
        # Preserve full token and projection shapes. Non-readers have no
        # influence on the reader's current row FFN, so skip their QK/PV.
        out = torch.empty_like(vv)
        for sl, plan in plans:
            out[sl] = sparse_attention(rq[sl], kk[sl], vv[sl], plan)
        return _shadow_block(nxt, ctx2, out)[0, reader]

    teacher_mask = base.clone()
    teacher_mask[:,actors] = True
    _, ty, (tq, tk, tv) = current(teacher_mask)
    if not torch.equal(tq[:,reader],rq[:,reader]) or not torch.equal(ty[:,reader],y[:,reader]):
        raise RuntimeError("teacher invariant failed")
    teacher = next_state(tk,tv)
    del ty, tq, tk, tv, _
    before = next_state(nk,nv)
    saved = _score(before,teacher)
    if any(float(saved[k]) != v for k,v in logged["baseline"].items()):
        raise RuntimeError(f"baseline differs {float(saved['train'])} vs {logged['baseline']['train']}")
    groups, inputs = [], []
    for g in menus:
        ids = torch.where(layout.block_id==g["block"])[0].to(device)
        groups.append((ids, []))
        inputs.append((ids, heads[:,ids], g["head"], [heads[g["head"],ids]]))
    for j in range(1,4):
        mask = _apply(base,menus,[j]*4)
        if _budget(mask,sizes)!=logged["budget"]:
            raise ValueError("cost change")
        hh, changed, (qq,kk,vv) = current(mask)
        outside = ~torch.isin(layout.block_id,torch.tensor(actors)).to(device)
        if not torch.equal(changed[:,outside],y[:,outside]) or not torch.equal(qq[:,reader],rq[:,reader]):
            raise RuntimeError("fixed-query invariant failed")
        for g, inp in zip(groups, inputs):
            ids, states = g
            states.append((kk[:,ids],vv[:,ids]))
            inp[3].append(hh[inp[2],ids])
        del hh, changed, qq, kk, vv
    records = [(ids,hb,h,torch.stack(ah)) for ids,hb,h,ah in inputs]
    bp = bench(block,ctx,records)
    print("bridge ready", prefix, bp["median_ms"], flush=True)
    keep = next_mask[:,rb].to(device).index_select(2,layout.block_id.long().to(device))
    def score_batch(batch):
        b,h,p,d = batch.shape
        out = batch.transpose(0,1).reshape(h,b*p,d).to(q.dtype)
        z = _shadow_block(nxt,ctx2,out,rows=reader.repeat(b),
                          hidden=y[:,reader].repeat(1,b,1))[0].reshape(b,p,-1)
        return _score(z,teacher)
    # Use FP32 logits as a second numerical bridge to the deployment kernel.
    fp = solve_joint(rq[:,reader].float(),nk.float(),nv.float(),keep,
                     [(rows, [(kc.float(),vc.float()) for kc,vc in states]) for rows,states in groups],
                     score_batch,chunk=16)
    kk,vv = nk.clone(),nv.clone()
    table = []
    actions = list(product(range(4),repeat=4))
    start = _now(device)
    for a in actions:
        for j,(ids,states) in zip(a,groups):
            ka,va = states[j-1] if j else (nk[:,ids],nv[:,ids])
            kk[:,ids],vv[:,ids] = ka,va
        table.append(_score(next_state(kk,vv),teacher))
    loss = {k:torch.stack([x[k] for x in table]).tolist() for k in table[0]}
    deployment_s = _now(device)-start
    result = _search(actions,[4]*4,loss["train"])
    # Independent direct two-block execution for the saved finalists
    # and for the deployment optimizer's actual best package.
    checks = {}
    keys = set(logged["replay"])
    for method in ("coordinate", "coordinate_local", "pair", "exhaustive"):
        keys.add("".join(map(str,result[method]["action"])))
    for key in sorted(keys):
        a = tuple(map(int,key))
        mask = _apply(base,menus,a)
        hh, yy, (qq, k2, v2) = current(mask)
        z = _shadow_block(nxt,_BlockInput(yy,ctx.temb,ctx.indices,ctx.rope),
                          _run(qq,k2,v2,layout,next_mask,8))[0,reader]
        check = {k:float(v) for k,v in _score(z,teacher).items()}
        if check != {k:v[actions.index(a)] for k,v in loss.items()}:
            raise RuntimeError("whole package does not match compositional replay")
        if key in logged["replay"] and check != logged["replay"][key]:
            raise RuntimeError("on-trajectory finalist mismatch")
        checks[key] = check
        del hh, yy, qq, k2, v2
    result.update(losses=loss, actions=[list(x) for x in actions], full_checks=checks,
                  elapsed_s=_now(device)-t0, table_eval_s=deployment_s, p2_bench=bp,
                  baseline_reproduced=True, fp32=fp,
                  job=os.environ.get("SLURM_JOB_ID"), device=torch.cuda.get_device_name())
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix",nargs="+",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    recipe = cli.read_json(Path(os.environ["H3_CONFIG"]))
    author = Path(os.environ["H3_UPSTREAM_DIR"])
    cli.validate_upstream(author,recipe)
    _, pipeline, _ = cli.import_author(author,recipe)
    model = Path(os.environ["H3_MODEL_PATH"])/"transformer_ref"
    for prefix in args.prefix:
        window = cli.read_json(prefix.with_suffix(".json"))
        layer = window["layer"]
        result = verify(prefix,load_block(model,layer),load_block(model,layer+1),pipeline._apply_rotary_emb)
        name = prefix.parents[3].name+"-"+prefix.name
        cli.write_json(args.output/(name+".json"), result)
        print(name, result["exhaustive"], result["elapsed_s"], flush=True)

if __name__=="__main__":
    main()
