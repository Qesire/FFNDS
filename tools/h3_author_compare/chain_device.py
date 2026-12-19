"""Test device planning and a first-order readback risk without candidate FFNs.

This exploratory follow-up is separate from the fixed exact joint scores.
Only the base path, support and given candidate masks can enter the scores.
"""
from statistics import median
from pathlib import Path
import json

import torch

from . import chain_menu, terminal_budget
from .chain_run import load, project, PANEL, ROLES
from .joint_runtime import _now
from .terminal_run import filename, parser, prepare, attend


def risk(q, k, v, visible, ids, readers, chunk=8):
    """Squared Jacobian Frobenius norm at a protected query, aggregated by input token.

    For a unit-variance perturbation per K/V component, one readout receives
    p_i^2 [d + ||q||^2/d * ||v_i-o||^2] in expected squared displacement.
    This ignores input covariance, residual propagation and FFN amplification.
    """
    h, n, d = q.shape
    if readers.ndim != 2 or not readers.numel() or ids.shape != (n,):
        raise ValueError("expected readers [roles, positions] and an original block ID per token")
    pos = readers.flatten()
    rb = ids.index_select(0, pos)
    sums = torch.zeros(len(readers), n, device=q.device)
    energies = torch.zeros(len(readers), device=q.device)
    for i in range(0, h, chunk):
        sl = slice(i,i+chunk)
        qr = q[sl].index_select(1,pos).float()
        logits = (qr @ k[sl].float().transpose(1,2)) * d**-0.5
        keep = visible[sl].index_select(1,rb).index_select(2,ids)
        p = logits.masked_fill_(~keep,-torch.inf).softmax(-1)
        value = v[sl].float()
        o = p @ value
        dist = (o.square().sum(-1,keepdim=True) + value.square().sum(-1)[:,None,:]
                - 2*(o @ value.transpose(1,2))).clamp_min_(0)
        importance = p.square() * (d+qr.square().sum(-1,keepdim=True)/d*dist)
        sums += importance.sum(0).reshape(len(readers),-1,n).sum(1)
        energies += o.square().sum((0,2)).reshape(len(readers),-1).sum(1)
    return sums / energies.clamp_min(1e-30)[:,None]


def write_proxy(q, k, v, lengths, support, drops):
    """Block means, centered write energy by state and writable query block."""
    s = (q @ k.transpose(1,2))*q.size(-1)**-0.5+lengths.log()
    p = s.masked_fill(~support,-torch.inf).softmax(-1)
    o = p @ v
    result = []
    for drop in drops:
        # Direct re-normalization stays stable for a near-unit mass deletion.
        reduced = s.masked_fill(~(support & ~drop),-torch.inf).softmax(-1) @ v
        result.append((reduced-o).square().sum((0,2)))
    return torch.stack(result)


def scores(w, p, drops, query, key, value, next_mask, joint_actions, group, readers):
    q,k,v = w.qkv
    weights = risk(query,key,value,next_mask,w.ids.to(w.dev),readers)
    write = sum(write_proxy(p._means(q[i:i+8]).index_select(1,p.blocks),p._means(k[i:i+8]),
                            p._means(v[i:i+8]),p.n,p.seen[i:i+8],drops[:,i:i+8])
                for i in range(0,len(q),8))
    # Original row map is deterministic and contains no implicit re-packing.
    dense = torch.zeros(3,len(p.source),device=w.dev).index_copy_(1,p.blocks,write)
    token = dense.index_select(1,w.ids.to(w.dev))
    normalized = torch.cat([torch.ones_like(weights[:1]),weights])
    g = (group[None,:,:]*normalized[:,None,:]) @ token.T
    # [1+roles, 4 groups, 3 states], no per-action state evaluation.
    total = g[:,torch.arange(4,device=w.dev),joint_actions-1].sum(-1)
    return torch.stack([total[0],total[1:].mean(0),total[1:].amax(0)])


def bench(fn,device,rep=7):
    times=[]
    for _ in range(rep):
        start=_now(device)
        result=fn()
        times.append((_now(device)-start)*1e3)
    return result,median(times[2:]),times[0]


def run(args, layer):
    from .chain_plan import Packer
    w,routes,_,protected,route_sha=load(args,layer)
    base=routes[layer]
    q,k,v=w.qkv
    old=terminal_budget.build(base,protected,w.layout,q,k)
    ref=old.mask_at((1,)*4)
    original=prepare(w,ref)
    def setup():
        p=chain_menu.prepare(base,protected,w.layout,w.dev)
        return p,Packer(p,chunk=w.chunk)
    (p,packer),setup_ms,init=bench(setup,w.dev)
    first,ok=p.device_levels(q,k)
    if not ok:
        raise RuntimeError("nonfinite mass")
    config=(2,)*4
    fast,compact_ms,_=bench(lambda:packer.pack(first,config),w.dev)
    def fresh():
        levels,flag=p.device_levels(q,k)
        plans=packer.pack(levels,config)
        if not flag:
            raise RuntimeError("invalid scores")
        return plans
    def original_path():
        return prepare(w,p.build(q,k).mask_at(config))
    costs=[]
    for i in range(9):
        t={}
        sequence=[("gpu",fresh),("cpu",original_path)]
        for name,fn in (sequence if i%2 else sequence[::-1]):
            start=_now(w.dev)
            plans=fn()
            t[name]=(_now(w.dev)-start)*1e3
        if i>=2:
            costs.append(t)
    for trial in (fast,fresh()):
        for (idx,a),(idx2,b) in zip(trial, original, strict=True):
            if (idx!=idx2 or a.metadata()!=b.metadata() or
                any(not torch.equal(getattr(a,name),getattr(b,name))
                    for name in ("row_indices","counts","row_ptr","col_indices"))):
                raise ValueError("different support or CSR order")
    if not torch.equal(attend(q,k,v,fast),attend(q,k,v,original)):
        raise ValueError("attention mismatch")
    _,_,query,key,value=project(w,base)
    drops=torch.cat(old.drops,dim=2).to(w.dev)
    grp=torch.zeros(4,len(w.ids))
    for i,r in enumerate(old.rows):
        grp[i,r]=1
    actions=torch.tensor(PANEL,device=w.dev)
    grp=grp.to(w.dev)
    readers=w.reader.reshape(2,-1)
    next_mask=w.next_mask.to(w.dev)
    def choose():
        return scores(w,p,drops,query,key,value,next_mask,actions,grp,readers)
    estimates,proxy_ms,_=bench(choose,w.dev)
    if not estimates.isfinite().all():
        raise RuntimeError("nonfinite proxy")
    record=dict(case=args.case,seed=args.seed,layer=layer,step=5,route_sha=route_sha,
                setup_ms=setup_ms,setup_first_ms=init,compact_ms=compact_ms,
                proxy_ms=proxy_ms,device=torch.cuda.get_device_name(),
                gpu_ms=median(x["gpu"] for x in costs),cpu_ms=median(x["cpu"] for x in costs),
                paired_ms=median(x["cpu"]-x["gpu"] for x in costs),
                choices=dict(zip(("centered","transport","transport_max"),estimates.argmin(-1).tolist())),
                cpu_gpu_match=True)
    out=args.output/(filename(args,layer)+".json")
    with out.open("x",encoding="utf8") as f:
        json.dump(record,f,allow_nan=False)
    print("device",layer,record["gpu_ms"],record["cpu_ms"],record["proxy_ms"],flush=True)


if __name__=="__main__":
    options=parser()
    options.add_argument("--second-capture",type=Path,default=None)
    args=options.parse_args()
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        runs=[(args.case,args.capture,args.seed)]
        if args.second_capture is not None:
            if args.case != "image_audio":
                raise ValueError("first capture must be image_audio for a two-source sweep")
            runs=[(case,cap,seed) for seed in (0,1) for case,cap in
                  (("image_audio",args.capture),("dancer_audio",args.second_capture))]
        for args.case,args.capture,args.seed in runs:
            for layer in args.layers:
                run(args,layer)
