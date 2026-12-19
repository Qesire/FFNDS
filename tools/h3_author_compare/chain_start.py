"""Repeat cost from CPU support and layout to a ready-to-run single mass CSR."""
import json
from pathlib import Path
from statistics import median
import torch
from . import chain_menu
from .chain_plan import Packer
from .chain_run import load
from .joint_runtime import _now
from .terminal_run import filename,parser,prepare,attend


def make(w,base,protected,mode):
    p=chain_menu.prepare(base,protected,w.layout,w.dev,stage_base=mode=="early")
    if mode=="host":
        return prepare(w,p.build(*w.qkv[:2]).mask_at((2,)*4))
    packer=Packer(p,chunk=w.chunk)
    first,ok=p.device_levels(*w.qkv[:2])
    result=packer.pack(first,(2,)*4)
    if not ok:
        raise ValueError("nonfinite mask score")
    return result


def run(args,layer):
    w,routes,_,protected,sha=load(args,layer)
    base=routes[layer]
    arms=("host","late","early")
    t={k:[] for k in arms}
    for rep in range(12):
        order=arms[rep%3:]+arms[:rep%3]
        for k in order:
            start=_now(w.dev)
            pack=make(w,base,protected,k)
            t[k].append((_now(w.dev)-start)*1000)
            del pack
    full={k:make(w,base,protected,k) for k in arms}
    ref=attend(*w.qkv,full["host"])
    for k in ("early","late"):
        for (i,got),(j,want) in zip(full[k],full["host"],strict=True):
            if i!=j or got.metadata()!=want.metadata() or any(
                not torch.equal(getattr(got,x),getattr(want,x))
                for x in ("counts","row_ptr","row_indices","col_indices")
            ):
                raise RuntimeError("route mismatch")
        if not torch.equal(ref,attend(*w.qkv,full[k])):
            raise RuntimeError("native attention mismatch")
    record=dict(case=args.case,seed=args.seed,layer=layer,step=5,route_sha=sha,
                device=torch.cuda.get_device_name(),full_match=True,
                first_ms={k:v[0] for k,v in t.items()},
                steady_ms={k:median(v[3:]) for k,v in t.items()},
                paired_ms={k:median(a-b for a,b in zip(t[k][3:],t["early"][3:],strict=True))
                           for k in ("host","late")})
    with (args.output/(filename(args,layer)+".json")).open("x",encoding="utf8") as f:
        json.dump(record,f,allow_nan=False)
    print("matched from mask",layer,record["steady_ms"],flush=True)


if __name__=="__main__":
    options=parser()
    options.add_argument("--second-capture",type=Path,required=True)
    args=options.parse_args()
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        cases=[("image_audio",args.capture),("dancer_audio",args.second_capture)]
        for args.seed in (0,1):
            for args.case,args.capture in cases:
                for layer in args.layers:
                    run(args,layer)
