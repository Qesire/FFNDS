"""Fit the two deployed J11 attention designs on paired native T2V calibration trajectories."""
import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import wraps
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch

from run_wan21_distill_pair import LAYERS, MODEL_SHA256, SHAPE, digest, init_pipeline
from transfer_calibration import AUDIT_LAYERS, BACKEND, CAL_ROWS, SEED, attention_geometry, register_capture, write_json


ROLES = {"high": ("OUT-ABS", "out_current"), "low": ("OUT-D", "out_delta")}
SOURCES = tuple(f"prompt_{ix+1:04d}" for ix in CAL_ROWS)


def tensor_sha(x):
    return sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_bytes())


def projection(old_fit):
    root = old_fit / "plan_assets"
    entry = load_json(root / "bases/manifest.json")["bases"]["P_v"]
    source = root / entry["path"]
    assert digest(source) == entry["sha256"]
    return torch.from_numpy(np.load(source, allow_pickle=False)[:, :64].copy()).float()


def panel(base):
    old_ids = load_json(base)["observer_ids"]
    probes = np.ravel_multi_index(np.unravel_index(old_ids, (21,29,52)), SHAPE)
    occupied = set(probes.tolist())
    spatial, temporal = [], []
    nt, ny, nx = SHAPE
    for origin in np.random.default_rng(80512867).permutation(nt*ny*nx):
        t,y,x = np.unravel_index(origin, SHAPE)
        if t == nt-1 or y == ny-1 or x == nx-1:
            continue
        a = int(origin)
        b = a + (1 if len(spatial)%4 == 0 else nx)
        c,d = a+ny*nx,b+ny*nx
        if occupied.intersection((a,b,c,d)):
            continue
        occupied.update((a,b,c,d))
        spatial.extend(((a,b),(c,d)))
        temporal.extend(((a,c),(b,d)))
        if len(occupied) == 512:
            break
    ids = np.array(sorted(occupied))
    p = np.searchsorted(ids, probes)
    h = np.setdiff1d(np.arange(512),p)
    assert len(occupied)==512 and len(h)==448 and len(spatial)==len(temporal)==224
    return dict(ids=ids.tolist(), probes=probes.tolist(), p=p.tolist(), h=h.tolist(),
                spatial=np.searchsorted(ids,spatial).tolist(), temporal=np.searchsorted(ids,temporal).tolist())


def endpoint(q,k,v,native,ids,support):
    """Original FP32 panel reduction; BF16 native output taken from the live trajectory."""
    qs = q.index_select(0,ids).transpose(0,1).float()
    keys, values = (x.transpose(0,1).float() for x in (k,v))
    scale = 128**-0.5
    full_lse, oracle = [], []
    for sub in qs.split(16,dim=1):
        score = (sub @ keys.transpose(1,2))*scale
        full_lse.append(score.logsumexp(-1))
        oracle.append(score.softmax(-1) @ values)
    full_lse, oracle = torch.cat(full_lse,1),torch.cat(oracle,1)
    actual = native.index_select(0,ids).reshape(512,40,128).transpose(0,1)
    assert float((oracle-actual.float()).norm()/oracle.norm()) < .006
    groups,counts = torch.unique_consecutive(ids//128,return_counts=True)
    heads = torch.arange(40,device=q.device)[:,None]
    offsets = torch.arange(128,device=q.device)
    selected,lse = [],[]
    start = 0
    for group,count in zip(groups.tolist(),counts.tolist()):
        indices = (support[:,group,:,None]*128+offsets).flatten(1)
        valid = indices < len(k)
        safe = indices.clamp_max(len(k)-1).long()
        score = (qs[:,start:start+count] @ keys[heads,safe].transpose(1,2))*scale
        score.masked_fill_(~valid[:,None,:],float("-inf"))
        lse.append(score.logsumexp(-1))
        selected.append((score.softmax(-1) @ values[heads,safe]).bfloat16())
        start += count
    diff = torch.cat(lse,1)-full_lse
    assert torch.isfinite(diff).all() and float(diff.max()) <= 5.1e-5
    return dict(native=actual, selected=torch.cat(selected,1), rho=-diff.expm1().unsqueeze(-1),
                noise=oracle-actual.float())


class Capture:
    def __init__(self, args):
        self.out = args.out/args.background
        self.out.mkdir(parents=True,exist_ok=True)
        self.panel = panel(args.old_base)
        write_json(self.out/"panel.json",self.panel)
        self.ids = torch.tensor(self.panel["ids"],device="cuda")
        self.pv = projection(args.old_fit).cuda()
        online = attention_geometry()
        self.router = online.OnlineAttention.__new__(online.OnlineAttention)
        self.weights = {}
        self.sites = []
        self.anchors = {}
        self.pending = None
        self.calls = 0

    @contextmanager
    def bind_metadata(self, owner):
        reals = owner.infer_self_attn,owner.infer_cross_attn

        @wraps(reals[0])
        def self_attn(model, phase, *args, **kwargs):
            layer = int(model.block_idx)
            if layer in AUDIT_LAYERS and layer not in self.weights:
                assert not phase.self_attn_o.has_lora_branch
                w = phase.self_attn_o._get_actual_weight()
                assert w.shape==(5120,5120) and w.dtype==torch.bfloat16
                path = self.out/f"weight_{layer:02}.pt"
                torch.save(w.detach().cpu().contiguous(),path)
                self.weights[layer] = dict(file=path.name,sha256=digest(path),tensor_sha256=tensor_sha(w))
            return reals[0](model,phase,*args,**kwargs)

        @wraps(reals[1])
        def cross_attn(model,phase,x,context,y_out,gate_msa):
            if self.pending is not None:
                step,layer,data = self.pending
                assert (step,layer)==(int(model.scheduler.step_index),int(model.block_idx))
                assert gate_msa.numel()==5120
                data["gate"] = gate_msa.detach().reshape(5120).float().cpu()
                role = ("high","low")[step//2]
                path = self.out/f"{self.source}_{role}_{layer:02}.pt"
                torch.save(data,path)
                self.sites.append(dict(source=self.source,role=role,layer=layer,file=path.name,sha256=digest(path)))
                self.pending = None
            return reals[1](model,phase,x,context,y_out,gate_msa)

        owner.infer_self_attn,owner.infer_cross_attn = self_attn,cross_attn
        try:
            yield
        finally:
            owner.infer_self_attn,owner.infer_cross_attn = reals

    def observe(self,step,layer,q,k,v,native):
        assert (step,layer)==divmod(self.calls,LAYERS) and self.pending is None
        self.calls+=1
        if layer not in AUDIT_LAYERS:
            return
        if step%2==0:
            _,support = self.router.route(q,k)
            field = endpoint(q,k,v,native,self.ids,support)
            sel,rho = field["selected"].float(),field["rho"]
            self.anchors[layer] = (support, rho, (field["native"].float()-(1-rho)*sel).bfloat16(), sel@self.pv)
            return
        support,rho,u0,old_feature = self.anchors.pop(layer)
        field = endpoint(q,k,v,native,self.ids,support)
        sel = field["selected"].float()
        data=dict(native=field["native"],selected=field["selected"],anchor=(1-rho)*sel+u0.float(),
                  feature=sel@self.pv,old_feature=old_feature,noise=field["noise"])
        self.pending=(step,layer,{key:value.cpu().contiguous() for key,value in data.items()})


def wide_port(cal,probes,out):
    import exact_port
    from fourstep_hit import make_hit

    path = cal/"FFN_PARAMS.json"
    record = load_json(path)
    assert record["checkpoint_sha256"]==MODEL_SHA256 and record["status"]=="PASS"
    for name,entry in record["sites"].items():
        rel = Path("params")/name[:-2]/(name[-2:]+".pt")
        assert Path(entry["path"]) == Path("calibration")/rel
        entry["path"]=str((cal/rel).resolve())
    resolved=out/"wide_params.json"
    write_json(resolved,record)
    loader=exact_port.site_loader(dict(cal_manifest=dict(path=str(resolved),sha256=digest(resolved)),
                                       active_sites=list(record["sites"])))
    # Resident anchor W2 returns its native BF16 tensor and copies into the historical slot.
    # The production direct-store optimization elides this bit-preserving copy.
    port=exact_port.ResidentPort(loader,probes,exact_port.prepare,make_hit(8192,reuse_base=True),
                                 grid=SHAPE,reserve_bytes=3*2**30)
    port.mode="fast512"
    return port


def capture(args):
    from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer
    state=Capture(args)
    register_capture(state)
    pipe,_,hashes=init_pipeline(args.base,args.checkpoint,args.official,BACKEND)
    ffn = wide_port(args.ffn_cal,state.panel["probes"],state.out) if args.background=="wide8192" else None
    prompts=load_json(args.prompts)
    sources={}
    scheduler=pipe.runner.scheduler
    original=scheduler.step_post
    def track():
        before=int(scheduler.step_index)
        if before==0:
            trace["initial_sha256"]=tensor_sha(scheduler.latents)
        result=original()
        trace["step_after_sha256"].append(tensor_sha(scheduler.latents))
        return result
    scheduler.step_post=track
    try:
        with state.bind_metadata(WanTransformerInfer):
            for ix,src in zip(CAL_ROWS,SOURCES):
                state.source,state.calls=src,0
                scheduler.generator=None
                trace = dict(step_after_sha256=[],seed=SEED,prompt_sha256=sha256(prompts[ix]["prompt"].encode()).hexdigest())
                with ffn.trajectory() if ffn else nullcontext(), ffn.bind(WanTransformerInfer,hashes["WanTransformerInfer"]) if ffn else nullcontext():
                    pipe.generate(seed=SEED,prompt=prompts[ix]["prompt"],return_result_tensor=True)
                assert state.calls==160 and state.pending is None and not state.anchors
                assert len(trace["step_after_sha256"])==4 and trace["initial_sha256"]
                if ffn:
                    assert ffn.counters["anchors"]==ffn.counters["hits"]==80
                    trace["ffn"]=dict(ffn.counters,hit_tile_rows=8192,cache_dtype="BF16")
                sources[src]=trace
                print("T2V_ATTN_CAPTURED",args.background,src,flush=True)
    finally:
        scheduler.step_post=original
    assert len(state.sites)==24 and len(state.weights)==4
    write_json(state.out/"capture.json",dict(status="PASS",background=args.background,sources=sources,sites=state.sites,
        weights=state.weights,grid=SHAPE,checkpoint_sha256=MODEL_SHA256,panel_sha256=digest(state.out/"panel.json"),
        matrix_sha256=tensor_sha(state.pv),ffn_manifest_sha256=digest(args.ffn_cal/"FFN_PARAMS.json") if ffn else None))


def training_stats(sites):
    records=defaultdict(list)
    for meta,path,_ in sites:
        data=torch.load(path,map_location="cuda",weights_only=True)
        f=data["feature"] if meta["role"]=="high" else data["feature"]-data["old_feature"]
        f=f.reshape(-1,64).double()
        innovation=data["native"].float()-data["anchor"]
        records[meta["source"]].append(((f.T@f)/len(f),float(innovation.square().mean(dtype=torch.float64))))
    return records


def transform(stats,sources):
    gram=torch.stack([torch.stack([x[0] for x in stats[s]]).mean(0) for s in sources]).mean(0)
    rms=gram.diag().clamp_min(0).sqrt()
    inv=torch.where(rms>0,rms.reciprocal(),0)
    eig,vec=torch.linalg.eigh(inv[:,None]*gram*inv[None,:])
    v=vec[:,-31:].flip(1)
    sign=v[v.abs().argmax(0),torch.arange(31,device=v.device)].sign()
    basis=(inv[:,None]*v*sign[None,:]).float()
    scale=math.sqrt(mean(mean(x[1] for x in stats[s]) for s in sources))*math.sqrt(128)
    assert scale>0 and torch.isfinite(basis).all()
    return basis,scale,eig.flip(0).cpu().tolist()


def cv_site(meta,path,w,index,basis,scale):
    from attention_panel_fit import GRID,apply_transform,optimality,schur_fit
    d=torch.load(path,map_location="cuda",weights_only=True)
    if meta["role"]=="high":
        base=d["selected"].float()
        x=apply_transform(d["feature"],basis)
    else:
        base=d["anchor"]
        delta=(d["feature"]@basis).bfloat16().float()-(d["old_feature"]@basis).bfloat16().float()
        x=torch.cat((torch.ones_like(delta[...,:1]),delta),dim=-1)
    native=d["native"].float()
    def energies(error):
        downstream=(error.transpose(0,1).reshape(512,5120)@w)*d["gate"]
        return {name:float(rows.square().sum(dtype=torch.float64)) for name,rows in (
            ("point",downstream[index.h]),("spatial",downstream[index.spatial[:,0]]-downstream[index.spatial[:,1]]),
            ("temporal",downstream[index.temporal[:,0]]-downstream[index.temporal[:,1]]))}
    selected=energies(d["selected"].float()-native)
    noise=energies(d["noise"])
    eligible=selected["point"]>noise["point"]
    row=dict(source=meta["source"],layer=meta["layer"],background=meta["background"],selected=selected,
             numerical_floor=noise,eligible=eligible,trials={})
    if eligible:
        xp=x.index_select(1,index.p)
        target=((native-base)/scale).index_select(1,index.p)
        for lam in GRID:
            ridge=len(index.p)*lam
            coeff,_,_=schur_fit(xp,target,None,None,ridge)
            residual=optimality(xp,target,None,None,coeff,None,0,ridge)
            pred=base+((x@coeff)*scale).float()
            metrics=energies(pred-native)
            assert residual<.02 and all(math.isfinite(v) for v in metrics.values())
            row["trials"][str(lam)]=dict(normalized_point=metrics["point"]/selected["point"],
                    energies=metrics,optimality_relative=residual)
    return row


def fit(args):
    from attention_panel_fit import GRID
    roots={"Dense":args.dense_root,"wide8192":args.wide_root}
    caps={bg:load_json(root/"capture.json") for bg,root in roots.items()}
    for bg,cap in caps.items():
        assert cap["status"]=="PASS" and cap["background"]==bg and cap["checkpoint_sha256"]==MODEL_SHA256
        assert cap["panel_sha256"]==digest(roots[bg]/"panel.json") and len(cap["sites"])==24
        assert set(cap["sources"])==set(SOURCES)
    dense,wide=caps.values()
    assert dense["ffn_manifest_sha256"] is None and wide["ffn_manifest_sha256"]
    for src in SOURCES:
        a,b=dense["sources"][src],wide["sources"][src]
        assert a["initial_sha256"]==b["initial_sha256"] and a["step_after_sha256"][0]==b["step_after_sha256"][0]
        assert a["prompt_sha256"]==b["prompt_sha256"] and a["seed"]==b["seed"]==SEED
    pv=projection(args.old_fit)
    assert dense["matrix_sha256"]==wide["matrix_sha256"]==tensor_sha(pv)
    assert dense["panel_sha256"]==wide["panel_sha256"]
    panel_info=load_json(args.dense_root/"panel.json")
    index=SimpleNamespace(**{k:torch.tensor(panel_info[k],device="cuda") for k in ("h","p","spatial","temporal")})
    sites=defaultdict(list)
    weights={}
    for bg,root in roots.items():
        for layer in AUDIT_LAYERS:
            ref=caps[bg]["weights"][str(layer)]
            path=root/ref["file"]
            assert digest(path)==ref["sha256"] and ref["tensor_sha256"]==dense["weights"][str(layer)]["tensor_sha256"]
            if layer not in weights:
                weights[layer]=torch.load(path,map_location="cuda",weights_only=True).float()
        for meta in caps[bg]["sites"]:
            path=root/meta["file"]
            assert digest(path)==meta["sha256"]
            sites[meta["role"]].append((dict(meta,background=bg),path,weights[meta["layer"]]))
    result={}
    sealed=dict(probes=torch.tensor(panel_info["probes"]),P_v=pv)
    for role,(arm,_) in ROLES.items():
        seen={(m["source"],m["background"],m["layer"]) for m,_,_ in sites[role]}
        assert seen=={(s,b,l) for s in SOURCES for b in roots for l in AUDIT_LAYERS}
        stats=training_stats(sites[role])
        folds={}
        for held in SOURCES:
            train=[s for s in SOURCES if s!=held]
            basis,scale,_=transform(stats,train)
            rows=[cv_site(meta,path,w,index,basis,scale) for meta,path,w in sites[role] if meta["source"]==held]
            use=[row for row in rows if row["eligible"]]
            assert len(rows)==8 and use
            folds[held]=dict(training_sources=train,basis_sha256=tensor_sha(basis),output_scale=scale,rows=rows,
                eligible_sites=len(use),mean_normalized_point={str(lam):mean(
                    row["trials"][str(lam)]["normalized_point"] for row in use) for lam in GRID})
        scores=[dict(lambda_value=lam,mean_SP_normalized_point=mean(
            folds[s]["mean_normalized_point"][str(lam)] for s in SOURCES)) for lam in GRID]
        chosen=min(scores,key=lambda v:(v["mean_SP_normalized_point"],v["lambda_value"]))["lambda_value"]
        basis,scale,eig=transform(stats,SOURCES)
        sealed[role]=dict(basis=basis.cpu(),lambda_value=chosen,output_scale=scale)
        result[role]=dict(arm=arm,lambda_value=chosen,output_scale=scale,folds=folds,scores=scores,
                          basis_sha256=tensor_sha(basis),standardized_gram_eigenvalues=eig,site_count=len(seen))
    args.out.mkdir(exist_ok=True,parents=True)
    temp=args.out/"attention.pt.tmp"
    torch.save(sealed,temp)
    temp.replace(args.out/"attention.pt")
    write_json(args.out/"attention_fit.json",dict(status="PASS",roles=result,sources=list(SOURCES),
        attention_sha256=digest(args.out/"attention.pt"),panel_sha256=dense["panel_sha256"],matrix_sha256=tensor_sha(pv),
        capture_sha256={bg:digest(root/"capture.json") for bg,root in roots.items()},
        low_fit_baseline="I2V original BF16 raw anchor; deployment retains mass-centered C128 transport",
        objective="equal-source LOSO mean H448 SP-normalized post-projection/gate point SSE, alpha=64*lambda"))
    print("T2V_ATTN_FIT_SEALED",{r:v["lambda_value"] for r,v in result.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="phase",required=True)
    cap=commands.add_parser("capture")
    cap.add_argument("--background",choices=("Dense","wide8192"),required=True)
    cap.add_argument("--ffn-cal",type=Path)
    for name in ("out","base","checkpoint","official","prompts","old-base","old-fit"):
        cap.add_argument("--"+name,type=Path,required=True)
    fitting=commands.add_parser("fit")
    for name in ("out","dense-root","wide-root","old-fit"):
        fitting.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.inference_mode():
        (capture if args.phase=="capture" else fit)(args)
