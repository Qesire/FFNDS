"""Aggregate only. Never export windows, actions, file receipts or model tensors."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import median
from .joint_analysis import _spearman

ROLES = ("audio","video")
POLICIES = ("mass","write","actor","joint","add","bound","key_only","value_only","chain","block")
ARMS = ("light","mass","heavy","open")
PATHS = ("return_other","self_kv","key_value")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def span(xs):
    values = [x for x in xs if x is not None]
    return [min(values),median(values),max(values)] if values else None


def mean_loss(d):
    return (d["audio"]+d["video"])/2


def summary(chosen, mass):
    def loss(x, r):
        return x[r] if r in ROLES else mean_loss(x)
    def rel(r):
        return 1-sum(loss(x,r) for x in chosen)/sum(loss(x,r) for x in mass)
    check(len(chosen)==len(mass)>0, "unpaired")
    pairs = list(zip(chosen,mass))
    return dict(
        pooled={r:rel(r) for r in (*ROLES,"mean")},
        role_l2={r:span(sqrt(x[r]) for x in chosen) for r in ROLES},
        both=sum(all(x[r]<b[r] for r in ROLES) for x,b in pairs),
        wins=sum(mean_loss(x)<mean_loss(b) for x,b in pairs),
        within=sum(x["audio"]<=0.04**2 and x["video"]<=0.02**2 for x in chosen),
        median_reduction=median(1-mean_loss(x)/mean_loss(b) for x,b in pairs),
    )


def readers(rows):
    result={}
    for suffix in ("m5","dense"):
        block=[x[suffix] for x in rows]
        methods=[x["methods"] for x in block]
        out={}
        for name in methods[0]:
            values=[x[name] for x in methods]
            data=summary([x["loss"] for x in values], [x["mass"]["loss"] for x in methods])
            data["rho"]=span(x["rho"] for x in values)
            out[name]=data
        diagnostics={}
        for r in ROLES:
            items=[x["composition"][r] for x in block]
            diagnostics[r]={key: span(x[key] for x in items) for key in ("cos","amplitude_ratio","relative_l2","alpha")}
            diagnostics[r]["better_than_zero"]=sum(x["beats_zero"] for x in items)
        result[suffix]=dict(methods=out,composition=diagnostics)
    return result


def label(i):
    return "mass" if i==0 else f"a{i}"


def verify(row):
    costs=row["costs"]
    check(row["step"]==5 and row["reader_count"]==24 and row["actions"]==len(row["candidates"])==16,
          "wrong rollout")
    check(row["fp32_max"]<1e-3 and row["den_min"]>0,"unsafe decomposition")
    check(costs["mass"]==costs["chain"]==costs["joint"],"costs differ")
    for key in ("tiles","pairs"):
        check(costs["base"][key]>costs["light"][key]>costs["mass"][key]>costs["heavy"][key],
              "non-monotone dose")
    check(len(row["actual"])==26, "wrong number of real suffix arms")
    for i in range(16):
        check(all(row["actual"][label(i)][r]>0 for r in ROLES),"invalid action loss")
    check(row["choices"]["mass"]==0 and set(row["choices"])==set(POLICIES),"invalid choices")
    check(all(0<=j<16 for j in row["choices"].values()),"invalid index")
    check(row["actual"]["base"]==dict(audio=0,video=0),"nonzero baseline")
    json.dumps(row,allow_nan=False)


def gpu(rows):
    check(rows,"empty set")
    for row in rows:
        verify(row)
    selected={}
    reference=[x["actual"]["mass"] for x in rows]
    for policy in (*POLICIES,"oracle"):
        ids=[]
        for x in rows:
            ids.append(min(range(16),key=lambda i:mean_loss(x["actual"][label(i)]))
                       if policy=="oracle" else x["choices"][policy])
        data=summary([x["actual"][label(i)] for x,i in zip(rows,ids)],reference)
        data["changed"]=sum(i!=0 for i in ids)
        data["mean_rank"]=sum(1+sum(mean_loss(x["actual"][label(j)])<mean_loss(x["actual"][label(i)])
                                    for j in range(16)) for x,i in zip(rows,ids))/len(rows)
        selected[policy]=data
    paths={}
    for path in PATHS:
        paths[path]={r:{k:span(x["paths"][r][path][k] for x in rows)
                        for k in rows[0]["paths"][r][path]} for r in ROLES}
    def ratio(a,b):
        return sum(x["costs"][a][b] for x in rows)/sum(x["costs"]["base"][b] for x in rows)
    doses={}
    for arm in (*ARMS,"joint","chain"):
        timing=[x["timing"] for x in rows]
        data=dict(
            fractions={k:1-ratio(arm,k) for k in ("tiles","pairs")},
            vs_base_ms=span(t["vs_base_ms"][arm] for t in timing),
            vs_mass_ms=span(t["vs_mass_ms"][arm] for t in timing),
        )
        if arm in ARMS:
            data["quality"]=summary([x["actual"][arm] for x in rows],reference)
        doses[arm]=data
    coeffs={}
    for x in rows:
        for key,val in x["timing"].items():
            if isinstance(val,(int,float)):
                coeffs.setdefault(key,[]).append(val)
    causal_levels={k:{r:span(sqrt(x["actual"][k][r]) for x in rows) for r in ROLES}
                   for k in ("mass","return","other","self","kv","key","value")}
    gap=[abs(c["joint"][r]-c["add"][r])/max(c["joint"][r],1e-30)
         for x in rows for c in x["candidates"] for r in ROLES]
    ranking={}
    for key in ("joint","add","bound","block","actor","write"):
        def scalar(z):
            return z[key] if key in ("actor","write") else mean_loss(z[key])
        ranking[key]=span(_spearman([scalar(c) for c in x["candidates"]],
                                    [mean_loss(x["actual"][label(i)]) for i in range(16)]) for x in rows)
    duplicate=[x["timing"]["vs_mass_ms"]["chain"] for x in rows if x["choices"]["chain"]==0]
    feasible=[sum(x["actual"][label(j)]["audio"]<=.04**2 and
                  x["actual"][label(j)]["video"]<=.02**2 for j in range(16)) for x in rows]
    joint_vs_write=summary([x["actual"][label(x["choices"]["joint"])] for x in rows],
                           [x["actual"][label(x["choices"]["write"])] for x in rows])
    return dict(n=len(rows),methods=selected,paths=paths,terminal_l2=causal_levels,doses=doses,
                feasible_actions=sum(feasible),windows_any_feasible=sum(v>0 for v in feasible),
                joint_vs_write=joint_vs_write,
                timings={k:span(v) for k,v in coeffs.items()},
                mass_after_positive=sum(x["timing"]["after_rank_plan_22_ms"]>0 for x in rows),
                mass_base_ms=span(x["timing"]["kernel_ms"]["base"] for x in rows),
                open_guard_tiles=span(x["open_removed_guard_tiles"] for x in rows),
                joint_add_same=sum(x["choices"]["joint"]==x["choices"]["add"] for x in rows),
                joint_bound_same=sum(x["choices"]["joint"]==x["choices"]["bound"] for x in rows),
                joint_add_rel_score_gap=span(gap),rank_spearman=ranking,
                repeated_mass_control_ms=span(duplicate),
                checks={k:span(x[k] for x in rows) for k in
                        ("fp32_max","key_value_gap","den_min","native_delta_relative_gap","peak_gb")})


def device_stats(items):
    out={}
    base=[x["actual"]["mass"] for x,t in items]
    for mode in ("centered","transport","transport_max"):
        out[mode]=summary([x["actual"][label(t["choices"][mode])] for x,t in items],base)
        out[mode]["changed"]=sum(t["choices"][mode]!=0 for x,t in items)
    elapsed={k:span(t[k] for x,t in items) for k in
             ("gpu_ms","cpu_ms","paired_ms","compact_ms","setup_ms","setup_first_ms","proxy_ms")}
    savings=[22*x["timing"]["vs_base_ms"]["mass"] for x,t in items]
    headroom=[(s-t["gpu_ms"],s-t["gpu_ms"]-t["setup_ms"],s-t["gpu_ms"]-t["setup_first_ms"],
               s-t["gpu_ms"]-t["setup_ms"]-t["proxy_ms"]) for s,(x,t) in zip(savings,items)]
    net={}
    for k,values in zip(("prepared","warm_setup","first_setup","with_proxy_lower_cost"),
                        zip(*headroom),strict=True):
        net[k]=dict(ms=span(values),positive=sum(v>0 for v in values))
    return dict(n=len(items),scores=out,times=elapsed,headroom_22=net,
                cpu_over_gpu=span(t["cpu_ms"]/t["gpu_ms"] for x,t in items),
                warm_uses_to_break_even=span((t["gpu_ms"]+t["setup_ms"])/x["timing"]["vs_base_ms"]["mass"]
                    for x,t in items if x["timing"]["vs_base_ms"]["mass"]>0))


def start_stats(rows, extra):
    index={(x["case"],x["seed"],x["layer"]):x for x in extra}
    check(len(index)==len(rows)==len(extra),"incomplete setup benchmark")
    paired=[]
    for x in rows:
        obs=index[(x["case"],x["seed"],x["layer"])]
        check(obs["route_sha"]==x["route_sha"] and obs["device"]==x["device"]
              and obs["step"]==5 and obs["full_match"],"invalid setup benchmark")
        check(all(t>0 for t in obs["steady_ms"].values()),"invalid construction time")
        paired.append((x["timing"]["vs_base_ms"]["mass"],obs))
    result={}
    for name in ("host","late","early"):
        arm=dict(first_ms=span(t["first_ms"][name] for _,t in paired),
                 steady_ms=span(t["steady_ms"][name] for _,t in paired))
        if name!="early":
            arm["paired_saving_ms"]=span(t["paired_ms"][name] for _,t in paired)
            arm["over_early"]=span(t["steady_ms"][name]/t["steady_ms"]["early"] for _,t in paired)
        for key in ("first_ms","steady_ms"):
            margin=[s*22-t[key][name] for s,t in paired]
            arm[key+"_net22"]=dict(ms=span(margin),positive=sum(x>0 for x in margin))
        arm["break_even_uses"]=span(t["steady_ms"][name]/s for s,t in paired if s>0)
        arm["positive_and_within"]=sum(
            (s*22>t["steady_ms"][name]) and x["actual"]["mass"]["audio"]<=.04**2
            and x["actual"]["mass"]["video"]<=.02**2 for x,(s,t) in zip(rows,paired))
        result[name]=arm
    return result


def build(cpu, rows, device, startup=None):
    old = cpu["windows"]
    check(cpu["schema"]==1 and len(old)==6,"reader analysis requires six windows")
    key=lambda x:(x["case"],x["seed"],x["layer"])
    inv={key(x):x for x in old}
    unique={key(x) for x in rows}
    sources={x["case"] for x in rows}
    check(len(rows)==8 and len(unique)==8 and len(sources)==2 and
          unique=={(s,i,l) for s in sources for i in (0,1) for l in (24,36)},"incomplete H3 panel")
    fresh=[x for x in rows if x["seed"]==1 and x["layer"]==24]
    prev=[x for x in rows if key(x) in inv]
    check(len(prev)==6 and not any(key(x) in inv for x in fresh),"wrong historical panel")
    lookup={key(x):x for x in device}
    check(len(device)==len(lookup)==8 and unique==set(lookup),"unpaired device costs")
    for x in rows:
        obs=lookup[key(x)]
        check(obs["route_sha"]==x["route_sha"] and obs["cpu_gpu_match"] and
              obs["device"]==x["device"] and obs["step"]==x["step"],"invalid device comparison")
        check(all(0<=j<16 for j in obs["choices"].values()),"invalid proxy index")
    for case in sources:
        for seed in (0,1):
            xs = [x for x in rows if x["case"]==case and x["seed"]==seed]
            check(len(set(x["route_sha"] for x in xs))==1,"different routes for one source")
        for layer in (24,36):
            xs = [x for x in rows if x["case"]==case and x["layer"]==layer]
            for field in ("route_sha","source_sha"):
                check(len(set(x[field] for x in xs))==2,"identical seeds")
    gaps=[]
    for x in prev:
        for role in ROLES:
            new=x["actual"]["mass"][role]
            old_loss=inv[key(x)]["m5"]["methods"]["mass"]["loss"][role]
            gaps.append(abs(new-old_loss)/old_loss)
    return dict(schema=1, input_sources=len(sources), step=5, devices=sorted(set(x["device"] for x in rows)),
                complete_plan=start_stats(rows,startup) if startup else None,
                ranges="min, median, max",units="Ratios as fractions. Loss reductions use pooled normalized squared velocity errors. Positive is better. Timings in ms except suffix_s. Frozen suffix unless stated.",
                archived_mass_max_rel_difference=max(gaps), reader_coverage=readers(old),
                historical=gpu(prev), new_windows=gpu(fresh), all=gpu(rows),
                device={name:device_stats([(x,lookup[key(x)]) for x in subset]) for name,subset in
                        (("all",rows),("historical",prev),("new_windows",fresh))})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",type=Path,required=True)
    p.add_argument("--device",type=Path,required=True)
    p.add_argument("--startup",type=Path,required=True)
    p.add_argument("--folders",nargs="+",type=Path,required=True)
    args=p.parse_args()
    def load(path):
        return json.loads(path.read_bytes())
    records=[load(f) for d in args.folders for f in sorted(d.glob("*-[01]-[23][46].json"))]
    device=[load(f) for f in sorted(args.device.glob("*-[01]-[23][46].json"))]
    startup=[load(f) for f in sorted(args.startup.glob("*-[01]-[23][46].json"))]
    check(len(startup)==8, "missing complete-plan measurements")
    print(json.dumps(build(load(args.cpu),records,device,startup),ensure_ascii=False,allow_nan=False,indent=2))
