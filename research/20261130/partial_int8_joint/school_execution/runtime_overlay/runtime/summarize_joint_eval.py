"""Reuse the frozen paired bootstrap and CI rules for J/M, J/D and factorial contrasts."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
from types import FunctionType
import numpy as np

from combo_runtime import HERE, digest, load_snapshot, verify_bundle
from eval_common import ARMS, DIMS, MAIN_ONLY, read, require, save, selection_sha

COMPARISONS=(("J11","M00"),("J11","D4"))
if not MAIN_ONLY:
    COMPARISONS+=(("F10","M00"),("A01","M00"),("J11","F10"),("J11","A01"))
PRIMARY=("J11/M00","J11/D4")


def helpers():
    original=load_snapshot("summarize_medium_eval")
    namespace=dict(original.__dict__,ARMS=ARMS,COMPARISONS=COMPARISONS)
    adapted={name:FunctionType(getattr(original,name).__code__,namespace,name,
                              getattr(original,name).__defaults__,getattr(original,name).__closure__)
             for name in ("quality_summary","descriptive_pairs","inspect_metric_rows","available_pairs")}
    return original,adapted


def timing_summary(run,cohort,rng):
    """Names only are mapped; the existing timing estimator runs unchanged."""
    original=load_snapshot("summarize_medium_eval")
    require(run["status"] == "COMPLETE" and run["phase"] == "timing","Incomplete formal timing run")
    aliases={"D4":"dense","M00":"wide8192","J11":"centered"}
    reverse={v:k for k,v in aliases.items()}
    mapped=dict(run,timing=[dict(r,arms={aliases[a]:w for a,w in r["arms"].items()}) for r in run["timing"]])
    for row in run["timing"]:
        for arm,output in row["arms"].items():
            require(output["execution_flags"]["codec_hashing"] is False, "Codec hashing entered timing")
            if arm != "D4":
                require(output["record"]["counters"]["new_packed_sites"] == 0,"Lazy preparation entered formal timing")
    value=original.summarize_timing(mapped,cohort,rng)
    def names(item):
        if isinstance(item,dict):
            return {"/".join(reverse.get(s,s) for s in k.split("/")):names(v) for k,v in item.items()}
        if isinstance(item,list):
            return [names(v) for v in item]
        return item
    value=names(value)
    value.update(warmup_requests=run["requests"]["warmup"],setup=run["setup"],
                 actual_generation_requests=run["total_generation_requests"],
                 main_history_memory_scope="formal process peaks are descriptive; use isolated peak receipts for peak comparisons")
    return value


def summarize(binding,scores_dir,binding_sha):
    original,f=helpers()
    ids=binding["sources"]
    people=binding["records"]
    require(len(ids)==50 and ids==[r["source"] for r in people],"Expected frozen fifty-source order")
    require(Counter(r["stratum"] for r in people)==original.EXPECTED_STRATA,"Changed strata")
    rng=np.random.default_rng(original.SEED)
    indices=original.paired_indices([r["stratum"] for r in people],rng)
    result=dict(schema="FFNDS_PARTIAL_INT8_JOINT_SUMMARY_V1",status="SCORING_INCOMPLETE",
        evaluation_mode="CUSTOM_PAIRED",study_design="MATCHED_EXTENSION_EXPOSED_COHORT",
        binding_sha256=binding_sha,scorer_sha256=digest(__file__),source_count=50,seed=42,
        original_summary_sha256=digest(HERE/"source/summarize_medium_eval.py"),
        bootstrap=dict(replicates=original.REPLICATES,seed=original.SEED,unit="paired_source_cluster_within_17_16_17_strata",
                       interval="two_sided_95_percentile_pointwise",shared_draws_all_arms_dimensions=True),
        study_noninferiority_margin=original.MARGIN,score_range=dict(expected=[0,1],numerical_tolerance=original.RANGE_EPSILON,clamp=False),
        decision_numerical_tolerance=original.DECISION_EPSILON,dimensions={},primary_verdicts={},
        reused_score_provenance=binding["reused_score_provenance"],human_review_status="NOT_REVIEWED")
    decisions={key:[] for key in PRIMARY}
    for dim in DIMS:
        path=Path(scores_dir)/(dim+".json")
        combined=dict(arms=dict(binding.get("reused_scores",{}).get(dim,{})))
        data=None
        if path.exists():
            data=read(path)
            require(data["dimension"]==dim and data["binding_sha256"]==binding_sha,"Score/binding mismatch: "+dim)
            require(data["scope_sha256"]==binding["metric_scope_sha256"] and data["evaluator_sha256"]==binding["evaluator_sha256"],
                    "Score context mismatch: "+dim)
            require(set(data["arms"])==set(binding["arms"]),"Unexpected scorer arms")
            require(not set(combined["arms"]) & set(data["arms"]),"Refusing to overwrite reused scores")
            combined["arms"].update(data["arms"])
        lookup,audit,missing,invalid=f["inspect_metric_rows"](combined,ids)
        common=dict(planned_n=50,actual_n_by_arm={a:audit[a]["n_rows"] for a in ARMS},
                    valid_n_by_arm={a:audit[a]["n_valid"] for a in ARMS},score_audit=audit,
                    missing_source_ids_by_arm=missing,invalid_score_source_ids_by_arm=invalid,
                    raw_score_sha256=digest(path) if path.exists() else None)
        if any(invalid.values()) or any(missing.values()):
            attempt_path=Path(scores_dir)/"attempts"/(dim+".json")
            attempt=read(attempt_path) if attempt_path.exists() else None
            if attempt:
                require(attempt["binding_sha256"]==binding_sha,"Score attempt belongs to another binding")
            status=("ERROR" if any(invalid.values()) or (attempt and attempt["status"]=="ERROR") else
                    "NOT_RUN" if data is None and attempt is None else "INCOMPLETE")
            result["dimensions"][dim]=dict(common,status=status,scoring_attempt=attempt,
                available_paired_comparisons=f["available_pairs"](lookup,ids),noninferiority="INCONCLUSIVE")
            for key in PRIMARY:
                decisions[key].append("INCONCLUSIVE")
            continue
        scores={a:np.asarray([lookup[a][sid] for sid in ids],dtype=float) for a in ARMS}
        table=f["quality_summary"](scores,indices)
        by_source=[dict(source_id=sid,source_cluster_id=people[i]["source_cluster_id"],stratum=people[i]["stratum"],
            scores={a:float(scores[a][i]) for a in ARMS},
            delta={a+"/"+b:float(scores[a][i]-scores[b][i]) for a,b in COMPARISONS})
            for i,sid in enumerate(ids)]
        result["dimensions"][dim]=dict(common,status="COMPLETE",comparisons=table,sources=ids,
            source_scores={a:scores[a].tolist() for a in ARMS},sourcewise=by_source,
            by_stratum={s:dict(n_source_clusters=n,comparisons=f["descriptive_pairs"](scores,
                np.asarray([i for i,r in enumerate(people) if r["stratum"]==s],dtype=int))) for s,n in original.EXPECTED_STRATA.items()},
            original_tag_subset=dict(quality_decision_role="descriptive_custom_input_subset_not_official_total",comparisons=
                f["descriptive_pairs"](scores,np.asarray([i for i,r in enumerate(people) if dim in r["original_dimension_tags"]],dtype=int))))
        if not MAIN_ONLY:
            interaction=scores["J11"]-scores["F10"]-scores["A01"]+scores["M00"]
            lo,hi=np.quantile(interaction[indices].mean(1),[.025,.975])
            for row,value in zip(by_source,interaction):
                row["interaction"]=float(value)
            result["dimensions"][dim]["interaction"]=dict(
                formula="J11-F10-A01+M00",mean=float(interaction.mean()),
                mean_percentage_points=float(interaction.mean()*100),ci95=[float(lo),float(hi)],n=50,
                interpretation="metric-level nonadditivity; no noninferiority verdict or unique physical mechanism follows")
        for key in PRIMARY:
            decisions[key].append(table[key]["noninferiority"])
    for key,values in decisions.items():
        result["primary_verdicts"][key]=dict(noninferiority="FAIL" if "FAIL" in values else "PASS" if all(v=="PASS" for v in values) else "INCONCLUSIVE",
            failed_dimensions=[d for d,v in zip(DIMS,values) if v=="FAIL"],
            inconclusive_dimensions=[d for d,v in zip(DIMS,values) if v=="INCONCLUSIVE"],
            scope="seven separate pointwise intervals; no scalar quality total")
    if all(r["status"]=="COMPLETE" for r in result["dimensions"].values()):
        result["status"]="COMPLETE"
    return result,rng


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binding",type=Path,required=True)
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--timing",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    verify_bundle()
    binding=load_snapshot("eval_anchor10").load_binding(args.binding)
    require(binding.get("execution_selection_sha256")==selection_sha(),"Metric execution selection differs")
    result,rng=summarize(binding,args.scores,digest(args.binding))
    if args.timing:
        timing=read(args.timing)
        require(timing["cohort_sha256"]==binding["cohort_sha256"],"Timing/quality cohort differs")
        require(timing["protocol_sha256"]==binding["protocol_sha256"],"Timing/quality protocol differs")
        require(timing["adapter_sha256"]==digest(HERE/"combo_runtime.py"),"Timing adapter differs")
        result["timing"]=timing_summary(timing,read(binding["cohort"]),rng)
        result["timing"]["generation_run_sha256"]=digest(args.timing)
    else:
        result["timing"]=dict(status="NOT_RUN")
    result["diagnostics"]="Run ../diagnostics/run_joint_diagnostics.py outside timing; latent/RGB/motion are explanatory, not quality gates"
    save(args.out,result)
    print(result["status"],result["primary_verdicts"])


if __name__=="__main__":
    main()
