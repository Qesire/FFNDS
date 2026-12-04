"""CPU-only checks of execution queues, lazy-pack warmups, and frozen CI reuse.

Synthetic control records are created only in a temporary directory and removed.
This does not verify GPU kernels, generate a video, or produce quality/timing data.
"""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from combo_runtime import HERE,digest,verify_bundle
from eval_common import (ARMS, ROOT, DIMS, MAIN_ONLY, NEW_ARMS, SELECTION_PATH, check_pair,
                         quality_queue, read, reference_index, save, timing_order)
from run_joint_eval import render_counted,run_timing
from summarize_joint_eval import helpers,summarize


def fails(fn):
    try:
        fn()
    except (ValueError,RuntimeError):
        return
    raise AssertionError("Expected the violated contract to fail")


class SimulatedRuntime:
    def __init__(self):
        self.port_epoch=0
        self.kind="native"
        self.packed=False
        self.actual=[]
        self.index={r["source_id"]:r for r in reference_index()["sources"]}

    def activate(self,arm):
        kind="native" if arm=="D4" else "partial" if arm=="J11" else "bf16"
        if kind!=self.kind:
            self.kind=kind
            self.port_epoch+=1
            self.packed=False
            return True
        return False

    def render(self,source,group,arm,**kwargs):
        self.activate(arm)
        packing=0 if self.kind=="native" or self.packed else 80
        self.packed=True
        self.actual.append((source,group,arm,packing))
        record=dict(source=source,group=group,initial="CPU_SYNTHETIC_INITIAL",
                    flows=["CPU_STEP0"]+["CPU_"+arm]*3,latents=["CPU_STEP0"]+["CPU_"+arm]*3,
                    video=dict(decoded_rgb24_sha256=self.index[source]["videos"][arm]["decoded_rgb24_sha256"]
                               if arm in ("D4","M00") else "CPU_SYNTHETIC"))
        if arm!="D4":
            record["counters"]=dict(new_packed_sites=packing)
        return dict(arm=arm,source_id=source,record=record,quality_capture_in_timing_window=False)


def verify():
    verify_bundle()
    binding=read(HERE/"SOURCE_BINDING.json")
    for entry in binding["files"]:
        raw=(HERE/entry["local"]).read_bytes()
        assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==entry["git_blob_sha1"]
    cohort=read(ROOT/"COHORT_BINDING.json")
    queue=list(quality_queue(cohort))
    expected_quality_requests=50*len(NEW_ARMS)
    assert len(queue)==50 and queue[0]==("vbi_1095",NEW_ARMS if MAIN_ONLY else ("J11","F10","A01"))
    assert len({(s,a) for s,order in queue for a in order})==expected_quality_requests
    if MAIN_ONLY:
        selection=read(SELECTION_PATH)
        assert selection["comparison_arms"]==list(ARMS) and selection["new_quality_arms"]==list(NEW_ARMS)
        assert all(order==NEW_ARMS for _,order in queue)
    assert set(s for s,_ in queue)=={r["source_id"] for r in cohort["sources"]}
    for i in range(12):
        orders=[timing_order(i,r) for r in range(3)]
        assert all(set(order)=={"D4","M00","J11"} for order in orders)
        assert all(len({order[pos] for order in orders})==3 for pos in range(3))
    outputs={a:dict(record=dict(initial="initial",flows=["f0","f1","f2","f3"],latents=["z0","z1","z2","z3"])) for a in ARMS}
    for arm in ("F10","J11") if not MAIN_ONLY else ("J11",):
        outputs[arm]["record"]["flows"][1:]=[arm]*3
        outputs[arm]["record"]["latents"][1:]=[arm]*3
    if not MAIN_ONLY:
        outputs["A01"]["record"]["flows"][3]="A01"
        bad=copy.deepcopy(outputs);bad["A01"]["record"]["flows"][2]="changed"
        fails(lambda:check_pair(bad))
    check_pair(outputs)
    bad=copy.deepcopy(outputs);bad["J11"]["record"]["latents"][0]="changed"
    fails(lambda:check_pair(bad))
    with tempfile.TemporaryDirectory(prefix="partial_joint_cpu_") as directory:
        temp=Path(directory)
        state=dict(warmup=[],timing=[],baseline_identity_checks=[],
                   requests=dict(quality=0,formal_timing=0,warmup=0,peak=0),
                   requests_attempted=dict(quality=0,formal_timing=0,warmup=0,peak=0))
        runtime=SimulatedRuntime()
        run_timing(runtime,state,SimpleNamespace(out=temp/"CPU_CONTROL_FLOW_ONLY.json"),cohort,"CPU")
        assert len(state["timing"])==36 and state["requests"]["formal_timing"]==108
        assert state["requests_attempted"]==state["requests"]
        assert all(w["record"].get("counters",{}).get("new_packed_sites",0)==0
                   for row in state["timing"] for w in row["arms"].values())
        simulated_warmups=state["requests"]["warmup"]
        class Failure:
            def render(self,*args,**kwargs):
                raise RuntimeError("CPU simulated render failure")
        attempts_before=state["requests_attempted"]["quality"]
        fails(lambda:render_counted(Failure(),state,SimpleNamespace(out=temp/"CPU_CONTROL_FLOW_ONLY.json"),
                                   "quality","vbi_1095","CPU_FAIL","J11"))
        assert state["requests_attempted"]["quality"]==attempts_before+1 and state["requests"]["quality"]==0
        original,functions=helpers()
        indices=original.paired_indices([r["stratum"] for r in cohort["sources"]],np.random.default_rng(original.SEED))
        scores={a:np.full(50,.8) for a in ARMS}
        scores["J11"][:]=.795
        table=functions["quality_summary"](scores,indices)
        assert table["J11/M00"]["noninferiority"]=="INCONCLUSIVE"
        ids=[r["source_id"] for r in cohort["sources"]]
        people=[dict(p,source=p["source_id"]) for p in cohort["sources"]]
        fake=dict(sources=ids,records=people,arms=list(ARMS),reused_scores={},reused_score_provenance={"status":"CPU_SYNTHETIC"},
                  metric_scope_sha256="CPU_SCOPE",evaluator_sha256="CPU_EVALUATOR")
        for dim in DIMS:
            data=dict(dimension=dim,binding_sha256="CPU_BINDING",scope_sha256="CPU_SCOPE",evaluator_sha256="CPU_EVALUATOR",arms={
                a:dict(rows=[dict(source=s,score={"D4":.8,"M00":.8,"F10":.81,"A01":.82,"J11":.83}[a]) for s in ids]) for a in ARMS})
            save(temp/(dim+".json"),data)
        result,_=summarize(fake,temp,"CPU_BINDING")
        assert result["status"]=="COMPLETE"
        if MAIN_ONLY:
            assert all("interaction" not in d and set(d["comparisons"])=={"J11/M00","J11/D4"}
                       for d in result["dimensions"].values())
        else:
            assert all(abs(d["interaction"]["mean"])<1e-15 for d in result["dimensions"].values())
        (temp/(DIMS[0]+".json")).unlink()
        save(temp/"attempts"/(DIMS[0]+".json"),dict(binding_sha256="CPU_BINDING",status="ERROR",reason="CPU injected failure"))
        result,_=summarize(fake,temp,"CPU_BINDING")
        assert result["dimensions"][DIMS[0]]["status"]=="ERROR"
        assert all(v["noninferiority"]=="INCONCLUSIVE" for v in result["primary_verdicts"].values())
        assert result["dimensions"][DIMS[0]]["actual_n_by_arm"]["J11"]==0
    return dict(status="CPU_CHECKS_PASSED_GPU_NOT_RUN",scope="control flow, file identities, and statistical reference only",
        checks=dict(frozen_git_blobs=len(binding["files"]),new_quality_queue_unique_requests=expected_quality_requests,
                    first_quality_request="vbi_1095/J11",formal_timing_requests=108,formal_pairs=36,
                    simulated_additional_warmups=simulated_warmups,formal_lazy_packing_zero=True,
                    arm_specific_trajectory_contracts=True,failed_attempt_count_preserved=True,
                    exact_NI_margin_stays_inconclusive=True,additive_score_interaction_zero=True,
                    missing_failed_dimension_ERROR_and_no_PASS=True),
        not_run=["GPU kernel execution","real model generation","official metric scoring","video decode/player playback","physical CUDA peak"],
        source_sha256={p.name:digest(p) for p in sorted(HERE.glob("*.py"))},python=sys.version.split()[0])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"CPU_VALIDATION.json")
    args=p.parse_args()
    report=verify()
    save(args.out,report)
    print(json.dumps(report["checks"],indent=2))
