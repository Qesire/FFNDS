"""Generate the fixed 50-source factorial extension, warm paired timings, or one isolated peak.

Requires the existing school model/runtime and private inputs. --help and the
CPU verification script do not import Torch or start inference.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import re

from combo_runtime import HERE, JointRuntime, digest
from eval_common import (ARMS, MAIN_ONLY, NEW_ARMS, ROOT, artifact, check_pair, load_previous_run,
                         old_source, quality_queue, read, reference_index, require, save, selection_sha,
                         timing_order, validate_cohort)


def state_header(runtime, args, cohort):
    exp = runtime.experiment
    return dict(schema="FFNDS_PARTIAL_INT8_JOINT_RUN_V1", phase=args.command, status="RUNNING",
                requested_arm=getattr(args,"arm",None),requested_source=getattr(args,"source",None),
                cohort=str(args.cohort), cohort_sha256=digest(args.cohort), seed=42,
                geometry=[832,464,81,16], analysis_arms=list(ARMS),
                protocol_sha256=digest(ROOT/"EVALUATION_SPEC.json"),
                execution_selection_sha256=selection_sha(),
                cohort_binding_sha256=digest(ROOT/"COHORT_BINDING.json"),
                driver_sha256=digest(__file__), adapter_sha256=digest(HERE/"combo_runtime.py"),
                source_binding_sha256=digest(HERE/"SOURCE_BINDING.json"),
                method_binding_sha256=runtime.binding_sha256,
                runtime_generate_sha256=runtime.runtime_generate_sha256,
                job=exp.job, pid=os.getpid(), gpu=exp.state["gpu"], output_root=str(exp.output),
                cold_init_seconds=exp.state["init_seconds"], setup=runtime.setup_events,
                timing_scope="original warm full request wall: model, cache construction, VAE, video save; original trace witnesses",
                memory_scope="one active FFN port; same-process CAL/library caches may persist; authoritative peaks use isolated jobs",
                warmup=[], quality=[], timing=[], baseline_identity_checks=[],
                requests=dict(quality=0,formal_timing=0,warmup=0,peak=0),
                requests_attempted=dict(quality=0,formal_timing=0,warmup=0,peak=0),
                actual_execution_flags=dict(codec_hashing=False, codec_codeword_D2H=False,
                                            codec_scale_validity_scalar_sync_in_A01_J11=True, profile=False,
                                            archive_routes=False, formal_tensor_capture=False))


def render_counted(runtime,state,args,phase,source,group,arm,**kwargs):
    state["requests_attempted"][phase]+=1
    state["active_attempt"]=dict(phase=phase,source_id=source,arm=arm,group=group,status="RUNNING")
    save(args.out,state)
    output=runtime.render(source,group,arm,**kwargs)
    state["requests"][phase]+=1
    state["active_attempt"]["status"]="COMPLETED"
    return output


def warm_for_formal(runtime, state, arm, prefix, args, warmed):
    state["active_activation"]=dict(arm=arm,port_epoch_before=runtime.port_epoch,status="RUNNING")
    save(args.out,state)
    runtime.activate(arm)
    state["active_activation"].update(port_epoch_after=runtime.port_epoch,status="COMPLETED")
    save(args.out,state)
    key = (arm, runtime.port_epoch) if arm != "D4" else ("D4", "native")
    if key in warmed:
        return
    i = len(state["warmup"])
    row = render_counted(runtime,state,args,"warmup","vbi_1095",f"{prefix}_warm_{i:03d}_{arm}",arm)
    state["warmup"].append(dict(arm=arm, port_epoch=runtime.port_epoch, output=row,
                                reason="new port lazy 80-site packing or first method compilation; outside formal timing"))
    save(args.out, state)
    identity=check_baseline_identity(row)
    if identity:
        state["baseline_identity_checks"].append(identity)
    save(args.out,state)
    warmed.add(key)


def require_warm(output):
    require(output["quality_capture_in_timing_window"] is False, "Tensor archival entered formal timing")
    if output["arm"] != "D4":
        require(output["record"]["counters"]["new_packed_sites"] == 0,
                "A formal request performed lazy weight packing; preserve this failure, repair warmup, rerun timing")
    return check_baseline_identity(output)


def check_baseline_identity(output):
    """The existing D/M warmups and formal requests also witness accepted identity."""
    arm=output["arm"]
    if arm not in ("D4","M00"):
        return
    sid=output["source_id"]
    expected=next(r for r in reference_index()["sources"] if r["source_id"]==sid)["videos"][arm]
    require(output["record"]["video"]["decoded_rgb24_sha256"] == expected["decoded_rgb24_sha256"],
            "New D/M execution differs from the exact quality baseline: "+sid+"/"+arm)
    return dict(source_id=sid,arm=arm,group=output["record"]["group"],
                decoded_rgb24_sha256=expected["decoded_rgb24_sha256"],accepted_identity_verified=True)


def run_quality(runtime, state, args, cohort, prefix):
    previous = load_previous_run(args.previous_run)
    require(previous["cohort_sha256"] == digest(args.cohort), "Use the original private cohort bytes")
    archive = args.archive_root or Path(previous["output_root"])
    state.update(previous_run=str(args.previous_run), previous_run_file_sha256=digest(args.previous_run),
                 previous_run_canonical_sha256="83d930ff0498db91d8facd66b0108e020afe7a40e4dbfd3339f13e252a028a9f",
                 archive_root=str(archive), quality_order="vbi_1095 J11, then frozen cohort order"
                 if MAIN_ONLY else "vbi_1095 J11/F10/A01, then frozen order with six permutations")
    reused = {}
    if args.resume_j11:
        require(MAIN_ONLY, "J11-only resume requires the main-comparison selection")
        earlier = read(args.resume_j11)
        require(earlier["phase"] == "quality", "Resume must be a quality run")
        for key in ("cohort_sha256", "protocol_sha256", "adapter_sha256", "method_binding_sha256",
                    "runtime_generate_sha256", "source_binding_sha256"):
            require(earlier[key] == state[key], "Resume identity differs: " + key)
        reused = {r["source_id"]: r for r in earlier["quality"] if "J11" in r["artifacts"]}
        state.update(j11_resume_run_sha256=digest(args.resume_j11),
                     j11_resume_output_root=earlier["output_root"])
    save(args.out, state)
    for sid, order in quality_queue(cohort):
        row = old_source(previous, archive, sid)
        row["order"] = list(order)
        state["quality"].append(row)
        save(args.out, state)
        for arm in order:
            if arm == "J11" and sid in reused:
                prior = reused[sid]
                output = prior["arms"][arm]
                item = artifact(state["j11_resume_output_root"], sid, output)
                require(item == prior["artifacts"][arm], "Resumed J11 artifact differs: " + sid)
                row["reused_arms"].append(arm)
            else:
                output = render_counted(runtime,state,args,"quality",sid,f"{prefix}_quality_{arm}",arm,capture_final_latent=True)
                item = artifact(runtime.experiment.output, sid, output)
                row["new_arms"].append(arm)
            row["arms"][arm] = output
            row["artifacts"][arm] = item
            save(args.out, state)
            check_pair(row["arms"])
            row["status"] = "COMPLETE" if set(row["arms"]) == set(ARMS) else "PARTIAL"
            save(args.out, state)
            if sid == "vbi_1095" and arm == "J11":
                ready = dict(status="FIRST_FULL_VIDEO_AVAILABLE", source_id=sid, frames=81, fps=16,
                             arms=["J11","M00","D4"], run=str(args.out),
                             artifacts={a:row["artifacts"][a] for a in ("J11","M00","D4")},
                             scoring_status="NOT_REQUIRED_FOR_FIRST_VIDEO_DELIVERY",
                             package_command=["python",str(HERE/"package_joint_videos.py"),"--run",str(args.out),
                                              "--source",sid,"--out",str(args.out.parent/"review1095")])
                save(args.out.with_name("FIRST_VIDEO_READY.json"), ready)
                print("FIRST_VIDEO_READY", args.out.with_name("FIRST_VIDEO_READY.json"), flush=True)
    require(state["requests"]["quality"] + len(reused) == len(cohort["sources"]) * len(NEW_ARMS),
            "Incomplete fixed quality budget")


def run_timing(runtime, state, args, cohort, prefix):
    lookup = {p["source_id"]:p for p in cohort["sources"]}
    warmed = set()
    for repeat in range(3):
        for index, sid in enumerate(cohort["timing_source_ids"]):
            order = timing_order(index, repeat)
            row = dict(source_id=sid, source_cluster_id=lookup[sid]["source_cluster_id"],
                       repeat=repeat, order=list(order), arms={})
            state["timing"].append(row)
            for arm in order:
                warm_for_formal(runtime, state, arm, prefix, args, warmed)
                output = render_counted(runtime,state,args,"formal_timing",sid,f"{prefix}_timing_{repeat}_{arm}",arm)
                row["arms"][arm] = output
                save(args.out, state)
                identity=require_warm(output)
                if identity:
                    state["baseline_identity_checks"].append(identity)
            check_pair(row["arms"])
            save(args.out, state)
    require(state["requests"]["formal_timing"] == 108, "Incomplete formal timing budget")


def run_peak(runtime, state, args, cohort, prefix):
    require(args.source == "vbi_1095", "Isolated peaks use the user-selected same input vbi_1095")
    state["init_peak"] = dict(allocated_bytes=int(runtime.torch.cuda.max_memory_allocated()),
                              reserved_bytes=int(runtime.torch.cuda.max_memory_reserved()),
                              note="Experiment construction, before this arm's port/calibration and warmup")
    warm_for_formal(runtime, state, args.arm, prefix, args, set())
    output = render_counted(runtime,state,args,"peak",args.source,prefix+"_peak_"+args.arm,args.arm)
    state["peak"] = output
    save(args.out,state)
    identity=require_warm(output)
    if identity:
        state["baseline_identity_checks"].append(identity)
    c = output["record"].get("counters",{})
    state["peak_summary"] = dict(arm=args.arm, source_id=args.source,
        independent_process=True, pid=os.getpid(), device=state["gpu"],
        device_total_bytes=int(runtime.torch.cuda.get_device_properties(runtime.torch.cuda.current_device()).total_memory),
        peak_allocated_bytes=output["measured"]["peak_allocated_bytes"],
        peak_reserved_bytes=output["measured"]["peak_reserved_bytes"],
        ffn_logical_slot_bytes=c.get("anchor_gpu_capacity_bytes",0),
        low_attention_logical_bytes=(output["codec"] or {}).get("logical_low_payload_peak_bytes"),
        static_main_history_projection=read(ROOT/"EVALUATION_SPEC.json")["resource_projection"].get(args.arm+"_gib"),
        memory_admission="SUCCEEDED", scope="actual steady-state complete request after warmup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("quality","timing","peak"):
        sub = commands.add_parser(name)
        for arg in ("runtime-dir","fit-dir","cohort","out"):
            sub.add_argument("--"+arg, type=Path, required=True)
        if name == "quality":
            sub.add_argument("--previous-run",type=Path,required=True)
            sub.add_argument("--archive-root",type=Path)
            sub.add_argument("--resume-j11",type=Path)
        if name == "peak":
            sub.add_argument("--arm",choices=ARMS,required=True)
            sub.add_argument("--source",default="vbi_1095")
    args = parser.parse_args()
    args = argparse.Namespace(**{k:v.resolve() if isinstance(v,Path) else v for k,v in vars(args).items()})
    require(not args.out.exists(), "Choose a fresh output; keep previous partial runs intact")
    cohort = validate_cohort(args.cohort)
    state=dict(schema="FFNDS_PARTIAL_INT8_JOINT_RUN_V1",phase="initialization",requested_phase=args.command,
               requested_arm=getattr(args,"arm",None),requested_source=getattr(args,"source",None),
               status="RUNNING",cohort=str(args.cohort),cohort_sha256=digest(args.cohort),
               requests=dict(quality=0,formal_timing=0,warmup=0,peak=0),
               requests_attempted=dict(quality=0,formal_timing=0,warmup=0,peak=0),measurements_produced=False)
    save(args.out,state)
    try:
        runtime = JointRuntime(args.runtime_dir,args.fit_dir)
        runtime.register_manifest(args.cohort)
        state = state_header(runtime,args,cohort)
        prefix = "partial_joint_"+str(runtime.experiment.job)+"_"+re.sub(r"[^A-Za-z0-9_-]","_",args.out.stem)
        save(args.out,state)
        {"quality":run_quality,"timing":run_timing,"peak":run_peak}[args.command](runtime,state,args,cohort,prefix)
        state["status"] = "COMPLETE"
        state["total_generation_requests"] = sum(state["requests"].values())
        state["total_generation_requests_completed"] = sum(state["requests"].values())
        state["total_generation_requests_attempted"] = sum(state["requests_attempted"].values())
        state["preparation_seconds"] = sum(e["seconds"] for e in state["setup"])
        state["warmup_full_request_seconds"] = sum(w["output"]["record"]["wall"] for w in state["warmup"])
        save(args.out,state)
    except BaseException as error:
        state["status"] = "ERROR"
        state["error"] = dict(type=type(error).__name__,message=str(error))
        for key in ("active_attempt","active_activation"):
            if state.get(key,{}).get("status")=="RUNNING":
                state[key]["status"]="ERROR"
        state["total_generation_requests"] = sum(state["requests"].values())
        state["total_generation_requests_completed"] = sum(state["requests"].values())
        state["total_generation_requests_attempted"] = sum(state["requests_attempted"].values())
        save(args.out,state)
        raise


if __name__ == "__main__":
    main()
