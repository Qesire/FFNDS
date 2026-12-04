"""Compare the frozen and recalibrated J11 using the same Wan2.1 student and real VBench videos."""
import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import sys


ARMS = ("dense", "old", "recal")
PROMPTS = {258: "a person swimming in ocean", 259: "a person giving a presentation to a room full of colleagues"}
DIMS = ("subject_consistency", "motion_smoothness", "dynamic_degree")
ORIGINAL_MP4 = {
    "dense": "f665cfbccb7075651c2431e87e28dc1dfc87d63fe09f23ff22903f9eb590230d",
    "old": "9271c94ade8f1cd6c18387910a9b3eccb1f6cf6996e7155c8c9fa31f8223f2d8",
}


def read(path):
    return json.loads(path.read_bytes())


def publish(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def file_sha(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prompt(path, index):
    row = read(path)[index - 1]
    assert row["underlying_prompt"] == PROMPTS[index] and row["seed"] == 0
    assert {name.split("/")[1] for name in row["output_path"]} == set(DIMS)
    return row


def setup(args):
    import torch
    import run_wan21_j11 as native
    from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer

    assert file_sha(Path(native.__file__)) == "4e2e340604af4d15ebac6f96aeccfcea762e9238838e7c1d28416fba588dc21e"
    assert callable(native.generate_request) and callable(native.validate_trajectory)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    attention = ffn = fit = params = None
    binding = {}
    if args.arm != "dense":
        assert args.cal is not None
        params = args.cal / "PARAMS.json"
        fit_file = args.cal / "attention.pt"
        manifest = read(params)
        assert manifest["checkpoint_sha256"] == native.MODEL_SHA256
        assert manifest["attention_sha256"] == file_sha(fit_file)
        assert len(manifest["sites"]) == 80
        binding.update(ffn_manifest_sha256=file_sha(params), attention_sha256=file_sha(fit_file))
        for name, site in manifest["sites"].items():
            relative = Path("params") / name[:-2] / (name[-2:] + ".pt")
            assert Path(site["path"]) == Path("calibration") / relative
            site["path"] = str((args.cal / relative).resolve())
        params = args.out / (args.command + "_" + args.arm + "_resolved_params.json")
        publish(params, manifest)
        fit = torch.load(fit_file, map_location="cpu", weights_only=True)
        attention = native.RecoveredAttention(fit)
    calls = native.register(attention)
    pipe, _, fingerprint = native.init_pipeline(args.base, args.checkpoint, args.official, native.BACKEND)
    if attention is not None:
        ffn = native.make_ffn(params, fit["probes"])
    device = torch.cuda.get_device_properties(0)
    binding.update(arm=args.arm, job=os.environ["SLURM_JOB_ID"], gpu=device.name,
                   gpu_uuid=str(getattr(device, "uuid", "")), node=os.uname().nodename,
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), model_sha256=native.MODEL_SHA256,
                   source_sha256=fingerprint, geometry=[832, 480, 81, 16], seed=0,
                   generator="reset before each request")
    return pipe, ffn, attention, calls, WanTransformerInfer, binding


@contextmanager
def record_steps(scheduler):
    tensors = {}
    original = scheduler.step_post

    def tracked():
        step = int(scheduler.step_index)
        if step in (0, 1):
            tensors["initial" if step == 0 else "second_input"] = scheduler.latents.detach().cpu().clone()
        if step == 1:
            tensors["second_flow"] = scheduler.noise_pred.detach().cpu().clone()
        result = original()
        if step in (1, 3):
            tensors["second_output" if step == 1 else "final"] = scheduler.latents.detach().cpu().clone()
        return result

    scheduler.step_post = tracked
    try:
        yield tensors
    finally:
        scheduler.step_post = original


def video_hash(path):
    import imageio_ffmpeg

    with closing(imageio_ffmpeg.read_frames(str(path))) as frames:
        info = next(frames)
        assert tuple(info["size"]) == (832, 480) and info["fps"] == 16
        assert sum(1 for _ in frames) == 81
    return file_sha(path)


def run_arm(args):
    import torch
    import run_wan21_j11 as native

    pipe, ffn, attention, calls, owner, binding = setup(args)
    scheduler = pipe.runner.scheduler

    def request(row, video):
        calls.clear()
        if attention is not None:
            assert not attention.slots
            attention.counts = dict.fromkeys(attention.counts, 0)
        scheduler.generator = None
        observed = native.generate_request(pipe, row, video, ffn, owner, binding["source_sha256"])
        native.validate_trajectory(calls, attention, ffn)
        observed["new_packed_sites"] = ffn.counters["new_packed_sites"] if ffn is not None else 0
        return observed

    if args.command == "steady":
        folder = args.out / "steady"
        folder.mkdir(exist_ok=True, parents=True)
        row = prompt(args.prompts, 258)
        path = folder / (args.arm + ".mp4")
        report = dict(**binding, prompt_index=258, prompt_sha256=sha256(row["prompt"].encode()).hexdigest(),
                      warmup=[], formal=[], status="running")
        for i in range(4):
            item = request(row, path)
            item["mp4_sha256"] = video_hash(path) if i == 0 else file_sha(path)
            assert item["new_packed_sites"] == (80 if i == 0 and ffn is not None else 0)
            if i:
                assert item["mp4_sha256"] == report["warmup"][0]["mp4_sha256"]
            if args.arm in ORIGINAL_MP4:
                assert item["mp4_sha256"] == ORIGINAL_MP4[args.arm]
            report["warmup" if i == 0 else "formal"].append(item)
            report["status"] = "complete" if i == 3 else "running"
            publish(folder / (args.arm + ".json"), report)
            print("STEADY", args.arm, i, item["seconds"], flush=True)
        path.unlink()
        return

    for index in PROMPTS:
        folder = args.out / str(index) / args.arm
        folder.mkdir(exist_ok=True, parents=True)
        row = prompt(args.prompts, index)
        path = folder / "video.mp4"
        with record_steps(scheduler) as tensors:
            request(row, path)
        assert set(tensors) == {"initial", "second_input", "second_flow", "second_output", "final"}
        assert all(t.isfinite().all() for t in tensors.values())
        hashes = {k: native.tensor_sha(t) for k, t in tensors.items()}
        torch.save({k: tensors[k] for k in ("second_flow","second_output","final")}, folder / "trajectory.pt")
        mp4 = video_hash(path)
        if index == 258 and args.arm in ORIGINAL_MP4:
            assert mp4 == ORIGINAL_MP4[args.arm]
        publish(folder / "receipt.json", dict(**binding, prompt_index=index, underlying_prompt=PROMPTS[index],
                prompt_sha256=sha256(row["prompt"].encode()).hexdigest(), mp4_sha256=mp4,
                actual_steps=[float(s) for s in scheduler.timesteps.cpu()], tensor_sha256=hashes,
                trajectory_sha256=file_sha(folder / "trajectory.pt"),
                attention=attention.counts.copy() if attention is not None else None,
                ffn=ffn.counters.copy() if ffn is not None else None))
        print("EVAL_VIDEO", index, args.arm, mp4, flush=True)


def pixel_metrics(dense, candidate):
    import imageio_ffmpeg
    import numpy as np

    sum_sq = sum_dt = 0.
    previous = None
    with closing(imageio_ffmpeg.read_frames(str(dense))) as a, closing(imageio_ffmpeg.read_frames(str(candidate))) as b:
        meta = [next(stream) for stream in (a,b)]
        assert all(tuple(x["size"]) == (832,480) and x["fps"] == 16 for x in meta)
        for count, (x,y) in enumerate(zip(a,b,strict=True), 1):
            delta = np.frombuffer(y,dtype=np.uint8).astype(np.float32) - np.frombuffer(x,dtype=np.uint8)
            sum_sq += np.square(delta).sum(dtype=np.float64)
            if previous is not None:
                sum_dt += np.abs(delta-previous).sum(dtype=np.float64)
            previous = delta
    assert count == 81
    size = 832*480*3
    return dict(rgb_rmse=float((sum_sq/(81*size))**0.5 / 255),
                temporal_difference_rgb_mae=float(sum_dt/(80*size) / 255))


def compare(root):
    import torch
    from run_wan21_j11 import tensor_sha

    torch.set_num_threads(4)
    report = {}
    for index in PROMPTS:
        folder = root / str(index)
        receipts, traces = {}, {}
        for arm in ARMS:
            base = folder / arm
            r = receipts[arm] = read(base/"receipt.json")
            assert r["arm"] == arm and r["prompt_index"] == index
            assert file_sha(base/"trajectory.pt") == r["trajectory_sha256"]
            assert file_sha(base/"video.mp4") == r["mp4_sha256"]
            traces[arm] = torch.load(base/"trajectory.pt", map_location="cpu", weights_only=True)
            assert all(tensor_sha(v) == r["tensor_sha256"][k] for k,v in traces[arm].items())
        d = receipts["dense"]
        result = dict(videos={k:r["mp4_sha256"] for k,r in receipts.items()}, candidates={})
        for arm in ("old","recal"):
            r = receipts[arm]
            assert all(d[k] == r[k] for k in ("seed","model_sha256","geometry","prompt_sha256","actual_steps","source_sha256"))
            assert all(d["tensor_sha256"][k] == r["tensor_sha256"][k] for k in ("initial","second_input"))
            errors = {}
            for k,t in traces["dense"].items():
                truth=t.double()
                assert truth.shape == traces[arm][k].shape and truth.norm() > 0
                errors[k+"_relative_l2"] = float((traces[arm][k].double()-truth).norm()/truth.norm())
            result["candidates"][arm] = dict(**errors, **pixel_metrics(folder/"dense/video.mp4",folder/arm/"video.mp4"))
        assert receipts["old"]["ffn_manifest_sha256"] != receipts["recal"]["ffn_manifest_sha256"]
        assert receipts["old"]["attention_sha256"] != receipts["recal"]["attention_sha256"]
        report[index]=result
    publish(root/"comparison.json", dict(status="complete", frames=81, seed=0, prompts=report))


def summarize_steady(root):
    records = {arm:read(root/"steady"/(arm+".json")) for arm in ARMS}
    for arm,r in records.items():
        assert r["status"] == "complete" and len(r["formal"]) == 3 and len(r["warmup"]) == 1
        assert all(r[k]==records["dense"][k] for k in
                   ("job","node","gpu_uuid","cuda_visible_devices","seed","model_sha256","geometry","prompt_sha256","source_sha256"))
        assert all(e["mp4_sha256"]==r["warmup"][0]["mp4_sha256"] for e in r["formal"])
    summary={a:dict(mean_seconds=mean(e["seconds"] for e in r["formal"]),
                    max_allocated_gib=max(e["cuda_allocated_bytes"] for e in r["formal"])/2**30,
                    max_reserved_gib=max(e["cuda_reserved_bytes"] for e in r["formal"])/2**30,
                    video_sha256=r["formal"][0]["mp4_sha256"]) for a,r in records.items()}
    for a,s in summary.items():
        s["speedup_vs_dense"]=summary["dense"]["mean_seconds"]/s["mean_seconds"]
    publish(root/"steady_summary.json", dict(job=records["dense"]["job"], results=summary))


def load_score_module(name, frozen):
    qualified="vbench."+name
    spec=importlib.util.spec_from_file_location(qualified,frozen/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    sys.modules[qualified]=module
    spec.loader.exec_module(module)
    return module


def score(args):
    import torch
    import vbench

    assert "A100" in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    vbench.utils=load_score_module("utils",args.frozen)
    scope=read(args.scope)
    cache=Path(scope["metric_cache_root"])
    amt=cache/"amt_model/amt-s.pth"
    dino=cache/"dino_model/dino_vitbase16_pretrain.pth"
    raft=cache/"raft_model/models/raft-things.pth"
    assert all(p.is_file() for p in (amt,dino,raft))
    sources=dict(subject_consistency=dict(repo_or_dir=str(dino.parent/"facebookresearch_dino_main"),
                    path=str(dino),model="dino_vitb16",source="local",read_frame=False),
                 motion_smoothness=dict(config=str(Path(vbench.__file__).parent/"third_party/amt/cfgs/AMT-S.yaml"),ckpt=str(amt)),
                 dynamic_degree=dict(model=str(raft)))
    metadata=read(args.frozen/"VBench_full_info.json")
    videos, bindings, expected = [],{},{}
    for index in PROMPTS:
        row=prompt(args.prompts,index)
        dims=[x["dimension"] for x in metadata if x["prompt_en"]==row["underlying_prompt"]]
        assert len(dims)==1 and set(dims[0])==set(DIMS)
        group=[]
        for arm in ARMS:
            folder=args.videos/str(index)/arm
            r=read(folder/"receipt.json")
            path=(folder/"video.mp4").resolve()
            assert r["prompt_sha256"] == sha256(row["prompt"].encode()).hexdigest()
            assert r["prompt_index"]==index and r["arm"]==arm and r["mp4_sha256"]==file_sha(path)
            bindings.setdefault(index,{})[arm]=r["mp4_sha256"]
            group.append(str(path))
            expected[path]=(index,arm)
        videos.append(dict(prompt_en=row["underlying_prompt"],dimension=dims[0],video_list=group))
    info=args.out/"standard_info.json"
    publish(info,videos)
    scores={i:{a:{} for a in ARMS} for i in PROMPTS}
    for dim in DIMS:
        measure=getattr(load_score_module(dim,args.frozen),"compute_"+dim)
        _,rows=measure(str(info),"cuda",sources[dim])
        assert len(rows)==len(expected) and {Path(r["video_path"]) for r in rows}==set(expected)
        for r in rows:
            i,a=expected[Path(r["video_path"])]
            scores[i][a][dim]=float(r["video_results"])
        print("EVAL_SCORED",dim,flush=True)
    publish(args.out/"scores.json", dict(status="complete", dimensions=DIMS, scores=scores,
            video_sha256=bindings, official_scope_sha256=file_sha(args.scope),
            official_source_sha256={n:file_sha(args.frozen/(n+".py")) for n in ("utils",*DIMS)},
            official_full_info_sha256=file_sha(args.frozen/"VBench_full_info.json")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    for command in ("generate","steady","compare","summarize-steady","score"):
        sub=commands.add_parser(command)
        sub.add_argument("--out",type=Path,required=True)
        if command in ("generate","steady"):
            sub.add_argument("--arm",choices=ARMS,required=True)
            sub.add_argument("--cal",type=Path)
            for field in ("base","checkpoint","official","prompts"):
                sub.add_argument("--"+field,type=Path,required=True)
        if command=="score":
            for field in ("videos","scope","prompts","frozen"):
                sub.add_argument("--"+field,type=Path,required=True)
    args=parser.parse_args()
    if args.command=="score":
        score(args)
    elif args.command=="compare":
        compare(args.out)
    elif args.command=="summarize-steady":
        summarize_steady(args.out)
    else:
        run_arm(args)


if __name__=="__main__":
    main()
