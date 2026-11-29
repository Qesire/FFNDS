"""Produce the five Native40 Dense reference trajectories at the guided-flow boundary."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    target = path.with_suffix(".tmp")
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    target.replace(path)


def main(stage, out, spec_path=None):
    scope = read(stage / "original_scope.json")
    contract = read(stage / "suite/protocol/NATIVE40_CONTRACT.json")
    inputs = read(stage / "DEV_INPUTS.json")["sources"]
    assert len(inputs) == 5 and len({r["source_cluster_id"] for r in inputs}) == 5
    assert os.environ["SLURM_JOB_PARTITION"] == "P107-A100"
    assert Path(sys.executable).resolve() == Path(scope["python_executable"]).resolve()
    model_root = Path(scope["base_model_dir"]).resolve()
    assets = {str(model_root / key): value for key, value in scope["base_assets_sha256"].items()}
    assets.update({entry["path"]: entry for entry in scope["original_weight_files"]})
    assert len(scope["original_weight_files"]) == 12
    before = {}
    for name, entry in assets.items():
        path = Path(name).resolve()
        st = path.stat()
        assert path.is_relative_to(model_root) and st.st_size == entry["size"] and digest(path) == entry["sha256"]
        after = path.stat()
        assert (st.st_size, st.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        before[path] = (st.st_size, st.st_mtime_ns)
    print("N40_CHECKPOINTS_VERIFIED", len(assets), flush=True)
    sys.path[:0] = scope["python_import_paths"]
    import numpy as np
    import torch
    import imageio_ffmpeg
    from normal_pipeline import build_normal_pipeline
    from runner_video import video_digest
    from lightx2v.models.schedulers.scheduler import BaseScheduler
    from lightx2v.models.schedulers.wan.scheduler import WanScheduler
    from lightx2v.models.runners.wan.wan_runner import MultiModelStruct
    from lightx2v.models.networks.wan.model import WanModel
    from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
    from safetensors.torch import save_file
    family = "n40_dense"
    native_steps = set(range(40))
    device_oracle = None
    if spec_path is not None:
        from native40_flow import GuidedHistory, verify_device
        device_oracle = verify_device(stage / "suite/builders", "cuda")
        print("N40_FLOW_DEVICE_ORACLE", device_oracle, flush=True)
        spec = read(spec_path)
        family = spec["family_id"]
        assert spec["source_ids"] == [r["source_id"] for r in inputs]
        kind = family.removeprefix("n40_flow_").split("_")[0]
        assert kind in ("hold", "vgen", "scalar", "ms")
        native_steps = set(spec["recipe"]["schedule"]["native_steps"])
        rank = spec["recipe"]["parameters"].get("max_input_rank", 2)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
    assert digest(imageio_ffmpeg.get_ffmpeg_exe()) == scope["ffmpeg_sha256"]
    versions = dict(torch=torch.__version__, numpy=np.__version__, imageio_ffmpeg=imageio_ffmpeg.__version__)
    assert versions == scope["runtime_versions"]
    module_hashes = {}
    for obj in (BaseScheduler, WanScheduler, MultiModelStruct, WanModel, GET_DTYPE):
        path = Path(inspect.getfile(inspect.unwrap(obj))).resolve()
        value = digest(path)
        assert value == scope["external_sources_sha256"][str(path)]
        module_hashes[obj.__name__] = value
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    time_start = time.perf_counter()
    pipe, _ = build_normal_pipeline(str(model_root), scope["required_runtime_config"])
    dispatch = pipe.runner.model
    scheduler = pipe.runner.scheduler
    assert scheduler.solver_order == 2 and len(dispatch.model) == 2
    native_dtype = GET_DTYPE()
    sensitive_dtype = GET_SENSITIVE_DTYPE()
    casts_between_steps = native_dtype == sensitive_dtype and not scheduler.keep_latents_dtype_in_scheduler
    latent_boundary = dict(model_dtype=str(native_dtype), sensitive_dtype=str(sensitive_dtype),
                           keep_scheduler_dtype=scheduler.keep_latents_dtype_in_scheduler,
                           native_step_pre_cast=casts_between_steps)
    print("N40_LATENT_BOUNDARY", latent_boundary, flush=True)
    init_s = time.perf_counter() - time_start
    out.mkdir(exist_ok=True)
    receipt = dict(status="running", family_id=family, job=os.environ["SLURM_JOB_ID"],
                   device_oracle_max_absolute_error=device_oracle,
                   contract_sha256=digest(stage / "suite/protocol/NATIVE40_CONTRACT.json"),
                   spec_sha256=digest(spec_path) if spec_path is not None else None,
                   predictor_sha256=digest(Path(__file__).with_name("native40_flow.py")) if spec_path is not None else None,
                   runner_sha256=digest(__file__), module_sha256=module_hashes,
                   latent_boundary=latent_boundary,
                   scope_sha256=digest(stage / "original_scope.json"), model_init_s=init_s,
                   measurement="instrumented_quality_full_request", sources={})
    save(out / "RESULT.json", receipt)
    original_dispatch = dispatch.get_current_model_index
    original_infer = dispatch.infer
    original_post = scheduler.step_post
    original_branches = [model._infer_cond_uncond for model in dispatch.model]
    for row in inputs:
        source = row["source_id"]
        assert row["seed"] == 42 and digest(row["image_path"]) == row["image_sha256"]
        assert hashlib.sha256(row["prompt"].encode()).hexdigest() == row["prompt_sha256"]
        traces = {"latent_before": [], "guided": [], "latent_after": []}
        before_dtypes, after_dtypes = [], []
        experts, branches, timesteps, sigmas, prediction = [], [], [], [], []
        history = GuidedHistory(kind, rank) if spec_path is not None else None
        forecast = None

        def select_expert():
            result = original_dispatch()
            step = int(scheduler.step_index)
            assert step == len(experts)
            if step == 0:
                timesteps.extend(scheduler.timesteps.cpu().tolist())
                sigmas.extend(scheduler.sigmas.cpu().tolist())
                assert timesteps == contract["model_timesteps"]
                torch.testing.assert_close(torch.tensor(sigmas), torch.tensor(contract["solver_sigmas_FP32"]), rtol=0, atol=1e-7)
            assert float(scheduler.sample_guide_scale) == 3.5
            experts.append(("high", "low")[dispatch.cur_model_index])
            before_dtypes.append(scheduler.latents.dtype)
            traces["latent_before"].append(scheduler.latents.detach().float().cpu().clone())
            return result

        def infer(inputs):
            nonlocal forecast
            step = int(scheduler.step_index)
            if history is None:
                return original_infer(inputs)
            history.select(contract["expert_schedule"][step])
            z = scheduler.latents
            t = contract["model_timesteps"][step] / 1000
            forecast, diagnostics = history.predict(t, z)
            prediction.append(dict(step=step, native=step in native_steps, **diagnostics))
            if step in native_steps:
                return original_infer(inputs)
            if forecast is None:
                raise RuntimeError("Prediction step lacks four same-expert native pairs")
            dispatch.get_current_model_index()
            scheduler.noise_pred = scheduler.noise_pred_guided = forecast
            scheduler.noise_pred_cond = scheduler.noise_pred_uncond = None

        def count_branch(original):
            def infer(*args, **kwargs):
                branches.append((int(scheduler.step_index), bool(kwargs["infer_condition"])))
                return original(*args, **kwargs)
            return infer

        def post():
            assert scheduler.noise_pred is scheduler.noise_pred_guided
            flow = scheduler.noise_pred
            step = int(scheduler.step_index)
            if history is not None and step in native_steps:
                if forecast is not None:
                    target = flow.float()
                    prediction[-1]["native_checkpoint_forecast_relative_l2"] = float(
                        (forecast.float() - target).norm() / target.norm().clamp_min(1e-12))
                history.observe(contract["model_timesteps"][step] / 1000, scheduler.latents, flow)
            traces["guided"].append(flow.detach().float().cpu().clone())
            result = original_post()
            after_dtypes.append(scheduler.latents.dtype)
            traces["latent_after"].append(scheduler.latents.detach().float().cpu().clone())
            return result

        video = out / (source + ".mp4")
        print("N40_START", source, flush=True)
        try:
            dispatch.get_current_model_index = select_expert
            dispatch.infer = infer
            scheduler.step_post = post
            for model, original in zip(dispatch.model, original_branches, strict=True):
                model._infer_cond_uncond = count_branch(original)
            scheduler.generator = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                pipe.generate(seed=42, image_path=row["image_path"], prompt=row["prompt"],
                              negative_prompt=row.get("negative_prompt", ""), save_result_path=str(video))
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
        finally:
            dispatch.get_current_model_index = original_dispatch
            dispatch.infer = original_infer
            scheduler.step_post = original_post
            for model, original in zip(dispatch.model, original_branches, strict=True):
                model._infer_cond_uncond = original
        assert experts == contract["expert_schedule"]
        assert branches == [(step, condition) for step in sorted(native_steps) for condition in (True, False)]
        rounded_handoffs = []
        handoffs = zip(traces["latent_after"][:-1], traces["latent_before"][1:],
                       after_dtypes[:-1], before_dtypes[1:], strict=True)
        for step, (solver_out, model_in, solver_dtype, model_dtype) in enumerate(handoffs, 1):
            expected_dtype = native_dtype if casts_between_steps else solver_dtype
            assert model_dtype == expected_dtype, (step, solver_dtype, model_dtype, expected_dtype)
            # Apply the native policy to an audit copy only. The pipeline ran untouched.
            expected_input = solver_out if solver_dtype == model_dtype else solver_out.to(model_dtype).float()
            assert torch.equal(expected_input, model_in), ("unexpected latent handoff", step, solver_dtype, model_dtype)
            if not torch.equal(solver_out, model_in):
                rounded_handoffs.append(step)
        tensors = dict(latents=torch.stack(traces["latent_before"] + traces["latent_after"][-1:]),
                       guided=torch.stack(traces["guided"]))
        assert list(tensors["latents"].shape) == [41, *contract["latent_shape"]]
        assert list(tensors["guided"].shape) == [40, *contract["latent_shape"]]
        assert all(torch.isfinite(x).all() for x in tensors.values())
        trace = out / (source + ".safetensors")
        save_file(tensors, str(trace))
        receipt["sources"][source] = dict(video=video_digest(video, scope["decoded_video_geometry"]),
            trace_sha256=digest(trace), expert_schedule=experts, model_timesteps=timesteps, solver_sigmas=sigmas,
            native_branches=len(branches), instrumented_request_seconds=wall, predictions=prediction,
            model_input_dtypes=list(map(str, before_dtypes)), solver_output_dtypes=list(map(str, after_dtypes)),
            audited_handoffs=39, native_rounded_handoff_steps=rounded_handoffs)
        save(out / "RESULT.json", receipt)
        print("N40_SOURCE_COMPLETE", source, flush=True)
    assert all((path.stat().st_size, path.stat().st_mtime_ns) == stamp for path, stamp in before.items())
    receipt["status"] = "complete"
    save(out / "RESULT.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spec", type=Path)
    args = parser.parse_args()
    main(args.stage.resolve(), args.out.resolve(), args.spec.resolve() if args.spec else None)
