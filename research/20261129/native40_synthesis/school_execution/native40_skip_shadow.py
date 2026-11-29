"""Query the preregistered skip-step teachers on exact archived owner trajectories."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys


TARGETS = (6, 21, 32)
CONTROLS = (9, 24)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(core, flow, suite, arm, out):
    scope = read(core / "original_scope.json")
    spec = read(core / "suite/families" / arm / "SPEC.json")
    contract = read(suite / "evidence/source/NATIVE40_CONTRACT.json")
    generation = read(suite / "evidence/source/N40_GENERATION_VERIFIED.json")[arm]
    recorded = read(flow / arm / "RESULT.json")
    inputs = read(core / "DEV_INPUTS.json")["sources"]
    assert recorded["status"] == "complete" and recorded["job"] == generation["job"]
    assert recorded["scope_sha256"] == digest(core / "original_scope.json")
    assert recorded["spec_sha256"] == digest(core / "suite/families" / arm / "SPEC.json")
    assert Path(sys.executable).resolve() == Path(scope["python_executable"]).resolve()
    native = set(spec["recipe"]["schedule"]["native_steps"])
    assert all(step not in native for step in TARGETS) and all(step in native for step in CONTROLS)
    src_ids = [r["source_id"] for r in inputs]
    assert set(src_ids) == set(generation["sources"]) == set(recorded["sources"]) and len(src_ids) == 5
    assert os.environ["SLURM_JOB_PARTITION"] == "P107-A100"
    model_root = Path(scope["base_model_dir"]).resolve()
    identities = {model_root / key: row for key, row in scope["base_assets_sha256"].items()}
    identities.update({Path(x["path"]): x for x in scope["original_weight_files"]})
    stamps = {}
    for path, record in identities.items():
        a = path.stat()
        assert path.resolve().is_relative_to(model_root) and a.st_size == record["size"] and digest(path) == record["sha256"]
        b = path.stat()
        assert (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns)
        stamps[path] = (a.st_size, a.st_mtime_ns)
    print("SHADOW_WEIGHTS_VERIFIED", len(stamps), flush=True)

    sys.path[:0] = [str(core), *scope["python_import_paths"]]
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.numpy import save_file
    from normal_pipeline import build_normal_pipeline
    from lightx2v.models.schedulers.scheduler import BaseScheduler
    from lightx2v.models.schedulers.wan.scheduler import WanScheduler
    from lightx2v.models.runners.wan.wan_runner import MultiModelStruct
    from lightx2v.models.networks.wan.model import WanModel
    from lightx2v.utils.envs import GET_DTYPE
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
    assert torch.__version__ == scope["runtime_versions"]["torch"] and np.__version__ == scope["runtime_versions"]["numpy"]
    for obj in (BaseScheduler, WanScheduler, MultiModelStruct, WanModel, GET_DTYPE):
        path = Path(inspect.getfile(inspect.unwrap(obj))).resolve()
        assert digest(path) == scope["external_sources_sha256"][str(path)] == recorded["module_sha256"][obj.__name__]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe, _ = build_normal_pipeline(str(model_root), scope["required_runtime_config"])
    runner = pipe.runner
    scheduler = runner.scheduler
    model = runner.model
    assert scheduler.solver_order == 2 and len(model.model) == 2
    solver_dtype = torch.float32
    model_dtype = GET_DTYPE()
    assert str(model_dtype) == recorded["latent_boundary"]["model_dtype"]
    original_main = runner.run_main
    original_branches = [net._infer_cond_uncond for net in model.model]
    registered_post = {}
    for expert, net in zip(("high", "low"), model.model, strict=True):
        path = Path(inspect.getfile(inspect.unwrap(net.post_infer.infer))).resolve()
        h = digest(path)
        assert h == scope["external_sources_sha256"][str(path)]
        registered_post[expert] = h
    out.mkdir(exist_ok=True)
    result = dict(status="running", job=os.environ["SLURM_JOB_ID"], family=arm, targets=TARGETS,
                  positive_controls=CONTROLS, verified_weight_files=len(stamps), post_infer_sha256=registered_post,
                  source_owner_job=recorded["job"], replay_source_sha256=digest(__file__), sources={})
    save(out / "RESULT.json", result)

    for row in inputs:
        source = row["source_id"]
        assert row["seed"] == 42 and digest(row["image_path"]) == row["image_sha256"]
        assert hashlib.sha256(row["prompt"].encode()).hexdigest() == row["prompt_sha256"]
        archive = flow / arm / (source + ".safetensors")
        h = digest(archive)
        assert h == generation["sources"][source]["trace_sha256"] == recorded["sources"][source]["trace_sha256"]
        control_steps = CONTROLS if source == src_ids[0] else ()
        queried = sorted(set(TARGETS) | set(control_steps))
        calls, teachers, control_log, types = [], {}, {}, {}

        def observe_branch(native_call):
            def wrapper(*args, **kwargs):
                calls.append((int(scheduler.step_index), bool(kwargs["infer_condition"])))
                return native_call(*args, **kwargs)
            return wrapper

        def run_shadow():
            runner.init_run()
            assert runner.video_segment_num == 1 and runner.model is model
            runner.init_run_segment(0)
            assert scheduler.timesteps.cpu().tolist() == contract["model_timesteps"]
            torch.testing.assert_close(scheduler.sigmas.cpu().float(), torch.tensor(contract["solver_sigmas_FP32"]),
                                       rtol=0, atol=1e-7)
            for step in range(40):
                scheduler.step_pre(step_index=step)
                archive_latent = torch.from_numpy(latent[step:step + 1][0].copy()).cuda()
                assert scheduler.latents.dtype == model_dtype
                assert torch.equal(scheduler.latents.float(), archive_latent), ("candidate state differs", source, step)
                original_flow = torch.from_numpy(flow_slice[step:step + 1][0].copy()).cuda()
                if step in queried:
                    model.infer(runner.inputs)
                    assert ("high", "low")[model.cur_model_index] == contract["expert_schedule"][step]
                    assert float(scheduler.sample_guide_scale) == 3.5 and scheduler.noise_pred is scheduler.noise_pred_guided
                    teacher = scheduler.noise_pred
                    types[str(step)] = str(teacher.dtype)
                    assert teacher.dtype == torch.float32 and bool(torch.isfinite(teacher).all())
                    if step in TARGETS:
                        teachers[f"step_{step}"] = teacher.detach().float().cpu().numpy().copy()
                    else:
                        exact = torch.equal(teacher, original_flow)
                        control_log[str(step)] = dict(exact=exact, max_abs=float((teacher-original_flow).abs().max()))
                        assert exact, ("archived native positive control differs", source, step, control_log)
                    assert torch.equal(scheduler.latents.float(), archive_latent)
                scheduler.noise_pred = scheduler.noise_pred_guided = original_flow
                scheduler.noise_pred_cond = scheduler.noise_pred_uncond = None
                scheduler.step_post()
            terminal = torch.from_numpy(latent[40:41][0].copy()).cuda()
            assert scheduler.latents.dtype == solver_dtype and torch.equal(scheduler.latents, terminal)
            del runner.inputs
            return {"video": None}

        print("SHADOW_START", arm, source, flush=True)
        with safe_open(str(archive), framework="np") as trace:
            latent, flow_slice = trace.get_slice("latents"), trace.get_slice("guided")
            assert latent.get_shape() == [41, *contract["latent_shape"]]
            assert flow_slice.get_shape() == [40, *contract["latent_shape"]]
            try:
                runner.run_main = run_shadow
                for net, native_call in zip(model.model, original_branches, strict=True):
                    net._infer_cond_uncond = observe_branch(native_call)
                scheduler.generator = None
                with torch.inference_mode():
                    pipe.generate(seed=42, image_path=row["image_path"], prompt=row["prompt"],
                                  negative_prompt=row.get("negative_prompt", ""), save_result_path=None)
                torch.cuda.synchronize()
            finally:
                runner.run_main = original_main
                for net, native_call in zip(model.model, original_branches, strict=True):
                    net._infer_cond_uncond = native_call
        assert calls == [(s, cond) for s in queried for cond in (True, False)]
        assert sorted(teachers) == sorted(f"step_{s}" for s in TARGETS)
        path = out / (source + ".safetensors")
        save_file(teachers, str(path))
        result["sources"][source] = dict(trace_sha256=h, teacher_sha256=digest(path), teacher_dtype=types,
            skip_branches=6, control_branches=2*len(control_steps), positive_controls=control_log,
            exact_entry_latents=40, exact_terminal_latent=True)
        save(out / "RESULT.json", result)
        print("SHADOW_SOURCE_COMPLETE", arm, source, flush=True)
    assert all((path.stat().st_size, path.stat().st_mtime_ns) == stamp for path, stamp in stamps.items())
    result["status"] = "complete"
    save(out / "RESULT.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("core", "flow", "suite", "out"):
        p.add_argument("--" + name, required=True, type=lambda x: Path(x).resolve())
    p.add_argument("--arm", required=True, choices=("n40_flow_hold_s18", "n40_flow_vgen_s18", "n40_flow_scalar_s18", "n40_flow_ms_r2_s18"))
    main(**vars(p.parse_args()))
