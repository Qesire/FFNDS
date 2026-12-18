"""Run the externally checked-out author's H3 experiment with an isolated route intervention.

This module owns provenance, pairing and invocation, not a second H3 pipeline.
Use ``python -m tools.h3_author_compare.cli --help`` from the FFNDS checkout.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/h3_author_compare/author_first.json"
ARMS = ("dense", "author_m5", "functional_m5")
UPSTREAM_FILES = (
    "h3attn/pipeline.py", "h3attn/layout.py", "h3attn/routing.py",
    "h3attn/stats.py", "h3attn/sparse.py", "h3attn/generate.py", "h3attn/evaluate.py",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_object(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def blob_hash(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def git_output(directory: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True, stderr=subprocess.PIPE).strip()


def validate_recipe(recipe: dict, placement: str) -> None:
    a, f = recipe["author"], recipe["functional"]
    if "deployed" in recipe:
        opt = recipe["deployed"]
        if "joint" in recipe or recipe.get("sparse_backend") != "triton":
            raise ValueError("the deployment solver replaces legacy search and requires Triton")
        if (set(opt) != {"readers_per_role_split", "allow_drop", "bucket"} or
                type(opt["readers_per_role_split"]) is not int or opt["readers_per_role_split"] < 1 or
                not all(type(opt[k]) is bool for k in ("allow_drop", "bucket")) or
                any(i+1 in f["layers"] for i in f["layers"])):
            raise ValueError("invalid deployment options or mutable next-layer mask")
    if recipe.get("sparse_backend", "masked") not in ("masked", "gather", "flex", "triton"):
        raise ValueError("sparse_backend must be masked, gather, flex or triton")
    if a["rule"] != "paper" or a["route_from"] != "warmup":
        raise ValueError("This comparison requires the author's protected paper + warmup M5 recipe.")
    if a["refresh_every"] or a["frozen_rows"] != "all" or a["warmup_rows"] != "all":
        raise ValueError("First comparison freezes all M5 rows once after dense warmup.")
    if a["dense_quadrants"]:
        raise ValueError("Dense quadrants would change the control from M5 to another author variant.")
    record_step = math.ceil(a["dense_step_fraction"] * (a["num_inference_steps"] - 1)) - 1
    if record_step < 0 or f["record_step"] != record_step:
        raise ValueError("Functional record_step must be the last original dense warmup call (zero-based).")
    if not f["enabled"] or not f["layers"] or any(layer in a["dense_layers"] for layer in f["layers"]):
        raise ValueError("Functional windows must be enabled, nonempty and outside permanently dense layers.")
    if placement == "block_offload":
        group = recipe["group_offload"]
        if group != {"num_blocks_per_group": 2, "use_stream": False}:
            raise ValueError("Supported offload uses two adjacent blocks per group, without prefetch streams.")
        if any(layer % 2 for layer in f["layers"]):
            raise ValueError("Each functional layer and its successor must share the same two-block offload group.")


def case_identity(upstream: Path, name: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("--case is an upstream cases/<name> directory name.")
    directory = upstream / "cases" / name
    request = read_json(directory / "request.json")
    files = {str(p.relative_to(upstream)): digest_file(p) for p in
             (directory / "request.json", directory / "prompt.txt")}
    media = []
    for kind in ("images", "videos", "audios"):
        for raw in request.get(kind, []):
            path = Path(raw)
            path = path if path.is_absolute() else upstream / path
            if not path.is_file():
                raise FileNotFoundError(f"Original case media is missing: {path}")
            media.append({"kind": kind, "request_path": raw, "bytes": path.stat().st_size,
                          "sha256": digest_file(path)})
    return {"case": name, "files": files, "media": media,
            "canvas": {key: request[key] for key in ("num_frames", "height", "width")}}


def validate_upstream(upstream: Path, recipe: dict) -> dict:
    revision = git_output(upstream, "rev-parse", "HEAD")
    if revision != recipe["upstream_commit"]:
        raise ValueError(f"Upstream revision mismatch: expected {recipe['upstream_commit']}, got {revision}")
    dirty = git_output(upstream, "status", "--porcelain", "--untracked-files=no", "--", "h3attn", "cases")
    if dirty:
        raise ValueError("Author source/cases have tracked modifications. Use a separate clean pinned checkout.")
    return {"commit": revision, "files": {p: digest_file(upstream / p) for p in UPSTREAM_FILES}}


def model_identity(model_path: str) -> tuple[Path, dict]:
    local = Path(model_path).expanduser()
    if not local.is_dir():
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(repo_id=model_path, local_files_only=True))
    local = local.resolve()
    if not (local / "transformer_ref").is_dir():
        raise FileNotFoundError("H3 Ref2VA snapshot must contain transformer_ref/. Prepare the original weights first.")
    configs, weights = {}, []
    for path in sorted(local.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(local))
        if path.suffix == ".json":
            configs[rel] = digest_file(path)
        elif path.suffix in (".safetensors", ".bin"):
            resolved = path.resolve()
            weights.append({"path": rel, "bytes": path.stat().st_size,
                            "blob_name": resolved.name,
                            "mtime_ns": path.stat().st_mtime_ns})
    if not weights:
        raise FileNotFoundError(f"No local H3 checkpoint shards found in {local}")
    return local, {"resolved_path": str(local), "snapshot_name": local.name,
                   "config_sha256": configs, "weights": weights,
                   "weight_identity_method": "local snapshot/config hashes/shard names+sizes+mtime; not a full shard rehash"}


def import_author(upstream: Path, recipe: dict):
    sys.path.insert(0, str(upstream))
    if (upstream / ".pydeps").is_dir():
        sys.path.insert(0, str(upstream / ".pydeps"))
    generate = importlib.import_module("h3attn.generate")
    pipeline = importlib.import_module("h3attn.pipeline")
    if not Path(generate.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError("h3attn imported from a different checkout.")
    import diffusers
    base = Path(diffusers.__file__).resolve().parent
    observed = {path: blob_hash(base / path) for path in recipe["diffusers_blobs"]}
    if observed != recipe["diffusers_blobs"]:
        bad = [path for path, value in observed.items() if value != recipe["diffusers_blobs"][path]]
        raise RuntimeError(f"Pinned Diffusers source mismatch: {bad}. Use the author's scripts/env.sh dependency installer.")
    return generate, pipeline, observed


def author_argv(arm: str, case: str, seed: int, output: Path, recipe: dict) -> list[str]:
    a = recipe["author"]
    argv = ["h3attn.generate", "--case", case, "--seed", str(seed), "--name", arm,
            "--out-dir", str(output), "--num-inference-steps", str(a["num_inference_steps"]),
            "--rule", "dense" if arm == "dense" else a["rule"]]
    for key in ("top_p", "pooling", "short_segment_tokens", "head_group", "row_chunk",
                "route_from", "refresh_every", "frozen_rows", "warmup_rows", "dense_step_fraction"):
        argv.extend(["--" + key.replace("_", "-"), str(a[key])])
    argv.extend(["--dense-layers", *(str(v) for v in a["dense_layers"])])
    return argv


def output_directory(args) -> Path:
    return Path(args.output).expanduser().resolve() / args.case / f"seed_{args.seed:06d}" / args.placement


def same_pair_budget(control: dict, candidate: dict) -> bool:
    """Fixed query-row budget; legal exchanges may redistribute key roles."""
    if not math.isclose(control["sparse_call_share"], candidate["sparse_call_share"], rel_tol=1e-7, abs_tol=1e-9):
        return False
    for section in ("sparse_layers", "all_layers"):
        for key in ("all", "cond_rows", "tgt_rows"):
            if not math.isclose(control[section][key], candidate[section][key], rel_tol=1e-7, abs_tol=1e-9):
                return False
    return True


def verify_artifacts(directory: Path, receipt: dict, suffix: str | None = None) -> None:
    artifacts = receipt.get("artifacts", {})
    expected = [f"gen_{receipt['arm']}.{ext}" for ext in ("json", "npz", "mp4")
                if suffix is None or ext == suffix]
    for name in expected:
        path, info = directory / name, artifacts.get(name)
        if info is None or not path.is_file() or path.stat().st_size != info["bytes"] or digest_file(path) != info["sha256"]:
            raise RuntimeError(f"Completed artifact does not match its recorded bytes: {path}")


def runtime_identity(torch) -> dict:
    packages = {}
    for name in ("torch", "diffusers", "transformers", "accelerate", "numpy", "torchaudio", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    devices = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        devices.append({"index": i, "name": p.name, "uuid": str(getattr(p, "uuid", "unknown")),
                        "total_bytes": p.total_memory})
    return {"python": sys.version, "packages": packages, "cuda": torch.version.cuda, "devices": devices,
            "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT",
                                                      "SLURM_JOB_QOS", "SLURM_JOB_NODELIST", "CUDA_VISIBLE_DEVICES")},
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "sdp_enabled": {"flash": torch.backends.cuda.flash_sdp_enabled(),
                            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                            "math": torch.backends.cuda.math_sdp_enabled()},
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def run_one(args) -> int:
    out = output_directory(args)
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / f"gen_{args.arm}.receipt.json"
    receipt = {"schema": 1, "status": "starting", "phase": "preflight", "arm": args.arm, "case": args.case, "seed": args.seed,
               "placement": args.placement, "started_unix": time.time(), "cluster_execution": False}
    installed = None
    executor = None
    try:
        recipe = read_json(Path(args.config).resolve())
        if args.seed < 0:
            raise ValueError("Use a nonnegative generation seed.")
        validate_recipe(recipe, args.placement)
        upstream = Path(args.upstream_dir).expanduser().resolve()
        source = validate_upstream(upstream, recipe)
        case = case_identity(upstream, args.case)
        model, model_info = model_identity(args.model_path)
        generate, pipeline, blobs = import_author(upstream, recipe)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the complete original H3 experiment.")
        runtime = runtime_identity(torch)
        contract = {"source": source, "case": case, "model": model_info,
                    "diffusers_blobs": blobs, "author_recipe": recipe["author"],
                    "seed": args.seed, "placement": args.placement,
                    "sparse_backend": recipe.get("sparse_backend", "masked"),
                    "group_offload": recipe["group_offload"] if args.placement == "block_offload" else None,
                    "packages": runtime["packages"], "cuda": runtime["cuda"],
                    "gpu_names": [d["name"] for d in runtime["devices"]],
                    "tf32_matmul": runtime["tf32_matmul"], "sdp_enabled": runtime["sdp_enabled"]}
        contract_sha = digest_object(contract)
        own_files = {str(path.relative_to(ROOT)): digest_file(path)
                     for path in sorted(Path(__file__).parent.rglob("*.py"))}
        receipt.update(contract=contract, contract_sha256=contract_sha, runtime=runtime,
                       recipe=recipe, implementation_files=own_files,
                       implementation_sha256=digest_object(own_files), cluster_execution=bool(os.environ.get("SLURM_JOB_ID")))
        existing = read_json(receipt_path) if receipt_path.exists() else {}
        artifacts = [out / f"gen_{args.arm}.{ext}" for ext in ("json", "npz", "mp4")]
        if existing.get("status") == "completed" and not args.rerun:
            if (existing.get("contract_sha256") != contract_sha or existing.get("recipe") != recipe
                    or existing.get("implementation_sha256") != receipt["implementation_sha256"]):
                raise RuntimeError("Existing result uses another contract or implementation; use a new output root or --rerun.")
            if all(path.is_file() and path.stat().st_size for path in artifacts):
                verify_artifacts(out, existing)
                print(f"Reusing completed, matching {receipt_path}")
                return 0
            raise RuntimeError("Completed receipt is missing output artifacts; use --rerun to regenerate.")
        if args.arm != "dense":
            dense = read_json(out / "gen_dense.receipt.json")
            if dense.get("status") != "completed" or dense.get("contract_sha256") != contract_sha:
                raise RuntimeError("Run the full dense case with the same source, inputs, model and placement first.")
        receipt["status"] = "loading"
        (out / "comparison.json").unlink(missing_ok=True)
        write_json(receipt_path, receipt)
        original_load, original_install = generate.load_pipeline, generate.install
        original_request, original_save = generate.run_request, generate.save_outputs
        original_id, original_argv, original_cwd = pipeline.REPO_ID, sys.argv, Path.cwd()
        pipeline.REPO_ID = str(model)
        state = {}

        def load_pipeline():
            receipt["phase"] = "model_loading"
            loading_started = time.perf_counter()
            if args.placement == "author":
                pipe = original_load()
                receipt["load_wall_seconds"] = time.perf_counter() - loading_started
                return pipe
            from diffusers import ComponentsManager, ModularPipeline
            manager = ComponentsManager()
            # Group residency differs from the full model footprint. Evict inactive components
            # before a new component executes; all arms use this exact scheduling policy.
            manager.enable_auto_cpu_offload(device="cuda", offload_strategy=lambda hooks, **_: hooks)
            pipe = ModularPipeline.from_pretrained(str(model), workflow="ref2va", components_manager=manager)
            pipe.load_components(dtype=torch.bfloat16)
            transformer = pipeline.find_transformer(pipe)
            transformer.enable_group_offload(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                             offload_type="block_level", num_blocks_per_group=2,
                                             use_stream=False, record_stream=False, non_blocking=False)
            receipt["load_wall_seconds"] = time.perf_counter() - loading_started
            return pipe

        def install(transformer, tracker, make_processor):
            nonlocal installed, executor
            processors = []
            def factory(layer):
                processor = make_processor(layer)
                processors.append(processor)
                return processor
            original_install(transformer, tracker, factory)
            state["tracker"], state["transformer"] = tracker, transformer
            receipt["transformer"] = {"class": type(transformer).__name__,
                                      "layers": len(transformer.transformer_blocks),
                                      "heads": transformer.transformer_blocks[0].attn.heads,
                                      "parameter_dtypes": sorted({str(p.dtype) for p in transformer.parameters()}),
                                      "attention_backend_settings": sorted({str(getattr(p, "_attention_backend", None))
                                                                            for p in processors}),
                                      "sparse_backend": ("native_dense" if args.arm == "dense" else
                                                         "author_masked_dense_QK_FP32_softmax_cast_PV")}
            if args.arm == "functional_m5":
                from .calibrator import CalibrationConfig, install_calibrator
                options = dict(recipe["functional"])
                options["layers"] = tuple(options["layers"])
                options["actor_heads"] = tuple(options["actor_heads"])
                installed = install_calibrator(transformer, tracker, processors[0].sparse, CalibrationConfig(**options))
                if "deployed" in recipe:
                    from .deploy_runtime import attach
                    attach(installed, out / "deployed", recipe["deployed"])
                elif "joint" in recipe:
                    if recipe.get("sparse_backend") != "triton":
                        raise ValueError("joint verification requires triton")
                    from .joint_runtime import attach
                    attach(installed, out / "joint", recipe["joint"])
            backend = recipe.get("sparse_backend", "masked")
            if args.arm != "dense" and backend != "masked":
                from .sparse_executor import SparseExecution
                executor = SparseExecution(processors[0].sparse, backend)
                receipt["transformer"]["sparse_backend"] = backend

        def run_request(pipe, namespace):
            receipt["phase"] = "full_request"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = original_request(pipe, namespace)
            torch.cuda.synchronize()
            receipt["request_wall_seconds"] = time.perf_counter() - start
            receipt["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            receipt["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            return result

        def save_outputs(result, stem):
            receipt["phase"] = "serialization"
            start = time.perf_counter()
            original_save(result, stem)
            receipt["serialization_wall_seconds"] = time.perf_counter() - start

        generate.load_pipeline, generate.install = load_pipeline, install
        generate.run_request, generate.save_outputs = run_request, save_outputs
        argv = author_argv(args.arm, args.case, args.seed, out, recipe)
        receipt["author_argv"] = argv
        receipt["status"] = "running"
        write_json(receipt_path, receipt)
        started = time.perf_counter()
        try:
            os.chdir(upstream)
            sys.argv = argv
            with torch.inference_mode():
                generate.main()
            if installed is not None:
                receipt["calibration"] = installed.finalize()
            if executor is not None:
                receipt["sparse_execution"] = executor.report()
        finally:
            if executor is not None:
                executor.remove()

            if installed is not None:
                installed.remove()
            generate.load_pipeline, generate.install = original_load, original_install
            generate.run_request, generate.save_outputs = original_request, original_save
            pipeline.REPO_ID, sys.argv = original_id, original_argv
            os.chdir(original_cwd)
        receipt["load_request_save_wall_seconds"] = time.perf_counter() - started
        report = read_json(out / f"gen_{args.arm}.json")
        expected_calls = recipe["author"]["num_inference_steps"] - 1
        if report["model_calls"] != expected_calls:
            raise RuntimeError(f"Author model-call count changed: {report['model_calls']} != {expected_calls}")
        if args.arm == "functional_m5" and (out / "gen_author_m5.receipt.json").exists():
            control_receipt = read_json(out / "gen_author_m5.receipt.json")
            if control_receipt.get("status") == "completed" and control_receipt.get("contract_sha256") == contract_sha:
                if not same_pair_budget(control_receipt["author_report"]["pair_density"], report["pair_density"]):
                    raise RuntimeError("Functional and author frozen masks have different token-pair densities.")
        receipt["author_report"] = report
        receipt["artifacts"] = {p.name: {"bytes": p.stat().st_size, "sha256": digest_file(p)} for p in artifacts}
        receipt["status"] = "completed"
        receipt["phase"] = "completed"
        receipt["completed_unix"] = time.time()
        write_json(receipt_path, receipt)
        print(json.dumps({"receipt": str(receipt_path), "status": "completed"}, ensure_ascii=False))
        return 0
    except Exception as exc:
        name = type(exc).__name__
        receipt["status"] = "resource_blocked" if "OutOfMemory" in name or "out of memory" in str(exc).lower() else "failed"
        receipt["error"] = {"type": name, "message": str(exc), "traceback": traceback.format_exc()}
        receipt["attempt_elapsed_seconds"] = time.time() - receipt["started_unix"]
        if executor is not None:
            with contextlib.suppress(Exception):
                receipt["sparse_execution"] = executor.report()
                executor.remove()
        if installed is not None:
            with contextlib.suppress(Exception):
                receipt["calibration"] = installed.report()
                installed.remove()
        # Preserve an earlier completed receipt when a mismatched rerun was refused.
        target = receipt_path
        if target.exists() and read_json(target).get("status") == "completed":
            target = out / f"gen_{args.arm}.attempt_failed.json"
        write_json(target, receipt)
        print(f"{receipt['status']}: {exc}\nReceipt: {target}", file=sys.stderr)
        return 2


def create_matrix(args) -> int:
    recipe = read_json(Path(args.config))
    validate_recipe(recipe, args.placement)
    if not args.seeds or min(args.seeds) < 0 or len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Generation seeds must be nonnegative and unique; duplicate tasks would share output files.")
    cases = [line.strip() for line in Path(args.case_list).read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Provide a nonempty external case list with unique upstream case names.")
    tasks = []
    upstream = Path(args.upstream_dir).expanduser().resolve()
    source = validate_upstream(upstream, recipe)
    identities = {name: case_identity(upstream, name) for name in cases}
    for seed in args.seeds:
        for name in cases:
            index = len(tasks)
            arms = list(ARMS) if index % 2 == 0 else ["dense", "functional_m5", "author_m5"]
            tasks.append({"task_id": index, "case": name, "seed": seed, "arms": arms,
                          "placement": args.placement, "model_path": args.model_path,
                          "config": str(Path(args.config).resolve()), "config_sha256": digest_file(Path(args.config)),
                          "output": str(Path(args.output).expanduser().resolve()), "upstream_dir": str(upstream),
                          "case_sha256": digest_object(identities[name]), "upstream_commit": source["commit"]})
    output = Path(args.tasks_file).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Matrix is already frozen: {output}. Choose another task filename.")
    output.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
    print(json.dumps({"tasks_file": str(output), "tasks": len(tasks), "arms_per_case": 3,
                      "tasks_sha256": digest_file(output)}, ensure_ascii=False, indent=2))
    return 0


def list_cases(args) -> int:
    upstream = Path(args.upstream_dir).expanduser().resolve()
    recipe = read_json(Path(args.config))
    validate_upstream(upstream, recipe)
    cases = sorted(path.name for path in (upstream / "cases").iterdir()
                   if path.is_dir() and (path / "request.json").is_file() and (path / "prompt.txt").is_file())
    if not cases:
        raise FileNotFoundError("The pinned original checkout contains no complete case definitions.")
    if args.only:
        if len(args.only) != len(set(args.only)) or any(name not in cases for name in args.only):
            raise ValueError("--only must select distinct existing original case names.")
        cases = list(args.only)
    output = Path(args.output_case_list).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(cases) + "\n")
    print(json.dumps({"case_list": str(output), "cases": cases, "count": len(cases)}, ensure_ascii=False, indent=2))
    return 0


def run_task(args) -> int:
    tasks = [json.loads(line) for line in Path(args.tasks_file).read_text().splitlines() if line.strip()]
    matches = [task for task in tasks if task["task_id"] == args.task_id]
    if len(matches) != 1:
        raise ValueError("task_id must identify exactly one row of the frozen task matrix.")
    task = matches[0]
    if digest_file(Path(task["config"])) != task["config_sha256"]:
        raise RuntimeError("Recipe changed after freezing the task matrix.")
    if digest_object(case_identity(Path(task["upstream_dir"]), task["case"])) != task["case_sha256"]:
        raise RuntimeError("Original case/media changed after freezing the task matrix.")
    if task["arms"][0] != "dense" or set(task["arms"]) != set(ARMS):
        raise RuntimeError("Each paired task must contain dense followed by the two sparse arms.")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    for arm in task["arms"]:
        command = [sys.executable, "-m", "tools.h3_author_compare.cli", "run", "--arm", arm]
        for key in ("upstream_dir", "case", "seed", "output", "config", "model_path", "placement"):
            command.extend(["--" + key.replace("_", "-"), str(task[key])])
        code = subprocess.call(command, cwd=ROOT, env=env)
        if code:
            return code
    return evaluate_task(task)


def finite_number(value: float):
    return float(value) if math.isfinite(float(value)) else str(float(value))


def evaluate_task(task: dict) -> int:
    import numpy as np
    upstream = Path(task["upstream_dir"]).resolve()
    recipe = read_json(Path(task["config"]))
    validate_upstream(upstream, recipe)
    sys.path.insert(0, str(upstream))
    evaluation = importlib.import_module("h3attn.evaluate")
    namespace = argparse.Namespace(**task)
    directory = output_directory(namespace)
    receipts = {arm: read_json(directory / f"gen_{arm}.receipt.json") for arm in ARMS}
    hashes = {r.get("contract_sha256") for r in receipts.values()}
    if len(hashes) != 1 or None in hashes or any(r.get("status") != "completed" for r in receipts.values()):
        raise RuntimeError("All three completed arms must share one comparison contract.")
    for receipt in receipts.values():
        verify_artifacts(directory, receipt, suffix="npz")
    a, f = receipts["author_m5"], receipts["functional_m5"]
    if not same_pair_budget(a["author_report"]["pair_density"], f["author_report"]["pair_density"]):
        raise RuntimeError("Actual paired token-pair budget mismatch.")
    dense = np.load(directory / "gen_dense.npz")
    scores = {}
    for arm in ARMS[1:]:
        run = np.load(directory / f"gen_{arm}.npz")
        if (run["video"].shape != dense["video"].shape or run["audio"].shape != dense["audio"].shape
                or int(run["sampling_rate"]) != int(dense["sampling_rate"])):
            raise RuntimeError("Paired media have mismatched shapes or sampling rates; do not silently truncate.")
        snr, mel = evaluation.audio_metrics(dense["audio"], run["audio"], int(dense["sampling_rate"]))
        scores[arm] = {"video_psnr": finite_number(evaluation.psnr(dense["video"], run["video"])),
                       "video_ssim": finite_number(evaluation.ssim(dense["video"], run["video"])),
                       "audio_snr": finite_number(snr), "audio_log_mel_l1": finite_number(mel)}
    summary = {"case": task["case"], "seed": task["seed"], "contract_sha256": next(iter(hashes)),
               "metrics_against_dense": scores, "pair_density_equal": True,
               "pair_density_by_arm": {arm: receipts[arm]["author_report"]["pair_density"] for arm in ARMS[1:]},
               "request_seconds": {arm: r["request_wall_seconds"] for arm, r in receipts.items()},
               "sparse_backend": f.get("contract", {}).get("sparse_backend", "masked"),
               "sparse_execution_by_arm": {arm: receipts[arm].get("sparse_execution") for arm in ARMS[1:]},
               "functional_overhead": calibration_cost_summary(f.get("calibration")),
               "calibration": f.get("calibration"),
               "interpretation": ("Paired full-request timings include backend preparation, model execution, "
                                  "calibration, refresh, and compilation when triggered. Use the dedicated "
                                  "microbenchmark for isolated kernel timings. Media distances are relative "
                                  "to dense; semantic quality and AV-sync require separate evaluation.")}
    write_json(directory / "comparison.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


def calibration_cost_summary(calibration: dict | None) -> dict:
    """Account for initial fitting, every refresh fit, and refresh probes once."""
    if not calibration:
        return {"initial_calibration_seconds": None, "refresh_calibration_seconds": None,
                "refresh_probe_seconds": None, "calibration_seconds": None,
                "functional_overhead_seconds": None, "accepted_swaps": None, "selection_status": ""}
    initial = calibration.get("windows", [])
    checks = calibration.get("refresh_checks", [])
    refreshed = [check["calibration"] for check in checks if "calibration" in check]
    initial_seconds = sum(window.get("wall_seconds", 0.0) for window in initial)
    refresh_seconds = sum(window.get("wall_seconds", 0.0) for window in refreshed)
    probes = sum(check.get("probe_seconds", 0.0) for check in checks)
    windows = initial + refreshed
    return {"initial_calibration_seconds": initial_seconds,
            "refresh_calibration_seconds": refresh_seconds, "refresh_probe_seconds": probes,
            "calibration_seconds": initial_seconds + refresh_seconds,
            "functional_overhead_seconds": initial_seconds + refresh_seconds + probes,
            "accepted_swaps": sum(window.get("accepted_swaps", 0) for window in windows),
            "selection_status": ";".join(window.get("selection_status", window.get("status", "unknown"))
                                         for window in windows)}


def summarize(args) -> int:
    """Keep every planned case, including pending/failed/no-change outcomes."""
    tasks = [json.loads(line) for line in Path(args.tasks_file).read_text().splitlines() if line.strip()]
    rows, pairs = [], []
    for task in tasks:
        directory = output_directory(argparse.Namespace(**task))
        pair_path = directory / "comparison.json"
        pair = read_json(pair_path) if pair_path.is_file() else None
        if pair is not None:
            pairs.append({"task_id": task["task_id"], "comparison": pair})
        for arm in ARMS:
            path = directory / f"gen_{arm}.receipt.json"
            receipt = read_json(path) if path.is_file() else {}
            row = {"task_id": task["task_id"], "case": task["case"], "seed": task["seed"], "arm": arm,
                   "status": receipt.get("status", "pending"), "placement": task["placement"],
                   "request_seconds": receipt.get("request_wall_seconds"),
                   "peak_allocated_bytes": receipt.get("peak_allocated_bytes"),
                   "execution_backend": ("native_dense" if arm == "dense" else
                                         receipt.get("contract", {}).get("sparse_backend", "masked")),
                   "receipt": str(path), "video": str(directory / f"gen_{arm}.mp4")}
            if pair is not None and arm != "dense":
                row.update(pair["metrics_against_dense"][arm])
            row.update(calibration_cost_summary(receipt.get("calibration")))
            route_cache = (receipt.get("sparse_execution", {}).get("route_cache") or {})
            for key in ("builds", "hits", "invalidations", "peak_index_bytes"):
                row[f"route_cache_{key}"] = route_cache.get(key)
            rows.append(row)
    summary = {"schema": 1, "planned_cases": len(tasks), "completed_comparisons": len(pairs),
               "tasks_sha256": digest_file(Path(args.tasks_file)), "runs": rows, "comparisons": pairs,
               "status_counts": {status: sum(row["status"] == status for row in rows)
                                 for status in sorted({row["status"] for row in rows})}}
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "matrix_summary.json", summary)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "matrix_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: summary[key] for key in ("planned_cases", "completed_comparisons", "status_counts")}, indent=2))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    for name in ("run", "matrix", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--upstream-dir", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--config", default=str(DEFAULT_CONFIG))
        p.add_argument("--model-path", default="MiniMaxAI/MiniMax-H3")
        p.add_argument("--placement", choices=("author", "block_offload"), default="author")
        if name == "matrix":
            p.add_argument("--case-list", required=True)
            p.add_argument("--tasks-file", required=True)
            p.add_argument("--seeds", type=int, nargs="+", default=[0])
        else:
            p.add_argument("--case", required=True)
            p.add_argument("--seed", type=int, default=0)
        if name == "run":
            p.add_argument("--arm", choices=ARMS, required=True)
            p.add_argument("--rerun", action="store_true")
    task = sub.add_parser("run-task")
    task.add_argument("--tasks-file", required=True)
    task.add_argument("--task-id", type=int, required=True)
    cases = sub.add_parser("cases")
    cases.add_argument("--upstream-dir", required=True)
    cases.add_argument("--config", default=str(DEFAULT_CONFIG))
    cases.add_argument("--output-case-list", required=True)
    cases.add_argument("--only", nargs="+", help="Freeze an explicit subset for the first complete paired pilot.")
    aggregate = sub.add_parser("summarize")
    aggregate.add_argument("--tasks-file", required=True)
    aggregate.add_argument("--output", required=True)
    return result


def main() -> int:
    args = parser().parse_args()
    if args.command == "run":
        return run_one(args)
    if args.command == "matrix":
        return create_matrix(args)
    if args.command == "run-task":
        return run_task(args)
    if args.command == "cases":
        return list_cases(args)
    if args.command == "summarize":
        return summarize(args)
    return evaluate_task(vars(args))


if __name__ == "__main__":
    raise SystemExit(main())
