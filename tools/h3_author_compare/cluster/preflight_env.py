"""Inspect a real allocation without loading or changing the H3 model.

The full-case Dense run, not a VRAM estimate, is the model resource gate.
Reports and all private inputs must stay outside the public checkout.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ARMS = {"dense", "author_m5", "functional_m5"}
PLACEMENTS = {"author", "block_offload"}
REPO = Path(__file__).resolve().parents[3]


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def read_cases(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not names:
        raise ValueError("case list is empty")
    if len(set(names)) != len(names):
        raise ValueError("case list contains duplicates")
    return names


def read_tasks(path: Path) -> list[dict]:
    tasks = []
    required = {"task_id", "case", "seed", "arms", "placement", "model_path",
                "config", "output", "upstream_dir", "config_sha256",
                "case_sha256", "upstream_commit"}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        task = json.loads(line)
        if not isinstance(task, dict) or not required <= task.keys():
            raise ValueError(f"task line {line_number} does not satisfy the task schema")
        if type(task["task_id"]) is not int or task["task_id"] != len(tasks):
            raise ValueError("task IDs must be contiguous integers starting at zero")
        if type(task["seed"]) is not int or task["seed"] < 0:
            raise ValueError("task seed must be a nonnegative integer")
        arms = task["arms"]
        if (not isinstance(arms, list) or not arms or arms[0] != "dense"
                or any(not isinstance(arm, str) or arm not in ARMS for arm in arms)
                or len(set(arms)) != len(arms) or set(arms) != ARMS):
            raise ValueError("each task must start with Dense and contain all three unique arms")
        if task["placement"] not in PLACEMENTS:
            raise ValueError("unknown task placement")
        for key in ("case", "model_path", "config", "output", "upstream_dir"):
            if not isinstance(task[key], str) or not task[key].strip():
                raise ValueError(f"task {key} must be a nonempty string")
        tasks.append(task)
    if not tasks:
        raise ValueError("task matrix is empty")
    return tasks


def local_model_path(value: str) -> Path | None:
    candidate = Path(value).expanduser()
    if candidate.is_absolute() or value.startswith((".", "~")) or candidate.exists():
        return candidate.resolve()
    return None  # A hub ID; this inspection does not download it.


def git_identity(path: Path) -> dict:
    try:
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
                              check=True, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD", "--"],
                               capture_output=True, timeout=10)
        return {"head": head, "tracked_changes": dirty.returncode == 1,
                "tracked_diff_check_ok": dirty.returncode in (0, 1)}
    except (OSError, subprocess.SubprocessError):
        return {"head": None, "status": "no_git_metadata_runner_must_hash_source_files"}


def host_memory() -> dict:
    result = {}
    try:
        rows = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                rows[key] = int(value.split()[0]) * 1024
        result.update(rows)
    except (OSError, ValueError):
        pass
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(name).read_text().strip()
            result["cgroup_limit_bytes"] = int(value) if value.isdigit() else value
            break
        except OSError:
            pass
    return result


def check_functional_imports(upstream: Path, repo: Path) -> dict:
    """Resolve the actual author entry and lazy H3 dependencies, without weights.

    Run once during bootstrap. The allocated CLI performs its own imports and
    pinned-source checks, so the GPU preflight does not repeat this extra pass.
    """
    prefix = [str(repo), str(upstream / ".pydeps"), str(upstream)]
    sys.path[:] = prefix + [entry for entry in sys.path if entry not in prefix]
    importlib.invalidate_caches()
    targets = (
        ("h3attn.generate", ()),
        ("h3attn.pipeline", ()),
        ("diffusers", ("ComponentsManager", "ModularPipeline")),
        ("diffusers.models.transformers.transformer_minimax_h3",
         ("MiniMaxH3AttnProcessor", "MiniMaxH3Transformer3DModel")),
        ("diffusers.models.autoencoders.autoencoder_kl_minimax_h3", ("AutoencoderKLMiniMaxH3",)),
        ("diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio", ("AutoencoderKLMiniMaxH3Audio",)),
        ("diffusers.modular_pipelines.minimax_h3",
         ("MiniMaxH3AudioReference", "MiniMaxH3ImageReference", "MiniMaxH3VideoReference")),
        ("diffusers.modular_pipelines.minimax_h3.encoders", ()),
        ("transformers", ("Qwen2TokenizerFast", "Qwen3VLForConditionalGeneration", "Qwen3VLProcessor")),
        ("av", ()), ("imageio", ()), ("imageio_ffmpeg", ()),
    )
    results = []
    for module_name, symbols in targets:
        row = {"module": module_name, "symbols": list(symbols)}
        try:
            module = importlib.import_module(module_name)
            origin = getattr(module, "__file__", None)
            row["origin"] = str(Path(origin).resolve()) if origin else None
            if module_name.startswith("h3attn.") and (not origin or not inside(Path(origin), upstream)):
                raise ImportError("author module resolved outside H3_UPSTREAM_DIR")
            for symbol in symbols:
                resolved = getattr(module, symbol)
                if ".dummy_" in getattr(resolved, "__module__", ""):
                    raise ImportError(f"{symbol} is a placeholder for an unavailable dependency")
            row["status"] = "imported"
        except Exception as exc:
            row.update(status="missing_or_incompatible", error_type=type(exc).__name__,
                       error=str(exc)[:4000])
        results.append(row)
    return {"status": "passed" if all(row["status"] == "imported" for row in results) else "blocked",
            "weights_loaded": False, "models_instantiated": False,
            "pythonpath_prefix": prefix, "imports": results}


def inspect(args: argparse.Namespace) -> dict:
    repo = Path(args.repo_dir).expanduser().resolve()
    errors, warnings = [], []
    report = {
        "schema": "h3_cluster_environment_v1",
        "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": platform.node(), "python": sys.version,
        "python_executable": str(Path(sys.executable).resolve()),
        "repo": {"path": str(repo), **git_identity(repo)},
        "errors": errors, "warnings": warnings,
        "resource_gate": {"performed": False, "required_precision": "bfloat16",
                          "same_backend_required": True,
                          "decision": "full_case_dense_execution_required",
                          "multi_gpu_memory_is_not_pooled": True},
    }

    def external(label: str, value: str, exists: bool = False) -> Path | None:
        if not value:
            errors.append(f"{label} is required")
            return None
        raw = Path(value).expanduser()
        if not raw.is_absolute():
            errors.append(f"{label} must be an absolute external path")
        path = raw.resolve()
        if inside(path, repo):
            errors.append(f"{label} must be outside the public FFNDS checkout")
        if exists and not path.exists():
            errors.append(f"{label} does not exist: {path}")
        return path

    output = external("output", args.output)
    if args.report:
        external("report", args.report)
    cases = []
    tasks = None
    if args.tasks_file:
        task_path = external("tasks_file", args.tasks_file, exists=True)
        try:
            tasks = read_tasks(task_path) if task_path else []
            if args.task_id is not None:
                if args.task_id < 0 or args.task_id >= len(tasks):
                    raise ValueError("task index is outside the frozen matrix")
                tasks = [tasks[args.task_id]]
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"task matrix: {exc}")
            tasks = []
    if tasks is None:
        if args.case_list:
            case_list = external("case_list", args.case_list, exists=True)
            try:
                cases = read_cases(case_list) if case_list else []
            except (OSError, ValueError) as exc:
                errors.append(f"case list: {exc}")
        elif args.case:
            cases = [args.case]
        else:
            errors.append("a case, external case list or external task matrix is required")
        tasks = [{"case": name, "upstream_dir": args.upstream_dir,
                  "output": args.output, "config": args.config,
                  "model_path": args.model_path} for name in cases]

    checked_upstreams = {}
    checked_models = {}
    checked_configs = {}
    case_records = []
    for task in tasks:
        upstream = external("upstream_dir", task["upstream_dir"], exists=True)
        external("task_output", task["output"])
        if upstream is not None:
            if not upstream.is_dir():
                errors.append("upstream_dir must be a directory")
            key = str(upstream)
            if key not in checked_upstreams:
                identity = git_identity(upstream)
                checked_upstreams[key] = identity
                expected = os.environ.get("H3_UPSTREAM_COMMIT", "")
                if expected and identity.get("head") != expected:
                    errors.append("upstream revision differs from H3_UPSTREAM_COMMIT")
            name = task["case"]
            fragment = Path(name)
            base = (upstream / "cases").resolve()
            case_path = (base / fragment).resolve()
            if fragment.is_absolute() or ".." in fragment.parts or not fragment.parts:
                errors.append("case name must stay within upstream cases/")
            elif not inside(case_path, base) or case_path == base:
                errors.append("case path escapes upstream cases/")
            elif not case_path.exists():
                errors.append(f"upstream case does not exist: {name}")
            case_records.append({"case": name, "path": str(case_path),
                                 "exists": case_path.exists()})
        config = Path(task["config"]).expanduser().resolve()
        checked_configs[str(config)] = {"exists": config.is_file()}
        if not config.is_file():
            errors.append(f"frozen recipe does not exist: {config}")
        model = task["model_path"]
        if model in checked_models:
            continue
        local = local_model_path(model)
        if local is None:
            checked_models[model] = {"kind": "hub_id", "local_availability": "not_verified"}
            warnings.append("hub model ID is not evidence of locally available weights")
        else:
            external("model_path", str(local), exists=True)
            checked_models[model] = {"kind": "local_snapshot", "path": str(local),
                                     "exists": local.exists(),
                                     "identity_and_completeness": "runner_must_verify"}
    report.update(upstreams=checked_upstreams, cases=case_records,
                  model_inputs=checked_models, configs=checked_configs,
                  output=str(output) if output else None)

    cache_names = ("HF_HOME", "HF_HUB_CACHE", "XDG_CACHE_HOME", "TRITON_CACHE_DIR",
                   "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR")
    report["cache_paths"] = {}
    for name in cache_names:
        value = os.environ.get(name)
        if value:
            path = external(name, value)
            report["cache_paths"][name] = str(path) if path else None
    names = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
             "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS",
             "SLURM_JOB_GPUS", "SLURM_GPUS", "SLURM_GPUS_PER_NODE",
             "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
             "CUDA_VISIBLE_DEVICES")
    report["allocation"] = {name: os.environ.get(name) for name in names}
    if args.require_slurm and not os.environ.get("SLURM_JOB_ID"):
        errors.append("a real Slurm allocation is required")
    report["host_memory"] = host_memory()
    if args.check_imports:
        if len(checked_upstreams) != 1:
            errors.append("functional bootstrap requires one authorized upstream checkout")
        else:
            upstream = Path(next(iter(checked_upstreams)))
            result = check_functional_imports(upstream, repo)
            report["functional_imports"] = result
            if result["status"] != "passed":
                failed = [row["module"] for row in result["imports"] if row["status"] != "imported"]
                errors.append("functional dependencies missing or incompatible: " + ", ".join(failed))
    packages = ("torch", "torchvision", "triton", "diffusers", "transformers", "tokenizers",
                "safetensors", "huggingface-hub", "flash-attn", "accelerate", "einops",
                "av", "imageio", "imageio-ffmpeg", "importlib_metadata", "zipp",
                "numpy", "scipy", "librosa", "soundfile", "Pillow", "scikit-image")
    report["packages"] = {}
    for name in packages:
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    report["gpus"] = []
    # Inspect CUDA only on request. Bootstrap on a login node never allocates a
    # GPU context. The Slurm wrapper exits this process before loading the model.
    if args.require_cuda:
        if args.require_slurm and not os.environ.get("SLURM_JOB_ID"):
            report["cuda_probe"] = "not_attempted_without_slurm_allocation"
        else:
            try:
                import torch
                report["torch_cuda_build"] = torch.version.cuda
                if not torch.cuda.is_available():
                    errors.append("CUDA is unavailable in this allocated Python environment")
                else:
                    for index in range(torch.cuda.device_count()):
                        with torch.cuda.device(index):
                            props = torch.cuda.get_device_properties(index)
                            free, total = torch.cuda.mem_get_info(index)
                            try:
                                bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
                            except TypeError:
                                bf16 = torch.cuda.is_bf16_supported()
                            report["gpus"].append({
                                "index": index, "name": props.name,
                                "compute_capability": [props.major, props.minor],
                                "total_bytes": total, "free_bytes_at_probe": free,
                                "native_bfloat16_supported": bool(bf16),
                            })
                            if not bf16:
                                errors.append(f"GPU {index} does not support the required BF16 path")
                    if not report["gpus"]:
                        errors.append("no visible allocated GPU")
            except Exception as exc:
                errors.append(f"CUDA environment probe failed: {type(exc).__name__}: {exc}")
    else:
        report["cuda_probe"] = "not_attempted_cpu_inventory_only"
    report["status"] = ("environment_blocked" if errors else
                        "environment_ready_model_untested" if args.require_cuda else
                        "cpu_inventory_complete_model_untested")
    return report


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=str(REPO))
    parser.add_argument("--upstream-dir", default=os.environ.get("H3_UPSTREAM_DIR", ""))
    parser.add_argument("--output", default=os.environ.get("H3_OUTPUT_DIR", ""))
    parser.add_argument("--model-path", default=os.environ.get("H3_MODEL_PATH", "MiniMaxAI/MiniMax-H3"))
    parser.add_argument("--config", default=os.environ.get("H3_CONFIG", ""))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case")
    group.add_argument("--case-list")
    group.add_argument("--tasks-file")
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--count-tasks", metavar="EXTERNAL_JSONL")
    parser.add_argument("--require-slurm", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--report")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.count_tasks:
        try:
            path = Path(args.count_tasks).expanduser().resolve()
            if inside(path, Path(args.repo_dir)):
                raise ValueError("task matrix must be outside the public checkout")
            print(len(read_tasks(path)))
            return 0
        except (OSError, ValueError, TypeError) as exc:
            print(f"invalid task matrix: {exc}", file=sys.stderr)
            return 2
    report = inspect(args)
    if args.report:
        target = Path(args.report).expanduser().resolve()
        if inside(target, Path(args.repo_dir)):
            print("refusing to write an environment report into the public checkout", file=sys.stderr)
            return 2
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
        except FileExistsError:
            print("refusing to overwrite an existing environment report", file=sys.stderr)
            return 2
        print(json.dumps({"status": report["status"], "report": str(target),
                          "errors": report["errors"]}, ensure_ascii=False))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
