"""Reproducible operator benchmarks for the H3 sparse execution backends.

The default CUDA run requires a real GPU. CPU mode only validates the fixture
and reference arithmetic; it never writes GPU latency or a speedup. The same
post-RoPE Q/K/V, original row mapping and frozen sparse mask feed all sparse
backends. Dense FlashAttention computes full attention as a cost baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
import traceback

try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = ROOT / "configs/h3_author_compare/kernel_baseline_smoke.json"
BACKENDS = ("triton", "dense_flash", "masked", "gather", "flex", "author_packed")


def source_identity():
    paths = sorted((ROOT / "tools/h3_author_compare/kernels").glob("*.py"))
    paths += [Path(__file__), ROOT / "tools/h3_author_compare/author_kernel_baseline.py",
              ROOT / "tools/h3_author_compare/sparse_executor.py"]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths if p.is_file()}
    try:
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"],
                                            stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        head, dirty = None, None
    return {"commit": head, "working_tree_dirty": dirty, "sha256": hashes}


def validate_case(case):
    for key in ("tokens", "heads", "head_dim"):
        if not isinstance(case.get(key), int) or isinstance(case[key], bool) or case[key] < 1:
            raise ValueError(f"case {key} must be a positive integer")
    if case["head_dim"] not in (64, 128):
        raise ValueError("head_dim must be 64 or 128")
    density = case.get("keep_fraction", .25)
    if not math.isfinite(density) or not 0 <= density <= 1:
        raise ValueError("keep_fraction must lie in [0,1]")
    if case.get("layout", "contiguous") not in ("contiguous", "interleaved"):
        raise ValueError("layout must be contiguous or interleaved")
    protected = case.get("protected_tiles", 1)
    if not isinstance(protected, int) or protected < 0 or protected > math.ceil(case["tokens"] / 64):
        raise ValueError("protected_tiles exceeds this layout")


def make_fixture(case, *, dtype, device, seed):
    """Synthetic, frozen geometry; protected rows AND columns plus diagonal."""
    validate_case(case)
    n, h, d = (case[k] for k in ("tokens", "heads", "head_dim"))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.arange(n, dtype=torch.int64) // 64
    if case.get("layout", "contiguous") == "interleaved":
        ids = ids[torch.randperm(n, generator=rng)]
    t = int(ids.max()) + 1
    mask = torch.rand((h, t, t), generator=rng) < case.get("keep_fraction", .25)
    mask |= torch.eye(t, dtype=torch.bool)[None]
    protected = case.get("protected_tiles", 1)
    mask[:, :protected, :] = True
    mask[:, :, :protected] = True
    qkv_rng = torch.Generator(device=device).manual_seed(seed)
    q, k, v = (torch.randn((h, n, d), device=device, dtype=dtype, generator=qkv_rng)
               for _ in range(3))
    return q, k, v, ids, mask


def sampled_reference(q, k, v, ids, mask, query_rows, *, native=False, dense=False):
    """Full-key oracle on selected original queries, with bounded memory.

    FP32 mode keeps its output in FP32. Native mode reproduces native QK and
    scaling rounding, then FP32 softmax -> input-dtype P -> native PV. Neither
    is used as an automatic execution fallback.
    """
    ids = ids.to(q.device)
    rows = query_rows.to(q.device)
    mask = mask.to(q.device)
    outputs, lses = [], []
    for head in range(q.shape[0]):
        logits = ((q[head, rows] @ k[head].T) if native else
                  (q[head, rows].float() @ k[head].float().T)) * q.shape[-1] ** -.5
        logits = logits.float()
        if not dense:
            keep = mask[head, ids[rows]][:, ids]
            logits.masked_fill_(~keep, -math.inf)
        nonempty = torch.isfinite(logits).any(-1)
        safe = torch.where(nonempty[:, None], logits, torch.zeros_like(logits))
        probability = safe.softmax(-1) * nonempty[:, None]
        value = (probability.to(q.dtype) @ v[head]) if native else probability @ v[head].float()
        outputs.append(value.float())
        lses.append(torch.where(nonempty, logits.logsumexp(-1), -math.inf))
    return torch.stack(outputs), torch.stack(lses)


def error_metrics(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("numeric comparison requires identical shapes")
    actual, expected = actual.double(), expected.double()
    finite = bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
    if not finite:
        return {"finite": False, "max_abs": None, "relative_l2": None}
    delta = actual - expected
    return {"finite": True, "max_abs": float(delta.abs().max()),
            "relative_l2": float(delta.norm() / expected.norm().clamp_min(1e-12))}


def lse_metrics(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("LSE comparison requires identical shapes")
    finite = torch.isfinite(expected)
    pattern = (torch.equal(torch.isfinite(actual), finite)
               and torch.equal(torch.isneginf(actual), torch.isneginf(expected)))
    valid = bool(pattern) and not bool(torch.isnan(actual).any()) and not bool(torch.isposinf(actual).any())
    error = None
    if valid:
        error = float((actual[finite].double()-expected[finite].double()).abs().max()) if bool(finite.any()) else 0.
    return {"finite_and_empty_patterns_match": valid, "max_abs": error,
            "passed": valid and error is not None and error <= .003}


def validation_rows(ids, mask, limit):
    """Prioritize ragged edges and full-protected queries, then sample coverage."""
    ids, mask = torch.as_tensor(ids).cpu(), torch.as_tensor(mask).cpu()
    tiles = mask.shape[-1]
    counts = torch.bincount(ids.long(), minlength=tiles)
    mandatory = []
    for tile in torch.argsort(counts, stable=True).tolist():
        if counts[tile] < 64:
            group = torch.where(ids == tile)[0]
            mandatory.extend([int(group[0]), int(group[-1])])
    for tile in torch.where(mask.all(-1).all(0))[0].tolist():
        mandatory.append(int(torch.where(ids == tile)[0][0]))
    proposed = mandatory + [0, len(ids)-1]
    proposed += torch.linspace(0, len(ids)-1, min(limit, len(ids))).long().tolist()
    proposed += list(range(min(limit, len(ids))))
    return torch.tensor(list(dict.fromkeys(proposed))[:min(limit, len(ids))], dtype=torch.int64).sort().values


def tolerances(dtype):
    # Engineering numeric checks on the saved fixtures, not video-quality gates.
    return ({"fp32": {"max_abs": .03, "relative_l2": .015},
             "native": {"max_abs": .06, "relative_l2": .03}} if dtype == torch.bfloat16 else
            {"fp32": {"max_abs": .005, "relative_l2": .004},
             "native": {"max_abs": .008, "relative_l2": .006}})


def passes(metrics, tolerance):
    return metrics["finite"] and all(metrics[k] <= value for k, value in tolerance.items())


def distribution(values):
    ordered = sorted(values)
    return {"median_ms": statistics.median(ordered), "min_ms": ordered[0],
            "p90_ms": ordered[min(len(ordered) - 1, math.ceil(.9 * len(ordered)) - 1)],
            "samples": len(ordered), "values_ms": values}


def make_backend(name, q, k, v, plan, ids, mask, args):
    """Prepare each backend outside cached-execution timing."""
    from .kernels import sparse_attention
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    info = {"backend": name, "operator": "full_attention" if name == "dense_flash" else "fixed_mask_attention",
            "output_allocation_policy": "wrapper allocates outputs on each eager invocation"}
    if name == "triton":
        info["preallocated_output_bytes"] = out.numel() * out.element_size()
        info["output_allocation_policy"] = "preallocated output, no per-call output allocation"
        return lambda: sparse_attention(q, k, v, plan, out=out), info
    if name == "dense_flash":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        import torch.nn.functional as F
        def dense_flash():
            # A forced backend raises on unsupported inputs. It cannot silently
            # choose the math kernel and still be labelled dense FlashAttention.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q[None], k[None], v[None],
                                                     dropout_p=0., is_causal=False)[0]
        info["forced_sdpa_backend"] = "FLASH_ATTENTION"
        return dense_flash, info
    if name == "author_packed":
        if not args.author_kernel_dir:
            raise ValueError("author_packed requires --author-kernel-dir pointing to the external kaiqin checkout")
        from .author_kernel_baseline import prepare_author_kernel
        author = prepare_author_kernel(args.author_kernel_dir, plan)
        info.update(author.metadata())
        info["output_allocation_policy"] = "author wrapper allocates output and padded LSE each eager invocation"
        return lambda: author(q, k, v), info
    if name in ("gather", "flex"):
        from .sparse_executor import gathered_attention, flex_block_attention
        call = gathered_attention if name == "gather" else flex_block_attention
        info["boundary"] = "existing wrapper, including its per-call layout/mask construction"
        return lambda: call(q, k, v, mask.to(q.device), ids.to(q.device)), info
    if name == "masked":
        # Chunk only Q to bound memory. All N keys still enter every QK/PV.
        ids_gpu, mask_gpu = ids.to(q.device), mask.to(q.device)
        def masked():
            result = torch.empty_like(q)
            for start in range(0, q.shape[1], args.row_chunk):
                rows = slice(start, min(start + args.row_chunk, q.shape[1]))
                keep = mask_gpu[:, ids_gpu[rows]][:, :, ids_gpu]
                logits = ((q[:, rows] @ k.transpose(-1, -2)) * q.shape[-1] ** -.5).float()
                logits.masked_fill_(~keep, -math.inf)
                nonempty = keep.any(-1, keepdim=True)
                safe = torch.where(nonempty, logits, torch.zeros_like(logits))
                p = (safe.softmax(-1) * nonempty).to(q.dtype)
                result[:, rows] = p @ v
            return result
        info["boundary"] = "native-dtype dense QK/PV with a mask; all key work retained"
        info["row_chunk"] = args.row_chunk
        return masked, info
    raise ValueError(f"unknown backend {name}")


def benchmark_case(case, args, *, dtype, device, index):
    from .kernels import prepare_plan, sparse_attention
    seed = args.seed + index
    fixture_identity = {"kind": "synthetic", "seed": seed, "case": case}
    if args.fixture:
        path = Path(args.fixture).expanduser().resolve()
        data = torch.load(path, map_location="cpu", weights_only=True)
        q, k, v = (data[key].detach().to(device) for key in ("q", "k", "v"))
        ids, mask = data["block_id"], data["block_mask"]
        if q.dtype != dtype:
            raise ValueError("fixture dtype differs from --dtype; implicit conversions are not benchmarked")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for part in iter(lambda: handle.read(8 << 20), b""):
                digest.update(part)
        fixture_identity = {"kind": "tensor_fixture", "sha256": digest.hexdigest(),
                            "bytes": path.stat().st_size, "filename": path.name}
    else:
        q, k, v, ids, mask = make_fixture(case, dtype=dtype, device=device, seed=seed)
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("fixture Q/K/V must have identical [H,N,D] shape")
    if any(x.dtype != dtype or not bool(torch.isfinite(x).all()) for x in (q, k, v)):
        raise ValueError("fixture Q/K/V must have one finite floating dtype")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    tick = time.perf_counter()
    plan = prepare_plan(ids, mask, device=device)
    if q.shape[:2] != (plan.n_heads, plan.n_tokens):
        raise ValueError("fixture Q/K/V heads and tokens must match the sparse layout and mask")
    if q.shape[-1] not in (64, 128):
        raise ValueError("fixture head_dim must be 64 or 128")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    plan_ms = (time.perf_counter() - tick) * 1e3
    rows = validation_rows(ids, mask, args.validation_rows)
    fp32, fp32_lse = sampled_reference(q, k, v, ids, mask, rows)
    native, _ = sampled_reference(q, k, v, ids, mask, rows, native=True)
    dense, _ = sampled_reference(q, k, v, ids, mask, rows, dense=True)
    result = {"fixture": fixture_identity, "shape": list(q.shape), "dtype": str(dtype),
              "plan": plan.metadata(), "plan_build_wall_ms": plan_ms,
              "validation_rows": rows.tolist(), "validation_scope": "sampled original query rows, all key rows",
              "sampling_policy": "ragged block edges, full-protected query representatives, then original-row coverage; capped at requested row count",
              "oracle_precision": "FP32 QK/softmax/PV with TF32 disabled; native rounding reported separately",
              "tolerances": tolerances(dtype),
              "mask_approximation_vs_dense": error_metrics(fp32, dense), "backends": []}
    if device.type == "cpu":
        from .kernels import reference_attention
        full = reference_attention(q, k, v, plan, mode="fp32")[:, rows]
        metrics = error_metrics(full, fp32)
        result.update(status="cpu_reference_validated", gpu_latency_measured=False,
                      reference_check=metrics)
        if not passes(metrics, tolerances(dtype)["fp32"]):
            raise AssertionError(f"CPU reference validation failed: {metrics}")
        return result

    functions, reports, graphs, graph_outputs = {}, {}, {}, {}
    for name in args.backends:
        report = {"backend": name, "status": "preparing"}
        reports[name] = report
        result["backends"].append(report)
        if name == "author_packed" and (dtype != torch.bfloat16 or q.shape[-1] != 128):
            report.update(status="unsupported", reason="the external author kernel supports BF16 D128 only")
            continue
        try:
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            fn, info = make_backend(name, q, k, v, plan, ids, mask, args)
            torch.cuda.synchronize(device)
            report.update(info, preparation_wall_ms=(time.perf_counter()-tick)*1e3)
            tick = time.perf_counter()
            output = fn()
            torch.cuda.synchronize(device)
            report["first_execution_wall_ms"] = (time.perf_counter()-tick)*1e3
            oracle = dense if name == "dense_flash" else fp32
            report["error_vs_fp32"] = error_metrics(output[:, rows.to(device)], oracle)
            if name != "dense_flash":
                report["error_vs_native"] = error_metrics(output[:, rows.to(device)], native)
            valid = passes(report["error_vs_fp32"], tolerances(dtype)["fp32"])
            if name != "dense_flash":
                valid = valid and passes(report["error_vs_native"], tolerances(dtype)["native"])
            if name == "triton":
                _, actual_lse = sparse_attention(q, k, v, plan, return_lse=True)
                observed = actual_lse[:, rows.to(device)]
                report["lse_error_vs_fp32"] = lse_metrics(observed, fp32_lse)
                valid = valid and report["lse_error_vs_fp32"]["passed"]
                del actual_lse, observed
            if not valid:
                report["status"] = "numeric_validation_failed"
                del output
                continue
            del output
            for _ in range(args.warmup):
                fn()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline_memory = torch.cuda.memory_allocated(device)
            output = fn()
            torch.cuda.synchronize(device)
            report["invocation_peak_increment_bytes"] = max(0, torch.cuda.max_memory_allocated(device)-baseline_memory)
            del output
            if args.cuda_graph and name not in ("gather", "flex"):
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_outputs[name] = fn()
                    graph.replay()
                    torch.cuda.synchronize(device)
                    graphs[name] = graph
                    report["cuda_graph"] = "captured"
                except Exception as exc:
                    report["cuda_graph"] = {"status": "unavailable", "reason": str(exc)}
            functions[name] = fn
            report.update(status="validated", eager_cuda_ms=[], eager_wall_ms=[], graph_cuda_ms=[])
        except Exception as exc:
            report.update(status="backend_failed", error=f"{type(exc).__name__}: {exc}")
            try:
                torch.cuda.synchronize(device)
            except Exception as sync_exc:
                report["synchronize_error"] = f"{type(sync_exc).__name__}: {sync_exc}"

    # Rotate and reverse the order to distribute warm cache/clock drift across
    # the backends. Every backend in this case uses the same device and QKV.
    names = list(functions)
    for repeat in range(args.repeats):
        order = names[repeat % max(1, len(names)):] + names[:repeat % max(1, len(names))]
        if repeat % 2:
            order.reverse()
        for name in order:
            if reports[name]["status"] == "timing_failed":
                continue
            try:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(device)
                tick = time.perf_counter()
                start.record()
                functions[name]()
                end.record()
                end.synchronize()
                reports[name]["eager_wall_ms"].append((time.perf_counter()-tick)*1e3)
                reports[name]["eager_cuda_ms"].append(start.elapsed_time(end))
                if name in graphs:
                    start.record()
                    for _ in range(args.graph_replays):
                        graphs[name].replay()
                    end.record()
                    end.synchronize()
                    reports[name]["graph_cuda_ms"].append(start.elapsed_time(end)/args.graph_replays)
            except Exception as exc:
                reports[name].update(status="timing_failed", error=f"{type(exc).__name__}: {exc}",
                                     failed_repeat=repeat)
    for name in names:
        for field in ("eager_wall_ms", "eager_cuda_ms", "graph_cuda_ms"):
            values = reports[name][field]
            reports[name][field] = distribution(values) if values else None
        if reports[name]["status"] != "timing_failed":
            reports[name]["status"] = "measured"
    rebuild_failed = False
    if "triton" in names and reports["triton"]["status"] == "measured":
        # Rebuild the layout/CSR and upload it on every call in this boundary.
        # It is separately reported instead of hidden in steady-state timing.
        refresh = []
        try:
            for _ in range(min(args.repeats, 5)):
                torch.cuda.synchronize(device)
                tick = time.perf_counter()
                fresh = prepare_plan(ids, mask, device=device)
                sparse_attention(q, k, v, fresh)
                torch.cuda.synchronize(device)
                refresh.append((time.perf_counter()-tick)*1e3)
            result["triton_plan_rebuild_and_execute_wall_ms"] = distribution(refresh)
        except Exception as exc:
            rebuild_failed = True
            result["triton_plan_rebuild_and_execute_wall_ms"] = {
                "status": "failed", "error": f"{type(exc).__name__}: {exc}", "completed_values_ms": refresh}
    result["timing_boundary"] = {
        "first_execution": "first call in this process; includes any JIT/cache load and allocations, not planning",
        "eager_cuda": "CUDA events around cached-route invocation; includes gaps from host dispatch",
        "eager_wall": "cached-route invocation plus stream completion synchronization",
        "graph_cuda": "CUDA events around graph replay; graph capture and first-use compilation excluded",
        "rebuild": "CPU layout+CSR construction, index upload, output allocation and one sparse execution",
        "model_scope": "attention operator only; routing estimation/refresh decisions and full DiT are excluded",
    }
    good = {r["backend"]: r for r in result["backends"] if r["status"] == "measured"}
    if "dense_flash" in good:
        dense_ms = good["dense_flash"]["eager_cuda_ms"]["median_ms"]
        for name, report in good.items():
            own_ms = report["eager_cuda_ms"]["median_ms"]
            report["eager_operator_speedup_vs_dense_flash"] = dense_ms / own_ms if own_ms > 0 else None
            own_graph, dense_graph = report["graph_cuda_ms"], good["dense_flash"]["graph_cuda_ms"]
            if own_graph and dense_graph and own_graph["median_ms"] > 0:
                report["graph_operator_speedup_vs_dense_flash"] = dense_graph["median_ms"] / own_graph["median_ms"]
    if "author_packed" in good and "triton" in good:
        own_ms = good["triton"]["eager_cuda_ms"]["median_ms"]
        good["triton"]["same_mask_eager_speedup_vs_author_packed"] = (
            good["author_packed"]["eager_cuda_ms"]["median_ms"] / own_ms if own_ms > 0 else None)
        own_graph, author_graph = good["triton"]["graph_cuda_ms"], good["author_packed"]["graph_cuda_ms"]
        if own_graph and author_graph and own_graph["median_ms"] > 0:
            good["triton"]["same_mask_graph_speedup_vs_author_packed"] = author_graph["median_ms"] / own_graph["median_ms"]
    result.update(status="measured" if len(good) == len(args.backends) and not rebuild_failed else "incomplete",
                  gpu_latency_measured=bool(good))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, help="external torch.save dict: q,k,v,block_id,block_mask")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=["triton", "dense_flash"])
    parser.add_argument("--author-kernel-dir", type=Path)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--graph-replays", type=int, default=5)
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validation-rows", type=int, default=64)
    parser.add_argument("--row-chunk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args(argv)
    if min(args.warmup, args.repeats, args.validation_rows, args.graph_replays, args.row_chunk) < 1:
        parser.error("warmup, repeats, validation-rows, graph-replays and row-chunk must be positive")
    if len(args.backends) != len(set(args.backends)):
        parser.error("backends must be unique")
    if args.output.exists():
        parser.error("output already exists; use a fresh receipt path")
    if args.device == "cpu" and args.fixture:
        parser.error("CPU mode is for small synthetic reference checks; tensor fixtures use CUDA")
    receipt = {"schema": "h3_sparse_kernel_benchmark_v1", "source": source_identity(),
               "requested_device": args.device, "requested_backends": args.backends,
               "python": platform.python_version(), "cases": [],
               "gpu_latency_measured": False, "full_model_validated": False}
    exit_code = 0
    try:
        if torch is None:
            raise RuntimeError("PyTorch is required for the kernel benchmark")
        receipt["torch"] = torch.__version__
        try:
            receipt["triton"] = importlib.metadata.version("triton")
        except importlib.metadata.PackageNotFoundError:
            receipt["triton"] = None
        if args.device == "cuda" and not torch.cuda.is_available():
            receipt["status"] = "environment_blocked"
            receipt["reason"] = "CUDA GPU is unavailable; no GPU timings or speedups were produced"
            exit_code = 2
        else:
            device = torch.device(args.device)
            if device.type == "cuda":
                if os.environ.get("TRITON_INTERPRET") == "1":
                    raise ValueError("GPU performance mode requires TRITON_INTERPRET to be unset")
                prop = torch.cuda.get_device_properties(device)
                receipt["gpu"] = {"name": prop.name, "capability": [prop.major, prop.minor],
                                  "total_memory_bytes": prop.total_memory, "cuda": torch.version.cuda}
                torch.backends.cuda.matmul.allow_tf32 = False
            dtype = getattr(torch, args.dtype)
            suite = json.loads(args.suite.read_text(encoding="utf-8"))
            cases = suite["cases"]
            if not cases:
                raise ValueError("suite must contain at least one case")
            receipt["suite"] = {"name": suite.get("name"), "sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest()}
            receipt["protocol"] = {k: getattr(args, k) for k in
                                   ("warmup", "repeats", "validation_rows", "cuda_graph", "graph_replays", "row_chunk", "seed")}
            if args.fixture:
                cases = [cases[0]]
            if device.type == "cpu" and any(c["tokens"] > 2048 for c in cases):
                raise ValueError("CPU reference mode supports small smoke cases up to 2048 tokens")
            with torch.inference_mode():
                for index, case in enumerate(cases):
                    print(json.dumps({"case": index, "name": case.get("name"), "phase": "running"}), flush=True)
                    try:
                        result = benchmark_case(case, args, dtype=dtype, device=device, index=index)
                    except Exception as exc:
                        receipt["cases"].append({"case": case, "status": "failed",
                                                 "error": f"{type(exc).__name__}: {exc}",
                                                 "traceback": traceback.format_exc(), "gpu_latency_measured": False})
                        raise
                    receipt["cases"].append(result)
                    receipt["gpu_latency_measured"] |= result["gpu_latency_measured"]
                    if result["status"] == "incomplete":
                        exit_code = 1
                    print(json.dumps({"case": index, "status": result["status"]}), flush=True)
            receipt["status"] = ("cpu_reference_validated" if device.type == "cpu" else
                                 "measured" if exit_code == 0 else "incomplete")
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        exit_code = 1
    receipt["exit_code"] = exit_code
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    print(json.dumps({"output": str(args.output), "status": receipt["status"], "exit_code": exit_code}), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
