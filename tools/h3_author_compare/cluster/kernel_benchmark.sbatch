#!/usr/bin/env bash
#SBATCH --partition=P107-A100
#SBATCH --account=competition
#SBATCH --qos=qos_p107-a100
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --no-requeue

# Operator-only baseline: no model weights, prompts or H3 conditioning assets.
# sbatch resource flags can override the historical school defaults above.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: sbatch kernel_benchmark.sbatch /absolute/FFNDS /absolute/output [external-kaiqin-checkout]\n' >&2
    exit 2
fi
repo_dir=$(realpath -e -- "$1")
output_root=$2
author_dir=${3:-}
[[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'Run this script inside a Slurm allocation.\n' >&2; exit 2; }
[[ "$output_root" = /* ]] || { printf 'Use an absolute output directory.\n' >&2; exit 2; }
H3_PYTHON=${H3_PYTHON:-/public/home/scc/pb23061276/miniconda3/envs/hif4/bin/python3.11}
[[ -x "$H3_PYTHON" ]] || { printf 'Set H3_PYTHON to the installed CUDA Python interpreter.\n' >&2; exit 2; }
mkdir -p -- "$output_root"
run_dir="$output_root/kernel-${SLURM_JOB_ID}"
mkdir -- "$run_dir"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$output_root/triton-cache}
unset TRITON_INTERPRET
phase=preflight
record_exit() {
    local rc=$?
    trap - EXIT
    "$H3_PYTHON" -B - "$run_dir/exit.json" "$rc" "$phase" <<'PYEXIT'
import json, os, pathlib, sys
path, code, phase = sys.argv[1:]
receipt = {"schema": "h3_kernel_cluster_exit_v1", "exit_code": int(code), "phase": phase,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "evidence": "per-suite JSON contains numeric gates, GPU identity and timings"}
with pathlib.Path(path).open("x", encoding="utf-8") as handle:
    json.dump(receipt, handle, indent=2)
    handle.write("\n")
PYEXIT
    exit "$rc"
}
trap record_exit EXIT
cd -- "$repo_dir"
"$H3_PYTHON" -B - "$run_dir/environment.json" <<'PYCHECK'
import json, os, pathlib, platform, sys
import torch
import triton
assert torch.cuda.is_available(), "CUDA GPU required; CPU results are not a performance baseline"
p = torch.cuda.get_device_properties(0)
assert p.major >= 8, "BF16 baseline requires Ampere or a newer NVIDIA GPU"
record = {"python": platform.python_version(), "torch": torch.__version__, "triton": triton.__version__,
          "cuda": torch.version.cuda, "gpu": p.name, "capability": [p.major, p.minor],
          "memory_bytes": p.total_memory,
          "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS")}}
with pathlib.Path(sys.argv[1]).open("x", encoding="utf-8") as f:
    json.dump(record, f, indent=2)
    f.write("\n")
print(json.dumps(record))
PYCHECK
phase=gpu_kernel_tests
H3_TEST_TRITON=1 "$H3_PYTHON" -B -m unittest discover -s tests -p 'test_h3_triton_kernel.py' -v \
    2>&1 | tee "$run_dir/kernel-tests.log"
if [[ -n "$author_dir" ]]; then
    author_dir=$(realpath -e -- "$author_dir")
    phase=author_kernel_tests
    H3_AUTHOR_KERNEL_DIR="$author_dir" "$H3_PYTHON" -B -m unittest discover \
        -s tests -p 'test_h3_author_kernel_baseline.py' -v 2>&1 | tee "$run_dir/author-tests.log"
fi
if [[ "${H3_KERNEL_MEMCHECK:-0}" == 1 ]]; then
    phase=compute_sanitizer
    command -v compute-sanitizer >/dev/null
    H3_TEST_TRITON=1 compute-sanitizer --tool memcheck --error-exitcode 3 \
        "$H3_PYTHON" -B -m unittest discover -s tests -p 'test_h3_triton_kernel.py' -v \
        2>&1 | tee "$run_dir/memcheck.log"
fi
phase=bf16_full_small_validation
"$H3_PYTHON" -B -m tools.h3_author_compare.benchmark_kernels \
    --output "$run_dir/smoke-bf16.json" --dtype bfloat16 --validation-rows 512 \
    --backends triton dense_flash masked gather
phase=fp16_full_small_validation
"$H3_PYTHON" -B -m tools.h3_author_compare.benchmark_kernels \
    --output "$run_dir/smoke-fp16.json" --dtype float16 --validation-rows 512 \
    --backends triton dense_flash masked gather
phase=h3_shape_operator_benchmark
backends=(triton dense_flash)
extra=()
if [[ -n "$author_dir" ]]; then
    backends+=(author_packed)
    extra+=(--author-kernel-dir "$author_dir")
fi
"$H3_PYTHON" -B -m tools.h3_author_compare.benchmark_kernels \
    --suite configs/h3_author_compare/kernel_baseline_a100.json \
    --output "$run_dir/a100-bf16.json" --dtype bfloat16 --validation-rows 64 \
    --warmup 10 --repeats 50 --backends "${backends[@]}" "${extra[@]}"
phase=complete
printf 'Kernel baseline receipts: %s\n' "$run_dir"
