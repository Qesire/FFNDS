#!/usr/bin/env bash
#SBATCH --partition=P107-A100
#SBATCH --account=competition
#SBATCH --qos=qos_p107-a100
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@60

set -euo pipefail
[[ $# -eq 7 ]] || { printf 'Use cluster/submit.sh; seven frozen launch arguments are required.\n' >&2; exit 2; }
H3_REPO_DIR=$(realpath -e -- "$1")
env_file=$2
env_sha=$3
source_mode=$4
source_value=$5
source_sha=$6
selected_arm=$7
script_dir="$H3_REPO_DIR/tools/h3_author_compare/cluster"
# Slurm spools this script; do not derive the checkout from BASH_SOURCE here.
# shellcheck source=common.sh
source "$script_dir/common.sh"
h3_verify_sha "$env_file" "$env_sha"
if [[ "$source_mode" != single ]]; then h3_verify_sha "$source_value" "$source_sha"; fi
h3_load_env "$env_file"
[[ -n "${SLURM_JOB_ID:-}" ]] || { h3_die 'run.sbatch requires a real Slurm allocation'; exit 2; }
h3_prepare_caches
cd -- "$H3_REPO_DIR"
job_dir="$H3_OUTPUT_DIR/cluster/job-${SLURM_JOB_ID}"
mkdir -p -- "$job_dir"
phase=environment_preflight
worker=
record_exit() {
    local rc=$?
    trap - EXIT
    "$H3_PYTHON" -B - "$job_dir/exit.json" "$rc" "$phase" <<'PYEXIT'
import datetime, json, os, pathlib, sys
path, rc, phase = sys.argv[1:]
record = {"schema": "h3_cluster_exit_v1", "exit_code": int(rc), "phase": phase,
          "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
          "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
          "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
          "end_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "model_status_source": "CLI run receipt; environment success is not model admission"}
with pathlib.Path(path).open("x", encoding="utf-8") as handle:
    json.dump(record, handle, indent=2)
    handle.write("\n")
PYEXIT
    exit "$rc"
}
terminate() {
    local code=$1
    if [[ -n "$worker" ]]; then kill -TERM "$worker" 2>/dev/null || true; wait "$worker" || true; fi
    exit "$code"
}
trap record_exit EXIT
trap 'terminate 143' TERM
trap 'terminate 130' INT
preflight=(--repo-dir "$H3_REPO_DIR" --upstream-dir "$H3_UPSTREAM_DIR" --output "$H3_OUTPUT_DIR"
           --model-path "$H3_MODEL_PATH" --config "$H3_CONFIG" --require-slurm --require-cuda
           --report "$job_dir/environment.json")
if [[ "$source_mode" == tasks ]]; then
    task_id=${SLURM_ARRAY_TASK_ID:?matrix mode requires SLURM_ARRAY_TASK_ID}
    preflight+=(--tasks-file "$source_value" --task-id "$task_id")
    run_args=(run-task --tasks-file "$source_value" --task-id "$task_id")
else
    if [[ "$source_mode" == list ]]; then
        h3_read_cases "$source_value"
        task_id=${SLURM_ARRAY_TASK_ID:?case-list mode requires SLURM_ARRAY_TASK_ID}
        [[ "$task_id" =~ ^[0-9]+$ && "$task_id" -lt ${#H3_CASES[@]} ]] || { h3_die 'case index is outside the frozen list'; exit 2; }
        case_name=${H3_CASES[$task_id]}
    elif [[ "$source_mode" == single ]]; then case_name=$source_value
    else h3_die 'unknown input mode'; exit 2; fi
    preflight+=(--case "$case_name")
    run_args=(run --upstream-dir "$H3_UPSTREAM_DIR" --case "$case_name" --output "$H3_OUTPUT_DIR"
              --arm "$selected_arm" --model-path "$H3_MODEL_PATH" --config "$H3_CONFIG"
              --placement "$H3_PLACEMENT" --seed "$H3_SEED")
fi
# This process exits before the model process starts, releasing its CUDA context.
"$H3_PYTHON" -B "$script_dir/preflight_env.py" "${preflight[@]}" &
worker=$!
wait "$worker"
worker=
phase=model_gate_and_run
# The CLI preserves BF16, backend, case and placement. It records a full-case
# Dense resource gate; an OOM is resource_blocked, never an implicit fallback.
"$H3_PYTHON" -B -m tools.h3_author_compare.cli "${run_args[@]}" &
worker=$!
wait "$worker"
worker=
phase=complete
