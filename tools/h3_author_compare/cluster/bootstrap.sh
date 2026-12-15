#!/usr/bin/env bash
# Read-only dependency/path check. Does not install into the shared hif4 env.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
H3_REPO_DIR=$(cd -- "$script_dir/../../.." && pwd -P)
# shellcheck source=common.sh
source "$script_dir/common.sh"
if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: %s /outside/repo/h3.env [external-report.json]\n' "$0" >&2
    exit 2
fi
h3_load_env "$1"
args=(--repo-dir "$H3_REPO_DIR" --upstream-dir "$H3_UPSTREAM_DIR" --output "$H3_OUTPUT_DIR"
      --model-path "$H3_MODEL_PATH" --config "$H3_CONFIG" --check-imports)
if [[ -n "${H3_TASKS_FILE:-}" ]]; then
    args+=(--tasks-file "$H3_TASKS_FILE")
elif [[ -n "${H3_CASE_LIST:-}" ]]; then
    args+=(--case-list "$H3_CASE_LIST")
elif [[ -n "${H3_CASE_NAME:-}" ]]; then
    args+=(--case "$H3_CASE_NAME")
else
    h3_die 'set H3_TASKS_FILE, H3_CASE_LIST or H3_CASE_NAME in the external environment file'
    exit 2
fi
[[ $# -eq 2 ]] && args+=(--report "$2")
"$H3_PYTHON" -B "$script_dir/preflight_env.py" "${args[@]}"
printf '%s\n' 'Environment inspection only. CUDA backend compatibility and full-case model fit remain untested until the allocated Dense gate runs.' >&2
