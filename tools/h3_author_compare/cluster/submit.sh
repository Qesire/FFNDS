#!/usr/bin/env bash
# Submit one case or an array of case/seed tasks; never one array item per arm.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
H3_REPO_DIR=$(cd -- "$script_dir/../../.." && pwd -P)
# shellcheck source=common.sh
source "$script_dir/common.sh"
if [[ $# -lt 1 ]]; then
    printf 'Usage: %s /outside/repo/h3.env [--dry-run] [--case NAME | --case-list FILE | --tasks-file FILE] [--arm ARM]\n' "$0" >&2
    exit 2
fi
env_arg=$1
shift
dry_run=0
mode_override=
source_override=
arm_override=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --case|--case-list|--tasks-file)
            [[ $# -ge 2 && -z "$mode_override" ]] || { h3_die 'select exactly one input mode'; exit 2; }
            case "$1" in --case) mode_override=single ;; --case-list) mode_override=list ;; --tasks-file) mode_override=tasks ;; esac
            source_override=$2
            shift 2 ;;
        --arm)
            [[ $# -ge 2 ]] || { h3_die '--arm needs a value'; exit 2; }
            arm_override=$2
            shift 2 ;;
        *) h3_die "unknown argument: $1"; exit 2 ;;
    esac
done
h3_load_env "$env_arg"
if [[ -n "$arm_override" ]]; then
    H3_ARM=$arm_override
    case "$H3_ARM" in dense|author_m5|functional_m5) ;; *) h3_die 'unknown arm'; exit 2 ;; esac
fi
if [[ -n "$mode_override" ]]; then
    source_mode=$mode_override
    source_value=$source_override
else
    configured=0
    [[ -n "${H3_TASKS_FILE:-}" ]] && configured=$((configured+1))
    [[ -n "${H3_CASE_LIST:-}" ]] && configured=$((configured+1))
    [[ -n "${H3_CASE_NAME:-}" ]] && configured=$((configured+1))
    [[ $configured -eq 1 ]] || { h3_die 'set exactly one of H3_TASKS_FILE, H3_CASE_LIST or H3_CASE_NAME'; exit 2; }
    if [[ -n "${H3_TASKS_FILE:-}" ]]; then source_mode=tasks; source_value=$H3_TASKS_FILE
    elif [[ -n "${H3_CASE_LIST:-}" ]]; then source_mode=list; source_value=$H3_CASE_LIST
    else source_mode=single; source_value=$H3_CASE_NAME; fi
fi
source_sha=-
count=1
if [[ "$source_mode" != single ]]; then
    h3_external_path job_input "$source_value"
    source_value=$(realpath -e -- "$source_value")
    source_sha=$(sha256sum -- "$source_value")
    source_sha=${source_sha%% *}
    if [[ "$source_mode" == tasks ]]; then
        [[ -z "$arm_override" ]] || { h3_die '--arm cannot override a frozen multi-arm task matrix'; exit 2; }
        count=$("$H3_PYTHON" -B "$script_dir/preflight_env.py" --count-tasks "$source_value")
    else
        # An independent single-arm case array is a diagnostic mode. For paired
        # comparisons use the multi-arm task matrix produced by the CLI.
        h3_read_cases "$source_value"
        count=${#H3_CASES[@]}
    fi
fi
[[ "$count" =~ ^[1-9][0-9]*$ ]] || { h3_die 'invalid task count'; exit 2; }
env_sha=$(sha256sum -- "$H3_ENV_FILE")
env_sha=${env_sha%% *}
log_dir="$H3_OUTPUT_DIR/cluster/logs"
cmd=(sbatch --parsable --partition="$H3_PARTITION" --account="$H3_ACCOUNT" --qos="$H3_QOS"
     --gres="$H3_GRES" --nodes=1 --ntasks=1 --cpus-per-task="$H3_CPUS" --mem="$H3_MEMORY"
     --time="$H3_TIME" --no-requeue --job-name=h3-author-compare --chdir="$H3_REPO_DIR"
     --output="$log_dir/slurm-%A_%a.out" --error="$log_dir/slurm-%A_%a.err")
if [[ "$source_mode" != single ]]; then
    cmd+=(--array="0-$((count-1))%$H3_MAX_CONCURRENT")
fi
cmd+=("$script_dir/run.sbatch" "$H3_REPO_DIR" "$H3_ENV_FILE" "$env_sha" "$source_mode" "$source_value" "$source_sha" "$H3_ARM")
if [[ $dry_run -eq 1 ]]; then
    printf 'DRY_RUN: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
command -v sbatch >/dev/null || { h3_die 'sbatch is unavailable; no job was submitted'; exit 2; }
mkdir -p -- "$log_dir"
"${cmd[@]}"
