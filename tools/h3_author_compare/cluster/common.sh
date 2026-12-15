#!/usr/bin/env bash
# Shared shell helpers; no scheduler submission or environment installation here.

h3_die() {
    printf 'h3-author-compare: %s\n' "$*" >&2
    return 2
}

h3_external_path() {
    local label=$1 value=$2 resolved
    [[ -n "$value" ]] || { h3_die "$label is required"; return 2; }
    resolved=$(realpath -m -- "$value") || return
    case "$resolved" in
        "$H3_REPO_DIR"|"$H3_REPO_DIR"/*)
            h3_die "$label must be outside the public FFNDS checkout"; return 2 ;;
    esac
}

h3_load_env() {
    local requested_env=$1
    [[ -f "$requested_env" ]] || { h3_die "environment file does not exist"; return 2; }
    H3_REPO_DIR=$(realpath -e -- "$H3_REPO_DIR") || return
    h3_external_path H3_ENV_FILE "$requested_env" || return
    H3_ENV_FILE=$(realpath -e -- "$requested_env") || return
    export H3_REPO_DIR
    # The user supplies this trusted shell file. Never print its contents.
    # shellcheck disable=SC1090
    source "$H3_ENV_FILE"
    : "${H3_PYTHON:=/public/home/scc/pb23061276/miniconda3/envs/hif4/bin/python3.11}"
    : "${H3_PARTITION:=P107-A100}"
    : "${H3_ACCOUNT:=competition}"
    : "${H3_QOS:=qos_p107-a100}"
    : "${H3_GRES:=gpu:A100:1}"
    : "${H3_CPUS:=4}"
    : "${H3_MEMORY:=160G}"
    : "${H3_TIME:=12:00:00}"
    : "${H3_MAX_CONCURRENT:=1}"
    : "${H3_ARM:=dense}"
    : "${H3_SEED:=0}"
    : "${H3_MODEL_PATH:=MiniMaxAI/MiniMax-H3}"
    : "${H3_CONFIG:=$H3_REPO_DIR/configs/h3_author_compare/author_first.json}"
    : "${H3_PLACEMENT:=author}"
    [[ -x "$H3_PYTHON" ]] || { h3_die "H3_PYTHON is not executable: $H3_PYTHON"; return 2; }
    h3_external_path H3_UPSTREAM_DIR "${H3_UPSTREAM_DIR:-}" || return
    h3_external_path H3_OUTPUT_DIR "${H3_OUTPUT_DIR:-}" || return
    [[ -d "$H3_UPSTREAM_DIR" ]] || { h3_die "H3_UPSTREAM_DIR is not a readable checkout directory"; return 2; }
    [[ -r "$H3_CONFIG" ]] || { h3_die "H3_CONFIG is not readable"; return 2; }
    case "$H3_ARM" in dense|author_m5|functional_m5) ;; *) h3_die "unknown H3_ARM"; return 2 ;; esac
    case "$H3_PLACEMENT" in author|block_offload) ;; *) h3_die "unknown H3_PLACEMENT"; return 2 ;; esac
    [[ "$H3_SEED" =~ ^[0-9]+$ ]] || { h3_die "H3_SEED must be a nonnegative integer"; return 2; }
    [[ "$H3_CPUS" =~ ^[1-9][0-9]*$ ]] || { h3_die "H3_CPUS must be a positive integer"; return 2; }
    [[ "$H3_MAX_CONCURRENT" =~ ^[1-9][0-9]*$ ]] || { h3_die "H3_MAX_CONCURRENT must be a positive integer"; return 2; }
    export H3_UPSTREAM_DIR H3_OUTPUT_DIR H3_MODEL_PATH H3_CONFIG H3_PLACEMENT H3_SEED H3_ARM
    export H3_UPSTREAM_COMMIT="${H3_UPSTREAM_COMMIT:-}"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS="$H3_CPUS" MKL_NUM_THREADS="$H3_CPUS" OPENBLAS_NUM_THREADS="$H3_CPUS"
    export PATH="$(dirname -- "$H3_PYTHON"):$PATH"
    export H3_PYDEPS="$H3_UPSTREAM_DIR/.pydeps"
    export PYTHONPATH="$H3_REPO_DIR:$H3_PYDEPS:$H3_UPSTREAM_DIR${PYTHONPATH:+:$PYTHONPATH}"
    local cache_variable
    for cache_variable in HF_HOME HF_HUB_CACHE XDG_CACHE_HOME TRITON_CACHE_DIR TORCH_EXTENSIONS_DIR TORCHINDUCTOR_CACHE_DIR; do
        if [[ -n "${!cache_variable:-}" ]]; then
            h3_external_path "$cache_variable" "${!cache_variable}" || return
            export "$cache_variable"
        fi
    done
}

h3_prepare_caches() {
    : "${H3_CACHE_ROOT:=${H3_OUTPUT_DIR}/cache}"
    : "${HF_HOME:=$H3_CACHE_ROOT/huggingface}"
    : "${HF_HUB_CACHE:=$HF_HOME/hub}"
    : "${XDG_CACHE_HOME:=$H3_CACHE_ROOT/xdg}"
    : "${TRITON_CACHE_DIR:=$H3_CACHE_ROOT/triton}"
    : "${TORCH_EXTENSIONS_DIR:=$H3_CACHE_ROOT/torch-extensions}"
    : "${TORCHINDUCTOR_CACHE_DIR:=$H3_CACHE_ROOT/torchinductor}"
    local variable
    for variable in H3_CACHE_ROOT HF_HOME HF_HUB_CACHE XDG_CACHE_HOME TRITON_CACHE_DIR TORCH_EXTENSIONS_DIR TORCHINDUCTOR_CACHE_DIR; do
        h3_external_path "$variable" "${!variable}" || return
        mkdir -p -- "${!variable}" || return
        export "$variable"
    done
}

h3_read_cases() {
    local path=$1 line previous comment_re='^[[:space:]]*#'
    [[ -r "$path" ]] || { h3_die "case list is not readable"; return 2; }
    H3_CASES=()
    while IFS= read -r line || [[ -n "$line" ]]; do
        line=${line%$'\r'}
        line=${line#"${line%%[![:space:]]*}"}
        line=${line%"${line##*[![:space:]]}"}
        [[ -z "${line//[[:space:]]/}" || "$line" =~ $comment_re ]] && continue
        for previous in "${H3_CASES[@]}"; do
            [[ "$previous" != "$line" ]] || { h3_die "case list contains duplicate entries"; return 2; }
        done
        H3_CASES+=("$line")
    done < "$path"
    [[ ${#H3_CASES[@]} -gt 0 ]] || { h3_die "case list is empty"; return 2; }
}

h3_verify_sha() {
    local path=$1 expected=$2 actual
    actual=$(sha256sum -- "$path") || return
    actual=${actual%% *}
    [[ "$actual" == "$expected" ]] || { h3_die "a frozen job input changed after submission: $path"; return 2; }
}
