#!/usr/bin/env bash
#SBATCH --job-name=h3-terminal
#SBATCH --partition=P107-A100
#SBATCH --account=competition
#SBATCH --qos=qos_p107-a100
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=03:58:00
#SBATCH --no-requeue

# Trusted local H3 environment only. No private inputs are distributed.
set -euo pipefail
umask 077
if [[ $# != 4 ]]; then
    echo 'Usage: sbatch terminal.sbatch REPO ORIGINAL_OUT PRIVATE_PARENT CASE' >&2
    exit 2
fi
repo=$(realpath -e -- "$1")
original=$(realpath -e -- "$2")
parent=$(realpath -e -- "$3")
case "$4" in
    image_audio|dancer_audio) name=$4 ;;
    *) echo 'Unknown H3 case' >&2; exit 2 ;;
esac
: "${SLURM_JOB_ID:?Use a Slurm allocation}"
: "${H3_PYTHON:?Set H3_PYTHON}"
: "${H3_UPSTREAM_DIR:?Set H3_UPSTREAM_DIR}"
: "${H3_MODEL_PATH:?Use a pinned local H3 snapshot}"
out="$parent/terminal-$SLURM_JOB_ID"
mkdir "$out"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export H3_CONFIG="$repo/configs/h3_author_compare/protected_joint_triton.json"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset TRITON_INTERPRET H3_COMPILE_TRITON
baseline="$original/$name/seed_000000/single_idle"
sha256sum "$baseline"/joint/s5-l{24,36}.{json,pt} "$baseline/gen_functional_m5.receipt.json" > "$out/inputs.sha256"
find tools/h3_author_compare tests configs/h3_author_compare -type f \
    \( -name '*.py' -o -name '*.json' -o -name '*.sbatch' \) -print0 |
    sort -z | xargs -0 sha256sum > "$out/code.sha256"
common=(--original "$original" --output "$out" --case "$name")
for seed in 0 1; do
    "$H3_PYTHON" -B -u -m tools.h3_author_compare.terminal_capture "${common[@]}" --seed "$seed" --resident
done
for phase in terminal_run terminal_check; do
    extra=()
    if [[ "$phase" == terminal_check ]]; then extra=(--records "$out"); fi
    for seed in 0 1; do
        layers=(24 36)
        if [[ "$seed" == 1 ]]; then layers=(36); fi
        "$H3_PYTHON" -B -u -m "tools.h3_author_compare.$phase" "${common[@]}" \
            --capture "$out" --seed "$seed" --layers "${layers[@]}" "${extra[@]}"
    done
done
sha256sum --quiet -c "$out/inputs.sha256"
sha256sum --quiet -c "$out/code.sha256"
printf 'Verified private folder %s\n' "$out"
