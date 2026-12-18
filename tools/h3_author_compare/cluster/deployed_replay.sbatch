#!/usr/bin/env bash
#SBATCH --job-name=h3-replay
#SBATCH --partition=P107-A100
#SBATCH --account=competition
#SBATCH --qos=qos_p107-a100
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --no-requeue

# Run only against the trusted snapshots, original receipts and deployment
# controls produced by the protected_joint_triton experiment.
set -euo pipefail
umask 077
if [[ $# != 4 && $# != 5 ]]; then
    echo 'Usage: sbatch deployed_replay.sbatch REPO ORIGINAL_OUT ORACLE_DIR OUTPUT_PARENT [STAGE]' >&2
    exit 2
fi
repo=$(realpath -e -- "$1")
original=$(realpath -e -- "$2")
oracle=$(realpath -e -- "$3")
parent=$(realpath -e -- "$4")
case ${5:-} in
    ""|teacher_replay|background_replay|support_replay|transfer_replay|background_full) ;;
    *) echo 'Unknown experiment' >&2; exit 2 ;;
esac
: "${SLURM_JOB_ID:?Run in a Slurm allocation}"
: "${H3_PYTHON:?Use the H3 Python environment}"
: "${H3_MODEL_PATH:?Set H3_MODEL_PATH}"
: "${H3_UPSTREAM_DIR:?Set H3_UPSTREAM_DIR}"
export H3_CONFIG="$repo/configs/h3_author_compare/protected_joint_triton.json"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset TRITON_INTERPRET
dest="$parent/h3-deployed-$SLURM_JOB_ID"
mkdir "$dest"
cd "$repo"
cases=("$original"/{image_audio,dancer_audio}/seed_000000/single_idle)
prefixes=()
files=()
for folder in "${cases[@]}"; do
    files+=("$folder/gen_functional_m5.receipt.json")
    for prefix in "$folder"/joint/s5-l{24,36}; do
        prefixes+=("$prefix")
        files+=("$prefix.pt" "$prefix.json")
    done
done
files+=("$oracle"/{image_audio,dancer_audio}-s5-l{24,36}.json)
sha256sum "${files[@]}" > "$dest/inputs.sha256"
find tools/h3_author_compare tests configs/h3_author_compare -type f \
    \( -name '*.py' -o -name '*.json' -o -name '*.sbatch' \) -print0 |
    sort -z | xargs -0 sha256sum > "$dest/code.sha256"
stages=(deploy_replay deploy_check deploy_profile deploy_m5)
pattern='test_h3_deploy*.py'
if [[ -n ${5:-} ]]; then
    stages=("$5")
    pattern='test_h3_background*.py'
fi
H3_TEST_TRITON=1 "$H3_PYTHON" -B -m unittest discover -s tests -p "$pattern" -v
for stage in "${stages[@]}"; do
    "$H3_PYTHON" -B -u -m "tools.h3_author_compare.$stage" \
        --prefix "${prefixes[@]}" --oracle "$oracle" --output "$dest/$stage"
done
sha256sum --quiet -c "$dest/inputs.sha256"
sha256sum --quiet -c "$dest/code.sha256"
if [[ -n ${5:-} ]]; then
    printf 'Checked private experiment folder %s\n' "$dest/$5"
    exit 0
fi
"$H3_PYTHON" -B -m tools.h3_author_compare.deploy_summary \
    --isolation "$dest/deploy_replay" --exact "$dest/deploy_check" \
    --profile "$dest/deploy_profile" --replacement "$dest/deploy_m5" > "$dest/summary.json"
printf 'Checked aggregate %s\n' "$dest/summary.json"
