#!/bin/bash
#SBATCH --job-name=h3-chain
#SBATCH --partition=P107-A100
#SBATCH --account=competition
#SBATCH --qos=qos_p107-a100
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
dest="$PWD"
sha256sum --quiet -c frozen.sha256
cd "$1"
sha256sum --quiet -c frozen.sha256
source single.env
cd "$dest"
export OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$H3_BASE/deps:$H3_UPSTREAM_DIR"
case "$2" in
    image_audio|dancer_audio) ;;
    *) exit 2 ;;
esac
out="$dest/results-$SLURM_JOB_ID"
mkdir "$out"
date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for spec in "${@:4}"; do
    seed=${spec%-*}
    layer=${spec#*-}
    "$H3_PYTHON" -B -u -m tools.h3_author_compare.chain_run --original "$H3_OUTPUT_DIR" \
        --output "$out" --capture "$3" --case "$2" --seed "$seed" --layers "$layer"
done
sha256sum --quiet -c frozen.sha256
date
