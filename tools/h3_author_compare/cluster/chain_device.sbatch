#!/bin/bash
#SBATCH --job-name=h3-read-cost
#SBATCH --partition=P107-A100
#SBATCH --account=competition
#SBATCH --qos=qos_p107-a100
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:16:00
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
out="$dest/results-$SLURM_JOB_ID"
mkdir "$out"
date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$H3_PYTHON" -B -u -m tools.h3_author_compare.chain_device --original "$H3_OUTPUT_DIR" \
    --output "$out" --capture "$2" --case image_audio --seed 0 --layers 36 24 --second-capture "$3"
sha256sum --quiet -c frozen.sha256
date
