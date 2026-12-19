#!/bin/bash
#SBATCH --job-name=h3-path-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:08:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
sha256sum --quiet -c frozen.sha256
dest="$PWD"
cd "$1"
source single.env
cd "$dest"
export PYTHONPATH="$PWD:$H3_BASE/deps:$H3_UPSTREAM_DIR"
export OMP_NUM_THREADS=2
"$H3_PYTHON" -B -m tools.h3_author_compare.chain_cpu --folder "$2" "$3" --output "reads-$SLURM_JOB_ID.json"
sha256sum --quiet -c frozen.sha256
