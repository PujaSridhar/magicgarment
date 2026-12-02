#!/bin/bash -l
# CPU work: meshes -> shells, surface samples, ground-truth points, views, measures. Run as an array, each task
# takes every n-th garment; a second job (submitted by rutgers.py with a dependency) writes splits.json.
#   sbatch --array=0-15%4 slurm/prepare.sbatch
#   sbatch --dependency=afterok:<array job> --export=ALL,SPLITS_ONLY=1 slurm/prepare.sbatch
#SBATCH --job-name=mg-prepare
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --mem=32g
source slurm/job_common.sh
# CPU jobs can land on the login machine (ilab1), where every process counts against your limit there:
# a few worker processes per task, one thread each
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORKERS=4   # iLab rejects --cpus-per-task, so the job sets its own worker count
LIMIT="${LIMIT:-}"
if [ "${SPLITS_ONLY:-0}" = "1" ]; then
  python -m mg.prepare --config configs/data.yaml --splits-only ${LIMIT:+--limit $LIMIT}
else
  i="${SLURM_ARRAY_TASK_ID:-0}"; n="${SLURM_ARRAY_TASK_COUNT:-1}"
  python -m mg.prepare --config configs/data.yaml --shard "$i/$n" --workers "$WORKERS" ${LIMIT:+--limit $LIMIT}
fi
echo "done: prepare"
