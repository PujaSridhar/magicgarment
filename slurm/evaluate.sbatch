#!/bin/bash -l
# Re-score every finished run on the test set with the current mg/evaluate.py (CPU), then compare them.
# Use after the metrics change: the meshes stay, only metrics.json / summary.md / comparison.md are rewritten.
#   sbatch slurm/evaluate.sbatch
#SBATCH --job-name=mg-evaluate
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=32g
source slurm/job_common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORKERS=4   # iLab rejects --cpus-per-task, so the job sets its own worker count
runs=()
for d in results/*/; do
  d="${d%/}"
  [ -d "$d/meshes" ] && [ -f "$d/metrics.json" ] || continue   # finished runs only (a seed run still training is skipped)
  python -m mg.evaluate --pred "$d" --workers "$WORKERS"
  runs+=("$d")
done
[ -d results/zeroshot ] && python -m mg.evaluate --compare results/zeroshot $(printf '%s\n' "${runs[@]}" | grep -v '^results/zeroshot$') --bootstrap
echo "done: evaluate ${runs[*]}"
# Redraw the qualitative figure, now picked by the stable (length-normalised) width curve.
[ -d results/zeroshot ] && [ -d results/lora_main ] && python -m mg.figure --runs results/zeroshot results/lora_main && echo "done: figure"
