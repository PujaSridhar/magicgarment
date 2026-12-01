# Sourced at the top of every job: environment, offline caches, and a GPU check.
set -euo pipefail
source slurm/env.sh
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
echo "job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+[$SLURM_ARRAY_TASK_ID]} on $(hostname), $(date)"

gpu_check() {
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit(f"torch {torch.__version__} (CUDA {torch.version.cuda}) can't use this GPU's driver. On the login node "
             "run: bash slurm/setup.sh env   (it installs the torch build that matches the driver), then submit again.")
print("torch", torch.__version__, "CUDA", torch.version.cuda, "|", torch.cuda.device_count(), "x", torch.cuda.get_device_name(0))
PY
}

n_gpus() { python -c "import torch; print(torch.cuda.device_count())"; }

# wait for the background processes in $pids; fail the job if any of them failed
pids=()
wait_all() {
  local bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  pids=()
  [ "$bad" = 0 ] || { echo "a GPU process failed; see the errors above" >&2; exit 1; }
}
