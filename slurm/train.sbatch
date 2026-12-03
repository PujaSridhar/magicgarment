#!/bin/bash -l
# LoRA fine-tuning on all GPUs of the node (torchrun), then the test set with the best adapters.
#   sbatch -G 4 --export=ALL,CONFIG=configs/train_pilot.yaml slurm/train.sbatch
# Submitting the same command again continues from runs/<run_name>/ckpt_last.pt.
#SBATCH --job-name=mg-train
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --mem=160g
source slurm/job_common.sh
gpu_check
CONFIG="${CONFIG:-configs/train_pilot.yaml}"
RUN_EVAL="${RUN_EVAL:-1}"
name="$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_name'])" "$CONFIG")"
n=$(n_gpus)
torchrun --standalone --nproc_per_node "$n" -m mg.train --config "$CONFIG"
if [ "$RUN_EVAL" = "1" ]; then
  adapter="runs/$name/adapter_best.pt"; [ -f "$adapter" ] || adapter="runs/$name/adapter_last.pt"
  for ((g = 0; g < n; g++)); do
    CUDA_VISIBLE_DEVICES=$g python -m mg.infer --adapter "$adapter" --out "results/$name" --shard "$g/$n" ${LIMIT:+--limit $LIMIT} & pids+=($!)
  done
  wait_all
  python -m mg.evaluate --pred "results/$name" ${LIMIT:+--limit $LIMIT}
  [ -f results/zeroshot/metrics.json ] && python -m mg.evaluate --compare results/zeroshot "results/$name"
fi
echo "done: train $name"
