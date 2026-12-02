#!/bin/bash -l
# Generate every test garment from its single test view, one process per GPU, then score them.
#   sbatch -G 6000_Blackwell:4 --export=ALL,ADAPTER=none,NAME=zeroshot slurm/infer.sbatch
#   sbatch -G 6000_Blackwell:4 --export=ALL,ADAPTER=runs/lora_main/adapter_best.pt,NAME=lora_main slurm/infer.sbatch
#SBATCH --job-name=mg-infer
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=96g
source slurm/job_common.sh
gpu_check
ADAPTER="${ADAPTER:-none}"; NAME="${NAME:-zeroshot}"
n=$(n_gpus)
for ((g = 0; g < n; g++)); do
  CUDA_VISIBLE_DEVICES=$g python -m mg.infer --adapter "$ADAPTER" --out "results/$NAME" --shard "$g/$n" ${LIMIT:+--limit $LIMIT} & pids+=($!)
done
wait_all
python -m mg.evaluate --pred "results/$NAME" ${LIMIT:+--limit $LIMIT}
if [ -f results/zeroshot/metrics.json ] && [ "$NAME" != zeroshot ]; then
  python -m mg.evaluate --compare results/zeroshot "results/$NAME"
fi
echo "done: infer $NAME"
