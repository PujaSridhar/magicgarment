#!/bin/bash -l
# Garments -> Hunyuan3D VAE latents (8 draws each), one process per GPU; then the VAE ceiling on 40 test garments.
#   sbatch -G 6000_Blackwell:1 slurm/encode.sbatch
#SBATCH --job-name=mg-encode
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=48g
source slurm/job_common.sh
gpu_check
n=$(n_gpus)
for ((g = 0; g < n; g++)); do
  CUDA_VISIBLE_DEVICES=$g python -m mg.encode_latents --config configs/data.yaml --samples "${SAMPLES:-8}" --shard "$g/$n" & pids+=($!)
done
wait_all
CUDA_VISIBLE_DEVICES=0 python -m mg.encode_latents --config configs/data.yaml --check "${CHECK:-40}"
echo "done: encode"
