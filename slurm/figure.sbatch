#!/bin/bash -l
# The paper's qualitative figure (CPU): input view, zero-shot, fine-tuned, ground truth for a few test garments.
#   sbatch slurm/figure.sbatch       (UIDS="a b c" to choose the garments yourself)
#SBATCH --job-name=mg-figure
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=16g
source slurm/job_common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m mg.figure --runs results/zeroshot results/lora_main ${UIDS:+--uids $UIDS}
echo "done: figure"
