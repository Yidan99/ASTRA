#!/usr/bin/env bash
# Submit from the repository root after activating the Python environment.
#SBATCH --job-name=mvseg-region
#SBATCH --output=mvseg-region-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script through sbatch from the repository root}"
test -f train.py
: "${MVSEG_DATA_ROOT:?Export the Cityscapes dataset root}"
: "${MVSEG_PRETRAINED:?Export the compatible ImageNet checkpoint path}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# Keep Slurm's CUDA_VISIBLE_DEVICES. GPU count changes updates per epoch.
exec python -u train.py --config configs/region.json "$@"
