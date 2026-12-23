#!/bin/bash
#SBATCH --job-name=sfem-ml-train
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH --uenv=prgenv-gnu/24.11:v2
#SBATCH --view=default
# One GPU trains, SFEM and the network both on it:
#
#   sbatch -A <account> train_alps.sbatch $SCRATCH/sfem-ml train.yaml out-directory [ml_train arguments]
#
# Continue one that ran out of time with `--resume out-directory`.
set -euo pipefail
WORK="$1"; CONFIG="$2"; OUT="$3"; shift 3
export OMP_NUM_THREADS=72 OMP_PROC_BIND=true
srun "$WORK/build-ml/ml_train" "$CONFIG" --out "$OUT" --device cuda --set execution_space=device "$@"
