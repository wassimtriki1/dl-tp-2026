#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH -J tp7-ex1
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
# SimCLR, 30 époques (≈ 11 min mesurées sur MIG), N = 512 comme les checkpoints de l'enseignant.
# --max-minutes arrête proprement avant la limite SLURM.
python -u train_simclr.py --tag e30 --epochs 30 --batch-size 512 --tau 0.2 --max-minutes 17
