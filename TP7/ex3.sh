#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:30:00
#SBATCH -J tp7-ex3
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
# Six pré-entraînements courts (10 époques), même graine : une seule variable change à chaque fois
COMMON="--epochs 10 --batch-size 256 --warmup 2 --knn-every 10"
python -u train_simclr.py --tag abl-ref    --tau 0.2  $COMMON
python -u train_simclr.py --tag abl-tau005 --tau 0.05 $COMMON
python -u train_simclr.py --tag abl-tau05  --tau 0.5  $COMMON
python -u train_simclr.py --tag abl-tau1   --tau 1.0  $COMMON
python -u train_simclr.py --tag abl-nocolor --tau 0.2 --aug no-color $COMMON
python -u train_simclr.py --tag abl-nocrop  --tau 0.2 --aug no-crop  $COMMON
