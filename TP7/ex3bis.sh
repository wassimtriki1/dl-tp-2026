#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH -J tp7-ex3bis
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
# Pour aller plus loin (à la maison) : taille de batch et accumulation de gradients
COMMON="--epochs 10 --tau 0.2 --warmup 2 --knn-every 10"
python -u train_simclr.py --tag abl-b64       --batch-size 64           $COMMON
python -u train_simclr.py --tag abl-b64-acc4  --batch-size 64 --accum 4 $COMMON
