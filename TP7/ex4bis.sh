#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH -J tp7-ex4bis
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
# À la maison : une seconde graine pour chaque perte, une variante de marge, deux taux d'apprentissage
python -u train_cub.py --tag triplet-s1 --loss triplet --seed 1
python -u train_cub.py --tag arcface-s1 --loss arcface --seed 1
python -u train_cub.py --tag arcface-m05 --loss arcface --arc-m 0.5
# Taux d'apprentissage de l'encodeur plus faible (question 6)
python -u train_cub.py --tag triplet-lr3e5 --loss triplet --lr 3e-5
python -u train_cub.py --tag arcface-lr3e5 --loss arcface --lr 3e-5
