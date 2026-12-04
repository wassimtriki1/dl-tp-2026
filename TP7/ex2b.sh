#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -J tp7-ex2b
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
# Votre checkpoint SimCLR (exercice 1), sur h et sur z, avec 100 %, 10 % et 1 % des étiquettes
python -u evaluate.py --tag e30 --kind simclr --ckpt checkpoints/simclr_e30.pt --space both \
    --label-fracs 1.0,0.1,0.01
