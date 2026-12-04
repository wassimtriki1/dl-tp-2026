#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -J tp7-ex5
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
python -u visualize.py \
    --cifar random:random simclr-e30:simclr:checkpoints/simclr_e30.pt \
            teacher-ep500:simclr:$TP7_TEACHER/simclr_teacher_ep500.pt sup-e30:sup:checkpoints/sup_e30.pt \
    --cub triplet:checkpoints/cub_triplet.pt arcface:checkpoints/cub_arcface.pt
