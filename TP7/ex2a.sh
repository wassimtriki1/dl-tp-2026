#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH -J tp7-ex2a
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
# A. Références supervisées : même encodeur, même nombre d'époques que votre SimCLR
python -u train_sup.py --tag e30 --epochs 30
python -u train_sup.py --tag e30-frac10 --epochs 30 --label-frac 0.1
# B. Encodeur aléatoire et checkpoints SimCLR de l'enseignant (10 à 500 époques)
python -u evaluate.py --tag random --kind random --label-fracs 1.0,0.1,0.01
for E in 10 25 50 100 200 500; do
  python -u evaluate.py --tag teacher-ep$E --kind simclr --ckpt "$TP7_TEACHER/simclr_teacher_ep$E.pt"
done
python -u evaluate.py --tag teacher-ep500 --kind simclr --ckpt "$TP7_TEACHER/simclr_teacher_ep500.pt" \
    --space both --label-fracs 0.1,0.01
# C. Les références supervisées, évaluées gelées comme les autres encodeurs
python -u evaluate.py --tag sup-e30 --kind sup --ckpt checkpoints/sup_e30.pt
python -u evaluate.py --tag sup-e30-frac10 --kind sup --ckpt checkpoints/sup_e30-frac10.pt --label-fracs 0.1
