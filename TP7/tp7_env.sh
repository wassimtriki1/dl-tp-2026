# TP7 : environnement commun, chargé par « source tp7_env.sh » dans chaque script sbatch.
source ~/miniforge3/etc/profile.d/conda.sh
conda activate tp6

export TP7_SHARED=${TP7_SHARED:-/mnt/hdd/homes/jromero/tp7}     # préparé par l'enseignant
export TP7_TEACHER=$TP7_SHARED/checkpoints                     # checkpoints SimCLR de 500 époques

# Copie locale (une fois par nœud) : les mesures ne dépendent ni du réseau ni du disque partagé.
LOCAL=/tmp/$USER/tp7
export TP7_CIFAR=$LOCAL/cifar10
export TP7_CUB_LOCAL=$LOCAL/cub_256
mkdir -p "$LOCAL"
(
  flock 9                                                      # deux jobs simultanés : une seule copie
  [ -f "$TP7_CIFAR/.ok" ] || { cp -r "$TP7_SHARED/cifar10" "$LOCAL/" && touch "$TP7_CIFAR/.ok"; }
  [ -f "$TP7_CUB_LOCAL/.ok" ] || { cp -r "$TP7_SHARED/cub_256" "$LOCAL/" && touch "$TP7_CUB_LOCAL/.ok"; }
) 9>"$LOCAL/.lock"

export OMP_NUM_THREADS=1        # les workers du DataLoader se partagent les CPU du job
mkdir -p logs checkpoints
