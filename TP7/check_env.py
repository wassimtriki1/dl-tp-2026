"""TP7 : versions, matériel, et téléchargement des poids ImageNet du ResNet-18."""
import os
import sys

import torch

print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "| CUDA", torch.version.cuda)
try:
    import torchvision
except RuntimeError as err:  # ex. « operator torchvision::nms does not exist »
    sys.exit(f"ÉCHEC de « import torchvision » : {err}\n"
             "torchvision ne correspond pas à la version de torch installée.\n"
             "Comparez : pip list 2>/dev/null | grep -E '^torch(vision)? '\n"
             "puis réinstallez le torchvision associé à votre torch (tableau de compatibilité de torchvision).")
print("torchvision ", torchvision.__version__)
try:
    import tensorboard
    print("tensorboard ", tensorboard.__version__)
except ImportError:
    print("tensorboard  ABSENT : mamba install tensorboard -c conda-forge")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU         ", p.name, f"| {p.total_memory / 1e9:.1f} Go | bf16 :", torch.cuda.is_bf16_supported())
print("CPU du job  ", len(os.sched_getaffinity(0)))
for var in ("TP7_CIFAR", "TP7_CUB_LOCAL", "TP7_TEACHER"):
    path = os.environ.get(var, "?")
    print(f"{var:12s} {path} {'OK' if os.path.exists(path) else 'INTROUVABLE'}")
# Télécharge une fois les poids pré-entraînés (cache ~/.cache/torch) pour l'exercice 4
torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
print("poids ResNet18_Weights.IMAGENET1K_V1 : OK")
