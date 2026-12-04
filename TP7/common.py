"""TP7 : code commun (graines, données, modèles, mesures)."""
import csv
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
from torchvision.transforms import v2

# Emplacements des données (fixés par tp7_env.sh, modifiables par variables d'environnement)
CIFAR_DIR = os.environ.get("TP7_CIFAR", "./data/cifar10")
CUB_DIR = os.environ.get("TP7_CUB_LOCAL", "./data/cub_256")
TEACHER_DIR = os.environ.get("TP7_TEACHER", "./checkpoints_teacher")

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
CIFAR10_CLASSES = ("avion", "auto", "oiseau", "chat", "cerf",
                   "chien", "grenouille", "cheval", "bateau", "camion")


# ---------------------------------------------------------------- Reproductibilité
def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # fixe aussi la graine de tous les GPU


def seed_worker(worker_id: int) -> None:
    """Graine distincte et reproductible pour chaque worker du DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(ds, batch_size=256, shuffle=False, workers=3, seed=0,
                drop_last=False, batch_sampler=None):
    g = torch.Generator()
    g.manual_seed(seed)
    common = dict(num_workers=workers, pin_memory=True, worker_init_fn=seed_worker,
                  generator=g, persistent_workers=workers > 0)
    if batch_sampler is not None:
        return DataLoader(ds, batch_sampler=batch_sampler, **common)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, **common)


# ---------------------------------------------------------------- Transformations
def _finish(mean, std):
    return [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]


def simclr_transform(aug: str = "full", size: int = 32):
    """Augmentations SimCLR pour CIFAR-10. aug : full, no-color ou no-crop."""
    ops = []
    if aug != "no-crop":
        ops.append(v2.RandomResizedCrop(size, scale=(0.2, 1.0)))
    ops.append(v2.RandomHorizontalFlip())
    if aug != "no-color":
        ops.append(v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8))
        ops.append(v2.RandomGrayscale(p=0.2))
    return v2.Compose(ops + _finish(CIFAR10_MEAN, CIFAR10_STD))


def cifar_sup_transform():
    """Augmentations « classiques » pour l'entraînement supervisé de référence."""
    return v2.Compose([v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()]
                      + _finish(CIFAR10_MEAN, CIFAR10_STD))


def cifar_test_transform():
    return v2.Compose(_finish(CIFAR10_MEAN, CIFAR10_STD))


def cub_train_transform():
    return v2.Compose([v2.RandomResizedCrop(224, scale=(0.3, 1.0)), v2.RandomHorizontalFlip()]
                      + _finish(IMNET_MEAN, IMNET_STD))


def cub_test_transform():
    return v2.Compose([v2.CenterCrop(224)] + _finish(IMNET_MEAN, IMNET_STD))


class DeuxVues:
    """Transforme une image en un couple de vues augmentées indépendamment."""

    def __init__(self, t):
        self.t = t

    def __call__(self, x):
        return self.t(x), self.t(x)


# ---------------------------------------------------------------- Données
def stratified_subset(targets, frac: float, seed: int = 0):
    """Indices d'une fraction frac de chaque classe (même tirage pour une graine donnée)."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for i, t in enumerate(targets):
        by_class[int(t)].append(i)
    idx = []
    for c in sorted(by_class):
        items = by_class[c][:]
        rng.shuffle(items)
        idx += items[:max(1, round(frac * len(items)))]
    return sorted(idx)


def cifar10(train: bool, transform, label_frac: float = 1.0, seed: int = 0):
    ds = torchvision.datasets.CIFAR10(CIFAR_DIR, train=train, transform=transform, download=False)
    if label_frac < 1.0:
        ds = Subset(ds, stratified_subset(ds.targets, label_frac, seed))
    return ds


class CUBDataset(Dataset):
    """CUB-200-2011 redimensionné (petit côté 256 px), split « train » (classes 1-100) ou « test » (101-200).
    labels : ne garder que ces étiquettes (0 à 199), par exemple pour réserver des classes à la validation."""

    def __init__(self, split: str, transform, root: str = CUB_DIR, labels=None):
        keep = set(labels) if labels is not None else None     # ex. range(80) : classes 1 à 80
        with open(os.path.join(root, "split.csv"), newline="") as fh:
            rows = [r for r in csv.DictReader(fh)
                    if r["split"] == split and (keep is None or int(r["label"]) in keep)]
        self.paths = [os.path.join(root, r["path"]) for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.class_names = {int(r["label"]): r["class_name"] for r in rows}
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


class PKSampler(Sampler):
    """Batchs de P classes × K images. Une époque ≈ len(labels) // (P·K) batchs."""

    def __init__(self, labels, P: int = 16, K: int = 4, seed: int = 0):
        self.by_class = defaultdict(list)
        for i, c in enumerate(labels):
            self.by_class[int(c)].append(i)
        self.P, self.K, self.seed, self.epoch = P, K, seed, 0
        self.n_batches = len(labels) // (P * K)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1  # nouveau tirage à chaque époque
        classes = sorted(self.by_class)
        for _ in range(self.n_batches):
            batch = []
            for c in rng.sample(classes, self.P):
                idx = self.by_class[c]
                batch += rng.sample(idx, self.K) if len(idx) >= self.K else rng.choices(idx, k=self.K)
            yield batch

    def __len__(self):
        return self.n_batches


# ---------------------------------------------------------------- Modèles
def resnet18_cifar() -> nn.Module:
    """ResNet-18 adapté aux images 32×32 ; sortie h de dimension 512."""
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    return m


class ProjectionHead(nn.Module):
    """Tête g de SimCLR : 512 → 512 → 128."""

    def __init__(self, dim_in=512, dim_hidden=512, dim_out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, dim_hidden, bias=False),
            nn.BatchNorm1d(dim_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(dim_hidden, dim_out),
        )

    def forward(self, h):
        return self.net(h)


class SimCLRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = resnet18_cifar()
        self.head = ProjectionHead()

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h)


class SupModel(nn.Module):
    """Référence supervisée : même encodeur, tête linéaire à 10 classes."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.encoder = resnet18_cifar()
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.fc(self.encoder(x))


class EmbeddingNet(nn.Module):
    """CUB : ResNet-18 pré-entraîné sur ImageNet, puis projection linéaire 512 → dim."""

    def __init__(self, dim=128, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.resnet18(weights=w)
        self.backbone.fc = nn.Identity()
        self.proj = nn.Linear(512, dim)

    def forward(self, x, raw: bool = False):
        h = self.backbone(x)
        return h if raw else self.proj(h)


def load_cifar_encoder(kind: str, path: str = None):
    """Renvoie (encodeur, tête de projection ou None) pour kind = random, simclr ou sup."""
    if kind == "sup":
        model = SupModel()
    else:
        model = SimCLRModel()
    if kind != "random":
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
    head = model.head if kind != "sup" else None
    return model.encoder, head


# ---------------------------------------------------------------- Mesures
@torch.no_grad()
def extract(encoder, loader, device, head=None):
    """Embeddings h (et z si head) d'un jeu de données, encodeur gelé."""
    encoder.eval()
    if head is not None:
        head.eval()
    H, Z, Y = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = encoder(x)
            z = head(h) if head is not None else None
        H.append(h.float().cpu())
        if z is not None:
            Z.append(z.float().cpu())
        Y.append(y)
    return torch.cat(H), (torch.cat(Z) if Z else None), torch.cat(Y)


def knn_indices(queries, base, k: int, exclude_self: bool = False, chunk: int = 1024):
    """Indices des k plus proches voisins cosinus de chaque requête dans base."""
    q = F.normalize(queries, dim=1)
    b = F.normalize(base, dim=1)
    out = []
    for i in range(0, len(q), chunk):
        sim = q[i:i + chunk] @ b.T
        if exclude_self:  # requêtes = base : on exclut la requête elle-même
            rows = torch.arange(sim.size(0), device=sim.device)
            sim[rows, rows + i] = float("-inf")
        out.append(sim.topk(k, dim=1).indices)
    return torch.cat(out)


def knn_accuracy(h_tr, y_tr, h_te, y_te, k: int = 20, device=None):
    """Précision d'un vote majoritaire des k voisins cosinus (code du cours)."""
    device = device or get_device()
    idx = knn_indices(h_te.to(device), h_tr.to(device), k)
    pred = y_tr.to(device)[idx].mode(dim=1).values
    return (pred == y_te.to(device)).float().mean().item()


def recall_at_k(emb, labels, ks=(1, 2, 4, 8), device=None):
    """Recall@k : chaque image sert de requête contre toutes les autres."""
    device = device or get_device()
    emb, labels = emb.to(device), labels.to(device)
    idx = knn_indices(emb, emb, max(ks), exclude_self=True)
    hits = labels[idx] == labels[:, None]                 # (N, kmax)
    return {k: hits[:, :k].any(dim=1).float().mean().item() for k in ks}


def align_uniform(z1, z2, t: float = 2.0, max_n: int = 4096):
    """Alignement et uniformité (Wang et Isola, 2020) sur des embeddings normalisés."""
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    align = (z1 - z2).pow(2).sum(dim=1).mean()
    sq = torch.pdist(z1[:max_n], p=2).pow(2)
    uniform = sq.mul(-t).exp().mean().log()
    return align.item(), uniform.item()


def append_csv(path: str, row: dict) -> None:
    """Ajoute une ligne à un fichier results_*.csv (en-tête écrit à la création)."""
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
