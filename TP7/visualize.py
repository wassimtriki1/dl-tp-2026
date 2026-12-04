"""TP7 : projector TensorBoard (CIFAR-10 et CUB) et grilles des cas d'échec."""
import argparse
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import v2
from torchvision.utils import make_grid, save_image

from common import (CIFAR10_CLASSES, CUBDataset, EmbeddingNet, cifar10, cifar_test_transform,
                    cub_test_transform, extract, get_device, knn_indices, load_cifar_encoder,
                    make_loader, seed_everything)

p = argparse.ArgumentParser()
p.add_argument("--cifar", nargs="*", default=[], help="nom:kind:chemin, ex. simclr:simclr:checkpoints/simclr_e30.pt")
p.add_argument("--cub", nargs="*", default=[], help="nom:chemin, ex. triplet:checkpoints/cub_triplet.pt")
p.add_argument("--n-cifar", type=int, default=2000)
p.add_argument("--cub-classes", type=int, default=20)
p.add_argument("--n-failures", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

seed_everything(args.seed)
device = get_device()
writer = SummaryWriter("runs/projector")
raw = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])   # vignettes dans [0, 1]

# ---------------------------------------------------------------- CIFAR-10
idx = random.Random(args.seed).sample(range(10000), args.n_cifar)
loader = make_loader(Subset(cifar10(False, cifar_test_transform()), idx), 500)
raw_ds = cifar10(False, raw)
thumbs = torch.stack([raw_ds[i][0] for i in idx])                           # (N, 3, 32, 32)
for spec in args.cifar:
    name, kind, path = (spec.split(":") + [None])[:3]
    encoder, _ = load_cifar_encoder(kind, path)
    h, _, y = extract(encoder.to(device), loader, device)
    writer.add_embedding(h,
                         metadata=[CIFAR10_CLASSES[c] for c in y.tolist()],
                         label_img=thumbs, tag=f"cifar_{name}")
    print("CIFAR-10 :", name)

# ---------------------------------------------------------------- CUB-200 (classes de test)
test_ds = CUBDataset("test", cub_test_transform())
keep_classes = sorted(set(test_ds.labels))[:args.cub_classes]
sub = [i for i, c in enumerate(test_ds.labels) if c in keep_classes]
small = v2.Compose([v2.CenterCrop(224), v2.Resize(64), v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
show = CUBDataset("test", small)


def cub_embed(model, ds):
    model.eval()
    E = []
    with torch.no_grad():
        for x, _ in make_loader(ds, 128):
            x = x.to(device).to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                E.append(model(x).float().cpu())
    return F.normalize(torch.cat(E), dim=1)


COLORS = {"query": [0.16, 0.43, 0.9], "ok": [0.0, 0.65, 0.31], "ko": [0.9, 0.0, 0.31]}


def with_border(img, kind: str, w: int = 4):
    """Cadre bleu : requête ; vert : même espèce ; rouge : autre espèce."""
    color = torch.tensor(COLORS[kind]).view(3, 1, 1)
    out = color.expand(3, img.size(1) + 2 * w, img.size(2) + 2 * w).clone()
    out[:, w:-w, w:-w] = img
    return out


labels = torch.tensor(test_ds.labels)
for spec in args.cub:
    name, path = spec.split(":")
    model = EmbeddingNet(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    model = model.to(device).to(memory_format=torch.channels_last)
    emb = cub_embed(model, test_ds)                                          # tout le jeu de test
    writer.add_embedding(emb[sub], metadata=[test_ds.class_names[test_ds.labels[i]] for i in sub],
                         label_img=torch.stack([show[i][0] for i in sub]), tag=f"cub_{name}")
    # Cas d'échec : requêtes dont le plus proche voisin n'est pas de la bonne espèce
    nn5 = knn_indices(emb, emb, 5, exclude_self=True)
    failed = (labels[nn5[:, 0]] != labels).nonzero().flatten().tolist()
    chosen = random.Random(args.seed).sample(failed, min(args.n_failures, len(failed)))
    rows = []
    for q in chosen:
        rows.append(with_border(show[q][0], "query"))
        rows += [with_border(show[j][0], "ok" if labels[j] == labels[q] else "ko")
                 for j in nn5[q].tolist()]
        print(f"[{name}] requête {test_ds.class_names[labels[q].item()]} → "
              + ", ".join(test_ds.class_names[labels[j].item()] for j in nn5[q].tolist()))
    save_image(make_grid(torch.stack(rows), nrow=6, padding=2, pad_value=1.0), f"failures_{name}.png")
    print(f"CUB : {name}, {len(failed)} échecs en Recall@1 sur {len(labels)} requêtes")
writer.close()
