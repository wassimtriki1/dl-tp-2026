"""TP7 : évaluer un encodeur CIFAR-10 gelé (k-NN et sonde linéaire)."""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (append_csv, cifar10, cifar_test_transform, extract, get_device,
                    knn_accuracy, load_cifar_encoder, make_loader, seed_everything,
                    stratified_subset)

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--kind", required=True, choices=["random", "simclr", "sup"])
p.add_argument("--ckpt", default=None)
p.add_argument("--space", default="h", choices=["h", "z", "both"])
p.add_argument("--label-fracs", default="1.0", help="ex. 1.0,0.1,0.01")
p.add_argument("--probe-epochs", type=int, default=100)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

seed_everything(args.seed)
device = get_device()
encoder, head = load_cifar_encoder(args.kind, args.ckpt)
encoder = encoder.to(device).to(memory_format=torch.channels_last)
encoder.requires_grad_(False)                       # encodeur gelé
if head is not None:
    head = head.to(device).requires_grad_(False)

train = make_loader(cifar10(True, cifar_test_transform()), 512, workers=args.workers)
test = make_loader(cifar10(False, cifar_test_transform()), 512, workers=args.workers)
h_tr, z_tr, y_tr = extract(encoder, train, device, head)
h_te, z_te, y_te = extract(encoder, test, device, head)


def linear_probe(f_tr, y_tr, f_te, y_te, epochs):
    """Régression logistique sur les embeddings mis en cache (standardisés)."""
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
    f_tr, f_te = ((f_tr - mu) / sd).to(device), ((f_te - mu) / sd).to(device)
    y_tr, y_te = y_tr.to(device), y_te.to(device)
    clf = nn.Linear(f_tr.size(1), 10).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    for _ in range(epochs):
        perm = torch.randperm(len(f_tr), generator=g).to(device)
        for i in range(0, len(f_tr), 1024):
            idx = perm[i:i + 1024]
            loss = F.cross_entropy(clf(f_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (clf(f_te).argmax(1) == y_te).float().mean().item()


epoch = "—"
if args.ckpt:
    epoch = torch.load(args.ckpt, map_location="cpu", weights_only=True).get("epoch", "—")
spaces = {"h": [("h", h_tr, h_te)], "z": [("z", z_tr, z_te)],
          "both": [("h", h_tr, h_te), ("z", z_tr, z_te)]}[args.space]
for name, f_tr, f_te in spaces:
    if f_tr is None:
        raise SystemExit("Pas de tête de projection pour cet encodeur : utilisez --space h.")
    for frac in [float(x) for x in args.label_fracs.split(",")]:
        idx = stratified_subset(y_tr.tolist(), frac, args.seed) if frac < 1 else slice(None)
        knn = knn_accuracy(f_tr[idx], y_tr[idx], f_te, y_te, k=20, device=device)
        probe = linear_probe(f_tr[idx], y_tr[idx], f_te, y_te,
                             args.probe_epochs if frac >= 0.1 else 10 * args.probe_epochs)
        row = dict(tag=args.tag, kind=args.kind, ckpt_epoch=epoch, space=name, label_frac=frac,
                   knn=round(knn, 4), probe=round(probe, 4))
        append_csv("results_eval.csv", row)
        print(row)
