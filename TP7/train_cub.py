"""TP7 : recherche d'images sur CUB-200-2011.
Classes 1-80 : entraînement ; 81-100 : validation (choix de l'époque) ; 101-200 : test, jamais vues."""
import argparse
import copy
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from common import (CUBDataset, EmbeddingNet, PKSampler, append_csv, cub_test_transform,
                    cub_train_transform, get_device, make_loader, recall_at_k, seed_everything)
from losses import ArcFaceHead, batch_hard_triplet

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--loss", required=True, choices=["none", "triplet", "arcface"])
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--val-classes", type=int, default=20, help="dernières classes d'entraînement réservées à la validation")
p.add_argument("--P", type=int, default=16)
p.add_argument("--K", type=int, default=4)
p.add_argument("--dim", type=int, default=128)
p.add_argument("--margin", type=float, default=0.2, help="marge du triplet")
p.add_argument("--arc-s", type=float, default=30.0, help="échelle s = 1/τ d'ArcFace")
p.add_argument("--arc-m", type=float, default=0.3, help="marge angulaire d'ArcFace (radians)")
p.add_argument("--lr", type=float, default=1e-4, help="encodeur")
p.add_argument("--lr-head", type=float, default=1e-3, help="projection (et prototypes × 10)")
p.add_argument("--workers", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="checkpoints")
args = p.parse_args()

seed_everything(args.seed)
device = get_device()
os.makedirs(args.out, exist_ok=True)
writer = SummaryWriter(f"runs/cub_{args.tag}")

n_fit = 100 - args.val_classes                         # classes d'entraînement effectives
train_ds = CUBDataset("train", cub_train_transform(), labels=range(n_fit))
fit_eval = make_loader(CUBDataset("train", cub_test_transform(), labels=range(n_fit)), 128, workers=args.workers)
val_loader = make_loader(CUBDataset("train", cub_test_transform(), labels=range(n_fit, 100)), 128,
                         workers=args.workers) if args.val_classes else None
test_loader = make_loader(CUBDataset("test", cub_test_transform()), 128, workers=args.workers)
print(f"entraînement : {len(train_ds)} images ({n_fit} classes), "
      f"validation : {len(val_loader.dataset) if val_loader else 0} images, "
      f"test : {len(test_loader.dataset)} images")

model = EmbeddingNet(args.dim).to(device).to(memory_format=torch.channels_last)
raw = args.loss == "none"                 # référence : embeddings ImageNet bruts (512), sans entraînement


@torch.no_grad()
def embed(loader):
    model.eval()
    E, Y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            E.append(model(x, raw=raw).float().cpu())
        Y.append(y)
    return torch.cat(E), torch.cat(Y)


def evaluate(loader):
    e, y = embed(loader)
    return recall_at_k(e, y, device=device)


t_start, best_epoch, best_val = time.time(), 0, -1.0
if args.loss != "none":
    sampler = PKSampler(train_ds.labels, args.P, args.K, seed=args.seed)
    loader = make_loader(train_ds, workers=args.workers, seed=args.seed, batch_sampler=sampler)
    head = None
    groups = [{"params": model.backbone.parameters(), "lr": args.lr},
              {"params": model.proj.parameters(), "lr": args.lr_head}]
    if args.loss == "arcface":
        head = ArcFaceHead(args.dim, n_classes=n_fit, s=args.arc_s, m=args.arc_m).to(device)
        groups.append({"params": head.parameters(), "lr": 10 * args.lr_head})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loader))
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run, active = time.time(), 0.0, 0.0
        for x, y in loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb = model(x)
            emb = emb.float()                                  # pertes en fp32, hors autocast
            if args.loss == "triplet":
                loss, frac_active = batch_hard_triplet(emb, y, args.margin)
                active += frac_active.item()
            else:
                loss = head(emb, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        writer.add_scalar("train/loss", run / len(loader), epoch)
        if args.loss == "triplet":
            writer.add_scalar("train/active_frac", active / len(loader), epoch)
        msg = f"époque {epoch:2d}  perte {run / len(loader):.4f}"
        if val_loader is not None:                          # le choix de l'époque se fait sur la validation
            rec_val = evaluate(val_loader)
            for k, v in rec_val.items():
                writer.add_scalar(f"val/recall@{k}", v, epoch)
            if rec_val[1] > best_val:
                best_val, best_epoch = rec_val[1], epoch
                best_state = copy.deepcopy(model.state_dict())
            msg += f"  R@1 val {rec_val[1]:.4f}"
        print(f"{msg}  {time.time() - t0:.1f} s")
    if best_state is not None:
        model.load_state_dict(best_state)                   # meilleure époque sur la validation
    else:
        best_epoch = args.epochs
    torch.save({"model": model.state_dict(), "epoch": best_epoch, "args": vars(args)},
               f"{args.out}/cub_{args.tag}.pt")
elif val_loader is not None:
    best_val = evaluate(val_loader)[1]

rec = evaluate(test_loader)               # le test n'est mesuré qu'une fois, sur le modèle retenu
rec_fit = evaluate(fit_eval)              # même mesure sur les classes VUES à l'entraînement
row = dict(tag=args.tag, loss=args.loss, epochs=0 if raw else args.epochs, best_epoch=best_epoch,
           seed=args.seed, margin=args.margin, arc_s=args.arc_s, arc_m=args.arc_m,
           R1_val=round(best_val, 4), **{f"R@{k}": round(v, 4) for k, v in rec.items()},
           R1_train_classes=round(rec_fit[1], 4), total_min=round((time.time() - t_start) / 60, 1))
append_csv("results_cub.csv", row)
print(row)
writer.close()
