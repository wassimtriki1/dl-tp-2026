"""TP7 : pré-entraînement SimCLR d'un ResNet-18 sur CIFAR-10, sans étiquettes."""
import argparse
import math
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from common import (DeuxVues, SimCLRModel, align_uniform, append_csv, cifar10,
                    cifar_test_transform, extract, get_device, knn_accuracy,
                    make_loader, seed_everything, simclr_transform)
from losses import nt_xent

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch-size", type=int, default=512, help="N images par micro-batch (2N vues)")
p.add_argument("--accum", type=int, default=1, help="micro-batchs par pas d'optimiseur")
p.add_argument("--tau", type=float, default=0.2)
p.add_argument("--aug", default="full", choices=["full", "no-color", "no-crop"])
p.add_argument("--lr", type=float, default=0.3, help="pour un batch effectif de 256")
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=5, help="époques de warm-up linéaire")
p.add_argument("--knn-every", type=int, default=5)
p.add_argument("--save-epochs", default="", help="ex. 10,25,50 : checkpoints intermédiaires")
p.add_argument("--max-minutes", type=float, default=0, help="arrêt propre avant la limite SLURM")
p.add_argument("--workers", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="checkpoints")
args = p.parse_args()

seed_everything(args.seed)
device = get_device()
os.makedirs(args.out, exist_ok=True)
writer = SummaryWriter(f"runs/simclr_{args.tag}")

train_ds = cifar10(True, DeuxVues(simclr_transform(args.aug)))
loader = make_loader(train_ds, args.batch_size, shuffle=True, workers=args.workers,
                     seed=args.seed, drop_last=True)       # N fixe : toujours 2N − 2 négatifs
# Pour le k-NN : images non augmentées
knn_train = make_loader(cifar10(True, cifar_test_transform()), 512, workers=args.workers)
knn_test = make_loader(cifar10(False, cifar_test_transform()), 512, workers=args.workers)

model = SimCLRModel().to(device).to(memory_format=torch.channels_last)
eff_batch = args.batch_size * args.accum
base_lr = args.lr * eff_batch / 256                         # règle linéaire (SGD)
opt = torch.optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=args.wd)
steps_per_epoch = len(loader) // args.accum
total, warm = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch


def lr_at(step):
    if step < warm:
        return base_lr * (step + 1) / warm
    return 0.5 * base_lr * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def knn_eval():
    h_tr, _, y_tr = extract(model.encoder, knn_train, device)
    h_te, _, y_te = extract(model.encoder, knn_test, device)
    model.train()
    return knn_accuracy(h_tr, y_tr, h_te, y_te, k=20, device=device)


save_epochs = {int(e) for e in args.save_epochs.split(",") if e}
step, loss_init, knn, t_start = 0, None, float("nan"), time.time()
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
print(f"{len(train_ds)} images, {steps_per_epoch} pas/époque, batch effectif {eff_batch}, lr {base_lr:.3f}")

for epoch in range(1, args.epochs + 1):
    model.train()
    t0, run_loss, n_micro = time.time(), 0.0, 0
    for i, ((x1, x2), _) in enumerate(loader):            # les étiquettes sont ignorées
        x = torch.cat([x1, x2]).to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, z = model(x)
        z1, z2 = z.float().chunk(2)                          # perte calculée en fp32, hors autocast
        loss = nt_xent(z1, z2, args.tau)
        if loss_init is None:
            loss_init = loss.item()
            print(f"perte initiale {loss_init:.3f}  (log(2N-1) = {math.log(2 * args.batch_size - 1):.3f})")
        (loss / args.accum).backward()
        run_loss += loss.item()
        n_micro += 1
        if (i + 1) % args.accum == 0:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
    epoch_s = time.time() - t0
    writer.add_scalar("train/loss", run_loss / n_micro, epoch)
    writer.add_scalar("train/lr", lr_at(step - 1), epoch)
    writer.add_scalar("train/epoch_s", epoch_s, epoch)
    last = epoch == args.epochs
    timeout = args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes - 2 * epoch_s / 60
    knn_txt = "—"
    if epoch % args.knn_every == 0 or last or timeout:
        knn = knn_eval()
        writer.add_scalar("eval/knn_acc", knn, epoch)
        knn_txt = f"{knn:.4f}"
    print(f"époque {epoch:3d}  perte {run_loss / n_micro:.4f}  k-NN {knn_txt}  {epoch_s:.1f} s")
    state = {"model": model.state_dict(), "epoch": epoch, "args": vars(args)}
    torch.save(state, f"{args.out}/simclr_{args.tag}.pt")    # écrasé à chaque époque
    if epoch in save_epochs:
        torch.save(state, f"{args.out}/simclr_{args.tag}_ep{epoch}.pt")
    if timeout and not last:
        print("Arrêt anticipé : la limite de temps approche.")
        break

# Alignement et uniformité sur deux vues augmentées du jeu de test
pairs = make_loader(cifar10(False, DeuxVues(simclr_transform(args.aug))), 512, workers=args.workers)
model.eval()
Z1, Z2 = [], []
with torch.no_grad():
    for (x1, x2), _ in pairs:
        for xs, Z in ((x1, Z1), (x2, Z2)):
            xs = xs.to(device).to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                Z.append(model(xs)[1].float().cpu())
align, unif = align_uniform(torch.cat(Z1), torch.cat(Z2))
peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
row = dict(tag=args.tag, epochs=epoch, batch=args.batch_size, accum=args.accum, tau=args.tau,
           aug=args.aug, seed=args.seed, loss_init=round(loss_init, 4),
           loss_final=round(run_loss / n_micro, 4), knn=round(knn, 4), align=round(align, 4),
           uniform=round(unif, 4), epoch_s=round(epoch_s, 1),
           total_min=round((time.time() - t_start) / 60, 1), peak_gb=round(peak, 2))
append_csv("results_simclr.csv", row)
print(row)
writer.close()
