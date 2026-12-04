"""TP7 : référence supervisée (même ResNet-18, entropie croisée)."""
import argparse
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from common import (SupModel, append_csv, cifar10, cifar_sup_transform, cifar_test_transform,
                    get_device, make_loader, seed_everything)

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--label-frac", type=float, default=1.0)
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="checkpoints")
args = p.parse_args()

seed_everything(args.seed)
device = get_device()
os.makedirs(args.out, exist_ok=True)
writer = SummaryWriter(f"runs/sup_{args.tag}")
train = make_loader(cifar10(True, cifar_sup_transform(), args.label_frac, args.seed),
                    args.batch_size, shuffle=True, workers=args.workers, seed=args.seed)
test = make_loader(cifar10(False, cifar_test_transform()), 512, workers=args.workers)

model = SupModel().to(device).to(memory_format=torch.channels_last)
opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train))


@torch.no_grad()
def accuracy():
    model.eval()
    correct = n = 0
    for x, y in test:
        x, y = x.to(device).to(memory_format=torch.channels_last), y.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n


t_start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    t0, run = time.time(), 0.0
    for x, y in train:
        x, y = x.to(device, non_blocking=True).to(memory_format=torch.channels_last), y.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        run += loss.item()
    acc = accuracy()
    writer.add_scalar("train/loss", run / len(train), epoch)
    writer.add_scalar("eval/test_acc", acc, epoch)
    print(f"époque {epoch:3d}  perte {run / len(train):.4f}  test {acc:.4f}  {time.time() - t0:.1f} s")

torch.save({"model": model.state_dict(), "epoch": args.epochs, "args": vars(args)},
           f"{args.out}/sup_{args.tag}.pt")
append_csv("results_sup.csv", dict(tag=args.tag, epochs=args.epochs, label_frac=args.label_frac,
                                    seed=args.seed, test_acc=round(acc, 4),
                                    total_min=round((time.time() - t_start) / 60, 1)))
writer.close()
