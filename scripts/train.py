"""Train one model.
    python scripts/train.py --task zones --model unet
    python scripts/train.py --task tumor --model unet
    python scripts/train.py --task tumor --init-from outputs/checkpoints/zones_unet_seed42_best.pt
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data import SliceDataset, load_cases
from src.engine import augment, evaluate, segmentation_loss
from src.models import build_model

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--task", choices=["tumor", "zones"], default="tumor")
parser.add_argument("--model", choices=["unet", "attention_unet", "deeplabv3plus"])
parser.add_argument("--epochs", type=int)
parser.add_argument("--batch-size", type=int)
parser.add_argument("--seed", type=int)
parser.add_argument("--no-pretrained", action="store_true")
parser.add_argument("--init-from", help="checkpoint to copy weights from, e.g. the zones model")
args = parser.parse_args()

cfg = yaml.safe_load(open(args.config))
for key in ("model", "epochs", "batch_size", "seed"):
    if getattr(args, key) is not None:
        cfg[key] = getattr(args, key)

random.seed(cfg["seed"])
np.random.seed(cfg["seed"])
torch.manual_seed(cfg["seed"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = cfg["amp"] and device.type == "cuda"
if device.type == "cpu":
    print("WARNING: no GPU found, training will be very slow")

train_cases = load_cases(cfg["data_dir"], "train.csv", args.task, cfg["image_size"])
valid_cases = load_cases(cfg["data_dir"], "valid.csv", args.task, cfg["image_size"])
dataset = SliceDataset(train_cases)
n_pos = int(dataset.has_tumor.sum())
print(f"{len(train_cases)} train / {len(valid_cases)} valid patients, {len(dataset)} train slices, {n_pos} with labels")

sampler = None
if args.task == "tumor":
    # Tumor slices are rare: draw them about half of the time
    weights = np.where(dataset.has_tumor, 0.5 / n_pos, 0.5 / (len(dataset) - n_pos))
    sampler = WeightedRandomSampler(torch.from_numpy(weights), len(dataset))
loader = DataLoader(dataset, cfg["batch_size"], sampler=sampler, shuffle=sampler is None, drop_last=True)

out_channels = 1 if args.task == "tumor" else 3
model = build_model(cfg["model"], cfg["in_channels"], not args.no_pretrained, out_channels).to(device)
if args.init_from:
    source = torch.load(args.init_from, map_location=device, weights_only=True)["model"]
    target = model.state_dict()
    # The last layer has a different number of classes, so it is not copied
    copied = {k: v for k, v in source.items() if k in target and v.shape == target[k].shape}
    model.load_state_dict(copied, strict=False)
    print(f"Copied {len(copied)} of {len(target)} weight tensors from {args.init_from}")
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
scaler = torch.amp.GradScaler(device.type, enabled=amp)

name = f"{args.task}_{cfg['model']}_seed{cfg['seed']}" + ("_transfer" if args.init_from else "")
ckpt_path = Path("outputs/checkpoints") / f"{name}_best.pt"
log_path = Path("outputs/results") / f"{name}.csv"
ckpt_path.parent.mkdir(parents=True, exist_ok=True)
log_path.parent.mkdir(parents=True, exist_ok=True)

best, writer = -1.0, None
with open(log_path, "w", newline="") as log:
    for epoch in range(1, cfg["epochs"] + 1):
        start, losses = time.time(), []
        model.train()
        for images, masks in loader:
            images, masks = augment(images.to(device), masks.to(device))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
            loss = segmentation_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()

        result = evaluate(model, valid_cases, device, args.task, cfg["batch_size"], amp)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), **result, "seconds": round(time.time() - start)}
        if writer is None:
            writer = csv.DictWriter(log, row.keys())
            writer.writeheader()
        writer.writerow(row)
        log.flush()

        star = ""
        if result["dice"] > best:
            best, star = result["dice"], "  <- saved"
            torch.save({"model": model.state_dict(), "config": cfg, "task": args.task, "epoch": epoch}, ckpt_path)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()) + star)

print(f"Best validation Dice: {best:.4f}\nCheckpoint: {ckpt_path}\nLog: {log_path}")