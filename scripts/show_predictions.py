"""Draw true and predicted tumor outlines for the validation patients.

    python scripts/show_predictions.py outputs/checkpoints/tumor_unet_seed42_best.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import load_cases
from src.models import build_model

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
cfg = ckpt["config"]
if ckpt["task"] != "tumor":
    sys.exit("This script is for tumor checkpoints")
model = build_model(cfg["model"], cfg["in_channels"], False, 1).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

cases = load_cases(cfg["data_dir"], "valid.csv", "tumor", cfg["image_size"])
rows = []
for case in cases:
    images = torch.from_numpy(case["image"].astype(np.float32)).permute(1, 0, 2, 3)
    with torch.no_grad():
        pred = np.concatenate([(model(b.to(device))[:, 0] > 0).cpu().numpy() for b in images.split(8)])
    mask = case["mask"].astype(bool)
    total = pred.sum() + mask.sum()
    dice = 2 * (pred & mask).sum() / total if mask.any() else None
    # Show the slice with the most tumor, or the most predicted pixels if there is none
    area = (mask if mask.any() else pred).sum((1, 2))
    s = int(area.argmax()) if area.any() else mask.shape[0] // 2
    rows.append((case["id"], case["image"][1, s], mask[s], pred[s], s, dice, int(mask.sum()), int(pred.sum())))

fig, axes = plt.subplots((len(rows) + 3) // 4, 4, figsize=(16, 4 * ((len(rows) + 3) // 4)), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, (case_id, adc, true, pred, s, dice, n_true, n_pred) in zip(axes.flat, rows):
    ax.imshow(adc.T.astype(np.float32), cmap="gray")
    for outline, color in ((true, "lime"), (pred, "red")):
        if outline.any():
            ax.contour(outline.T.astype(float), [0.5], colors=color, linewidths=1.5)
    score = "no tumor" if dice is None else f"Dice {dice:.2f}"
    ax.set_title(f"case {case_id}, slice {s}: {score}")
    print(f"case {case_id}: {score}, true voxels {n_true}, predicted voxels {n_pred}")
fig.suptitle("ADC image. Green = radiologist, red = model")
fig.tight_layout()
out = Path("outputs/figures") / f"{Path(args.checkpoint).stem}_predictions.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=100)
print(f"Saved {out}")
