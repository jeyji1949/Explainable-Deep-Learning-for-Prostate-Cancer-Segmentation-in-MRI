"""Clean tumor predictions and compare the scores on the validation patients.

    python scripts/cleanup.py outputs/checkpoints/tumor_unet_seed42_best.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy import ndimage

from src.data import load_cases
from src.models import build_model

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("--zones", default="outputs/checkpoints/zones_unet_seed42_best.pt")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path, out_channels):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], cfg["in_channels"], False, out_channels).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


@torch.no_grad()
def predict(model, image):
    """image is (3, S, H, W). Returns logits (S, classes, H, W)."""
    images = torch.from_numpy(image.astype(np.float32)).permute(1, 0, 2, 3)
    return torch.cat([model(b.to(device)).cpu() for b in images.split(8)])


def remove_small(mask, min_voxels):
    """Delete 3D blobs smaller than min_voxels."""
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[labels]


tumor_model, cfg = load_model(args.checkpoint, 1)
zones_model, _ = load_model(args.zones, 3)
cases = load_cases(cfg["data_dir"], "valid.csv", "tumor", cfg["image_size"])

results = []
for case in cases:
    pred = (predict(tumor_model, case["image"])[:, 0] > 0).numpy()
    prostate = predict(zones_model, case["image"]).argmax(1).numpy() > 0
    # Grow the prostate by 5 pixels (2 mm) inside each slice so edge tumors are not cut
    grow = np.zeros((3, 3, 3), bool)
    grow[1] = True
    prostate = ndimage.binary_dilation(prostate, structure=grow, iterations=5)
    results.append((case["mask"].astype(bool), pred, pred & prostate))


def score(min_voxels, use_prostate):
    dices, found, false_alarms, healthy = [], 0, 0, 0
    for mask, raw, inside in results:
        pred = remove_small(inside if use_prostate else raw, min_voxels)
        if mask.any():
            overlap = (pred & mask).sum()
            dices.append(2 * overlap / (pred.sum() + mask.sum()))
            found += int(overlap > 0)
        else:
            healthy += 1
            false_alarms += int(pred.any())
    return (f"dice={np.mean(dices):.4f}  patients found={found}/{len(dices)}  "
            f"false alarms={false_alarms}/{healthy}")


print(f"\nRaw prediction           {score(0, False)}")
for size in (0, 100, 200, 500, 1000):
    print(f"Prostate + min {size:>4} vox  {score(size, True)}")