"""Seg-Grad-CAM heatmaps for the tumor U-Net on validation patients.

    python scripts/gradcam.py outputs/checkpoints/tumor_unet_seed42_transfer_best.pt
    python scripts/gradcam.py outputs/checkpoints/tumor_unet_seed42_transfer_best.pt --cases 47 87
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
import torch.nn.functional as F
from scipy import ndimage

from src.data import load_cases
from src.models import build_model

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("--zones", default="outputs/checkpoints/zones_unet_seed42_best.pt")
parser.add_argument("--cases", nargs="*", help="patient IDs, default: all with a prediction")
parser.add_argument("--min-voxels", type=int, default=200)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path, out_channels):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    if cfg["model"] != "unet":
        sys.exit("This script only handles the U-Net")
    model = build_model("unet", cfg["in_channels"], False, out_channels).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


@torch.no_grad()
def predict(model, image):
    images = torch.from_numpy(image.astype(np.float32)).permute(1, 0, 2, 3)
    return torch.cat([model(b.to(device)).cpu() for b in images.split(8)])


def clean(pred, prostate):
    """Same cleanup as cleanup.py: inside the prostate, no tiny 3D blobs."""
    grow = np.zeros((3, 3, 3), bool)
    grow[1] = True
    pred = pred & ndimage.binary_dilation(prostate, structure=grow, iterations=5)
    labels, n = ndimage.label(pred)
    if n == 0:
        return pred
    keep = np.bincount(labels.ravel()) >= args.min_voxels
    keep[0] = False
    return keep[labels]


def seg_grad_cam(model, layer, x, region):
    """Heatmap of what in `layer` raises the tumor score inside `region`."""
    saved = {}
    hook = layer.register_forward_hook(lambda module, inputs, output: saved.update(act=output))
    logits = model(x)
    hook.remove()
    score = logits[0, 0][region].sum()
    grad = torch.autograd.grad(score, saved["act"])[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * saved["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


model, cfg = load_model(args.checkpoint, 1)
zones_model, _ = load_model(args.zones, 3)
layers = {"bottleneck": model.encoder.layer4, "middle": model.decoder.blocks[1], "decoder": model.decoder.blocks[-2]}
cases = load_cases(cfg["data_dir"], "valid.csv", "tumor", cfg["image_size"])
if args.cases:
    cases = [c for c in cases if str(c["id"]).lstrip("0") in {i.lstrip("0") for i in args.cases}]

rows = []
for case in cases:
    pred = (predict(model, case["image"])[:, 0] > 0).numpy()
    prostate = predict(zones_model, case["image"]).argmax(1).numpy() > 0
    pred = clean(pred, prostate)
    if not pred.any():
        print(f"case {case['id']}: no tumor predicted, skipped")
        continue
    s = int(pred.sum((1, 2)).argmax())
    x = torch.from_numpy(case["image"][:, s].astype(np.float32))[None].to(device)
    region = torch.from_numpy(pred[s]).to(device)
    truth = case["mask"][s].astype(bool)
    cams = {name: seg_grad_cam(model, layer, x, region) for name, layer in layers.items()}

    if (pred[s] & truth).any():
        kind, target = "hit", truth
    else:
        kind, target = "false alarm", pred[s]
    # Measure inside the prostate only, so faint heat on the background does not count
    area = prostate[s] | target
    scores = []
    for name, cam in cams.items():
        inside = cam * area
        share = inside[target].sum() / max(inside.sum(), 1e-6)
        peak = inside.max() > 0 and target.ravel()[inside.argmax()]
        scores.append(f"{name}={share:.2f}{'*' if peak else ''}")
    chance = target.sum() / area.sum()
    print(f"case {case['id']} slice {s} ({kind}): {'  '.join(scores)}  (chance {chance:.2f})")
    rows.append((case["id"], s, kind, case["image"][1, s].astype(np.float32), truth, pred[s], cams))

if not rows:
    sys.exit("Nothing to show")

fig, axes = plt.subplots(len(rows), len(layers) + 1, figsize=(4 * (len(layers) + 1), 4 * len(rows)), squeeze=False)
for ax_row, (case_id, s, kind, adc, truth, pred, cams) in zip(axes, rows):
    panels = [("prediction", None)] + list(cams.items())
    for ax, (title, cam) in zip(ax_row, panels):
        ax.imshow(adc.T, cmap="gray")
        if cam is not None:
            ax.imshow(cam.T, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        for outline, color in ((truth, "lime"), (pred, "red" if cam is None else "white")):
            if outline.any():
                ax.contour(outline.T.astype(float), [0.5], colors=color, linewidths=1.2)
        ax.set_title(f"case {case_id}, slice {s} ({kind}): {title}")
        ax.axis("off")
fig.tight_layout()
out = Path("outputs/figures") / f"{Path(args.checkpoint).stem}_gradcam.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=90)
print(f"Saved {out}")
