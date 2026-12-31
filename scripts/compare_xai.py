"""Grad-CAM, LIME and SHAP side by side on the same validation slices.

    python scripts/compare_xai.py outputs/checkpoints/tumor_unet_seed42_transfer_best.pt
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import GradientShap
from scipy import ndimage
from skimage.segmentation import slic
from sklearn.linear_model import Ridge

from src.data import load_cases
from src.models import build_model

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("--zones", default="outputs/checkpoints/zones_unet_seed42_best.pt")
parser.add_argument("--cases", nargs="*", help="patient IDs, default: all with a prediction")
parser.add_argument("--min-voxels", type=int, default=200)
parser.add_argument("--samples", type=int, default=1000, help="perturbed images per slice for LIME")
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


@torch.no_grad()
def lime_map(model, x, region, samples):
    """Hide random superpixels, then fit a linear model to see which ones raise the score."""
    image = x[0].cpu().numpy().transpose(1, 2, 0)
    # The 3 channels are MRI sequences, not colors, so no Lab color conversion
    segments = slic(image, n_segments=200, compactness=0.5, convert2lab=False, channel_axis=-1, start_label=0)
    n = int(segments.max()) + 1
    if n < 30:
        sys.exit(f"Only {n} superpixels, LIME would be meaningless")
    segments_t = torch.from_numpy(segments).long().to(device)
    baseline = x.mean((2, 3), keepdim=True)

    rng = np.random.default_rng(42)
    on = rng.integers(0, 2, (samples, n)).astype(np.float32)
    on[0] = 1  # the untouched image
    scores = []
    for batch in torch.from_numpy(on).split(16):
        keep = batch.to(device)[:, segments_t][:, None]
        logits = model(x * keep + baseline * (1 - keep))
        scores.append(logits[:, 0][:, region].mean(1).cpu())
    scores = torch.cat(scores).numpy()
    # Put the scores on one scale, so the Ridge penalty acts the same on every slice
    scores = (scores - scores.mean()) / max(scores.std(), 1e-8)

    # Samples closer to the original image count more
    distance = 1 - np.sqrt(on.mean(1))
    weights = np.exp(-(distance**2) / 0.25**2)
    linear = Ridge(alpha=1.0).fit(on, scores, sample_weight=weights)
    fit = linear.score(on, scores, sample_weight=weights)
    heat = np.clip(linear.coef_, 0, None)[segments]
    return (heat / heat.max() if heat.max() > 0 else heat), fit


def shap_map(model, x, region, rounds=8):
    """GradientSHAP: average gradients on the way from blank images to the real one."""
    explainer = GradientShap(lambda batch: model(batch)[:, 0][:, region].mean(1))
    # Two references: an all-black image and a flat image with each channel's mean
    references = torch.cat([torch.zeros_like(x), x.mean((2, 3), keepdim=True).expand_as(x)])
    torch.manual_seed(42)
    total = 0
    for _ in range(rounds):  # small rounds so 4 GB of GPU memory is enough
        total = total + explainer.attribute(x, baselines=references, n_samples=8, stdevs=0.02).detach()
    values = (total / rounds)[0].cpu().numpy()  # (3, H, W)

    # How much each MRI sequence matters, counting positive and negative values
    strength = np.abs(values).sum((1, 2))
    sequences = strength / max(strength.sum(), 1e-12)
    # Heatmap: what pushes toward tumor, lightly smoothed because pixel values are noisy
    heat = ndimage.gaussian_filter(np.clip(values.sum(0), 0, None), 2)
    return (heat / heat.max() if heat.max() > 0 else heat), sequences


# Share of the image that is hidden at each step of the deletion test
FRACTIONS = np.array([0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20])
curves = {"Grad-CAM": [], "LIME": [], "SHAP": [], "Random": []}


@torch.no_grad()
def deletion_curve(model, x, region, heat):
    """Blur the most important pixels first and record how much tumor probability is left."""
    blurred = ndimage.gaussian_filter(x[0].cpu().numpy(), (0, 10, 10))
    blurred = torch.from_numpy(blurred)[None].to(device)
    # A tiny random number breaks ties, for example many pixels with zero heat
    noisy = heat.ravel() + 1e-9 * np.random.default_rng(42).random(heat.size)
    rank = np.empty(heat.size, dtype=np.int64)
    rank[np.argsort(-noisy)] = np.arange(heat.size)
    rank = torch.from_numpy(rank.reshape(heat.shape)).to(device)

    batch = torch.cat([torch.where(rank < round(f * heat.size), blurred, x) for f in FRACTIONS])
    probability = torch.cat([torch.sigmoid(model(b))[:, 0][:, region].mean(1) for b in batch.split(8)])
    return (probability / probability[0].clamp(min=1e-6)).cpu().numpy()


model, cfg = load_model(args.checkpoint, 1)
zones_model, _ = load_model(args.zones, 3)
cases = load_cases(cfg["data_dir"], "valid.csv", "tumor", cfg["image_size"])
if args.cases:
    cases = [c for c in cases if str(c["id"]).lstrip("0") in {i.lstrip("0") for i in args.cases}]

rows = []
for case in cases:
    pred = (predict(model, case["image"])[:, 0] > 0).numpy()
    prostate = predict(zones_model, case["image"]).argmax(1).numpy() > 0
    pred = clean(pred, prostate)
    if not pred.any():
        continue
    s = int(pred.sum((1, 2)).argmax())
    x = torch.from_numpy(case["image"][:, s].astype(np.float32))[None].to(device)
    region = torch.from_numpy(pred[s]).to(device)
    truth = case["mask"][s].astype(bool)
    kind, target = ("hit", truth) if (pred[s] & truth).any() else ("false alarm", pred[s])

    start = time.time()
    cam = seg_grad_cam(model, model.decoder.blocks[-2], x, region)
    cam_time = time.time() - start
    start = time.time()
    heat, fit = lime_map(model, x, region, args.samples)
    lime_time = time.time() - start
    start = time.time()
    shap_heat, sequences = shap_map(model, x, region)
    shap_time = time.time() - start

    area = prostate[s] | target
    print(f"case {case['id']} slice {s} ({kind}), chance {target.sum() / area.sum():.2f}")
    panels_for_case = {}
    for name, m, seconds in (("gradcam", cam, cam_time), ("lime", heat, lime_time),
                             ("shap", shap_heat, shap_time)):
        inside = m * area
        share = inside[target].sum() / max(inside.sum(), 1e-6)
        # A whole superpixel shares the top value, so count a hit if any of those pixels is on target
        in_prostate = inside.max() > 0 and target[inside == inside.max()].any()
        in_image = m.max() > 0 and target[m == m.max()].any()
        label = {"gradcam": "Grad-CAM", "lime": "LIME", "shap": "SHAP"}[name]
        panels_for_case[f"{label}, share {share:.2f}"] = m
        extra = f"  linear fit R2={fit:.2f}" if name == "lime" else ""
        print(f"    {name:8s} share={share:.2f}  peak on target: prostate={'yes' if in_prostate else 'no'} "
              f"image={'yes' if in_image else 'no'}  {seconds:.1f}s{extra}")
    print("    shap by sequence: " + "  ".join(f"{n}={v:.2f}" for n, v in zip(("T2", "ADC", "DWI"), sequences)))
    random_heat = np.random.default_rng(0).random(cam.shape)
    for label, m in (("Grad-CAM", cam), ("LIME", heat), ("SHAP", shap_heat), ("Random", random_heat)):
        curves[label].append(deletion_curve(model, x, region, m))
    # The middle layer stays in the deletion test to show how much the layer choice matters
    cam_middle = seg_grad_cam(model, model.decoder.blocks[1], x, region)
    curves.setdefault("Grad-CAM middle", []).append(deletion_curve(model, x, region, cam_middle))
    rows.append((case["id"], s, kind, case["image"][1, s].astype(np.float32), truth, pred[s], panels_for_case))

if not rows:
    sys.exit("Nothing to show")

fig, axes = plt.subplots(len(rows), 4, figsize=(16, 4 * len(rows)), squeeze=False)
for ax_row, (case_id, s, kind, adc, truth, pred, cams) in zip(axes, rows):
    panels = [("prediction", None)] + list(cams.items())
    for ax, (title, cam) in zip(ax_row, panels):
        ax.imshow(adc.T, cmap="gray")
        if cam is not None:
            ax.imshow(cam.T, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        for outline, color in ((truth, "lime"), (pred, "red" if cam is None else "white")):
            if outline.any():
                ax.contour(outline.T.astype(float), [0.5], colors=color, linewidths=1.2)
        ax.set_title(f"case {case_id} ({kind}): {title}", fontsize=10)
        ax.axis("off")
fig.tight_layout()
out = Path("outputs/figures") / f"{Path(args.checkpoint).stem}_compare_xai.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=90)
print(f"Saved {out}")

# Area under each curve, from 0 to 1. Lower is better.
width = np.diff(FRACTIONS)
areas = {name: ((np.array(c)[:, 1:] + np.array(c)[:, :-1]) / 2 * width).sum(1) / FRACTIONS[-1]
         for name, c in curves.items()}
best = np.argmin(np.stack([areas[n] for n in ("Grad-CAM", "LIME", "SHAP")]), axis=0)
print(f"\nDeletion test on {len(rows)} slices (lower is better)")
for i, name in enumerate(areas):
    wins = f"  best on {int((best == i).sum())} slices" if i < 3 else ""
    print(f"  {name:8s} area={areas[name].mean():.3f} +/- {areas[name].std():.3f}{wins}")

plt.figure(figsize=(7, 5))
for name, c in curves.items():
    plt.plot(FRACTIONS * 100, np.mean(c, axis=0), marker="o", label=name)
plt.xlabel("Image pixels blurred (%)")
plt.ylabel("Tumor probability left (1 = original)")
plt.title(f"Deletion test, mean of {len(rows)} slices")
plt.legend()
plt.tight_layout()
out = out.with_name(f"{Path(args.checkpoint).stem}_deletion.png")
plt.savefig(out, dpi=150)
print(f"Saved {out}")