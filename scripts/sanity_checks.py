"""Weight randomization test: do the heatmaps change when the model is destroyed?

    python scripts/sanity_check.py outputs/checkpoints/tumor_unet_seed42_transfer_best.pt
"""
from pathlib import Path

# Reuse the settings and functions of compare_xai.py, so the methods are exactly the same
source = Path(__file__).with_name("compare_xai.py").read_text()
exec(compile(source.split("\nmodel, cfg = load_model")[0], "compare_xai.py", "exec"))

from scipy.stats import spearmanr

STAGES = ["trained", "random head", "random head+decoder", "all random"]
METHODS = ["Grad-CAM", "LIME", "SHAP"]


def randomize(model, stage):
    """Replace trained weights with random ones, starting from the output side."""
    torch.manual_seed(0)
    parts = [model.segmentation_head, model.decoder, model.encoder][:stage]
    for part in parts:
        for module in part.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    return model.eval()


def heatmaps(model, x, region):
    return {"Grad-CAM": seg_grad_cam(model, model.decoder.blocks[-2], x, region),
            "LIME": lime_map(model, x, region, args.samples)[0],
            "SHAP": shap_map(model, x, region)[0]}


def similarity(a, b):
    """Rank correlation of two heatmaps: 1 = same picture, 0 = unrelated."""
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b).statistic)


model, cfg = load_model(args.checkpoint, 1)
zones_model, _ = load_model(args.zones, 3)
models = [model] + [randomize(load_model(args.checkpoint, 1)[0], stage) for stage in (1, 2, 3)]
cases = load_cases(cfg["data_dir"], "valid.csv", "tumor", cfg["image_size"])
if args.cases:
    cases = [c for c in cases if str(c["id"]).lstrip("0") in {i.lstrip("0") for i in args.cases}]

results = {name: [] for name in METHODS}
example = None
for case in cases:
    pred = (predict(model, case["image"])[:, 0] > 0).numpy()
    prostate = predict(zones_model, case["image"]).argmax(1).numpy() > 0
    pred = clean(pred, prostate)
    if not pred.any():
        continue
    s = int(pred.sum((1, 2)).argmax())
    x = torch.from_numpy(case["image"][:, s].astype(np.float32))[None].to(device)
    # Every model explains the same region: the one the trained model predicted
    region = torch.from_numpy(pred[s]).to(device)
    area = prostate[s] | pred[s]

    maps = [heatmaps(m, x, region) for m in models]
    for name in METHODS:
        results[name].append([similarity(maps[0][name][area], maps[i][name][area]) for i in (1, 2, 3)])
    print(f"case {case['id']}: " + "  ".join(f"{n}={results[n][-1][-1]:.2f}" for n in METHODS))
    if example is None:
        example = (case["id"], case["image"][1, s].astype(np.float32), pred[s], maps)

if example is None:
    sys.exit("Nothing to show")

print(f"\nSimilarity to the trained model's heatmap, {len(results['LIME'])} slices (lower is better)")
print(f"  {'':9s}" + "".join(f"{stage:>22s}" for stage in STAGES[1:]))
for name in METHODS:
    values = np.array(results[name])
    cells = [f"{m:.2f} +/- {d:.2f}" for m, d in zip(values.mean(0), values.std(0))]
    print(f"  {name:9s}" + "".join(f"{c:>22s}" for c in cells))

case_id, adc, pred_slice, maps = example
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for row, name in enumerate(METHODS):
    for col, stage in enumerate(STAGES):
        ax = axes[row, col]
        ax.imshow(adc.T, cmap="gray")
        ax.imshow(maps[col][name].T, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        ax.contour(pred_slice.T.astype(float), [0.5], colors="white", linewidths=1.2)
        ax.set_title(f"case {case_id}: {name}, {stage}", fontsize=10)
        ax.axis("off")
fig.tight_layout()
out = Path("outputs/figures") / f"{Path(args.checkpoint).stem}_sanity.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=90)
print(f"Saved {out}")
