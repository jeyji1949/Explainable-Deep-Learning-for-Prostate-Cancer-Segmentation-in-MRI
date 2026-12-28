"""List the files of one case and plot the middle slice of each.
Usage: python scripts/explore_data.py data/raw/prostate158_train/train/<case_folder>
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

case = Path(sys.argv[1])
files = sorted(case.glob("*.nii*"))
if not files:
    sys.exit(f"No NIfTI files in {case}")

fig, axes = plt.subplots(1, len(files), figsize=(4 * len(files), 4), squeeze=False)
for ax, f in zip(axes[0], files):
    img = nib.load(f)
    vol = np.asarray(img.dataobj)
    print(f.name, "shape", vol.shape, "spacing", img.header.get_zooms(), "values", vol.min(), "to", vol.max())
    ax.imshow(np.rot90(vol[:, :, vol.shape[2] // 2]), cmap="gray")
    ax.set_title(f.name, fontsize=8)
    ax.axis("off")

out = Path("outputs/figures")
out.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(out / f"case_{case.name}.png", dpi=150)
print("Saved", out / f"case_{case.name}.png")
