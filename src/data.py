"""Prostate158 loading: whole volumes cached in RAM, served as 2D slices."""
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

# Which CSV column holds the ground truth for each task
LABEL_COLUMN = {"tumor": "adc_tumor_reader1", "zones": "t2_anatomy_reader1"}


def center_crop(vol, size):
    """Center crop (or zero-pad) the first two dimensions to size x size."""
    out = np.zeros((size, size, vol.shape[2]), dtype=vol.dtype)
    src, dst = [], []
    for n in vol.shape[:2]:
        length = min(n, size)
        src.append(slice((n - length) // 2, (n - length) // 2 + length))
        dst.append(slice((size - length) // 2, (size - length) // 2 + length))
    out[dst[0], dst[1]] = vol[src[0], src[1]]
    return out


def normalize(vol):
    """Scale one MRI volume to [0, 1] using its 0.5 and 99.5 percentiles."""
    low, high = np.percentile(vol, (0.5, 99.5))
    return np.clip((vol - low) / max(high - low, 1e-6), 0, 1)


def load_cases(data_dir, csv_name, task, size):
    """Return a list of cases: image (3, S, H, W) float16 and mask (S, H, W) uint8."""
    data_dir = Path(data_dir)
    with open(data_dir / csv_name, newline="") as f:
        rows = list(csv.DictReader(f))

    cases = []
    for row in tqdm(rows, desc=f"Loading {csv_name}"):
        channels = []
        for key in ("t2", "adc", "dwi"):
            vol = nib.load(data_dir / row[key]).get_fdata(dtype=np.float32)
            channels.append(normalize(center_crop(vol, size)))
        image = np.stack(channels).transpose(0, 3, 1, 2)

        label = np.asarray(nib.load(data_dir / row[LABEL_COLUMN[task]]).dataobj)
        if label.shape != vol.shape:
            raise ValueError(f"Case {row['ID']}: mask {label.shape} and image {vol.shape} differ")
        label = center_crop(label, size).transpose(2, 0, 1)
        if task == "tumor":
            label = label > 0
        cases.append({"id": row["ID"], "image": image.astype(np.float16), "mask": label.astype(np.uint8)})
    return cases


class SliceDataset(Dataset):
    def __init__(self, cases):
        self.cases = cases
        self.index = [(c, s) for c, case in enumerate(cases) for s in range(case["mask"].shape[0])]
        self.has_tumor = np.array([cases[c]["mask"][s].any() for c, s in self.index])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        c, s = self.index[i]
        case = self.cases[c]
        image = torch.from_numpy(case["image"][:, s].astype(np.float32))
        mask = torch.from_numpy(case["mask"][s].astype(np.int64))
        return image, mask
