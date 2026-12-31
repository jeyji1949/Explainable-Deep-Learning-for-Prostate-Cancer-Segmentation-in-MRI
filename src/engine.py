"""Augmentation, loss and per-patient evaluation."""
import numpy as np
import torch
import torch.nn.functional as F


def augment(images, masks):
    """Random flip, small rotation/scale/shift and intensity change, on the GPU."""
    n, device = images.shape[0], images.device

    def uniform(limit):
        return (torch.rand(n, device=device) * 2 - 1) * limit

    angle = uniform(np.deg2rad(15))
    scale = 1 + uniform(0.1)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)  # left-right
    theta = torch.zeros(n, 2, 3, device=device)
    # Volumes are stored (x, y), so left-right is the slice's row axis
    theta[:, 0, 0] = torch.cos(angle) * scale
    theta[:, 0, 1] = -torch.sin(angle) * scale
    theta[:, 1, 0] = torch.sin(angle) * scale * flip
    theta[:, 1, 1] = torch.cos(angle) * scale * flip
    theta[:, 0, 2] = uniform(0.08)
    theta[:, 1, 2] = uniform(0.08)

    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", align_corners=False)
    masks = F.grid_sample(masks[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()

    gain = 1 + uniform(0.15).view(n, 1, 1, 1)
    images = (images * gain).clamp(0, 1)
    return images, masks


def segmentation_loss(logits, masks):
    """Cross-entropy + Dice. Dice is computed over the whole batch so empty slices are safe."""
    logits = logits.float()
    if logits.shape[1] == 1:  # tumor: binary
        target = masks[:, None].float()
        ce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
    else:  # zones: background + 2 zones
        ce = F.cross_entropy(logits, masks)
        probs = torch.softmax(logits, 1)[:, 1:]
        target = F.one_hot(masks, logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (probs * target).sum((0, 2, 3))
    total = probs.sum((0, 2, 3)) + target.sum((0, 2, 3))
    dice = (2 * inter + 1) / (total + 1)
    return ce + 1 - dice.mean()


def dice_score(pred, target):
    total = pred.sum() + target.sum()
    return 2 * (pred & target).sum() / total if total else np.nan


@torch.no_grad()
def evaluate(model, cases, device, task, batch_size, amp):
    """3D Dice per patient. For tumor, patients without tumor are counted separately."""
    model.eval()
    scores, healthy, false_alarms = [], 0, 0
    for case in cases:
        preds = []
        for start in range(0, case["mask"].shape[0], batch_size):
            batch = case["image"][:, start : start + batch_size].astype(np.float32)
            batch = torch.from_numpy(batch).permute(1, 0, 2, 3).to(device)
            with torch.autocast(device.type, enabled=amp):
                logits = model(batch)
            pred = logits[:, 0] > 0 if logits.shape[1] == 1 else logits.argmax(1)
            preds.append(pred.cpu().numpy().astype(np.uint8))
        pred, mask = np.concatenate(preds), case["mask"]

        if task == "tumor":
            if mask.any():
                scores.append([dice_score(pred == 1, mask == 1)])
            else:
                healthy += 1
                false_alarms += int(pred.any())
        else:
            scores.append([dice_score(pred == k, mask == k) for k in (1, 2)])

    per_class = np.nanmean(np.array(scores), axis=0)
    result = {"dice": float(per_class.mean())}
    if task == "tumor":
        result.update(tumor_patients=len(scores), healthy_patients=healthy, healthy_with_false_alarm=false_alarms)
    else:
        result.update(dice_central=float(per_class[0]), dice_peripheral=float(per_class[1]))
    return result
