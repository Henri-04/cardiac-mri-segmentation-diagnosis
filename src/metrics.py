import torch
import numpy as np
from scipy import ndimage
from . import postprocessing

# Class IDs in the masks (standard ACDC labels)
CLASS_NAMES = {1: "RV", 2: "Myo", 3: "LV"}


def evaluate(model, loader, loss_function, device, num_classes=4, postprocess=None):
    model.eval()

    total_loss = 0.0
    intersection = torch.zeros(num_classes)
    total = torch.zeros(num_classes)

    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.squeeze(1).to(device)

            outputs = model(imgs)

            # Loss: kept to monitor training with the same loss the model trains on
            loss = loss_function(outputs, masks)
            total_loss += loss.item() * imgs.size(0)

            # Hard predictions: one class per pixel
            preds = torch.argmax(outputs, dim=1)
            if postprocess:
                preds = postprocessing.postprocess_batch(preds, postprocess)     # Loss is unchanged: computed on raw outputs

            # Accumulate intersection and total for each class over the whole dataset
            for c in range(num_classes):
                pred_c = (preds == c)
                gt_c = (masks == c)
                intersection[c] += (pred_c & gt_c).sum().item()
                total[c] += pred_c.sum().item() + gt_c.sum().item()

    avg_loss = total_loss / len(loader.dataset)

    # Dice per class over the whole dataset
    eps = 1e-8 # Avoid 0/0 if a class never appears
    dice = (2 * intersection + eps) / (total + eps)

    # IoU per class: |P ∩ G| / |P ∪ G|, with |P ∪ G| = |P| + |G| - |P ∩ G| = total - intersection
    iou = (intersection + eps) / (total - intersection + eps)

    # Keep foreground classes only (RV, Myo, LV) and their mean
    dice_per_class = {name: dice[c].item() for c, name in CLASS_NAMES.items()}
    mean_dice = sum(dice_per_class.values()) / len(dice_per_class)
    iou_per_class = {name: iou[c].item() for c, name in CLASS_NAMES.items()}
    mean_iou = sum(iou_per_class.values()) / len(iou_per_class)

    return avg_loss, dice_per_class, mean_dice, iou_per_class, mean_iou


def _surface_distances(pred, gt):
    # Distances between the contours of two binary masks (in pixels), in both directions
    # Contour = mask minus its erosion (pixels of the mask touching the outside)
    pred_border = pred ^ ndimage.binary_erosion(pred)
    gt_border = gt ^ ndimage.binary_erosion(gt)

    # Distance transform: for every pixel, distance to the nearest contour pixel
    dist_to_gt = ndimage.distance_transform_edt(~gt_border)
    dist_to_pred = ndimage.distance_transform_edt(~pred_border)

    # Predicted contour -> nearest true contour, and true contour -> nearest predicted contour
    return np.concatenate([dist_to_gt[pred_border], dist_to_pred[gt_border]])


def hausdorff(model, loader, device, postprocess=None):
    # Hausdorff distance (HD) and its 95th percentile (HD95) per class, in pixels
    # Computed per image and per class, then averaged over the images where it is defined
    model.eval()
    hd = {name: [] for name in CLASS_NAMES.values()}
    hd95 = {name: [] for name in CLASS_NAMES.values()}
    missed = {name: 0 for name in CLASS_NAMES.values()}     # Class in GT but not predicted, or the reverse

    with torch.no_grad():
        for imgs, masks in loader:
            preds = torch.argmax(model(imgs.to(device)), dim=1).cpu().numpy()   # (N, H, W)
            if postprocess:
                preds = postprocessing.postprocess_array(preds, postprocess)
            masks = masks.squeeze(1).numpy()                                    # (N, H, W)

            for pred, gt in zip(preds, masks):
                for c, name in CLASS_NAMES.items():
                    p, g = (pred == c), (gt == c)
                    if not p.any() and not g.any():
                        continue                             # Class absent from both: nothing to measure
                    if not p.any() or not g.any():
                        missed[name] += 1                    # Distance undefined: counted separately
                        continue
                    d = _surface_distances(p, g)
                    hd[name].append(d.max())
                    hd95[name].append(np.percentile(d, 95))

    hd_per_class = {name: float(np.mean(v)) if v else float("nan") for name, v in hd.items()}
    hd95_per_class = {name: float(np.mean(v)) if v else float("nan") for name, v in hd95.items()}
    mean_hd = float(np.nanmean(list(hd_per_class.values())))
    mean_hd95 = float(np.nanmean(list(hd95_per_class.values())))

    return hd_per_class, mean_hd, hd95_per_class, mean_hd95, missed