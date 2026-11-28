import numpy as np
from scipy import ndimage

# Classes évaluées (le fond, classe 0, est exclu : il couvre ~95 % des pixels et son Dice est toujours ~1)
CLASS_NAMES = {1: "RV", 2: "Myo", 3: "LV"}


def dice_iou_global(results):
    # Dice et IoU par classe, calculés sur TOUT le jeu d'images :
    # on cumule les intersections et les tailles sur toutes les images, puis on divise.
    # C'est la même définition que pendant l'entraînement (Dice val = 0.914 sur la val complète).
    dice, iou = {}, {}
    for c, name in CLASS_NAMES.items():
        inter, size_pred, size_gt = 0, 0, 0
        for r in results:
            p, g = (r["pred"] == c), (r["gt"] == c)
            inter += np.logical_and(p, g).sum()
            size_pred += p.sum()
            size_gt += g.sum()
        dice[name] = 2 * inter / (size_pred + size_gt) if size_pred + size_gt > 0 else np.nan
        union = size_pred + size_gt - inter
        iou[name] = inter / union if union > 0 else np.nan
    return dice, iou


def dice_iou_image(pred, gt):
    # Dice et IoU par classe pour UNE image (NaN si la classe est absente du GT et de la prédiction)
    dice, iou = {}, {}
    for c, name in CLASS_NAMES.items():
        p, g = (pred == c), (gt == c)
        inter = np.logical_and(p, g).sum()
        total = p.sum() + g.sum()
        dice[name] = 2 * inter / total if total > 0 else np.nan
        iou[name] = inter / (total - inter) if total > 0 else np.nan
    return dice, iou


def _contour_distances(pred, gt):
    # Distances (en pixels) entre les contours de deux masques binaires, dans les deux sens.
    # Contour = masque moins son érosion (pixels du masque qui touchent l'extérieur)
    pred_border = pred ^ ndimage.binary_erosion(pred)
    gt_border = gt ^ ndimage.binary_erosion(gt)

    # Pour chaque pixel : distance au pixel de contour le plus proche
    dist_to_gt = ndimage.distance_transform_edt(~gt_border)
    dist_to_pred = ndimage.distance_transform_edt(~pred_border)

    # Contour prédit -> contour vrai le plus proche, et contour vrai -> contour prédit le plus proche
    return np.concatenate([dist_to_gt[pred_border], dist_to_pred[gt_border]])


def hausdorff_image(pred, gt):
    # Distance de Hausdorff (HD = pire écart) et HD95 (95e percentile, moins sensible aux pixels isolés)
    # par classe pour UNE image, en pixels.
    # NaN si la classe est absente des deux masques, ou présente dans un seul (distance non définie).
    hd, hd95 = {}, {}
    for c, name in CLASS_NAMES.items():
        p, g = (pred == c), (gt == c)
        if p.any() and g.any():
            d = _contour_distances(p, g)
            hd[name] = d.max()
            hd95[name] = np.percentile(d, 95)
        else:
            hd[name], hd95[name] = np.nan, np.nan
    return hd, hd95
