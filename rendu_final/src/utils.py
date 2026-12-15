import os
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F
from torchvision import transforms

_TO_TENSOR = transforms.ToTensor()
_STRUCT_8 = np.ones((3, 3), dtype=int)
SEG_CLASS_NAMES = {1: "RV", 2: "Myo", 3: "LV"}


# ==================== Chargement / Sauvegarde d'images & métadonnées ==================== #

def load_image_tensor(path):
    """Charge une coupe IRM PNG en tenseur grayscale (1, H, W) dans [0, 1]."""
    return _TO_TENSOR(Image.open(path).convert("L"))


def load_gt_mask(path):
    """Charge un masque vérité terrain ACDC (0, 85, 170, 255) -> classes entières {0, 1, 2, 3}."""
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return np.round(arr * 3.0).astype(np.uint8)


def save_mask_acdc(mask, path):
    """Sauvegarde un masque {0, 1, 2, 3} au format PNG niveaux de gris ACDC (0, 85, 170, 255)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 85), mode="L").save(path)


def load_metadata(meta_dir):
    """Lit les fichiers Info-PatXXX.cfg -> dict patient -> {ED, ES, label}."""
    meta = {}
    if not meta_dir or not os.path.isdir(meta_dir):
        return meta
    for fn in sorted(os.listdir(meta_dir)):
        if not fn.startswith("Info-Pat"):
            continue
        pat = "patient" + fn.split("Pat")[1].split(".")[0]
        info = {}
        with open(os.path.join(meta_dir, fn)) as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    info[k.strip()] = v.strip()
        grp = "ARV" if info.get("Group") == "RV" else info.get("Group")
        meta[pat] = {"ED": int(info["ED"]), "ES": int(info["ES"]), "label": grp}
    return meta


def index_patients(img_dirs, meta_dir=None):
    """Regroupe les PNG patientXXX_YY_ZZ.png par patient et associe les piles ED et ES.

    Si meta_dir est fourni, utilise ED/ES et le diagnostic de Info-PatXXX.cfg.
    Sinon, suit la convention ACDC : plus petit numéro de frame = ED, plus grand = ES.
    """
    if isinstance(img_dirs, str):
        img_dirs = [img_dirs]
    meta = load_metadata(meta_dir)

    by_patient = {}
    for d in img_dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".png"):
                continue
            parts = fn[:-4].rsplit("_", 2)
            if len(parts) != 3:
                continue
            pat, fr_str, pos_str = parts
            by_patient.setdefault(pat, {}).setdefault(int(fr_str), []).append((int(pos_str), os.path.join(d, fn)))

    patients = []
    for pat in sorted(by_patient):
        frames = sorted(by_patient[pat].keys())
        if len(frames) < 2:
            continue
        if pat in meta:
            ed_fr, es_fr, label = meta[pat]["ED"], meta[pat]["ES"], meta[pat]["label"]
        else:
            ed_fr, es_fr, label = frames[0], frames[-1], None
        if ed_fr not in by_patient[pat] or es_fr not in by_patient[pat]:
            continue
        ed_paths = [p for _, p in sorted(by_patient[pat][ed_fr])]
        es_paths = [p for _, p in sorted(by_patient[pat][es_fr])]
        patients.append({"name": pat, "ED": ed_fr, "ES": es_fr, "label": label,
                         "ed_paths": ed_paths, "es_paths": es_paths})
    return patients


# ==================== Inférence TTA & Post-traitement morphologique ==================== #

@torch.no_grad()
def predict_probs(model, imgs, use_tta=False):
    """Prédit les probabilités softmax (N, C, H, W), avec TTA 4 vues (flips H/V/180°) optionnelle."""
    probs = F.softmax(model(imgs), dim=1)
    if not use_tta:
        return probs
    probs = probs + torch.flip(F.softmax(model(torch.flip(imgs, dims=[3])), dim=1), dims=[3])
    probs = probs + torch.flip(F.softmax(model(torch.flip(imgs, dims=[2])), dim=1), dims=[2])
    probs = probs + torch.flip(F.softmax(model(torch.flip(imgs, dims=[2, 3])), dim=1), dims=[2, 3])
    return probs / 4.0


def keep_largest_cc(mask, classes=(2, 1, 3)):
    """Garde uniquement la plus grande composante connexe (8-connectée) par classe."""
    out = np.zeros_like(mask, dtype=np.uint8)
    for c in classes:
        binary = (mask == c)
        if not binary.any():
            continue
        labels, n = ndimage.label(binary, structure=_STRUCT_8)
        if n == 1:
            out[binary] = c
        else:
            sizes = ndimage.sum(binary, labels, range(1, n + 1))
            out[labels == (1 + int(np.argmax(sizes)))] = c
    return out


def remove_small_blobs(mask, min_area=50):
    """Supprime les composantes connexes (8-connectées) de moins de min_area pixels (Tâche 2)."""
    out = mask.copy()
    for c in (1, 2, 3):
        blobs, n = ndimage.label(out == c, structure=_STRUCT_8)
        for k in range(1, n + 1):
            if (blobs == k).sum() < min_area:
                out[blobs == k] = 0
    return out


# ==================== Métriques d'évaluation ==================== #

def _surface_distances(pred, gt):
    pred_border = pred ^ ndimage.binary_erosion(pred)
    gt_border = gt ^ ndimage.binary_erosion(gt)
    d_to_gt = ndimage.distance_transform_edt(~gt_border)
    d_to_pred = ndimage.distance_transform_edt(~pred_border)
    return np.concatenate([d_to_gt[pred_border], d_to_pred[gt_border]])


def evaluate_segmentation(preds, gts, num_classes=4):
    """Calcule Dice, IoU (globaux) et HD, HD95, ASD, missed (par coupe)."""
    inter = np.zeros(num_classes, dtype=np.float64)
    total = np.zeros(num_classes, dtype=np.float64)
    hd = {n: [] for n in SEG_CLASS_NAMES.values()}
    hd95 = {n: [] for n in SEG_CLASS_NAMES.values()}
    asd = {n: [] for n in SEG_CLASS_NAMES.values()}
    missed = {n: 0 for n in SEG_CLASS_NAMES.values()}

    for pred, gt in zip(preds, gts):
        for c in range(num_classes):
            pc, gc = (pred == c), (gt == c)
            inter[c] += np.logical_and(pc, gc).sum()
            total[c] += pc.sum() + gc.sum()
        for c, name in SEG_CLASS_NAMES.items():
            p, g = (pred == c), (gt == c)
            if not p.any() and not g.any():
                continue
            if not p.any() or not g.any():
                missed[name] += 1
                continue
            d = _surface_distances(p, g)
            hd[name].append(float(d.max()))
            hd95[name].append(float(np.percentile(d, 95)))
            asd[name].append(float(d.mean()))

    eps = 1e-8
    dice = (2.0 * inter + eps) / (total + eps)
    iou = (inter + eps) / (total - inter + eps)

    res = {}
    for c, name in SEG_CLASS_NAMES.items():
        res[f"Dice_{name}"] = float(dice[c])
        res[f"IoU_{name}"] = float(iou[c])
        res[f"HD_{name}"] = float(np.mean(hd[name])) if hd[name] else float("nan")
        res[f"HD95_{name}"] = float(np.mean(hd95[name])) if hd95[name] else float("nan")
        res[f"ASD_{name}"] = float(np.mean(asd[name])) if asd[name] else float("nan")
        res[f"Missed_{name}"] = missed[name]

    names = list(SEG_CLASS_NAMES.values())
    res["Dice_mean"] = float(np.mean([res[f"Dice_{n}"] for n in names]))
    res["IoU_mean"] = float(np.mean([res[f"IoU_{n}"] for n in names]))
    res["HD_mean"] = float(np.nanmean([res[f"HD_{n}"] for n in names]))
    res["HD95_mean"] = float(np.nanmean([res[f"HD95_{n}"] for n in names]))
    res["ASD_mean"] = float(np.nanmean([res[f"ASD_{n}"] for n in names]))
    res["Missed_total"] = int(sum(missed.values()))
    return res


def evaluate_classification(y_true, y_pred, class_names):
    """Calcule Accuracy, Balanced Accuracy, Macro-F1, rapport par classe et matrice de confusion."""
    k = len(class_names)
    idx = {name: i for i, name in enumerate(class_names)}
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1

    per_class = []
    for c, name in enumerate(class_names):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class.append({"Class": name, "Support": int(cm[c, :].sum()),
                          "Precision": prec, "Recall": rec, "F1": f1})

    summary = {
        "Accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "Balanced_Accuracy": float(np.mean([r["Recall"] for r in per_class])),
        "Macro_Precision": float(np.mean([r["Precision"] for r in per_class])),
        "Macro_Recall": float(np.mean([r["Recall"] for r in per_class])),
        "Macro_F1": float(np.mean([r["F1"] for r in per_class])),
    }
    return summary, per_class, cm
