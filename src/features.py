import os
import math
import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F
from scipy import ndimage


# Class IDs in the segmentation masks
RV, MYO, LV = 1, 2, 3


def load_metadata(meta_dir):
    meta = {}
    for filename in sorted(os.listdir(meta_dir)):
        if not filename.startswith("Info-Pat"):
            continue
        patient = "patient" + filename.split("Pat")[1].split(".")[0]
        info = {}
        with open(os.path.join(meta_dir, filename)) as f:
            for line in f:
                if ":" in line:
                    key, value = line.split(":", 1)
                    info[key.strip()] = value.strip()
        group = "ARV" if info["Group"] == "RV" else info["Group"] # "RV" = abnormal right ventricle group
        meta[patient] = {"ED": int(info["ED"]), "ES": int(info["ES"]), "group": group,
                         "height": float(info["Height"]), "weight": float(info["Weight"])}
        
    return meta


def index_slices(img_dirs):
    index = {}
    for img_dir in img_dirs:
        for filename in os.listdir(img_dir):
            if filename.lower().endswith(".png"):
                patient, frame, pos = filename[:-4].split("_")
                index.setdefault((patient, int(frame)), []).append(os.path.join(img_dir, filename))

    return index


def count_pixels(model, paths, img_transform, device, num_classes=4):
    imgs = torch.stack([img_transform(Image.open(p).convert("L")) for p in paths]).to(device)
    with torch.no_grad():
        preds = model(imgs).argmax(dim=1)

    return torch.bincount(preds.flatten(), minlength=num_classes).cpu().numpy()


def extract_features(model, meta, index, img_transform, device, thickness=False):
    model.eval()
    rows = {}
    eps = 1e-6 # Avoid division by 0

    for patient, m in sorted(meta.items()):
        if (patient, m["ED"]) not in index or (patient, m["ES"]) not in index:
            continue
        ed_pred = predict_masks(model, index[(patient, m["ED"])], img_transform, device)
        es_pred = predict_masks(model, index[(patient, m["ES"])], img_transform, device)
        ed = np.bincount(ed_pred.ravel(), minlength=4)          # Pixels per class, all slices of the phase
        es = np.bincount(es_pred.ravel(), minlength=4)

        # Body surface area (Mosteller formula, m²): normalizes volumes by body size
        bsa = math.sqrt(m["height"] * m["weight"] / 3600)

        rows[patient] = {
            # Ejection fractions: share of blood pumped out (scale-invariant)
            "LV_EF": (ed[LV] - es[LV]) / (ed[LV] + eps),
            "RV_EF": (ed[RV] - es[RV]) / (ed[RV] + eps),
            # Ratios between structures (scale-invariant)
            "RV_LV_ratio_ED": ed[RV] / (ed[LV] + eps),
            "Myo_LV_ratio_ED": ed[MYO] / (ed[LV] + eps),
            "Myo_ES_ED_ratio": es[MYO] / (ed[MYO] + eps),
            # Volumes normalized by body size (approximate: in pixels)
            "LV_ED_bsa": ed[LV] / bsa,
            "LV_ES_bsa": es[LV] / bsa,
            "RV_ED_bsa": ed[RV] / bsa,
            "RV_ES_bsa": es[RV] / bsa,
            "Myo_ED_bsa": ed[MYO] / bsa,
        }

        if thickness:
            # Local wall thickness of the myocardium (pixels), from the predicted masks
            t_ed = myo_thickness_values(ed_pred)
            t_es = myo_thickness_values(es_pred)
            rows[patient].update({
                "Myo_thick_max_ED": float(np.percentile(t_ed, 95)),                    # Thickest segments (HCM)
                "Myo_thick_mean_ED": float(t_ed.mean()),                               # Average wall thickness
                "Myo_thick_ratio_ED": float(np.percentile(t_ed, 95) / (t_ed.mean() + eps)),  # Localized thickening
                "Myo_thickening": float(t_es.mean() / (t_ed.mean() + eps)),            # Systolic thickening (MINF)
            })

    return rows

def encoder_maps(model, imgs):
    # Deepest encoder level of UNetPaper (bottleneck): (N, 16c, H/16, W/16), i.e. (N, 512, 16, 16) for c = 32
    x = model.inc(imgs)
    for down in (model.down1, model.down2, model.down3, model.down4):
        x = down(x)
    return x


def phase_embedding(model, paths, img_transform, device, pooling="heart"):
    # One vector per phase: encoder features pooled over all slices of the phase
    imgs = torch.stack([img_transform(Image.open(p).convert("L")) for p in paths]).to(device)
    with torch.no_grad():
        maps = encoder_maps(model, imgs)                                   # (slices, C, h, w)
        if pooling == "global":
            # Average over the whole images (heart + background)
            return maps.mean(dim=(0, 2, 3)).cpu().numpy()
        # "heart": average only where the model segments the heart (RV + Myo + LV)
        heart = (model(imgs).argmax(dim=1, keepdim=True) > 0).float()      # (slices, 1, H, W)
        w = F.interpolate(heart, size=maps.shape[-2:], mode="area")        # Fraction of heart pixels per cell
        return ((maps * w).sum(dim=(0, 2, 3)) / (w.sum() + 1e-6)).cpu().numpy()


def extract_encoder_features(model, meta, index, img_transform, device, pooling="heart"):
    # One vector per patient: [ED, ES, ED - ES] encoder features (the difference captures the contraction)
    model.eval()
    rows = {}
    for patient, m in sorted(meta.items()):
        if (patient, m["ED"]) not in index or (patient, m["ES"]) not in index:
            continue
        ed = phase_embedding(model, index[(patient, m["ED"])], img_transform, device, pooling)
        es = phase_embedding(model, index[(patient, m["ES"])], img_transform, device, pooling)
        rows[patient] = np.concatenate([ed, es, ed - es])
    return rows


def predict_masks(model, paths, img_transform, device):
    # Predicted class IDs for all slices of a phase: (slices, H, W) numpy array
    imgs = torch.stack([img_transform(Image.open(p).convert("L")) for p in paths]).to(device)
    with torch.no_grad():
        return model(imgs).argmax(dim=1).cpu().numpy()


def myo_thickness_values(preds, min_pixels=20):
    # Local myocardium thickness (pixels) on the medial line ("ridge") of the predicted Myo, all slices together
    values = []
    for pred in preds:
        myo = (pred == MYO)
        if myo.sum() < min_pixels:
            continue                                            # Slice without (or with a tiny) myocardium
        dist = ndimage.distance_transform_edt(myo)              # Distance of each Myo pixel to the nearest non-Myo pixel
        ridge = myo & (dist == ndimage.maximum_filter(dist, size=3))   # Local maxima = middle of the wall
        values.append(2 * dist[ridge])                          # Thickness = 2 x distance to the border
    return np.concatenate(values) if values else np.array([0.0])