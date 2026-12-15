import os
import math
import numpy as np
import torch
from PIL import Image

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


def extract_features(model, meta, index, img_transform, device):
    model.eval()
    rows = {}
    eps = 1e-6 # Avoid division by 0

    for patient, m in sorted(meta.items()):
        if (patient, m["ED"]) not in index or (patient, m["ES"]) not in index:
            continue
        ed = count_pixels(model, index[(patient, m["ED"])], img_transform, device)
        es = count_pixels(model, index[(patient, m["ES"])], img_transform, device)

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

    return rows