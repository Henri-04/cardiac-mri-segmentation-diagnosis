import numpy as np
import torch
from scipy import ndimage

# Class IDs in the masks
RV, MYO, LV = 1, 2, 3

# 8-connectivity: diagonal pixels count as connected (avoids splitting the thin Myo ring)
STRUCTURE = np.ones((3, 3), dtype=bool)

# Post-processing modes: name -> rules applied
MODES = {
    "all": dict(largest=True, fill=True),
    "largest": dict(largest=True),
    "fill": dict(fill=True),
    "heart": dict(heart=True),
    "heart_fill": dict(heart=True, fill=True),
    "heart_size": dict(heart_ratio=0.2),
}


def keep_largest_component(pred, c):
    # Keep only the largest connected component of class c, the other components become BG (0)
    mask = (pred == c)
    labeled, n = ndimage.label(mask, structure=STRUCTURE)
    if n <= 1:
        return pred                                          # 0 or 1 component: nothing to remove
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))      # Number of pixels of each component
    largest = np.argmax(sizes) + 1                           # Component labels start at 1
    pred[mask & (labeled != largest)] = 0
    return pred


def keep_largest_heart(pred):
    # Keep only the largest connected component of the foreground (RV + Myo + LV together),
    # everything outside it becomes BG (0). A broken Myo arc still touching the LV or RV is kept
    fg = (pred > 0)
    labeled, n = ndimage.label(fg, structure=STRUCTURE)
    if n <= 1:
        return pred                                          # 0 or 1 component: nothing to remove
    sizes = ndimage.sum(fg, labeled, range(1, n + 1))        # Number of pixels of each component
    largest = np.argmax(sizes) + 1                           # Component labels start at 1
    pred[fg & (labeled != largest)] = 0
    return pred


def keep_large_heart_components(pred, ratio=0.2):
    # Remove foreground components (RV + Myo + LV together) smaller than ratio * the largest one,
    # removed pixels become BG (0). A large detached structure (e.g. RV not touching the Myo) is kept
    fg = (pred > 0)
    labeled, n = ndimage.label(fg, structure=STRUCTURE)
    if n <= 1:
        return pred                                          # 0 or 1 component: nothing to remove
    sizes = ndimage.sum(fg, labeled, range(1, n + 1))        # Number of pixels of each component
    keep_ids = np.where(sizes >= ratio * sizes.max())[0] + 1 # Labels of the components to keep (start at 1)
    pred[fg & ~np.isin(labeled, keep_ids)] = 0
    return pred


def fill_holes(pred, c):
    # Pixels fully enclosed by class c are assigned to class c
    filled = ndimage.binary_fill_holes(pred == c)
    pred[filled] = c
    return pred


def postprocess(pred, largest=False, heart=False, heart_ratio=None, fill=False):
    # pred: (H, W) numpy array of class IDs. Returns a post-processed copy
    # Order: remove components first, then fill holes
    pred = pred.copy()
    if heart:
        pred = keep_largest_heart(pred)
    if heart_ratio is not None:
        pred = keep_large_heart_components(pred, heart_ratio)
    if largest:
        for c in (RV, MYO, LV):
            pred = keep_largest_component(pred, c)
    if fill:
        # Never for the Myo: its "hole" is the LV
        for c in (RV, LV):                                   # LV last: it wins if the two overlap
            pred = fill_holes(pred, c)
    return pred


def postprocess_array(preds, mode="all"):
    # preds: (N, H, W) numpy array of class IDs. Applies the chosen mode to every image
    return np.stack([postprocess(p, **MODES[mode]) for p in preds])


def postprocess_batch(preds, mode="all"):
    # preds: (N, H, W) tensor of class IDs. Returns a tensor on the same device
    out = postprocess_array(preds.cpu().numpy(), mode)
    return torch.from_numpy(out).to(preds.device)