import random
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)                       # Python built-in random
    np.random.seed(seed)                    # NumPy random
    torch.manual_seed(seed)                 # PyTorch CPU
    torch.cuda.manual_seed_all(seed)        # PyTorch all GPUs
    torch.backends.cudnn.deterministic = False  # Allow faster non-deterministic ops
    torch.backends.cudnn.benchmark = True       # Auto-tune best cuDNN algorithms


def load_segmentation_model(model_name, weights_path, device, num_classes=4, in_channels=1, base_channels=32):
    """Instancie UNet ou UNetPaper, charge un checkpoint .pth et passe le modèle en eval()."""
    from . import unet

    if model_name == "UNetPaper":
        model = unet.UNetPaper(num_classes=num_classes, in_channels=in_channels, base_channels=base_channels)
    elif model_name == "UNet":
        model = unet.UNet(num_classes=num_classes, in_channels=in_channels)
    else:
        raise ValueError(f"Architecture inconnue : {model_name}")

    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict_probs(model, imgs, use_tta=False):
    """Prédit les probabilités softmax (N, C, H, W), avec TTA diédrale 4 vues optionnelle."""
    if not use_tta:
        return F.softmax(model(imgs), dim=1)

    probs = F.softmax(model(imgs), dim=1)
    # Flip horizontal
    probs = probs + torch.flip(F.softmax(model(torch.flip(imgs, dims=[3])), dim=1), dims=[3])
    # Flip vertical
    probs = probs + torch.flip(F.softmax(model(torch.flip(imgs, dims=[2])), dim=1), dims=[2])
    # Rotation 180° (flips H + V)
    probs = probs + torch.flip(F.softmax(model(torch.flip(imgs, dims=[2, 3])), dim=1), dims=[2, 3])
    return probs / 4.0


# Ordre de reconstruction : Myo (anneau) puis RV et LV (cavités)
_STRUCTURE_8 = np.ones((3, 3), dtype=int)


def keep_largest_cc(mask, classes=(2, 1, 3)):
    """Garde uniquement la plus grande composante connexe (8-connectivité) par classe."""
    out = np.zeros_like(mask, dtype=np.uint8)
    for c in classes:
        binary = (mask == c)
        if not binary.any():
            continue
        labels, num_labels = ndimage.label(binary, structure=_STRUCTURE_8)
        if num_labels == 1:
            out[binary] = c
        else:
            sizes = ndimage.sum(binary, labels, range(1, num_labels + 1))
            largest = 1 + int(np.argmax(sizes))
            out[labels == largest] = c
    return out


def remove_small_cc(mask, min_area=50, classes=(2, 1, 3)):
    """Supprime les composantes connexes dont l'aire est inférieure à min_area pixels."""
    out = np.zeros_like(mask, dtype=np.uint8)
    for c in classes:
        binary = (mask == c)
        if not binary.any():
            continue
        labels, num_labels = ndimage.label(binary, structure=_STRUCTURE_8)
        sizes = ndimage.sum(binary, labels, range(1, num_labels + 1))
        for lbl, area in enumerate(sizes, start=1):
            if area >= min_area:
                out[labels == lbl] = c
    return out
