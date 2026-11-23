import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

IGNORE_VALUE = 255   # Value written in the PNG for low-confidence pixels


def generate_pseudo_labels(model, dataset, save_dir, device, threshold=0.9, batch_size=16, num_classes=4):
    # Predict a mask for every unlabeled image and save it as a PNG (same filename)
    # Pixels whose max softmax probability is below the threshold are set to IGNORE_VALUE

    os.makedirs(save_dir, exist_ok=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    model.eval()
    kept_pixels, total_pixels = 0, 0
    class_counts = torch.zeros(num_classes, dtype=torch.long)

    with torch.no_grad():
        for imgs, names in loader:
            probs = torch.softmax(model(imgs.to(device)), dim=1)
            confidence, labels = probs.max(dim=1)

            confident = confidence >= threshold
            labels[~confident] = IGNORE_VALUE
            labels = labels.cpu()

            # Statistics: how many pixels are kept, and their class distribution
            kept_pixels += confident.sum().item()
            total_pixels += confident.numel()
            class_counts += torch.bincount(labels[labels != IGNORE_VALUE].flatten(), minlength=num_classes)

            for label, name in zip(labels, names):
                Image.fromarray(label.numpy().astype(np.uint8)).save(os.path.join(save_dir, name))

    stats = {
        "num_images": len(dataset),
        "kept_pixels_%": round(100 * kept_pixels / total_pixels, 2),
        "class_distribution_%": {name: round(100 * count.item() / max(class_counts.sum().item(), 1), 2)
                                 for name, count in zip(["BG", "RV", "Myo", "LV"], class_counts)},
    }
    print(f"Pseudo-labels saved in {save_dir}")
    print(stats)

    return stats