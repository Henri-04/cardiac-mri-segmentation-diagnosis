import os
import csv
import random
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

CLASSES = ["NOR", "MINF", "DCM", "HCM", "ARV"]


def get_patient_id(filename):
    # "patient012_01_1.png" -> "patient012"
    return filename.split("_")[0]


def load_labels(meta_dir):
    labels = {}

    for filename in sorted(os.listdir(meta_dir)):
        if not filename.startswith("Info-Pat"):
            continue

        number = filename.split("Pat")[1].split(".")[0]
        patient = f"patient{number}"

        info = {}

        with open(os.path.join(meta_dir, filename)) as f:
            for line in f:
                if ":" in line:
                    key, value = line.split(":", 1)
                    info[key.strip()] = value.strip()

        group = info["Group"]
        if group == "RV":
            group = "ARV"

        labels[patient] = CLASSES.index(group)

    return labels


class ClassificationDataset(Dataset):
    def __init__(self, img_dirs, labels, img_transform=None, augment=False, patient_ids=None):
        self.samples = []
        for img_dir in img_dirs:
            for filename in sorted(os.listdir(img_dir)):
                if not filename.lower().endswith(".png"):
                    continue
                patient = get_patient_id(filename)
                if patient in labels and (patient_ids is None or patient in patient_ids):
                    self.samples.append((os.path.join(img_dir, filename), labels[patient], patient))
        self.img_transform = img_transform
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, patient = self.samples[idx]
        img = Image.open(path).convert("L")
        if self.img_transform:
            img = self.img_transform(img)

        if self.augment:
            if random.random() > 0.5:
                img = TF.hflip(img)
                # print("Applying hflip.")
            if random.random() > 0.5:
                img = TF.vflip(img)
                # print("Applying vflip.")
            if random.random() > 0.5:
                img = TF.adjust_brightness(img, random.uniform(0.7, 1.3))
                # print(f"Applying brightness factor (Image only): {brightness_factor}.")
            if random.random() > 0.5:
                img = TF.adjust_contrast(img, random.uniform(0.7, 1.3))
                # print(f"Applying contrast factor (Image only): {contrast_factor}.")
            
            # Default settings
            angle = 0
            translate = [0,0]
            scale = 1.0
            shear = 0

            if random.random() > 0.5:
                angle = random.uniform(-20, 20)
                # print(f"Applying {angle} angle.")
            if random.random() > 0.5:
                translate = [random.randint(-25, 25), random.randint(-25, 25)]
                # print(f"Applying {translate} translation.")
            if random.random() > 0.5:
                scale = random.uniform(0.8, 1.2)
                # print(f"Applying {scale} scale.")
            if random.random() > 0.5:
                shear = random.uniform(-10, 10)
                # print(f"Applying {shear} shear.")

            img = TF.affine(
                img,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=shear,
                interpolation=InterpolationMode.BILINEAR # Each pixel computes a weighted sum of the 4 pixels around.
            )

        return img, label, patient


class UNetClassifier(nn.Module):
    # Transfer learning: encoder of a trained UNetPaper + classification head
    def __init__(self, unet_paper, num_classes=5, dropout=0.5, freeze_encoder=False):
        super().__init__()
        # Reuse the encoder layers of the segmentation network with their trained weights
        self.inc = unet_paper.inc
        self.down1 = unet_paper.down1
        self.down2 = unet_paper.down2
        self.down3 = unet_paper.down3
        self.down4 = unet_paper.down4

        if freeze_encoder:
            for module in [self.inc, self.down1, self.down2, self.down3, self.down4]:
                for p in module.parameters():
                    p.requires_grad = False

        bottleneck_channels = unet_paper.final.in_channels * 16
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_channels, num_classes)
        )

    def forward(self, x):
        x = self.inc(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.down4(x)
        return self.head(x)


def evaluate_classification(model, loader, loss_function, device, num_classes=5):
    # Slice-level and patient-level accuracy + patient-level confusion matrix
    model.eval()
    total_loss, correct_slices, n_slices = 0.0, 0, 0
    patient_probs, patient_labels = {}, {}

    with torch.no_grad():
        for imgs, labels, patients in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            total_loss += loss_function(logits, labels).item() * imgs.size(0)

            probs = torch.softmax(logits, dim=1)
            correct_slices += (probs.argmax(dim=1) == labels).sum().item()
            n_slices += imgs.size(0)

            # Accumulate slice probabilities per patient
            for p, prob, lab in zip(patients, probs.cpu(), labels.cpu()):
                patient_probs[p] = patient_probs.get(p, torch.zeros(num_classes)) + prob
                patient_labels[p] = lab.item()

    # Patient prediction = argmax of the summed (= averaged) slice probabilities
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for p in patient_probs:
        confusion[patient_labels[p], patient_probs[p].argmax().item()] += 1

    return {
        "loss": total_loss / n_slices,
        "slice_acc": correct_slices / n_slices,
        "patient_acc": confusion.diag().sum().item() / confusion.sum().item(),
        "confusion": confusion,
    }

def split_patients(labels, patient_ids, val_ratio=0.2, seed=42):
    # Stratified split BY PATIENT: each class keeps the same proportion in train and val
    # All slices of a patient end up on the same side (no leakage between train and val)
    rng = random.Random(seed)
    train_ids, val_ids = set(), set()
    for c in range(len(CLASSES)):
        ids = sorted(p for p in patient_ids if labels[p] == c)
        rng.shuffle(ids)
        n_val = max(1, round(len(ids) * val_ratio))     # At least 1 val patient per class
        val_ids.update(ids[:n_val])
        train_ids.update(ids[n_val:])
    return train_ids, val_ids