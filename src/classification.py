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


def load_phases(meta_dir):
    phases = {}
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
        phases[patient] = (int(info["ED"]), int(info["ES"]))
    return phases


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


class PairedClassificationDataset(Dataset):
    def __init__(self, img_dirs, labels, phases, img_transform=None, augment=False, patient_ids=None):
        paths = {}
        for img_dir in img_dirs:
            for filename in os.listdir(img_dir):
                if filename.lower().endswith(".png"):
                    patient, frame, pos = filename[:-4].split("_")
                    paths[(patient, int(frame), int(pos))] = os.path.join(img_dir, filename)

        self.samples = [] # List of (ED path, ES path, class ID, patient ID)
        for (patient, frame, pos), ed_path in sorted(paths.items()):
            if patient not in labels or patient not in phases:
                continue
            if patient_ids is not None and patient not in patient_ids:
                continue
            ed, es = phases[patient]
            if frame != ed:
                continue # Build each pair once, starting from the ED slice
            es_path = paths.get((patient, es, pos))
            if es_path is not None:
                self.samples.append((ed_path, es_path, labels[patient], patient))

        self.img_transform = img_transform
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ed_path, es_path, label, patient = self.samples[idx]
        ed = Image.open(ed_path).convert("L")
        es = Image.open(es_path).convert("L")
        if self.img_transform:
            ed, es = self.img_transform(ed), self.img_transform(es)
        img = torch.cat([ed, es], dim=0)

        if self.augment:
            # Geometric transforms on the stacked tensor: ED and ES stay aligned
            if random.random() > 0.5:
                img = TF.hflip(img)
            if random.random() > 0.5:
                img = TF.vflip(img)
            if random.random() > 0.5:
                img = TF.affine(img, angle=random.uniform(-20, 20),
                                translate=[random.randint(-20, 20), random.randint(-20, 20)],
                                scale=random.uniform(0.9, 1.1), shear=0,
                                interpolation=InterpolationMode.BILINEAR)
            # Intensity transforms: same factor on both channels, applied channel by channel
            # (torchvision's brightness/contrast only accept 1 or 3 channels)
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                img = torch.cat([TF.adjust_brightness(img[c:c+1], factor) for c in range(2)], dim=0)
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                img = torch.cat([TF.adjust_contrast(img[c:c+1], factor) for c in range(2)], dim=0)

        return img, label, patient


class UNetClassifier(nn.Module):
    # Transfer learning: encoder of a trained UNetPaper + classification head
    def __init__(self, unet_paper, num_classes=5, dropout=0.5, freeze_encoder=False, in_channels=1):
        super().__init__()
        # Reuse the encoder layers of the segmentation network with their trained weights
        self.inc = unet_paper.inc
        self.down1 = unet_paper.down1
        self.down2 = unet_paper.down2
        self.down3 = unet_paper.down3
        self.down4 = unet_paper.down4

        # Adapt the first convolution to in_channels (e.g. 2 = ED + ES)
        # Pretrained weights are copied to each channel and divided by in_channels,
        # so at the start the network sees the average of ED and ES (= what it knows from segmentation)
        if in_channels != 1:
            old = self.inc.block[0]
            new = nn.Conv2d(in_channels, old.out_channels, kernel_size=3, padding=1, bias=False)
            with torch.no_grad():
                new.weight.copy_(old.weight.repeat(1, in_channels, 1, 1) / in_channels)
            self.inc.block[0] = new

        if freeze_encoder:
            for module in [self.inc, self.down1, self.down2, self.down3, self.down4]:
                for p in module.parameters():
                    p.requires_grad = False
            # The new first conv must stay trainable: with identical weights on both channels,
            # it only sees the AVERAGE of ED and ES. It has to learn to use their DIFFERENCE
            if in_channels != 1:
                for p in self.inc.block[0].parameters():
                    p.requires_grad = True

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