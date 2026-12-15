from torch.utils.data import Dataset
from collections import defaultdict
import os
from PIL import Image
import random
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import torch


def _parse_slice_key(filename):
    # Parse "patientXXX_YY_ZZ.png" -> scan ("patientXXX", "YY") and numeric slice index int(ZZ)
    stem = os.path.splitext(filename)[0]
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Unexpected ACDC filename format (expected patientXXX_YY_ZZ.png): {filename}")
    patient, frame, slice_str = parts
    return (patient, frame), int(slice_str)


def _build_slice_stacks(filenames, num_slices=1):
    # Build per-slice neighbor lists: [z] for 2D (num_slices=1), or [z-1, z, z+1] for 2.5D (num_slices=3)
    if num_slices < 1 or num_slices % 2 == 0:
        raise ValueError(f"num_slices must be a positive odd integer, got {num_slices}")
    if num_slices == 1:
        return [[f] for f in filenames]

    scans = defaultdict(list)
    for f in filenames:
        scan_key, z_idx = _parse_slice_key(f)
        scans[scan_key].append((z_idx, f))

    half = num_slices // 2
    stack_by_name = {}
    for scan_key, items in scans.items():
        # Sort numerically on int(ZZ), never alphabetically
        items.sort(key=lambda x: x[0])
        ordered = [f for _, f in items]
        n = len(ordered)
        for i, fname in enumerate(ordered):
            # Replicate padding at volume boundaries
            stack_by_name[fname] = [
                ordered[min(max(i + offset, 0), n - 1)]
                for offset in range(-half, half + 1)
            ]

    stacks = [stack_by_name[f] for f in filenames]
    assert len(stacks) == len(filenames), "Slice grouping lost files"
    return stacks


class MedicalDatasets(Dataset):
    def __init__(self, split_dir, img_transform=None, mask_transform=None, augment=False,
                 img_folder="Img", gt_folder="GT", pseudo=False, ignore_index=-100,
                 num_slices=1):
        self.split_dir = split_dir
        self.img_dir = os.path.join(split_dir, img_folder)
        self.gt_dir = os.path.join(split_dir, gt_folder)
        self.filenames = sorted([img for img in os.listdir(self.img_dir) if img.lower().endswith(".png")])
        self.num_slices = num_slices
        self.slice_stacks = _build_slice_stacks(self.filenames, num_slices=num_slices)
        self.img_transform = img_transform
        self.mask_transform = mask_transform
        self.augment = augment
        self.pseudo = pseudo
        self.ignore_index = ignore_index

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        gt_path = os.path.join(self.gt_dir, filename)

        if self.num_slices == 1:
            img = Image.open(os.path.join(self.img_dir, filename)).convert("L")
            if self.img_transform:
                img = self.img_transform(img)
        else:
            slices = []
            for slice_name in self.slice_stacks[idx]:
                s = Image.open(os.path.join(self.img_dir, slice_name)).convert("L")
                if self.img_transform:
                    s = self.img_transform(s)
                slices.append(s)
            img = torch.cat(slices, dim=0)  # (num_slices, H, W)

        gt = Image.open(gt_path).convert("L")     # Convert to grayscale to have one pixel value for each class
        if self.mask_transform:
            gt = self.mask_transform(gt)

        if self.augment:
            if random.random() > 0.5:
                img = TF.vflip(img)
                gt = TF.vflip(gt)
                # print("Applying vflip.")

            if random.random() > 0.5:
                img = TF.hflip(img)
                gt = TF.hflip(gt)
                # print("Applying hflip.")

            if random.random() > 0.5:
                brightness_factor = random.uniform(0.5, 1.5)
                if img.shape[0] == 1:
                    img = TF.adjust_brightness(img, brightness_factor)
                else:
                    # Apply the same brightness factor independently to each slice
                    img = torch.cat(
                        [TF.adjust_brightness(img[c:c + 1], brightness_factor) for c in range(img.shape[0])],
                        dim=0,
                    )

            if random.random() > 0.5:
                contrast_factor = random.uniform(0.5, 1.5)
                if img.shape[0] == 1:
                    img = TF.adjust_contrast(img, contrast_factor)
                else:
                    # Apply the same contrast factor per slice (avoids RGB luma weighting across slices)
                    img = torch.cat(
                        [TF.adjust_contrast(img[c:c + 1], contrast_factor) for c in range(img.shape[0])],
                        dim=0,
                    )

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
            
            gt = TF.affine(
                gt,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=shear,
                interpolation=InterpolationMode.NEAREST # Each pixel copies the closest of the 4 pixels around.
            )

        if self.pseudo:
            # Pseudo-labels: ToTensor divided by 255 -> multiply back to get raw values [0, 1, 2, 3] and 255
            gt = torch.round(gt * 255).long()
            gt[gt == 255] = self.ignore_index # Low-confidence pixels are ignored by the loss
        else:
            # Real GT: [0.0, 0.3333, 0.6667, 1.0] -> class IDs [0, 1, 2, 3]
            gt = torch.round(gt * 3).long()
        
        return img, gt


class UnlabeledDataset(Dataset):
    # Images only (no mask): used to generate pseudo-labels and semi-supervised training
    def __init__(self, img_dir, img_transform=None, num_slices=1):
        self.img_dir = img_dir
        self.filenames = sorted([img for img in os.listdir(img_dir) if img.lower().endswith(".png")])
        self.num_slices = num_slices
        self.slice_stacks = _build_slice_stacks(self.filenames, num_slices=num_slices)
        self.img_transform = img_transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        if self.num_slices == 1:
            img = Image.open(os.path.join(self.img_dir, filename)).convert("L")
            if self.img_transform:
                img = self.img_transform(img)
        else:
            slices = []
            for slice_name in self.slice_stacks[idx]:
                s = Image.open(os.path.join(self.img_dir, slice_name)).convert("L")
                if self.img_transform:
                    s = self.img_transform(s)
                slices.append(s)
            img = torch.cat(slices, dim=0)  # (num_slices, H, W)

        return img, filename # Filename kept to save the pseudo-label under the same name