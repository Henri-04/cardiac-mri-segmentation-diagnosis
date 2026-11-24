from torch.utils.data import Dataset
import os
from PIL import Image
import random
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import torch

class MedicalDatasets(Dataset):
    def __init__(self, split_dir, img_transform=None, mask_transform=None, augment=False):
        self.split_dir = split_dir
        self.img_dir = os.path.join(split_dir, "Img")
        self.gt_dir = os.path.join(split_dir, "GT")
        self.filenames = sorted([img for img in os.listdir(self.img_dir) if img.lower().endswith(".png")])
        self.img_transform = img_transform
        self.mask_transform = mask_transform
        self.augment = augment

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]

        img_dir = os.path.join(self.img_dir, filename)
        gt_dir = os.path.join(self.gt_dir, filename)
        
        img = Image.open(img_dir).convert("L")   # 1 canal (niveaux de gris) pour UNetClassic
        gt = Image.open(gt_dir).convert("L")     # Convert to grayscale to have one pixel value for each class

        if self.img_transform:
            img = self.img_transform(img)
        
        if self.mask_transform:
            gt = self.mask_transform(gt)

        if self.augment:
            if random.random() > 0.5:
                img = TF.vflip(img)
                gt = TF.vflip(gt)
                # print("Applying vflip.")

            if random.random() > 0.5:
                # print("Applying hflip.")
                img = TF.hflip(img)
                gt = TF.hflip(gt)

            if random.random() > 0.5:
                brightness_factor = random.uniform(0.5,1.5)
                img = TF.adjust_brightness(img,brightness_factor)
                # print(f"Applying brightness factor (Image only): {brightness_factor}.")

            if random.random() > 0.5:
                contrast_factor = random.uniform(0.5,1.5)
                img = TF.adjust_contrast(img,contrast_factor)
                # print(f"Applying contrast factor (Image only): {contrast_factor}.")
                
            if random.random() > 0.5:
                angle = round(random.uniform(-20,20), 1)
                translate = [round(random.randint(-25,25), 1), round(random.randint(-25,25), 1)]
                scale = round(random.uniform(0.8,1.2), 1)
                shear = round(random.uniform(-10,10), 1)

                # Note: uncomment to set custom parameters
                # angle = 0
                # translate = [0,0]
                # scale = 1.0
                # shear = 0

                # print(f"Applying {angle} angle.")
                # print(f"Applying {translate} translation.")
                # print(f"Applying {scale} scale.")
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

        # Convert [0.0, 0.3333, 0.6667, 1.0] to integer class IDs [0, 1, 2, 3] for later loss computation
        gt = torch.round(gt*3).long()
        
        return img, gt

class UnlabeledDataset(Dataset):
    """Images d'entraînement sans annotation (train/Img-Unlabeled), pour le semi-supervisé."""

    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.filenames = sorted([img for img in os.listdir(img_dir) if img.lower().endswith(".png")])
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.filenames[idx])).convert("L")

        if self.transform:
            img = self.transform(img)

        return img
