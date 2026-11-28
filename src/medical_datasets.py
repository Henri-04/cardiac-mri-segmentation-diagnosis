from torch.utils.data import Dataset
import os
from PIL import Image
import random
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import torch
import torch.nn.functional as F


class MedicalDatasets(Dataset):
    def __init__(self, split_dir, img_transform=None, mask_transform=None, augment=False,
                 img_folder="Img", gt_folder="GT", pseudo=False, ignore_index=-100,
                 crop_box=None, crop_out=256):
        self.split_dir = split_dir
        self.img_dir = os.path.join(split_dir, img_folder)
        self.gt_dir = os.path.join(split_dir, gt_folder)
        self.filenames = sorted([img for img in os.listdir(self.img_dir) if img.lower().endswith(".png")])
        self.img_transform = img_transform
        self.mask_transform = mask_transform
        self.augment = augment
        self.pseudo = pseudo
        self.ignore_index = ignore_index
        self.crop_box = crop_box          # [top, left, side] fixed square, or None (full image)
        self.crop_out = crop_out          # Size of the crop after resizing

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]

        img_dir = os.path.join(self.img_dir, filename)
        gt_dir = os.path.join(self.gt_dir, filename)

        # print(f"Image mode : {Image.open(img_dir).mode}")
        # print(f"GT mode : {Image.open(gt_dir).mode}")
        
        img = Image.open(img_dir).convert("L")   # Convert to grayscale to have one pixel value for each class
        gt = Image.open(gt_dir).convert("L")     # Convert to grayscale to have one pixel value for each class

        if self.img_transform:
            img = self.img_transform(img)
        
        if self.mask_transform:
            gt = self.mask_transform(gt)

        if self.crop_box is not None:
            # Same fixed square for every image, enlarged to crop_out x crop_out
            top, left, side = self.crop_box
            img = img[:, top:top + side, left:left + side]
            gt = gt[:, top:top + side, left:left + side]
            size = (self.crop_out, self.crop_out)
            img = F.interpolate(img[None], size=size, mode="bilinear", align_corners=False)[0]
            gt = F.interpolate(gt[None], size=size, mode="nearest")[0]          # Nearest: keeps discrete labels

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
                brightness_factor = random.uniform(0.5,1.5)
                img = TF.adjust_brightness(img,brightness_factor)
                # print(f"Applying brightness factor (Image only): {brightness_factor}.")

            if random.random() > 0.5:
                contrast_factor = random.uniform(0.5,1.5)
                img = TF.adjust_contrast(img,contrast_factor)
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
    # Images only (no mask): used to generate pseudo-labels
    def __init__(self, img_dir, img_transform=None):
        self.img_dir = img_dir
        self.filenames = sorted([img for img in os.listdir(img_dir) if img.lower().endswith(".png")])
        self.img_transform = img_transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        img = Image.open(os.path.join(self.img_dir, filename)).convert("L")
        if self.img_transform:
            img = self.img_transform(img)
        
        return img, filename # Filename kept to save the pseudo-label under the same name