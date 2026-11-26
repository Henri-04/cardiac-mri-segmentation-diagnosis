from __future__ import print_function, division
import os
import torch
import pandas as pd
from skimage import io, transform
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from PIL import Image, ImageOps
from random import random, randint
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

# Ignore warnings
import warnings

import pdb

warnings.filterwarnings("ignore")


def make_dataset(root, mode):
    assert mode in ['train','val', 'test']
    items = []

    if mode == 'train':
        train_img_path = os.path.join(root, 'train', 'Img')
        train_mask_path = os.path.join(root, 'train', 'GT')

        images = os.listdir(train_img_path)
        labels = os.listdir(train_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(train_img_path, it_im), os.path.join(train_mask_path, it_gt))
            items.append(item)


    elif mode == 'val':
        val_img_path = os.path.join(root, 'val', 'Img')
        val_mask_path = os.path.join(root, 'val', 'GT')

        images = os.listdir(val_img_path)
        labels = os.listdir(val_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(val_img_path, it_im), os.path.join(val_mask_path, it_gt))
            items.append(item)
    else:
        test_img_path = os.path.join(root, 'test', 'Img')
        test_mask_path = os.path.join(root, 'test', 'GT')

        images = os.listdir(test_img_path)
        labels = os.listdir(test_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(test_img_path, it_im), os.path.join(test_mask_path, it_gt))
            items.append(item)

    return items


class MedicalImageDataset(Dataset):
    """Face Landmarks dataset."""

    def __init__(self, mode, root_dir, transform=None, mask_transform=None, augment=False, equalize=False):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mask_transform = mask_transform
        self.imgs = make_dataset(root_dir, mode)
        self.augmentation = augment
        self.equalize = equalize
        self.mode = mode

    def __len__(self):
        return len(self.imgs)

#3 transfomations -> flip / mirror / rotate 
    def augment(self, img, mask):
        if random() > 0.5:
            img = ImageOps.flip(img)
            mask = ImageOps.flip(mask)
        if random() > 0.5:
            img = ImageOps.mirror(img)
            mask = ImageOps.mirror(mask)

        # Modifications photométriques : image seulement
        if random() > 0.5:
            img = TF.adjust_brightness(img, random() + 0.5)
        if random() > 0.5:
            img = TF.adjust_contrast(img, random() + 0.5)

        # Paramètres spatiaux partagés entre l'image et le masque
        angle = random() * 40 - 20 if random() > 0.5 else 0
        translate = (
            [randint(-25, 25), randint(-25, 25)]
            if random() > 0.5 else [0, 0]
        )
        scale = 0.8 + random() * 0.4 if random() > 0.5 else 1.0
        shear = random() * 20 - 10 if random() > 0.5 else 0

        img = TF.affine(
            img, angle=angle, translate=translate, scale=scale, shear=shear,
            interpolation=InterpolationMode.BILINEAR,
        )
        mask = TF.affine(
            mask, angle=angle, translate=translate, scale=scale, shear=shear,
            interpolation=InterpolationMode.NEAREST,
        )

        return img, mask

    def __getitem__(self, index):
        img_path, mask_path = self.imgs[index]
        img = Image.open(img_path)
        mask = Image.open(mask_path).convert('L')


        #ameliore le contraste en redistribuant les niveaux de luminosité des pixels
        if self.equalize:
            img = ImageOps.equalize(img)

        #fait la data augmentation 
        if self.augmentation:
            img, mask = self.augment(img, mask)

        
        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(mask)

        return [img, mask, img_path]