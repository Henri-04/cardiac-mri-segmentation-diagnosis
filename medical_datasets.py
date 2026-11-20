from torch.utils.data import Dataset
import os
from PIL import Image

class MedicalDatasets(Dataset):
    def __init__(self, split_dir, img_transform=None, mask_transform=None):
        self.split_dir = split_dir
        self.img_dir = os.path.join(split_dir, "Img")
        self.gt_dir = os.path.join(split_dir, "GT")
        self.filenames = sorted([img for img in os.listdir(self.img_dir) if img.lower().endswith(".png")])
        self.img_transform = img_transform
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]

        img_dir = os.path.join(self.img_dir, filename)
        gt_dir = os.path.join(self.gt_dir, filename)
        
        img = Image.open(img_dir).convert("RGB")
        gt = Image.open(gt_dir).convert("L")

        if self.img_transform:
            img = self.img_transform(img)
        
        if self.mask_transform:
            gt = self.mask_transform(gt)
        
        return img, gt