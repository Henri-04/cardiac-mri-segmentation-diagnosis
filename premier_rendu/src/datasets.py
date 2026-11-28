import os
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class InferenceDataset(Dataset):
    # Charge les images PNG d'un dossier et, si on le fournit, les masques GT du même nom.
    # Même prétraitement que pendant l'entraînement, sans augmentation.
    #
    # img_dir : dossier des images (ex. "sample_data/Img")
    # gt_dir  : dossier des masques (ex. "sample_data/GT"), ou None si on n'a pas de masques

    def __init__(self, img_dir, gt_dir=None):
        self.img_dir = img_dir
        self.gt_dir = gt_dir
        self.filenames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".png"))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]

        # Image en niveaux de gris -> tenseur (1, H, W) avec des valeurs dans [0, 1]
        img = TF.to_tensor(Image.open(os.path.join(self.img_dir, name)).convert("L"))

        if self.gt_dir is None:
            gt = torch.zeros(0)  # Pas de masque : tenseur vide (le DataLoader n'accepte pas None)
        else:
            # Masque en niveaux de gris 0 / 85 / 170 / 255 -> to_tensor donne 0 / 0.33 / 0.67 / 1
            # -> x 3 et arrondi -> identifiants de classe 0 / 1 / 2 / 3 (BG / RV / Myo / LV)
            gt = TF.to_tensor(Image.open(os.path.join(self.gt_dir, name)).convert("L"))
            gt = torch.round(gt * 3).long().squeeze(0)  # (H, W)

        return img, gt, name
