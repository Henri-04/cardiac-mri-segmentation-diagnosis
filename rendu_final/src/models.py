import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import utils

SEG_CLASSES = ["BG", "RV", "Myo", "LV"]
DIAG_CLASSES = ["NOR", "MINF", "DCM", "HCM", "ARV"]
MEASURE_NAMES = ["EF_LV", "EF_RV", "RV/LV", "Myo/LV", "RV_ED", "Myo_ED", "LV_ED", "RV_ES", "LV_ES"]


# ==================== Blocs UNet de base ==================== #

class _DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class _Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(self.pool(x))


class _Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ==================== Tâche 1 : Segmentation & Post-traitement neuronal ==================== #

class UNetPaper(nn.Module):
    """U-Net (Ronneberger et al., 2015) avec BatchNorm et padding=1 (base_channels=32)."""

    def __init__(self, num_classes=4, in_channels=1, base_channels=32):
        super().__init__()
        c = base_channels
        self.inc = _DoubleConv(in_channels, c)
        self.down1 = _Down(c, 2 * c)
        self.down2 = _Down(2 * c, 4 * c)
        self.down3 = _Down(4 * c, 8 * c)
        self.down4 = _Down(8 * c, 16 * c)
        self.up1 = _Up(16 * c, 8 * c)
        self.up2 = _Up(8 * c, 4 * c)
        self.up3 = _Up(4 * c, 2 * c)
        self.up4 = _Up(2 * c, c)
        self.final = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.final(x)


class PostDAE(nn.Module):
    """Auto-encodeur débruiteur anatomique résiduel (mini U-Net 3 niveaux sur les probabilités)."""

    def __init__(self, num_classes=4, base_channels=16, use_image=False):
        super().__init__()
        self.use_image = use_image
        in_ch = (1 if use_image else 0) + num_classes
        c = base_channels
        self.inc = _DoubleConv(in_ch, c)
        self.down1 = _Down(c, 2 * c)
        self.down2 = _Down(2 * c, 4 * c)
        self.down3 = _Down(4 * c, 8 * c)
        self.up1 = _Up(8 * c, 4 * c)
        self.up2 = _Up(4 * c, 2 * c)
        self.up3 = _Up(2 * c, c)
        self.head = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, probs, img=None):
        x = torch.cat([img, probs], dim=1) if (self.use_image and img is not None) else probs
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return torch.log(probs.clamp(min=1e-4)) + self.head(x)


class SegmentationModel(nn.Module):
    """Pipeline complet Tâche 1 : UNetPaper32 + TTA (4 vues) + PostDAE_MaskOnly + LCC."""

    def __init__(self, use_tta=True, use_postproc=True, use_lcc=True):
        super().__init__()
        self.unet = UNetPaper(num_classes=4, in_channels=1, base_channels=32)
        self.postproc = PostDAE(num_classes=4, base_channels=16, use_image=False)
        self.use_tta = use_tta
        self.use_postproc = use_postproc
        self.use_lcc = use_lcc

    @classmethod
    def load(cls, unet_ckpt, postproc_ckpt=None, device="cpu", use_tta=True, use_lcc=True):
        model = cls(use_tta=use_tta, use_postproc=(postproc_ckpt is not None), use_lcc=use_lcc)
        model.unet.load_state_dict(torch.load(unet_ckpt, map_location=device, weights_only=True))
        if postproc_ckpt is not None:
            model.postproc.load_state_dict(torch.load(postproc_ckpt, map_location=device, weights_only=True))
        return model.to(device).eval()

    def forward(self, imgs):
        """Retourne les logits (N, 4, H, W) après UNet (+ TTA + PostDAE optionnels)."""
        probs = utils.predict_probs(self.unet, imgs, use_tta=self.use_tta)
        if self.use_postproc:
            return self.postproc(probs)
        return torch.log(probs.clamp(min=1e-6))

    @torch.no_grad()
    def predict(self, imgs):
        """Prédit les masques discrets uint8 (N, H, W) avec classes {0:BG, 1:RV, 2:Myo, 3:LV}."""
        self.eval()
        logits = self.forward(imgs)
        preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        if self.use_lcc:
            preds = np.stack([utils.keep_largest_cc(m) for m in preds], axis=0)
        return preds


# ==================== Tâche 2 : Diagnostic cardiaque (9 mesures) ==================== #

class CardiacDiagnosisModel(nn.Module):
    """Pipeline complet Tâche 2 : UNetPaper32 figé -> MinArea50 -> 9 mesures -> Linear(9, 5)."""

    def __init__(self, min_area=50):
        super().__init__()
        self.seg_model = UNetPaper(num_classes=4, in_channels=1, base_channels=32)
        self.head = nn.Linear(9, 5)
        self.register_buffer("mean", torch.zeros(9))
        self.register_buffer("std", torch.ones(9))
        self.min_area = min_area
        self.measure_names = list(MEASURE_NAMES)
        self.class_names = list(DIAG_CLASSES)

    @classmethod
    def load(cls, unet_ckpt, cls_ckpt, device="cpu"):
        ckpt = torch.load(cls_ckpt, map_location=device, weights_only=False)
        min_area = ckpt.get("config", {}).get("min_area", 50)
        model = cls(min_area=min_area)
        model.seg_model.load_state_dict(torch.load(unet_ckpt, map_location=device, weights_only=True))
        model.head.load_state_dict(ckpt["weights"])
        model.mean.copy_(ckpt["mean"].float())
        model.std.copy_(ckpt["std"].float())
        model.measure_names = ckpt.get("measure_names", list(MEASURE_NAMES))
        model.class_names = ckpt.get("class_names", list(DIAG_CLASSES))
        return model.to(device).eval()

    @torch.no_grad()
    def _volumes(self, imgs):
        """Segmente toutes les coupes d'une phase (ED ou ES) et somme les volumes (RV, Myo, LV)."""
        masks = self.seg_model(imgs).argmax(dim=1).cpu().numpy()
        rv, myo, lv = 0.0, 0.0, 0.0
        for mask in masks:
            mask = utils.remove_small_blobs(mask, min_area=self.min_area)
            rv += float((mask == 1).sum())
            myo += float((mask == 2).sum())
            lv += float((mask == 3).sum())
        return rv, myo, lv

    @torch.no_grad()
    def extract_measures(self, ed_imgs, es_imgs):
        """Calcule les 9 mesures cliniques d'un patient à partir de ses piles d'images ED et ES."""
        rv_ed, myo_ed, lv_ed = self._volumes(ed_imgs)
        rv_es, _, lv_es = self._volumes(es_imgs)
        eps = 1e-6
        measures = torch.tensor([
            (lv_ed - lv_es) / max(lv_ed, eps),   # EF_LV
            (rv_ed - rv_es) / max(rv_ed, eps),   # EF_RV
            rv_ed / max(lv_ed, eps),             # RV/LV
            myo_ed / max(lv_ed, eps),            # Myo/LV
            rv_ed, myo_ed, lv_ed,                # volumes ED
            rv_es, lv_es,                        # volumes ES
        ], dtype=torch.float32, device=self.mean.device)
        return measures

    def forward(self, measures):
        """Normalise un tenseur de 9 mesures (..., 9) et retourne les logits (..., 5)."""
        x = (measures - self.mean) / self.std
        return self.head(x)

    @torch.no_grad()
    def predict_patient(self, ed_imgs, es_imgs):
        """Prédit (classe_str, probabilités_dict, mesures_dict) pour un patient."""
        self.eval()
        dev = self.mean.device
        measures = self.extract_measures(ed_imgs.to(dev), es_imgs.to(dev))
        probs = F.softmax(self.forward(measures), dim=-1).cpu().numpy()
        pred_cls = self.class_names[int(np.argmax(probs))]
        probs_dict = {name: float(p) for name, p in zip(self.class_names, probs)}
        measures_dict = {name: float(v) for name, v in zip(self.measure_names, measures.cpu().numpy())}
        return pred_cls, probs_dict, measures_dict
