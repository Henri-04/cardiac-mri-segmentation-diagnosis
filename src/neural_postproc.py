import copy
import random

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from . import losses
from .unet import _DoubleConv, _Down, _Up

_STRUCTURE_8 = np.ones((3, 3), dtype=int)


# ==================== 1. Corruptions synthétiques vectorisées (CPU ou GPU) ==================== #

def _morph_batch(mask_b1hw, dilate=True, radius=1):
    """Dilatation ou érosion morphologique par batch via max_pool2d."""
    k = 2 * radius + 1
    if dilate:
        return F.max_pool2d(mask_b1hw, kernel_size=k, stride=1, padding=radius)
    return 1.0 - F.max_pool2d(1.0 - mask_b1hw, kernel_size=k, stride=1, padding=radius)


def corrupt_batch_to_probs(gt_batch, base_probs=None, p_base=0.0, num_classes=4):
    """Corrompt un batch de masques GT (B, H, W) en probabilités softmax réalistes (B, C, H, W).

    Simule les erreurs typiques du U-Net :
    - Dilatations/érosions aléatoires par classe (sur-épaisseur Myo, bords RV/LV).
    - Légers décalages spatiaux et trous / effacements locaux.
    - Îlots faux positifs distants (pics Hausdorff RV) et faux positifs sur coupes vides.
    - Calibration douce aux frontières + mélange optionnel avec les probabilités du modèle de base.
    """
    dev = gt_batch.device
    b, h, w = gt_batch.shape
    corrupted = gt_batch.clone()

    # 1. Perturbations morphologiques par classe (Myo puis RV puis LV)
    for c in (2, 1, 3):
        binary = (corrupted == c).float().unsqueeze(1)  # (B, 1, H, W)
        r = random.randint(1, 3)
        dil = _morph_batch(binary, dilate=True, radius=r) > 0.5
        ero = _morph_batch(binary, dilate=False, radius=r) > 0.5
        u = torch.rand(b, 1, 1, 1, device=dev)
        p_dil = 0.55 if c == 2 else 0.375
        p_ero = 0.20 if c == 2 else 0.375
        mod = torch.where(u < p_dil, dil, torch.where(u < p_dil + p_ero, ero, binary > 0.5)).squeeze(1)
        corrupted = torch.where(corrupted == c, torch.zeros_like(corrupted), corrupted)
        corrupted = torch.where(mod, torch.full_like(corrupted, c), corrupted)

    # 2. Petit décalage spatial aléatoire (±2 px)
    if random.random() < 0.45:
        dy, dx = random.randint(-2, 2), random.randint(-2, 2)
        if dy != 0 or dx != 0:
            corrupted = torch.roll(corrupted, shifts=(dy, dx), dims=(1, 2))

    # Grille de coordonnées partagée pour trous et îlots faux positifs
    yy = torch.arange(h, device=dev, dtype=torch.float32).view(1, h, 1)
    xx = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w)

    # Centre approximatif du cœur par image (ou centre de l'image si coupe vide)
    fg = (gt_batch > 0).float()
    fg_sum = fg.sum(dim=(1, 2))
    has_fg = fg_sum > 0
    cy_heart = torch.where(has_fg, (fg * yy).sum(dim=(1, 2)) / fg_sum.clamp_min(1.0), torch.full((b,), h / 2.0, device=dev))
    cx_heart = torch.where(has_fg, (fg * xx).sum(dim=(1, 2)) / fg_sum.clamp_min(1.0), torch.full((b,), w / 2.0, device=dev))

    # 3. Trou / effacement local près du cœur
    hole_active = (torch.rand(b, device=dev) < 0.40) & has_fg
    hy = (cy_heart + torch.empty(b, device=dev).uniform_(-20, 20)).view(b, 1, 1)
    hx = (cx_heart + torch.empty(b, device=dev).uniform_(-20, 20)).view(b, 1, 1)
    hry = torch.empty(b, device=dev).uniform_(3, 10).view(b, 1, 1)
    hrx = torch.empty(b, device=dev).uniform_(3, 10).view(b, 1, 1)
    hole = (((yy - hy) / hry) ** 2 + ((xx - hx) / hrx) ** 2 <= 1.0) & hole_active.view(b, 1, 1)
    corrupted = torch.where(hole, torch.zeros_like(corrupted), corrupted)

    # 4. Îlots faux positifs distants (jusqu'à 2 par image, majoritairement RV=1 ou Myo=2)
    for _ in range(2):
        active = torch.rand(b, device=dev) < 0.55
        dist = torch.where(
            has_fg,
            torch.empty(b, device=dev).uniform_(15, 65),
            torch.empty(b, device=dev).uniform_(0, 45),
        )
        angle = torch.empty(b, device=dev).uniform_(0, 2 * np.pi)
        by = (cy_heart + dist * torch.sin(angle)).clamp(12, h - 12).view(b, 1, 1)
        bx = (cx_heart + dist * torch.cos(angle)).clamp(12, w - 12).view(b, 1, 1)
        ry = torch.empty(b, device=dev).uniform_(3, 13).view(b, 1, 1)
        rx = torch.empty(b, device=dev).uniform_(3, 13).view(b, 1, 1)
        blob = (((yy - by) / ry) ** 2 + ((xx - bx) / rx) ** 2 <= 1.0) & active.view(b, 1, 1) & (corrupted == 0)
        cls_fp = torch.where(torch.rand(b, 1, 1, device=dev) < 0.75, 1, 2)
        corrupted = torch.where(blob, cls_fp, corrupted)

    # 5. Conversion en probabilités calibrées (lissage des bords + label smoothing + léger bruit)
    one_hot = F.one_hot(corrupted, num_classes=num_classes).permute(0, 3, 1, 2).float()
    k = 3 if random.random() < 0.6 else 5
    probs = F.avg_pool2d(one_hot, kernel_size=k, stride=1, padding=k // 2)

    eps = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.01, 0.08)
    probs = (1.0 - eps) * probs + eps / num_classes
    probs = (probs + torch.randn_like(probs) * 0.02).clamp(1e-4, 1.0)
    probs = probs / probs.sum(dim=1, keepdim=True)

    # 6. Mélange optionnel avec les probabilités du modèle de base (aligne la calibration)
    if base_probs is not None and p_base > 0:
        use_base = (torch.rand(b, 1, 1, 1, device=dev) < p_base).float()
        alpha = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.4, 0.75) * use_base
        probs = (alpha * base_probs + (1.0 - alpha) * probs).clamp(1e-4, 1.0)
        probs = probs / probs.sum(dim=1, keepdim=True)

    return probs


def corrupt_mask_to_probs(gt_mask, num_classes=4, seed=None):
    """Wrapper simple sur une seule image (H, W) -> tenseur de probabilités (C, H, W)."""
    if seed is not None:
        py_state = random.getstate()
        th_state = torch.random.get_rng_state()
        random.seed(seed)
        torch.manual_seed(seed)
    probs = corrupt_batch_to_probs(torch.as_tensor(gt_mask, dtype=torch.long).unsqueeze(0), num_classes=num_classes)[0]
    if seed is not None:
        random.setstate(py_state)
        torch.random.set_rng_state(th_state)
    return probs


# ==================== 2. Dataset & Loss orientée contours / HD ==================== #

class RefinerDataset(Dataset):
    """Dataset léger (images, GT, cartes de distance HD, et probabilités de base optionnelles)."""
    def __init__(self, images, gts, base_probs=None):
        self.images = images  # list of (1, H, W) float32 tensors
        self.gts = [torch.as_tensor(g, dtype=torch.long) for g in gts]
        self.base_probs = [torch.as_tensor(p, dtype=torch.float32) for p in base_probs] if base_probs is not None else None

        # Distance euclidienne au foreground (pré-calculée une seule fois)
        self.dist_maps = []
        for gt in gts:
            fg = (np.asarray(gt) > 0)
            if fg.any():
                dist = np.clip(ndimage.distance_transform_edt(~fg) / 30.0, 0.0, 1.0).astype(np.float32)
            else:
                dist = np.ones_like(gt, dtype=np.float32)
            self.dist_maps.append(torch.from_numpy(dist))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        bp = self.base_probs[idx] if self.base_probs is not None else torch.zeros(4, *self.gts[idx].shape)
        return self.images[idx], self.gts[idx], self.dist_maps[idx], bp


def _augment_batch(imgs, probs, gts, dists):
    """Augmentations géométriques exactes (flips + rot90) + contraste/luminosité sur l'image."""
    if random.random() < 0.5:
        imgs, probs, gts, dists = (
            torch.flip(imgs, [3]), torch.flip(probs, [3]),
            torch.flip(gts, [2]), torch.flip(dists, [2]),
        )
    if random.random() < 0.5:
        imgs, probs, gts, dists = (
            torch.flip(imgs, [2]), torch.flip(probs, [2]),
            torch.flip(gts, [1]), torch.flip(dists, [1]),
        )
    k = random.randint(0, 3)
    if k > 0:
        imgs = torch.rot90(imgs, k, [2, 3])
        probs = torch.rot90(probs, k, [2, 3])
        gts = torch.rot90(gts, k, [1, 2])
        dists = torch.rot90(dists, k, [1, 2])
    if random.random() < 0.5:
        b = imgs.size(0)
        c_fac = torch.empty(b, 1, 1, 1, device=imgs.device).uniform_(0.85, 1.15)
        b_fac = torch.empty(b, 1, 1, 1, device=imgs.device).uniform_(-0.08, 0.08)
        imgs = (imgs * c_fac + b_fac).clamp(0.0, 1.0)
    return imgs, probs, gts, dists


class RefinerLoss(nn.Module):
    """FocalCEDiceLoss + pénalité de distance euclidienne sur les faux positifs (cible HD/HD95)."""
    def __init__(self, lambda_dist=1.0):
        super().__init__()
        self.base_loss = losses.FocalCEDiceLoss(gamma=1.5)
        self.lambda_dist = lambda_dist

    def forward(self, logits, targets, dist_map):
        loss = self.base_loss(logits, targets)
        if self.lambda_dist > 0:
            fg_prob = F.softmax(logits, dim=1)[:, 1:].sum(dim=1)
            loss = loss + self.lambda_dist * (fg_prob * dist_map).mean()
        return loss


# ==================== 3. Architectures de post-traitement neuronal ==================== #

def _probs_to_logits(probs):
    """Log-probabilités bornées pour le skip résiduel (même échelle en train et en inférence)."""
    return torch.log(probs.clamp(min=1e-4))


class ResidualRefiner(nn.Module):
    """Raffineur résiduel léger guidé par l'image (convolutions 3x3 + dilatées, init à zéro)."""
    def __init__(self, num_classes=4, hidden=32):
        super().__init__()
        in_ch = 1 + num_classes
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(hidden, num_classes, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img, probs):
        x = torch.cat([img, probs], dim=1)
        return _probs_to_logits(probs) + self.head(self.net(x))


class PostDAE(nn.Module):
    """Auto-encodeur débruiteur anatomique (mini U-Net 3 niveaux, champ récepteur global)."""
    def __init__(self, num_classes=4, base_channels=16, use_image=True):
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
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img, probs):
        x = torch.cat([img, probs], dim=1) if self.use_image else probs
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return _probs_to_logits(probs) + self.head(x)


def find_heart_roi_box(probs_np, roi_size=128, jitter=0):
    """Trouve la boîte (y0, x0) de taille roi_size centrée sur la plus grande composante cardiaque."""
    _, h, w = probs_np.shape
    pred_fg = (np.argmax(probs_np, axis=0) > 0)

    if pred_fg.any():
        labels, n = ndimage.label(pred_fg, structure=_STRUCTURE_8)
        if n > 1:
            sizes = ndimage.sum(pred_fg, labels, range(1, n + 1))
            pred_fg = (labels == (1 + int(np.argmax(sizes))))
        cy, cx = ndimage.center_of_mass(pred_fg)
    else:
        fg_soft = probs_np[1:].sum(axis=0)
        if fg_soft.sum() > 1e-3:
            cy, cx = ndimage.center_of_mass(fg_soft)
        else:
            cy, cx = h / 2.0, w / 2.0

    if jitter > 0:
        cy += random.randint(-jitter, jitter)
        cx += random.randint(-jitter, jitter)

    half = roi_size // 2
    y0 = int(np.clip(round(cy) - half, 0, h - roi_size))
    x0 = int(np.clip(round(cx) - half, 0, w - roi_size))
    return y0, x0


class ROIRefiner(nn.Module):
    """Coarse-to-Fine : recadre une ROI 128x128 sur le cœur, raffine, et met le reste à BG."""
    def __init__(self, num_classes=4, base_channels=16, roi_size=128):
        super().__init__()
        self.num_classes = num_classes
        self.roi_size = roi_size
        self.refiner = PostDAE(num_classes=num_classes, base_channels=base_channels, use_image=True)

    def forward(self, img, probs, boxes=None):
        b, _, h, w = img.shape
        r = self.roi_size
        if boxes is None:
            probs_np = probs.detach().cpu().numpy()
            boxes = [find_heart_roi_box(probs_np[i], roi_size=r) for i in range(b)]

        crops_img = torch.stack([img[i, :, y0:y0 + r, x0:x0 + r] for i, (y0, x0) in enumerate(boxes)])
        crops_probs = torch.stack([probs[i, :, y0:y0 + r, x0:x0 + r] for i, (y0, x0) in enumerate(boxes)])
        crop_logits = self.refiner(crops_img, crops_probs)

        full_logits = torch.full((b, self.num_classes, h, w), -8.0, device=img.device, dtype=crop_logits.dtype)
        full_logits[:, 0] = 8.0
        for i, (y0, x0) in enumerate(boxes):
            full_logits[i, :, y0:y0 + r, x0:x0 + r] = crop_logits[i]
        return full_logits


# ==================== 4. Entraînement, fabrique & inférence ==================== #

def train_refiner(model, train_loader, val_batch_corrupted, device, epochs=120, lr=1e-3,
                  weight_decay=1e-4, lambda_dist=1.0, p_base=0.3, is_roi=False):
    """Entraîne un post-processeur et sélectionne le meilleur état sur le split interne."""
    model = model.to(device)
    criterion = RefinerLoss(lambda_dist=lambda_dist)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    v_imgs, v_probs, v_gts, v_dists = [t.to(device) for t in val_batch_corrupted]
    best_dice = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_loss": [], "val_dice": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n = 0.0, 0
        for imgs, gts, dists, base_p in train_loader:
            imgs = imgs.to(device)
            gts = gts.to(device)
            dists = dists.to(device)
            base_p = base_p.to(device)

            probs = corrupt_batch_to_probs(gts, base_probs=base_p, p_base=p_base)
            imgs, probs, gts, dists = _augment_batch(imgs, probs, gts, dists)

            optimizer.zero_grad(set_to_none=True)
            if is_roi:
                probs_np = probs.detach().cpu().numpy()
                boxes = [find_heart_roi_box(probs_np[i], roi_size=model.roi_size, jitter=16)
                         for i in range(imgs.size(0))]
                logits = model(imgs, probs, boxes=boxes)
            else:
                logits = model(imgs, probs)

            loss = criterion(logits, gts, dists)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)

        scheduler.step()
        train_loss = total_loss / n

        # Validation interne déterministe (sans jamais toucher Data/val)
        model.eval()
        with torch.no_grad():
            v_logits = model(v_imgs, v_probs)
            val_loss = criterion(v_logits, v_gts, v_dists).item()
            v_preds = v_logits.argmax(dim=1)
            inter = torch.tensor([((v_preds == c) & (v_gts == c)).sum() for c in range(1, 4)], device=device)
            tot = torch.tensor([(v_preds == c).sum() + (v_gts == c).sum() for c in range(1, 4)], device=device)
            val_dice = float(((2.0 * inter + 1e-8) / (tot + 1e-8)).mean().item())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice"].append(val_dice)

        if val_dice > best_dice:
            best_dice = val_dice
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:3d}/{epochs} | TrainLoss={train_loss:.4f} | "
                  f"IntValLoss={val_loss:.4f} | IntValDice={val_dice:.4f} (best {best_dice:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def apply_refiner(refiner, imgs_center, probs_list, device, batch_size=16):
    """Applique un post-processeur neuronal sur des listes d'images (1,H,W) et probabilités (C,H,W)."""
    refiner.eval()
    preds_out = []
    for i in range(0, len(imgs_center), batch_size):
        img_b = torch.stack(imgs_center[i:i + batch_size]).to(device)
        prob_b = torch.from_numpy(np.stack(probs_list[i:i + batch_size])).to(device)
        logits = refiner(img_b, prob_b)
        preds_out.extend(logits.argmax(dim=1).cpu().numpy().astype(np.uint8))
    return preds_out


def build_refiner(refiner_type, num_classes=4, weights_path=None, device=None):
    """Instancie un post-processeur par son nom et charge optionnellement ses poids .pth."""
    if refiner_type == "ResidualRefiner":
        model = ResidualRefiner(num_classes=num_classes, hidden=32)
    elif refiner_type == "PostDAE_MaskOnly":
        model = PostDAE(num_classes=num_classes, base_channels=16, use_image=False)
    elif refiner_type == "PostDAE_ImgMask":
        model = PostDAE(num_classes=num_classes, base_channels=16, use_image=True)
    elif refiner_type == "ROIRefiner":
        model = ROIRefiner(num_classes=num_classes, base_channels=16, roi_size=128)
    else:
        raise ValueError(f"Post-processeur inconnu : {refiner_type}")

    if weights_path is not None:
        state = torch.load(weights_path, map_location=device or "cpu", weights_only=True)
        model.load_state_dict(state)
    if device is not None:
        model = model.to(device).eval()
    return model
