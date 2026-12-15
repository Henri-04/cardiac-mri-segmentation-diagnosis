"""
Teste la perte semi-supervisée de la branche master (SemiSupervisedLoss :
consistance spatiale MSE + minimisation d'entropie + divergence KL vers les priors)
directement sur notre UNetPaper32 pré-entraîné par inpainting, dans les mêmes
conditions que Mean Teacher 2D (200 époques, AdamW lr=1e-3, bs=16, FocalCE+Dice,
augment=True, évaluation exacte via src/metrics.py).
"""
import os
import sys
import json
import time
import copy
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from src import unet, losses, metrics, medical_datasets, utils

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = os.path.join(ROOT, "Data")
PRETRAIN_CKPT = os.path.join(ROOT, "results/models/UNetPaper32_inpainting_ep50.pth")
OUT_DIR = os.path.join(ROOT, "results/mutual_information")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_class_priors(dataset, num_classes=4):
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for i in range(len(dataset)):
        _, gt = dataset[i]
        counts += torch.bincount(gt.view(-1), minlength=num_classes).double()
    return (counts / counts.sum()).float()


def apply_spatial_transform(images, probs):
    if random.random() < 0.5:
        images = torch.flip(images, dims=[3])
        probs = torch.flip(probs, dims=[3])
    if random.random() < 0.5:
        images = torch.flip(images, dims=[2])
        probs = torch.flip(probs, dims=[2])
    k = random.randint(0, 3)
    if k > 0:
        images = torch.rot90(images, k=k, dims=[2, 3])
        probs = torch.rot90(probs, k=k, dims=[2, 3])
    return images, probs


class SemiSupervisedLoss(nn.Module):
    """Exacte classe SemiSupervisedLoss issue de la branche master."""
    def __init__(self, class_priors, w_cons=20.0, w_ent=0.1, w_kl=1.5):
        super().__init__()
        self.register_buffer("priors", class_priors.clamp(min=1e-6))
        self.w_cons = w_cons
        self.w_ent = w_ent
        self.w_kl = w_kl

    def forward(self, logits_t, ref_probs_t):
        probs_t = F.softmax(logits_t.float(), dim=1).clamp(min=1e-6, max=1.0)
        ref_probs_t = ref_probs_t.float()

        loss_cons = F.mse_loss(probs_t, ref_probs_t)
        loss_ent = -(probs_t * torch.log(probs_t)).sum(dim=1).mean()
        marginal = probs_t.mean(dim=(0, 2, 3)).clamp(min=1e-6)
        loss_kl = torch.sum(marginal * (torch.log(marginal) - torch.log(self.priors)))

        total = self.w_cons * loss_cons + self.w_ent * loss_ent + self.w_kl * loss_kl
        return total, loss_cons.item(), loss_ent.item(), loss_kl.item()


def main():
    utils.set_seed(42)
    print(f"Device: {DEVICE}", flush=True)

    tf = transforms.ToTensor()
    train_noaug = medical_datasets.MedicalDatasets(
        os.path.join(DATA_ROOT, "train"), img_transform=tf, mask_transform=tf, augment=False
    )
    class_priors = compute_class_priors(train_noaug, num_classes=4)
    print("Class priors:", [round(x, 4) for x in class_priors.tolist()], flush=True)

    train_set = medical_datasets.MedicalDatasets(
        os.path.join(DATA_ROOT, "train"), img_transform=tf, mask_transform=tf, augment=True
    )
    unlabeled_set = medical_datasets.UnlabeledDataset(
        os.path.join(DATA_ROOT, "train/Img-Unlabeled"), img_transform=tf
    )
    val_set = medical_datasets.MedicalDatasets(
        os.path.join(DATA_ROOT, "val"), img_transform=tf, mask_transform=tf, augment=False
    )

    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
    unlabeled_loader = DataLoader(unlabeled_set, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    # UNetPaper32 + warm-start inpainting
    model = unet.UNetPaper(num_classes=4, in_channels=1, base_channels=32).to(DEVICE)
    pre_sd = torch.load(PRETRAIN_CKPT, map_location=DEVICE, weights_only=True)
    model_sd = model.state_dict()
    matched = {k: v for k, v in pre_sd.items() if k in model_sd and v.shape == model_sd[k].shape}
    model_sd.update(matched)
    model.load_state_dict(model_sd)
    print(f"Loaded {len(matched)}/{len(model_sd)} pretrained tensors from {os.path.basename(PRETRAIN_CKPT)}", flush=True)

    criterion = losses.FocalCEDiceLoss(gamma=1.5).to(DEVICE)
    unsup_criterion = SemiSupervisedLoss(class_priors, w_cons=20.0, w_ent=0.1, w_kl=1.5).to(DEVICE)

    epochs = 200
    lambda_max = 0.75
    rampup_epochs = 35

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    use_amp = (DEVICE.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice = -1.0
    best_epoch = 0
    best_state = None
    val_dice_hist = []
    unlabeled_iter = iter(unlabeled_loader)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        lambda_u = lambda_max * min(1.0, ep / rampup_epochs)

        for imgs, masks in train_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            masks = masks.squeeze(1).long().to(DEVICE, non_blocking=True)

            try:
                u_imgs, _ = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                u_imgs, _ = next(unlabeled_iter)
            u_imgs = u_imgs.to(DEVICE, non_blocking=True)

            # Référence f(x_u) sans gradient (comme sur master)
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                ref_probs = F.softmax(model(u_imgs).float(), dim=1)

            u_t, ref_t = apply_spatial_transform(u_imgs, ref_probs)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                sup_out = model(imgs)
                l_sup = criterion(sup_out, masks)
                u_out = model(u_t)
                l_unsup, _, _, _ = unsup_criterion(u_out, ref_t)
                loss = l_sup + lambda_u * l_unsup

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        _, _, v_dice, _, _ = metrics.evaluate(model, val_loader, criterion, DEVICE)
        val_dice_hist.append(float(v_dice))
        if v_dice > best_dice:
            best_dice = float(v_dice)
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        if ep in (1, 25, 50, 100, 150, 200):
            print(f"  [MI_UNetPaper32] ep {ep:3d}/{epochs} | lambda={lambda_u:.2f} | val_dice={v_dice:.4f} | best={best_dice:.4f} (ep {best_epoch}) | {time.time()-t0:.1f}s", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    _, dice_cls, dice_mean, iou_cls, iou_mean = metrics.evaluate(model, val_loader, criterion, DEVICE)
    hd_cls, hd_mean, hd95_cls, hd95_mean, missed = metrics.hausdorff(model, val_loader, DEVICE)

    ckpt_out = os.path.join(OUT_DIR, "UNetPaper32_SemiSup_MasterLoss_ep200_warm.pth")
    torch.save(best_state, ckpt_out)

    res = {
        "model": "UNetPaper32 (pretrain inpainting) + SemiSupervisedLoss (master: w_cons=20, w_ent=0.1, w_kl=1.5, lambda_max=0.75)",
        "epochs": epochs,
        "best_epoch": best_epoch,
        "elapsed_sec": round(time.time() - t0, 1),
        "dice_mean": float(dice_mean),
        "dice": {k: float(v) for k, v in dice_cls.items()},
        "iou_mean": float(iou_mean),
        "iou": {k: float(v) for k, v in iou_cls.items()},
        "hd_mean": float(hd_mean),
        "hd": {k: float(v) for k, v in hd_cls.items()},
        "hd95_mean": float(hd95_mean),
        "hd95": {k: float(v) for k, v in hd95_cls.items()},
        "missed_total": int(sum(missed.values())),
        "missed": {k: int(v) for k, v in missed.items()},
        "last10_dice_mean": float(np.mean(val_dice_hist[-10:])),
        "last10_dice_std": float(np.std(val_dice_hist[-10:])),
    }
    out_json = os.path.join(OUT_DIR, "mutual_info_unetpaper_results.json")
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)

    print(f"==> DONE [MI_UNetPaper32] (best_ep={best_epoch}): "
          f"Dice={dice_mean:.4f}, IoU={iou_mean:.4f}, HD={hd_mean:.2f}, HD95={hd95_mean:.2f}, missed={res['missed_total']}", flush=True)


if __name__ == "__main__":
    main()
