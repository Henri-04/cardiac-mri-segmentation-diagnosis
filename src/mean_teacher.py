import os
import json
import copy
import random
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset, DataLoader

from . import training, metrics, medical_datasets, utils


# ==================== Unlabeled data with augmentation ==================== #

def augment_image(img):
    # Same augmentation as MedicalDatasets, image only (no mask for unlabeled images)
    if random.random() > 0.5:
        img = TF.vflip(img)
    if random.random() > 0.5:
        img = TF.hflip(img)
    if random.random() > 0.5:
        img = TF.adjust_brightness(img, random.uniform(0.5, 1.5))
    if random.random() > 0.5:
        img = TF.adjust_contrast(img, random.uniform(0.5, 1.5))
    angle = random.uniform(-20, 20) if random.random() > 0.5 else 0
    translate = [random.randint(-25, 25), random.randint(-25, 25)] if random.random() > 0.5 else [0, 0]
    scale = random.uniform(0.8, 1.2) if random.random() > 0.5 else 1.0
    shear = random.uniform(-10, 10) if random.random() > 0.5 else 0
    return TF.affine(img, angle=angle, translate=translate, scale=scale, shear=shear,
                     interpolation=InterpolationMode.BILINEAR)


class UnlabeledAugDataset(Dataset):
    # Unlabeled images, augmented (same transform for student and teacher: only the noise differs)
    def __init__(self, img_dir, img_transform, augment=True):
        self.base = medical_datasets.UnlabeledDataset(img_dir, img_transform)
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, _ = self.base[idx]                                    # Filename not needed here
        return augment_image(img) if self.augment else img


# ==================== Mean Teacher components ==================== #

def add_noise(imgs, std=0.1, clip=0.2):
    # Gaussian noise, clipped so that it stays a small perturbation
    return imgs + torch.clamp(torch.randn_like(imgs) * std, -clip, clip)


def sigmoid_rampup(epoch, rampup_epochs):
    # Weight of the consistency loss: 0 at the start -> 1 after rampup_epochs, smooth S-shaped curve
    if rampup_epochs == 0:
        return 1.0
    t = np.clip(epoch / rampup_epochs, 0.0, 1.0)
    return float(np.exp(-5.0 * (1.0 - t) ** 2))


def update_teacher(teacher, student, decay, step):
    # Teacher weights = exponential moving average (EMA) of the student weights
    # Early steps: smaller decay, so the teacher follows the student quickly while both are poor
    decay = min(1 - 1 / (step + 1), decay)
    with torch.no_grad():
        for t_param, s_param in zip(teacher.parameters(), student.parameters()):
            t_param.mul_(decay).add_(s_param, alpha=1 - decay)
        # BatchNorm statistics copied from the student (computed on clean images only)
        for t_buf, s_buf in zip(teacher.buffers(), student.buffers()):
            t_buf.copy_(s_buf)


# ==================== Training ==================== #

def run_MeanTeacher(config, data_root="./data"):
    print("# ==================== Mean Teacher training ==================== #")
    run_name = config["run_name"]
    if config["seed"] is not None:
        utils.set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for key, value in config.items():
        print(f"{key:18s}: {value}")

    os.makedirs("./results/configs", exist_ok=True)
    with open(f"./results/configs/{run_name}.json", "w") as f:
        json.dump(config, f, indent=4)

    # Labeled train set + val set (same as supervised), and unlabeled set
    train_set, val_set = training.get_datasets(config, data_root)
    img_transform, _ = training.get_transforms()
    unlabeled_set = UnlabeledAugDataset(os.path.join(data_root, "train", "Img-Unlabeled"), img_transform,
                                        augment=config.get("augment", False))
    bs = config["batch_size"]
    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True, num_workers=config["num_workers"])
    unlabeled_loader = DataLoader(unlabeled_set, batch_size=bs, shuffle=True, num_workers=config["num_workers"],
                                  drop_last=True)
    val_loader = DataLoader(val_set, batch_size=bs, shuffle=False, num_workers=config["num_workers"])
    print(f"Labeled: {len(train_set)} | Unlabeled: {len(unlabeled_set)} | Val: {len(val_set)}")

    # Student (trained) and teacher (EMA copy, never trained by gradient descent)
    student = training.get_model(config).to(device)
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad_(False)

    sup_loss_function = training.get_loss(config["loss_name"])
    optimizer = training.get_optimizer(config["optimizer_name"], student.parameters(),
                                       config["lr"], config.get("weight_decay", 0.0))
    scheduler = training.get_scheduler(config.get("scheduler"), optimizer, config["num_epochs"])

    best_dice, best_epoch, step = -1.0, -1, 0
    train_losses, val_losses, val_dices = [], [], []
    teacher_dices = []
    val_dices_per_class = {"RV": [], "Myo": [], "LV": []}
    os.makedirs("./results/models", exist_ok=True)
    unlabeled_iter = iter(unlabeled_loader)
    steps_per_epoch = len(train_loader)

    for epoch in range(config["num_epochs"]):
        student.train()
        teacher.train()                                   # BatchNorm uses batch statistics, like the student
        sum_sup, sum_cons = 0.0, 0.0

        for i, (imgs, masks) in enumerate(train_loader):
            # Next unlabeled batch (restart the unlabeled loader when it is exhausted)
            try:
                u_imgs = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                u_imgs = next(unlabeled_iter)

            imgs, masks = imgs.to(device), masks.squeeze(1).to(device)
            u_imgs = u_imgs.to(device)

            # Student: ONE forward on labeled + unlabeled images, without noise
            # (BatchNorm statistics computed on clean images only, like at evaluation time)
            n_lab = imgs.shape[0]
            outputs = student(torch.cat([imgs, u_imgs]))
            sup_loss = sup_loss_function(outputs[:n_lab], masks)
            student_probs = torch.softmax(outputs[n_lab:], dim=1)

            # Teacher: same unlabeled images WITH noise; its prediction is the target of the consistency loss
            with torch.no_grad():
                teacher_probs = torch.softmax(teacher(add_noise(u_imgs, config["mt_noise_std"])), dim=1)
            cons_loss = F.mse_loss(student_probs, teacher_probs)

            # Total loss, consistency weight ramped up from 0 to mt_consistency
            weight = config["mt_consistency"] * sigmoid_rampup(epoch + i / steps_per_epoch, config["mt_rampup_epochs"])
            loss = sup_loss + weight * cons_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_teacher(teacher, student, config["mt_ema_decay"], step)
            step += 1

            sum_sup += sup_loss.item()
            sum_cons += cons_loss.item()

        train_losses.append(sum_sup / steps_per_epoch)

        # Validation of both networks: the student is the main model (as in SSL4MIS), the teacher is kept for comparison
        val_loss, dice_pc, mean_dice, _, _ = metrics.evaluate(student, val_loader, sup_loss_function, device, config["num_classes"])
        _, _, teacher_dice, _, _ = metrics.evaluate(teacher, val_loader, sup_loss_function, device, config["num_classes"])
        val_losses.append(val_loss)
        val_dices.append(mean_dice)
        teacher_dices.append(teacher_dice)
        for name in val_dices_per_class:
            val_dices_per_class[name].append(dice_pc[name])

        print(f"Epoch {epoch+1:3d}/{config['num_epochs']} | Sup {sum_sup/steps_per_epoch:.4f} | "
              f"Cons {sum_cons/steps_per_epoch:.5f} (w {weight:.3f}) | Val Dice student {mean_dice:.4f} "
              f"(RV {dice_pc['RV']:.3f}, Myo {dice_pc['Myo']:.3f}, LV {dice_pc['LV']:.3f}) | teacher {teacher_dice:.4f}")

        if mean_dice > best_dice:
            best_dice, best_epoch = mean_dice, epoch + 1
            torch.save(student.state_dict(), f"./results/models/{run_name}.pth")
        if teacher_dice >= max(teacher_dices):
            torch.save(teacher.state_dict(), f"./results/models/{run_name}_teacher.pth")

        if scheduler is not None:
            scheduler.step()

    print(f"\nBest epoch: {best_epoch} | Best val Dice (student): {best_dice:.4f}")

    os.makedirs("./results/curves", exist_ok=True)
    np.save(f"./results/curves/{run_name}_teacher_dices.npy", np.array(teacher_dices))
    print(f"Teacher: best {max(teacher_dices):.4f} | last-10 {np.mean(teacher_dices[-10:]):.4f}")

    return train_losses, val_losses, val_dices, val_dices_per_class