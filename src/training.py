import os
import json
import torch
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms
from . import unet, losses, metrics, medical_datasets, utils
import segmentation_models_pytorch as smp


# ==================== Builders: create objects from their name in the config ==================== #

def get_loss(loss_name):
    # Build the loss function from its name
    if loss_name == "TorchCCE":
        return torch.nn.CrossEntropyLoss()
    elif loss_name == "CustomCCE":
        return losses.CategoricalCrossEntropy()
    elif loss_name == "DiceLoss":
        return losses.DiceLoss()
    elif loss_name == "CCEDiceLoss":
        return losses.CCEDiceLoss()
    raise ValueError(f"Unknown loss: {loss_name}")


def get_optimizer(optimizer_name, parameters, lr, weight_decay=0.0):
    # Build the optimizer from its name
    if optimizer_name == "Adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "AdamW":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "SGD":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "SGDNesterov":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {optimizer_name}")


def get_scheduler(scheduler_name, optimizer, num_epochs):
    # Build the learning-rate scheduler from its name (None = constant lr)
    if scheduler_name is None:
        return None
    elif scheduler_name == "cosine":
        # lr decreases from its initial value to eta_min following half a cosine over num_epochs
        # eta_min = 1% of the initial lr, so the last epochs still learn a little
        initial_lr = optimizer.param_groups[0]["lr"]
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=initial_lr * 0.01
        )
    raise ValueError(f"Unknown scheduler: {scheduler_name}")


def get_model(config):
    # Build the model from its name
    if config["model_name"] == "UNet":
        return unet.UNet(num_classes=config["num_classes"])
    elif config["model_name"] == "UNetPaper":
        return unet.UNetPaper(num_classes=config["num_classes"], base_channels=config["base_channels"])
    if config["model_name"] == "ResNetUNet":
        # UNet decoder on a ResNet encoder (segmentation_models_pytorch)
        # encoder_weights: "imagenet" = pretrained encoder, None = trained from scratch
        # in_channels=1: with pretrained weights, smp sums the 3 RGB filters of the first conv
        return smp.Unet(
            encoder_name=config["encoder_name"],
            encoder_weights=config["encoder_weights"],
            in_channels=1,
            classes=config["num_classes"],       # Raw logits, like UNetPaper (no softmax)
        )
    raise ValueError(f"Unknown model: {config['model_name']}")


def get_pseudo_folder(config):
    # Folder of the pseudo-labels, relative to data/train: one folder per (teacher, threshold)
    return os.path.join("Pseudo", f"{config['pseudo_teacher']}_t{config['pseudo_threshold']:g}")


# ==================== Datasets ==================== #

def get_transforms():
    # Image and mask: PNG -> tensor (separate objects because they store different information)
    img_transform = transforms.Compose([transforms.ToTensor()])
    mask_transform = transforms.Compose([transforms.ToTensor()])
    return img_transform, mask_transform


def get_datasets(config, data_root="./data"):
    # Build the training set (augmented or not, + pseudo-labels if any) and the validation set
    # Validation is NEVER augmented: we evaluate on the real images
    train_root = os.path.join(data_root, "train")
    val_root = os.path.join(data_root, "val")
    img_transform, mask_transform = get_transforms()

    train_set = medical_datasets.MedicalDatasets(
        split_dir=train_root,
        img_transform=img_transform,
        mask_transform=mask_transform,
        augment=config.get("augment", False),
        crop_box=config.get("crop_box"),
    )

    # Semi-supervised: add the pseudo-labeled unlabeled images
    if config.get("pseudo_teacher") is not None:
        pseudo_set = medical_datasets.MedicalDatasets(
            split_dir=train_root,
            img_transform=img_transform,
            mask_transform=mask_transform,
            augment=config.get("augment", False),
            img_folder="Img-Unlabeled",
            gt_folder=get_pseudo_folder(config),
            pseudo=True,
            crop_box=config.get("crop_box"),
        )
        train_set = ConcatDataset([train_set, pseudo_set])      # Labeled + pseudo-labeled images
        print(f"Training images : {len(train_set)} ({len(pseudo_set)} pseudo-labeled)")

    val_set = medical_datasets.MedicalDatasets(
        split_dir=val_root,
        img_transform=img_transform,
        mask_transform=mask_transform,
        augment=False,
        crop_box=config.get("crop_box"),
    )
    return train_set, val_set


# ==================== Training ==================== #

def run_Training(config, data_root="./data"):
    print("# ==================== Training ==================== #")
    run_name = config["run_name"]

    # Fix the seed first, before anything random (model init, shuffle, dropout)
    if config["seed"] is not None:
        utils.set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device : {device}")
    for key, value in config.items():
        print(f"{key:15s}: {value}")

    # Save the full configuration of this run next to its results
    os.makedirs("./results/configs", exist_ok=True)
    with open(f"./results/configs/{run_name}.json", "w") as f:
        json.dump(config, f, indent=4)

    # Datasets and loaders, built from the config
    train_set, val_set = get_datasets(config, data_root)
    train_loader = DataLoader(
        train_set,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"]
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"]
    )

    # Model, loss, optimizer and scheduler built from the config
    model = get_model(config).to(device)
    print(f"Number of parameters : {sum(p.numel() for p in model.parameters()):,}\n")
    loss_function = get_loss(config["loss_name"])
    optimizer = get_optimizer(
        config["optimizer_name"],
        model.parameters(),
        config["lr"],
        config.get("weight_decay", 0.0)
    )
    scheduler = get_scheduler(config.get("scheduler"), optimizer, config["num_epochs"])

    # Store values across epochs
    best_mean_dice = -1.0
    best_epoch = -1
    train_losses, val_losses, val_dices = [], [], []
    val_dices_per_class = {"RV": [], "Myo": [], "LV": []}

    os.makedirs("./results/models", exist_ok=True)
    num_epochs = config["num_epochs"]

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0

        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.squeeze(1).to(device)     # (N, 1, H, W) -> (N, H, W)

            optimizer.zero_grad()                   # Reset gradients
            outputs = model(imgs)                   # Forward pass
            loss = loss_function(outputs, masks)    # Compute loss
            loss.backward()                         # Backpropagation
            optimizer.step()                        # Update weights

            train_loss += loss.item() * imgs.size(0)

        epoch_train_loss = train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        # Validation: same loss for monitoring + Dice per class for model selection
        epoch_val_loss, dice_per_class, mean_dice, _, _ = metrics.evaluate(
            model, val_loader, loss_function, device, config["num_classes"]
        )
        val_losses.append(epoch_val_loss)
        val_dices.append(mean_dice)
        for name in val_dices_per_class:
            val_dices_per_class[name].append(dice_per_class[name])

        print(f"Epoch {epoch+1:3d}/{num_epochs} | Train Loss: {epoch_train_loss:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Dice: {mean_dice:.4f} "
              f"(RV {dice_per_class['RV']:.4f}, Myo {dice_per_class['Myo']:.4f}, LV {dice_per_class['LV']:.4f})"
              f" | lr {optimizer.param_groups[0]['lr']:.2e}")

        # Save the model when the mean val Dice improves
        if mean_dice > best_mean_dice:
            best_mean_dice = mean_dice
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"./results/models/{run_name}.pth")

        # Update the learning rate once per epoch
        if scheduler is not None:
            scheduler.step()

    print(f"\nBest epoch: {best_epoch} | Best val Dice: {best_mean_dice:.4f}")

    return train_losses, val_losses, val_dices, val_dices_per_class


# ==================== Utility test ==================== #

def find_max_batch(config, sizes=(16, 32, 64, 128, 204)):
    # Try one training step per batch size until the GPU runs out of memory (fake data, no dataset needed)
    device = torch.device("cuda")
    model = get_model(config).to(device)
    loss_function = get_loss(config["loss_name"])
    optimizer = get_optimizer(config["optimizer_name"], model.parameters(),
                              config["lr"], config.get("weight_decay", 0.0))
    model.train()

    for bs in sizes:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            imgs = torch.randn(bs, 1, 256, 256, device=device)
            masks = torch.randint(0, config["num_classes"], (bs, 256, 256), device=device)
            optimizer.zero_grad()
            loss = loss_function(model(imgs), masks)
            loss.backward()
            optimizer.step()
            print(f"batch {bs:4d}: OK  | peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        except torch.cuda.OutOfMemoryError:
            print(f"batch {bs:4d}: OUT OF MEMORY")
            break

    # Free the GPU memory used by the test
    del model, optimizer
    torch.cuda.empty_cache()