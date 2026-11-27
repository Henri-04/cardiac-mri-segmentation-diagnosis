import torch

# Class IDs in the masks (standard ACDC labels)
CLASS_NAMES = {1: "RV", 2: "Myo", 3: "LV"}


def evaluate(model, loader, loss_function, device, num_classes=4):
    model.eval()

    total_loss = 0.0
    intersection = torch.zeros(num_classes)
    total = torch.zeros(num_classes)

    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.squeeze(1).to(device)

            outputs = model(imgs)

            # Loss: kept to monitor training with the same loss the model trains on
            loss = loss_function(outputs, masks)
            total_loss += loss.item() * imgs.size(0)

            # Hard predictions: one class per pixel
            preds = torch.argmax(outputs, dim=1)

            # Accumulate intersection and total for each class over the whole dataset
            for c in range(num_classes):
                pred_c = (preds == c)
                gt_c = (masks == c)
                intersection[c] += (pred_c & gt_c).sum().item()
                total[c] += pred_c.sum().item() + gt_c.sum().item()

    avg_loss = total_loss / len(loader.dataset)

    # Dice per class over the whole dataset
    eps = 1e-8 # Avoid 0/0 if a class never appears
    dice = (2 * intersection + eps) / (total + eps)

    # IoU per class: |P ∩ G| / |P ∪ G|, with |P ∪ G| = |P| + |G| - |P ∩ G| = total - intersection
    iou = (intersection + eps) / (total - intersection + eps)

    # Keep foreground classes only (RV, Myo, LV) and their mean
    dice_per_class = {name: dice[c].item() for c, name in CLASS_NAMES.items()}
    mean_dice = sum(dice_per_class.values()) / len(dice_per_class)
    iou_per_class = {name: iou[c].item() for c, name in CLASS_NAMES.items()}
    mean_iou = sum(iou_per_class.values()) / len(iou_per_class)

    return avg_loss, dice_per_class, mean_dice, iou_per_class, mean_iou