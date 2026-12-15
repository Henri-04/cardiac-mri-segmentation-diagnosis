import os
import matplotlib.pyplot as plt
import torch

def plot_curves(train_losses, val_losses, val_dices, run_name, save_dir="./results/plots", ref_losses=None, val_ious=None):

    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)  # Epochs start at 1, not 0

    ncols = 3 if val_ious is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4))

    # ---------------- Left: train & val loss ---------------- #
    axes[0].plot(epochs, train_losses, label="Train loss", color="red")
    axes[0].plot(epochs, val_losses, label="Val loss", color="green")
    if ref_losses is not None:
        for label, value in ref_losses.items():
            axes[0].axhline(value, linestyle="--", linewidth=1, label=label)
    axes[0].set_title("Training & validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # ---------------- Middle: val Dice ---------------- #
    best_epoch = max(epochs, key=lambda e: val_dices[e - 1])  # Epoch with the highest val Dice
    axes[1].plot(epochs, val_dices, label="Val Dice (mean RV, Myo, LV)", color="blue")
    axes[1].axvline(best_epoch, linestyle="--", color="gray",
                    label=f"Best epoch {best_epoch} ({val_dices[best_epoch - 1]:.3f})")
    axes[1].set_title("Validation Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0, 1)  # Dice is always between 0 and 1
    axes[1].legend()

    # ---------------- Right (optional): val IoU ---------------- #
    if val_ious is not None:
        best_iou_epoch = max(epochs, key=lambda e: val_ious[e - 1])
        axes[2].plot(epochs, val_ious, label="Val IoU (mean RV, Myo, LV)", color="purple")
        axes[2].axvline(best_iou_epoch, linestyle="--", color="gray",
                        label=f"Best epoch {best_iou_epoch} ({val_ious[best_iou_epoch - 1]:.3f})")
        axes[2].set_title("Validation IoU")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("IoU")
        axes[2].set_ylim(0, 1)  # IoU is always between 0 and 1
        axes[2].legend()

    fig.suptitle(run_name)
    fig.tight_layout()

    save_path = os.path.join(save_dir, f"{run_name}_curves.png")
    fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)

    return save_path

def save_predictions(model, dataset, indices, run_name, device, save_dir="./results/predictions"):

    os.makedirs(save_dir, exist_ok=True)
    class_names = ["BG", "RV", "Myo", "LV"]

    model.eval()
    fig, axes = plt.subplots(len(indices), 3, figsize=(9, 3 * len(indices)))

    with torch.no_grad():
        for r, k in enumerate(indices):
            img, gt = dataset[k]
            gt = gt.squeeze(0)

            logits = model(img.unsqueeze(0).to(device))
            pred = torch.argmax(logits, dim=1)[0].cpu()

            name = dataset.filenames[k]
            count_gt = torch.bincount(gt.flatten(), minlength=4).tolist()
            count_pred = torch.bincount(pred.flatten(), minlength=4).tolist()
            print(name)
            print("  GT   :", dict(zip(class_names, count_gt)))
            print("  Pred :", dict(zip(class_names, count_pred)))

            axes[r, 0].imshow(img[img.shape[0] // 2], cmap="gray")
            axes[r, 1].imshow(gt, cmap="viridis", vmin=0, vmax=3)
            axes[r, 2].imshow(pred, cmap="viridis", vmin=0, vmax=3)
            axes[r, 0].set_title(name, fontsize=8)
            axes[r, 1].set_title("Ground truth")
            axes[r, 2].set_title("Prediction")
            for c in range(3):
                axes[r, c].axis("off")

    fig.suptitle(run_name)
    fig.tight_layout()
    save_path = os.path.join(save_dir, f"{run_name}_predictions.png")
    fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)

    return save_path


def save_all_predictions(model, dataset, run_name, device, save_dir="./results/predictions"):
    
    run_dir = os.path.join(save_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    model.eval()

    with torch.no_grad():
        for k in range(len(dataset)):
            img, gt = dataset[k]
            gt = gt.squeeze(0)

            logits = model(img.unsqueeze(0).to(device))
            pred = torch.argmax(logits, dim=1)[0].cpu()

            name = dataset.filenames[k]

            fig, axes = plt.subplots(1, 3, figsize=(9, 3))
            axes[0].imshow(img[img.shape[0] // 2], cmap="gray")
            axes[1].imshow(gt, cmap="viridis", vmin=0, vmax=3)
            axes[2].imshow(pred, cmap="viridis", vmin=0, vmax=3)
            axes[0].set_title(name, fontsize=8)
            axes[1].set_title("Ground truth")
            axes[2].set_title("Prediction")
            for c in range(3):
                axes[c].axis("off")
            fig.tight_layout()

            fig.savefig(os.path.join(run_dir, name), dpi=100)
            plt.close(fig)

    print(f"{len(dataset)} predictions saved in {run_dir}")

    return run_dir