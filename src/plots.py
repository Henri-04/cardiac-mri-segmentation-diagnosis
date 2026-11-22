import os
import matplotlib.pyplot as plt


def plot_curves(train_losses, val_losses, val_dices, run_name,
                save_dir="./results/plots", ref_losses=None):

    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)  # Epochs start at 1, not 0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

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

    # ---------------- Right: val Dice ---------------- #
    best_epoch = max(epochs, key=lambda e: val_dices[e - 1])  # Epoch with the highest val Dice
    axes[1].plot(epochs, val_dices, label="Val Dice (mean RV, Myo, LV)", color="blue")
    axes[1].axvline(best_epoch, linestyle="--", color="gray",
                    label=f"Best epoch {best_epoch} ({val_dices[best_epoch - 1]:.3f})")
    axes[1].set_title("Validation Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0, 1)  # Dice is always between 0 and 1
    axes[1].legend()

    fig.suptitle(run_name)
    fig.tight_layout()

    save_path = os.path.join(save_dir, f"{run_name}_curves.png")
    fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)

    return save_path