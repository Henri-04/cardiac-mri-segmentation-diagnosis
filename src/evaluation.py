import os
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from . import metrics, plots, training, cropping

# Suffix added to run_name in summary.csv for each post-processing mode
PP_SUFFIX = {None: "", "all": "_pp", "largest": "_ppL", "fill": "_ppF", "heart": "_ppH",
             "heart_fill": "_ppHF", "heart_size": "_ppHS"}

def evaluate_model(config, summary_path="./results/summary.csv", data_root="./data",
                   indices=(5, 20, 40, 60), save_figures=True, postprocess=None):
    # Reload the best checkpoint of a run, compute its val Dice per class, store it in summary.csv,
    # and save the predictions (4 displayed in the notebook + all val images as PNGs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Validation set built from the config (never augmented)
    _, val_dataset = training.get_datasets(config, data_root)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    model = training.get_model(config).to(device)
    model.load_state_dict(torch.load(f"./results/models/{config['run_name']}.pth", map_location=device))

    if config.get("crop_box"):
        # Crop model: evaluate on the FULL val images (same metrics as the other runs)
        _, val_dataset = training.get_datasets({**config, "crop_box": None}, data_root)
        val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)
        model = cropping.CenterCropModel(model, config["crop_box"]).to(device)

    val_loss, dice_per_class, mean_dice, iou_per_class, mean_iou = metrics.evaluate(
        model,
        val_loader,
        # training.get_loss(config["loss_name"]),
        training.get_loss(config.get("eval_loss_name", config["loss_name"])),
        device,
        config["num_classes"],
        postprocess=postprocess
    )

    # Hausdorff distances (in pixels), on the same model and val set
    hd_per_class, mean_hd, hd95_per_class, mean_hd95, missed = metrics.hausdorff(model, val_loader, device, postprocess=postprocess)

    # Best epoch and last-10 mean read from the saved curves (not available for runs trained elsewhere)
    curves_path = f"./results/curves/{config['run_name']}.npz"
    if os.path.exists(curves_path):
        curves = np.load(curves_path)
        best_epoch = int(np.argmax(curves["val_dices"])) + 1
        last10 = curves["val_dices"][-10:]                # Mean val Dice of the last 10 epochs (robust metric)
    else:
        best_epoch, last10 = "", None

    # # Best epoch and last-10 mean read from the saved curves
    # curves = np.load(f"./results/curves/{config['run_name']}.npz")
    # best_epoch = int(np.argmax(curves["val_dices"])) + 1
    # last10 = curves["val_dices"][-10:]                    # Mean val Dice of the last 10 epochs (robust metric)

    # One row per run: what was tested + the results
    row = {
        "run_name": config["run_name"] + PP_SUFFIX[postprocess],
        "model": config["model_name"],
        "base_channels": config.get("base_channels", "") if config["model_name"] == "UNetPaper" else "",
        "encoder": f"{config['encoder_name']}_{config.get('encoder_weights') or 'scratch'}" if config["model_name"] == "ResNetUNet" else "",
        "crop": str(config["crop_box"]) if config.get("crop_box") else "",
        "augment": config.get("augment", False),
        "loss": config["loss_name"],
        "optimizer": config["optimizer_name"],
        "lr": config["lr"],
        "weight_decay": config.get("weight_decay", 0.0),
        "scheduler": config.get("scheduler") or "",
        "num_epochs": config["num_epochs"],
        "best_epoch": best_epoch,
        "dice_RV": round(dice_per_class["RV"], 4),
        "dice_Myo": round(dice_per_class["Myo"], 4),
        "dice_LV": round(dice_per_class["LV"], 4),
        "dice_mean": round(mean_dice, 4),
        # "dice_last10_mean": round(float(last10.mean()), 4),
        # "dice_last10_std": round(float(last10.std()), 4),
        "dice_last10_mean": round(float(last10.mean()), 4) if last10 is not None else "",
        "dice_last10_std": round(float(last10.std()), 4) if last10 is not None else "",
        "iou_RV": round(iou_per_class["RV"], 4),
        "iou_Myo": round(iou_per_class["Myo"], 4),
        "iou_LV": round(iou_per_class["LV"], 4),
        "iou_mean": round(mean_iou, 4),
        "hd_RV": round(hd_per_class["RV"], 2),
        "hd_Myo": round(hd_per_class["Myo"], 2),
        "hd_LV": round(hd_per_class["LV"], 2),
        "hd_mean": round(mean_hd, 2),
        "hd95_RV": round(hd95_per_class["RV"], 2),
        "hd95_Myo": round(hd95_per_class["Myo"], 2),
        "hd95_LV": round(hd95_per_class["LV"], 2),
        "hd95_mean": round(mean_hd95, 2),
        "hd_missed": sum(missed.values()),
        "pseudo_teacher": config.get("pseudo_teacher") or "",
        "pseudo_threshold": config.get("pseudo_threshold", "") if config.get("pseudo_teacher") else "",
        "semi_method": config.get("semi_method") or "",
        "postprocess": postprocess or "",
    }

    # Read existing rows (if any), replace the row of this run, rewrite the file
    rows = {}
    if os.path.exists(summary_path):
        with open(summary_path, newline="") as f:
            rows = {r["run_name"]: r for r in csv.DictReader(f)}
    rows[row["run_name"]] = row                          # Re-evaluating a run overwrites its row

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()), restval="")
        writer.writeheader()
        writer.writerows(rows.values())

    print(f"{row['run_name']} | best epoch {best_epoch} | Dice {mean_dice:.4f} | IoU {mean_iou:.4f} | "
          f"HD {mean_hd:.2f} px | HD95 {mean_hd95:.2f} px | missed {sum(missed.values())}")

    if save_figures:
        # 4 images displayed in the notebook (+ saved as one figure)
        plots.save_predictions(model, val_dataset, indices=list(indices), run_name=config["run_name"], device=device)
        # Every val image saved as its own PNG (nothing displayed)
        plots.save_all_predictions(model, val_dataset, run_name=config["run_name"], device=device)
    
    return row