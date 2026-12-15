import os
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import metrics, plots, training


def evaluate_model(config, summary_path="./results/summary.csv", data_root="./data",
                   indices=(5, 20, 40, 60), save_figures=True):
    # Reload the best checkpoint of a run, compute its val Dice per class, store it in summary.csv,
    # and save the predictions (4 displayed in the notebook + all val images as PNGs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Validation set built from the config (never augmented)
    _, val_dataset = training.get_datasets(config, data_root)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    model = training.get_model(config).to(device)
    model.load_state_dict(torch.load(f"./results/models/{config['run_name']}.pth", map_location=device))

    val_loss, dice_per_class, mean_dice, iou_per_class, mean_iou = metrics.evaluate(
        model,
        val_loader,
        training.get_loss(config["loss_name"]),
        device,
        config["num_classes"]
    )

    # Hausdorff distances (in pixels), on the same model and val set
    hd_per_class, mean_hd, hd95_per_class, mean_hd95, missed = metrics.hausdorff(model, val_loader, device)

    # Best epoch and last-10 mean read from the saved curves
    curves = np.load(f"./results/curves/{config['run_name']}.npz")
    best_epoch = int(np.argmax(curves["val_dices"])) + 1
    last10 = curves["val_dices"][-10:]                    # Mean val Dice of the last 10 epochs (robust metric)

    # One row per run: what was tested + the results
    row = {
        "run_name": config["run_name"],
        "model": config["model_name"],
        "base_channels": config.get("base_channels", "") if config["model_name"] == "UNetPaper" else "",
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
        "dice_last10_mean": round(float(last10.mean()), 4),
        "dice_last10_std": round(float(last10.std()), 4),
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
    }

    # Read existing rows (if any), replace the row of this run, rewrite the file
    rows = {}
    if os.path.exists(summary_path):
        with open(summary_path, newline="") as f:
            rows = {r["run_name"]: r for r in csv.DictReader(f)}
    rows[config["run_name"]] = row                       # Re-evaluating a run overwrites its row

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()), restval="")
        writer.writeheader()
        writer.writerows(rows.values())

    print(f"{config['run_name']} | best epoch {best_epoch} | Dice {mean_dice:.4f} | IoU {mean_iou:.4f} | "
          f"HD {mean_hd:.2f} px | HD95 {mean_hd95:.2f} px | missed {sum(missed.values())}")

    if save_figures:
        # 4 images displayed in the notebook (+ saved as one figure)
        plots.save_predictions(model, val_dataset, indices=list(indices), run_name=config["run_name"], device=device)
        # Every val image saved as its own PNG (nothing displayed)
        plots.save_all_predictions(model, val_dataset, run_name=config["run_name"], device=device)
    
    return row


def evaluate_masks(preds, gts, num_classes=4):
    """Calcule Dice, IoU (globaux) et HD, HD95, ASD, missed (par image) sur des listes de masques."""
    class_names = metrics.CLASS_NAMES  # {1: "RV", 2: "Myo", 3: "LV"}
    intersection = np.zeros(num_classes, dtype=np.float64)
    total = np.zeros(num_classes, dtype=np.float64)

    hd = {name: [] for name in class_names.values()}
    hd95 = {name: [] for name in class_names.values()}
    asd = {name: [] for name in class_names.values()}
    missed = {name: 0 for name in class_names.values()}

    for pred, gt in zip(preds, gts):
        for c in range(num_classes):
            p_c, g_c = (pred == c), (gt == c)
            intersection[c] += np.logical_and(p_c, g_c).sum()
            total[c] += p_c.sum() + g_c.sum()

        for c, name in class_names.items():
            p, g = (pred == c), (gt == c)
            if not p.any() and not g.any():
                continue
            if not p.any() or not g.any():
                missed[name] += 1
                continue
            d = metrics._surface_distances(p, g)
            hd[name].append(float(d.max()))
            hd95[name].append(float(np.percentile(d, 95)))
            asd[name].append(float(d.mean()))

    eps = 1e-8
    dice = (2.0 * intersection + eps) / (total + eps)
    iou = (intersection + eps) / (total - intersection + eps)

    row = {}
    for c, name in class_names.items():
        row[f"Dice_{name}"] = float(dice[c])
        row[f"IoU_{name}"] = float(iou[c])
        row[f"HD_{name}"] = float(np.mean(hd[name])) if hd[name] else float("nan")
        row[f"HD95_{name}"] = float(np.mean(hd95[name])) if hd95[name] else float("nan")
        row[f"ASD_{name}"] = float(np.mean(asd[name])) if asd[name] else float("nan")
        row[f"Missed_{name}"] = missed[name]

    names = list(class_names.values())
    row["Dice_mean"] = float(np.mean([row[f"Dice_{n}"] for n in names]))
    row["IoU_mean"] = float(np.mean([row[f"IoU_{n}"] for n in names]))
    row["HD_mean"] = float(np.nanmean([row[f"HD_{n}"] for n in names]))
    row["HD95_mean"] = float(np.nanmean([row[f"HD95_{n}"] for n in names]))
    row["ASD_mean"] = float(np.nanmean([row[f"ASD_{n}"] for n in names]))
    row["Missed_total"] = int(sum(missed.values()))
    return row


def build_comparison_tables(rows, index_col="Method", baseline_name=None):
    """Construit (summary_df, detailed_df) avec les gains Δ par rapport à la baseline."""
    import pandas as pd

    detailed_df = pd.DataFrame(rows).set_index(index_col)
    cols = [c for c in ["Dice_mean", "IoU_mean", "HD_mean", "HD95_mean", "ASD_mean", "Missed_total", "ms_per_img"]
            if c in detailed_df.columns]
    summary_df = detailed_df[cols].copy()

    if baseline_name is not None and baseline_name in detailed_df.index:
        base = detailed_df.loc[baseline_name]
        summary_df["ΔDice"] = summary_df["Dice_mean"] - base["Dice_mean"]
        summary_df["ΔIoU"] = summary_df["IoU_mean"] - base["IoU_mean"]
        summary_df["ΔHD"] = summary_df["HD_mean"] - base["HD_mean"]
        summary_df["ΔHD95"] = summary_df["HD95_mean"] - base["HD95_mean"]
        summary_df["ΔASD"] = summary_df["ASD_mean"] - base["ASD_mean"]

    return summary_df, detailed_df