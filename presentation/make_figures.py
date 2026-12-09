"""Generate and prepare all figures for the MTI 865 presentation (LaTeX + PPTX)."""
from __future__ import annotations

import glob
import os
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive palette
NAVY = "#0F2942"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def copy_existing() -> None:
    copies = {
        "results/heart_3d/hearts_3d_ed_vs_es.png": "fig_s1_hearts_ed_es.png",
        "results/hpo/phase1_hp_sensitivity.png": "fig_s7_hpo_sens.png",
        "results/hpo/final_hpo_comparison.png": "fig_s7_hpo_comp.png",
        "results/heart_3d/val_3d_gt_vs_pred_patient001.png": "fig_s9_3d_gt_vs_pred.png",
        "results/heart_3d/hearts_3d_heartbeat_NOR_vs_DCM.gif": "fig_s9_heartbeat.gif",
    }
    for src, dst in copies.items():
        shutil.copy2(ROOT / src, FIG_DIR / dst)

    # First frame PNG of the animated GIF for LaTeX PDF compatibility
    with Image.open(ROOT / "results/heart_3d/hearts_3d_heartbeat_NOR_vs_DCM.gif") as im:
        im.seek(0)
        im.convert("RGB").save(FIG_DIR / "fig_s9_heartbeat_frame.png")


def crop_existing() -> None:
    # 1) Top 3 rows of visual_worst_hd.png (2940 x 2520)
    with Image.open(ROOT / "results/neural_postprocessing/visual_worst_hd.png") as im:
        w, h = im.size
        # Include column titles + top 3 rows cleanly
        crop = im.crop((20, 45, w - 20, int(h * 0.515)))
        crop.save(FIG_DIR / "fig_s8_worst_hd_top3.png")

    # 2) DCM, HCM, ARV rows of gradcam_by_class.png (2250 x 2250), columns 1-4 (ED, ES, GC-ED, GC-ES)
    with Image.open(ROOT / "results/classification/gradcam_by_class.png") as im:
        w, h = im.size
        # Keep rows 3, 4, 5 (DCM, HCM, ARV) with full row headers and columns 1..4
        crop = im.crop((35, int(h * 0.420), int(w * 0.785), int(h * 0.992)))
        crop.save(FIG_DIR / "fig_s12_gradcam_3cls.png")

    # 3) Bottom-right panel (t-SNE Transfer_Hybrid) + bottom legend of latent_space_pca_tsne.png (2250 x 1875)
    with Image.open(ROOT / "results/latent_space/latent_space_pca_tsne.png") as im:
        w, h = im.size
        panel = im.crop((int(w * 0.505), int(h * 0.512), int(w * 0.992), int(h * 0.958)))
        legend = im.crop((int(w * 0.18), int(h * 0.960), int(w * 0.84), h))
        # Resize legend to fit panel width cleanly
        pw, ph = panel.size
        lw, lh = legend.size
        scale = min(1.0, (pw - 20) / lw)
        legend_r = legend.resize((int(lw * scale), int(lh * scale)), Image.Resampling.LANCZOS)
        out = Image.new("RGB", (pw, ph + legend_r.size[1] + 16), "white")
        out.paste(panel, (0, 0))
        out.paste(legend_r, ((pw - legend_r.size[0]) // 2, ph + 8))
        out.save(FIG_DIR / "fig_s12_tsne_hybrid.png")


def make_s2_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.7), dpi=220)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.7)
    ax.axis("off")

    boxes = [
        (0.15, 0.55, 1.70, 1.60, LIGHT_BG, NAVY, "IRM Ciné-MR\n(ED & ES)", "256×256 px\n66 patients\n(12 annotés)"),
        (2.35, 0.40, 2.55, 1.90, "#EFF6FF", BLUE, "Tâche 1 : Segmentation", "UNetPaper32 (Inpainting\n+ Mean Teacher EMA)\n+ TTA + PostDAE + LCC"),
        (5.40, 0.55, 1.60, 1.60, "#F0FDFA", TEAL, "Masques 3D", "4 classes :\nBG, RV,\nMyo, LV"),
        (7.50, 0.40, 2.85, 1.90, "#FEF3C7", AMBER, "Tâche 2 : Diagnostic", "Transfert figé → 9 mesures\n(EF, ratios, volumes)\n→ Linear(9→5) : 87.9 %"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=NAVY)
        ax.text(x + w / 2, y + (h - 0.52) / 2, body, ha="center", va="center",
                fontsize=8.8, color=SLATE, linespacing=1.35)

    arrows = [(1.92, 2.28), (4.97, 5.33), (7.07, 7.43)]
    for x0, x1 in arrows:
        arr = FancyArrowPatch((x0, 1.35), (x1, 1.35),
                              arrowstyle="-|>,head_length=7,head_width=4.5",
                              color=NAVY, linewidth=2.2)
        ax.add_patch(arr)

    fig.tight_layout(pad=0.1)
    fig.savefig(FIG_DIR / "fig_s2_pipeline.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_s3_eda() -> None:
    # Compute real counts & bounding boxes from Data/
    meta_files = sorted(glob.glob(str(ROOT / "Data/MetaData/Info-Pat*.cfg")))
    counts = {"NOR": 0, "MINF": 0, "DCM": 0, "HCM": 0, "ARV": 0}
    alias = {"RV": "ARV"}
    for mf in meta_files:
        txt = Path(mf).read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"Group\s*:\s*(\w+)", txt)
        if m:
            grp = alias.get(m.group(1), m.group(1))
            if grp in counts:
                counts[grp] += 1

    gt_files = sorted(glob.glob(str(ROOT / "Data/train/GT/*.png")))
    widths, heights, areas_pct = [], [], []
    for gf in gt_files:
        arr = np.array(Image.open(gf))
        fg = arr > 0
        areas_pct.append(100.0 * fg.mean())
        if fg.any():
            ys, xs = np.where(fg)
            widths.append(int(xs.max() - xs.min() + 1))
            heights.append(int(ys.max() - ys.min() + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=220)

    # Panel 1: Pathology distribution
    labels = ["HCM", "NOR", "MINF", "DCM", "ARV"]
    vals = [counts[k] for k in labels]
    colors = [TEAL, BLUE, "#6366F1", AMBER, RED]
    bars = ax1.bar(labels, vals, color=colors, width=0.58, edgecolor="none", zorder=3)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.set_ylim(0, max(vals) + 4)
    ax1.set_ylabel("Nombre de patients (total = 66)")
    ax1.set_title("Répartition des 5 pathologies (ACDC)")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v}\n({100*v/66:.0f}%)",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.annotate("Classe minoritaire\n(×2 moins que HCM)", xy=(4, counts["ARV"]),
                 xytext=(2.6, 15.2), fontsize=8.5, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))

    # Panel 2: Heart bounding box vs 128x128 ROI
    ax2.scatter(widths, heights, s=26, alpha=0.72, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3,
                label=f"Coupes annotées (n={len(widths)})")
    roi = mpatches.Rectangle((0, 0), 128, 128, facecolor="#CCFBF1", edgecolor=TEAL,
                             linewidth=2.0, linestyle="--", alpha=0.35, zorder=1,
                             label="Fenêtre ROI 128×128 px")
    ax2.add_patch(roi)
    ax2.axvline(max(widths), color=AMBER, linestyle=":", linewidth=1.3, zorder=2)
    ax2.axhline(max(heights), color=AMBER, linestyle=":", linewidth=1.3, zorder=2)
    ax2.set_xlim(0, 142)
    ax2.set_ylim(0, 142)
    ax2.set_xlabel("Largeur boîte englobante du cœur (px)")
    ax2.set_ylabel("Hauteur boîte englobante du cœur (px)")
    ax2.set_title(f"Emprise du cœur dans 256×256 (moy. {np.mean(areas_pct):.1f}% px)")
    ax2.grid(linestyle="--", alpha=0.4, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(max(widths) + 3, 18, f"Max : {max(widths)}×{max(heights)} px\n100% inclus dans 128×128",
             fontsize=8.5, color=NAVY, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=TEAL, lw=1.0))
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig_s3_eda.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_s4_hd_vs_dice() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=220)
    yy, xx = np.mgrid[0:160, 0:160]
    gt = ((xx - 60) ** 2 + (yy - 80) ** 2) <= 28 ** 2
    pred_good = ((xx - 61) ** 2 + (yy - 81) ** 2) <= 27.5 ** 2
    island = ((xx - 132) ** 2 + (yy - 32) ** 2) <= 4.5 ** 2
    pred_bad = pred_good | island

    def draw_panel(ax, pred, title, dice_txt, hd_txt, bad=False):
        img = np.ones((160, 160, 3)) * 0.96
        tp = gt & pred
        fn = gt & (~pred)
        fp = (~gt) & pred
        img[tp] = [0.05, 0.58, 0.53]   # teal TP
        img[fn] = [0.15, 0.39, 0.92]   # blue FN
        img[fp] = [0.86, 0.15, 0.15]   # red FP
        ax.imshow(img, origin="upper")
        ax.set_title(title, fontsize=10.5, color=NAVY, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(RED if bad else TEAL)
            sp.set_linewidth(2.0)
        if bad:
            ax.annotate("", xy=(132, 32), xytext=(78, 59),
                        arrowprops=dict(arrowstyle="<->", color=RED, lw=2.0))
            ax.text(112, 62, "HD = 45 px !", color=RED, fontsize=9.2, fontweight="bold",
                    ha="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.9))
            ax.text(132, 17, "Petit îlot FP\n(~0.3% aire)", color=RED, fontsize=8.0,
                    fontweight="bold", ha="center")
        ax.text(80, 146, f"Dice = {dice_txt}  |  HD = {hd_txt}", ha="center", va="center",
                fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.28", fc=(RED if bad else TEAL), ec="none"))

    draw_panel(ax1, pred_good, "Prédiction propre", "0.948", "3.0 px", bad=False)
    draw_panel(ax2, pred_bad, "+ 1 petit îlot faux positif distant", "0.941 (-0.007)", "45.0 px (×15 !)", bad=True)

    handles = [
        mpatches.Patch(color=[0.05, 0.58, 0.53], label="Vrai Positif (TP)"),
        mpatches.Patch(color=[0.86, 0.15, 0.15], label="Faux Positif (FP)"),
        mpatches.Patch(color=[0.15, 0.39, 0.92], label="Faux Négatif (FN)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_DIR / "fig_s4_hd_vs_dice.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_s5_seg_progression() -> None:
    stages = [
        "1. UNet cours\n(60k, 50 ep)",
        "2. UNet cours\n(60k, 300 ep)",
        "3. UNetPaper32\n(7.8M, sans aug)",
        "4. UNetPaper32\n+ Augmentations",
        "5. + Mean Teacher\n+ PostDAE + LCC",
    ]
    scores = [0.00, 0.69, 0.86, 0.902, 0.9073]
    colors = [RED, AMBER, BLUE, "#0284C7", TEAL]
    deltas = ["Collapse\nfond", "+0.69\n(+steps)", "+0.17\n(capacité)", "+0.04\n(augment.)", "+0.005\n(HD -31%)"]

    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=220)
    x = np.arange(len(stages))
    bars = ax.bar(x, scores, width=0.58, color=colors, zorder=3)
    ax.plot(x, scores, color=NAVY, marker="o", linewidth=1.8, markersize=5, zorder=4)
    ax.set_ylim(0, 1.07)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylabel("Dice moyen validation (RV / Myo / LV)")
    ax.set_title("Progression incrémentale de la segmentation (Tâche 1)")
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (b, v, d) in enumerate(zip(bars, scores, deltas)):
        y_pos = max(v, 0.04) + 0.025
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:.3f}" if v > 0.9 else f"{v:.2f}",
                ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=NAVY)
        if i == 0:
            ax.text(b.get_x() + b.get_width() / 2, 0.16, d, ha="center", va="bottom",
                    fontsize=8.0, color=RED, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=RED, lw=0.8))
        else:
            ax.text(b.get_x() + b.get_width() / 2, v / 2, d, ha="center", va="center",
                    fontsize=7.8, color="white", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_s5_seg_progression.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_s6_semisup() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 3.2), dpi=220)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    # Stage 1 box
    r1 = FancyBboxPatch((0.15, 0.55), 2.85, 2.15, boxstyle="round,pad=0.06,rounding_size=0.14",
                        fc="#EFF6FF", ec=BLUE, lw=2.0)
    ax.add_patch(r1)
    ax.text(1.57, 2.38, "Étape 1 : Inpainting (SSL)", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=NAVY)
    ax.text(1.57, 1.40, "• 1 208 images (204 + 1 004)\n• Masquage aléatoire 50 ep\n• Perte L1 (90 % zones masquées)\n→ Warm-start anti-collapse",
            ha="center", va="center", fontsize=8.4, color=SLATE, linespacing=1.4)

    # Arrow stage 1 -> stage 2
    ax.add_patch(FancyArrowPatch((3.08, 1.62), (3.72, 1.62),
                                 arrowstyle="-|>,head_length=7,head_width=4.5", color=NAVY, lw=2.2))
    ax.text(3.40, 2.02, "Poids\ninitiaux", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)

    # Stage 2 outer container
    r2 = FancyBboxPatch((3.80, 0.20), 6.05, 2.80, boxstyle="round,pad=0.06,rounding_size=0.14",
                        fc="#F0FDFA", ec=TEAL, lw=2.0)
    ax.add_patch(r2)
    ax.text(6.82, 2.75, "Étape 2 : Mean Teacher Semi-Supervisé (200 ep, AMP + CosineLR)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)

    # Student box
    rs = FancyBboxPatch((4.10, 1.56), 2.45, 0.88, boxstyle="round,pad=0.05,rounding_size=0.10",
                        fc="white", ec=BLUE, lw=1.6)
    ax.add_patch(rs)
    ax.text(5.32, 2.00, "Student (UNetPaper32)\nVue perturbée (bruit + aug)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY)

    # Teacher box
    rt = FancyBboxPatch((4.10, 0.36), 2.45, 0.84, boxstyle="round,pad=0.05,rounding_size=0.10",
                        fc="white", ec=TEAL, lw=1.6)
    ax.add_patch(rt)
    ax.text(5.32, 0.78, "Teacher (EMA α = 0.99)\nVue propre (sans gradient)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY)

    # EMA arrow
    ax.add_patch(FancyArrowPatch((5.32, 1.50), (5.32, 1.25),
                                 arrowstyle="-|>,head_length=5,head_width=3.5", color=TEAL, lw=1.8, linestyle="--"))
    ax.text(5.48, 1.38, "EMA", fontsize=7.8, color=TEAL, fontweight="bold", va="center")

    # Losses box
    rl = FancyBboxPatch((7.15, 0.55), 2.48, 1.85, boxstyle="round,pad=0.05,rounding_size=0.10",
                        fc="#FEF3C7", ec=AMBER, lw=1.6)
    ax.add_patch(rl)
    ax.text(8.39, 2.10, "Loss totale", ha="center", va="center", fontsize=9.4, fontweight="bold", color=NAVY)
    ax.text(8.39, 1.28, "L_sup (204 annotées)\nFocalCEDice\n+\nλ(t) · MSE_cons (1004)\n(rampe sigmoïde 30 ep,\nλ_max = 10)",
            ha="center", va="center", fontsize=8.0, color=SLATE, linespacing=1.28)

    ax.add_patch(FancyArrowPatch((6.60, 1.96), (7.12, 1.75),
                                 arrowstyle="-|>,head_length=6,head_width=3.8", color=NAVY, lw=1.7))
    ax.add_patch(FancyArrowPatch((6.60, 0.84), (7.12, 1.05),
                                 arrowstyle="-|>,head_length=6,head_width=3.8", color=TEAL, lw=1.7))

    fig.tight_layout(pad=0.1)
    fig.savefig(FIG_DIR / "fig_s6_semisup.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_s10_cls_progression() -> None:
    approaches = [
        "1. Encodeur gelé\n(down4 seul)",
        "2. U-Net complet gelé\n(up4) / Transfer_CNN",
        "3. Fine-tuning partiel\n(up3 + up4)",
        "4. Transfer_Hybrid\n(CNN + 14 biomarqueurs)",
        "5. Modèle final livré\n9 mesures → Linear(9→5)",
    ]
    acc = [57.6, 72.7, 77.3, 86.4, 87.9]
    f1 = [54.5, 73.3, 76.8, 85.8, 87.2]
    colors = [MUTED, BLUE, "#0284C7", AMBER, TEAL]

    fig, ax = plt.subplots(figsize=(7.8, 4.1), dpi=220)
    y = np.arange(len(approaches))
    h = 0.36
    b1 = ax.barh(y + h / 2, acc, height=h, color=colors, label="Accuracy (%)", zorder=3)
    b2 = ax.barh(y - h / 2, f1, height=h, color=colors, alpha=0.45, hatch="//", edgecolor=NAVY,
                 linewidth=0.6, label="Macro-F1 (%)", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(approaches, fontsize=8.8)
    ax.set_xlim(0, 102)
    ax.set_xlabel("Score 5-fold CV stratifiée (66 patients, dernière époque, %)")
    ax.set_title("Progression des stratégies de transfert (Tâche 2)")
    ax.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(b1, acc):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                va="center", ha="left", fontsize=9.0, fontweight="bold", color=NAVY)
    for bar, val in zip(b2, f1):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                va="center", ha="left", fontsize=8.2, color=SLATE)

    ax.legend(loc="lower right", fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_s10_cls_progression.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_s11_cm_and_weights() -> None:
    classes = ["NOR", "MINF", "DCM", "HCM", "ARV"]
    # Exact 5-fold CV confusion matrix reconstructed from dylan:classification/classification_mesures.ipynb Cell 18
    cm = np.array([
        [13,  0,  0,  1,  1],  # NOR  (15)
        [ 0, 13,  1,  1,  0],  # MINF (15)
        [ 0,  1, 11,  0,  0],  # DCM  (12)
        [ 1,  0,  0, 15,  0],  # HCM  (16)
        [ 1,  1,  0,  0,  6],  # ARV  (8)
    ])

    ckpt = torch.load(ROOT / "rendu_final/checkpoints/cls_final_model.pth", map_location="cpu", weights_only=False)
    W = ckpt["weights"]["weight"].detach().cpu().numpy()  # (5, 9)
    measures = ckpt["measure_names"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel 1: Confusion Matrix
    im1 = ax1.imshow(cm, cmap="Blues", vmin=0, vmax=16)
    ax1.set_xticks(range(5))
    ax1.set_yticks(range(5))
    ax1.set_xticklabels(classes, fontweight="bold")
    ax1.set_yticklabels(classes, fontweight="bold")
    ax1.set_xlabel("Classe prédite")
    ax1.set_ylabel("Classe réelle")
    ax1.set_title("Matrice de confusion 5-fold CV\nAcc = 87.9 % (58/66) | Macro-F1 = 87.2 %")
    for i in range(5):
        for j in range(5):
            val = cm[i, j]
            ax1.text(j, i, str(val), ha="center", va="center",
                     fontsize=10.5, fontweight="bold" if i == j else "normal",
                     color="white" if val >= 9 else NAVY)

    # Panel 2: Linear weights heatmap (explainability!)
    vmax = float(np.abs(W).max())
    im2 = ax2.imshow(W, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_xticks(range(len(measures)))
    ax2.set_xticklabels(measures, rotation=32, ha="right", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(range(5))
    ax2.set_yticklabels(classes, fontweight="bold")
    ax2.set_title("Poids de Linear(9 → 5) (modèle 100 % explicable)")
    for i in range(5):
        for j in range(len(measures)):
            v = W[i, j]
            ax2.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.6,
                     color="white" if abs(v) > 0.55 * vmax else NAVY,
                     fontweight="bold" if abs(v) > 0.45 * vmax else "normal")
    cbar = fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.03)
    cbar.set_label("Poids normalisé", fontsize=8.5)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig_s11_cm_and_weights.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    copy_existing()
    crop_existing()
    make_s2_pipeline()
    make_s3_eda()
    make_s4_hd_vs_dice()
    make_s5_seg_progression()
    make_s6_semisup()
    make_s10_cls_progression()
    make_s11_cm_and_weights()
    files = sorted(FIG_DIR.glob("*"))
    print(f"Generated {len(files)} figures in {FIG_DIR}:")
    for f in files:
        print(f"  - {f.name} ({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
