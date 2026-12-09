"""Generate publication-grade 3D isometric conv-block architecture diagrams
for the MTI 865 cardiac MRI project:
  1. arch_1_unet_paper32       : UNetPaper32 (7.76M params)
  2. arch_2_mean_teacher       : Mean Teacher (Student + EMA Teacher + Inpainting)
  3. arch_3_unet_postproc      : UNetPaper32 + TTA + PostDAE_MaskOnly (483k) + LCC

Outputs both 300 DPI PNG and vector SVG in presentation/figures/architectures/.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch, Circle
import matplotlib.colors as mcolors
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures" / "architectures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive palette
NAVY = "#0F2942"
BLUE = "#2563EB"
SKY = "#0284C7"
TEAL = "#0D9488"
MINT = "#5EEAD4"
AMBER = "#D97706"
RED = "#DC2626"
PURPLE = "#7C3AED"
SLATE = "#334155"
MUTED = "#64748B"
GRAY_SLAB = "#94A3B8"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def shade(hex_color: str, factor: float) -> tuple[float, float, float]:
    """Lighten (factor > 1) or darken (factor < 1) a hex color."""
    r, g, b = mcolors.to_rgb(hex_color)
    if factor >= 1.0:
        t = min(1.0, factor - 1.0)
        return (r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t)
    return (r * factor, g * factor, b * factor)


def draw_3d_box(
    ax,
    x: float,
    yc: float,
    w: float,
    h: float,
    depth: float,
    color: str,
    alpha: float = 0.96,
    edgecolor: str = "#0F172A",
    lw: float = 0.85,
    dx_ratio: float = 0.55,
    dy_ratio: float = 0.42,
    zorder: int = 5,
    n_slabs: int = 1,
) -> dict[str, float]:
    """Draw a 3D isometric convolutional block centered vertically at yc, starting at x.

    If n_slabs > 1, draws internal split lines along width to visually depict stacked conv layers
    (e.g. DoubleConv = 2 stacked Conv 3x3 + BN + ReLU slabs).
    Returns anchor coordinates (left, right, top, bottom, mid_x, mid_y, right_front).
    """
    y0 = yc - h / 2.0
    dx = depth * dx_ratio
    dy = depth * dy_ratio

    front_col = shade(color, 1.0)
    top_col = shade(color, 1.32)
    side_col = shade(color, 0.72)

    # Front face
    front = [(x, y0), (x + w, y0), (x + w, y0 + h), (x, y0 + h)]
    # Top face
    top = [(x, y0 + h), (x + w, y0 + h), (x + w + dx, y0 + h + dy), (x + dx, y0 + h + dy)]
    # Right side face
    side = [(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y0 + h + dy), (x + w, y0 + h)]

    ax.add_patch(Polygon(top, closed=True, facecolor=top_col, edgecolor=edgecolor, linewidth=lw, alpha=alpha, zorder=zorder))
    ax.add_patch(Polygon(side, closed=True, facecolor=side_col, edgecolor=edgecolor, linewidth=lw, alpha=alpha, zorder=zorder))
    ax.add_patch(Polygon(front, closed=True, facecolor=front_col, edgecolor=edgecolor, linewidth=lw, alpha=alpha, zorder=zorder))

    if n_slabs > 1:
        for k in range(1, n_slabs):
            xs = x + w * (k / n_slabs)
            ax.plot([xs, xs], [y0, y0 + h], color=edgecolor, lw=lw * 0.85, alpha=0.85, zorder=zorder + 1)
            ax.plot([xs, xs + dx], [y0 + h, y0 + h + dy], color=edgecolor, lw=lw * 0.85, alpha=0.85, zorder=zorder + 1)

    return {
        "left": x,
        "right": x + w + dx,
        "right_front": x + w,
        "bottom": y0,
        "top": y0 + h + dy,
        "top_front": y0 + h,
        "mid_x": x + w / 2.0,
        "mid_x_top": x + w / 2.0 + dx / 2.0,
        "mid_y": yc,
    }


def draw_arrow(ax, p0, p1, color=NAVY, lw=1.6, ls="-", rad=0.0, zorder=12, head=6.0):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle=f"-|>,head_length={head},head_width={head * 0.62}",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_legend_chip(ax, x: float, y: float, color: str, label: str, n_slabs: int = 1, fontsize: float = 8.4):
    draw_3d_box(ax, x, y, w=0.34, h=0.26, depth=0.16, color=color, lw=0.65, n_slabs=n_slabs, zorder=10)
    ax.text(x + 0.50, y + 0.02, label, va="center", ha="left", fontsize=fontsize, color=SLATE, fontweight="bold")


# ==============================================================================
# FIGURE 1 — UNetPaper32 (7.76 M paramètres)
# ==============================================================================
def make_arch_1_unet() -> None:
    fig, ax = plt.subplots(figsize=(14.8, 7.3), dpi=300)
    ax.set_xlim(-0.3, 17.85)
    ax.set_ylim(-1.65, 7.68)
    ax.axis("off")

    # Title banner
    ax.text(8.75, 7.32, "Architecture UNetPaper32 — Segmentation cardiaque 2D (7,76 M paramètres)",
            ha="center", va="center", fontsize=14.8, fontweight="bold", color=NAVY)
    ax.text(8.75, 6.94, "Ronneberger et al. (2015) avec padding = 1, BatchNorm2d et base_channels = 32  |  Entrée : 1 × 256 × 256  →  Sortie : 4 × 256 × 256",
            ha="center", va="center", fontsize=9.6, color=MUTED)

    # Symmetric U-shape coordinates
    enc_specs = [
        ("inc",   1.20, 5.18, 0.54, 2.02, 0.50, "32",  "256×256"),
        ("down1", 2.75, 3.85, 0.70, 1.64, 0.46, "64",  "128×128"),
        ("down2", 4.45, 2.60, 0.88, 1.28, 0.42, "128", "64×64"),
        ("down3", 6.25, 1.48, 1.08, 0.96, 0.38, "256", "32×32"),
    ]
    bot_spec = ("down4 (Bottleneck)", 8.05, 0.35, 1.38, 0.76, 0.36, "512", "16×16")

    dec_specs = [
        ("up1", 10.25, 1.48, 0.42, 0.96, 0.96, 0.38, "256", "32×32"),
        ("up2", 12.25, 2.60, 0.36, 0.78, 1.28, 0.42, "128", "64×64"),
        ("up3", 14.00, 3.85, 0.30, 0.64, 1.64, 0.46, "64",  "128×128"),
        ("up4", 15.55, 5.18, 0.26, 0.50, 2.02, 0.50, "32",  "256×256"),
    ]

    # Input MRI slice
    inp = draw_3d_box(ax, 0.05, 5.18, w=0.22, h=2.02, depth=0.50, color=GRAY_SLAB, n_slabs=1, zorder=6)
    ax.text(inp["mid_x"] + 0.08, inp["top"] + 0.16, "IRM\n1×256²", ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=SLATE)

    # Draw Encoder blocks
    enc_boxes = []
    for i, (name, x, yc, w, h, depth, ch, res) in enumerate(enc_specs):
        b = draw_3d_box(ax, x, yc, w, h, depth, color=BLUE, n_slabs=2, zorder=6 + i)
        enc_boxes.append(b)
        ax.text(b["mid_x_top"], b["top"] + 0.12, f"{ch} × {res}", ha="center", va="bottom",
                fontsize=8.4, fontweight="bold", color=NAVY)
        ax.text(b["mid_x"], b["bottom"] - 0.14, name, ha="center", va="top",
                fontsize=8.1, color=BLUE, fontweight="bold")
        if i == 0:
            draw_arrow(ax, (inp["right"] + 0.04, yc), (b["left"] - 0.06, yc), color=NAVY, lw=1.6)
        else:
            prev = enc_boxes[i - 1]
            px0, py0 = prev["mid_x"], prev["bottom"] - 0.38
            px1, py1 = b["left"] - 0.08, yc
            draw_arrow(ax, (px0, py0), (px1, py1), color=RED, lw=1.9, rad=0.20)
            ax.text((px0 + px1) / 2.0 - 0.22, (py0 + py1) / 2.0 - 0.34, "MaxPool 2×2",
                    ha="center", va="center", fontsize=7.0, color=RED, fontweight="bold", zorder=20,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec=RED, lw=0.6))

    # Bottleneck
    bname, bx, byc, bw, bh, bdep, bch, bres = bot_spec
    bot = draw_3d_box(ax, bx, byc, bw, bh, bdep, color=NAVY, n_slabs=2, zorder=10)
    ax.text(bot["mid_x_top"], bot["top"] + 0.11, f"{bch} × {bres}", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(bot["mid_x"] + 0.10, bot["bottom"] - 0.17, "down4 (Bottleneck — 512 canaux)",
            ha="center", va="top", fontsize=8.4, fontweight="bold", color=NAVY)

    # Arrow down3 -> bottleneck
    prev = enc_boxes[-1]
    draw_arrow(ax, (prev["mid_x"], prev["bottom"] - 0.38), (bot["left"] - 0.08, byc), color=RED, lw=1.9, rad=0.20)
    ax.text(prev["mid_x"] + 0.05, (prev["bottom"] - 0.38 + byc) / 2.0 - 0.30, "MaxPool 2×2",
            ha="center", va="center", fontsize=7.0, color=RED, fontweight="bold", zorder=20,
            bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec=RED, lw=0.6))

    # Draw Decoder blocks (symmetrical ascending staircase)
    dec_boxes = []
    for i, (name, x, yc, ws, wc, h, depth, ch, res) in enumerate(dec_specs):
        bs = draw_3d_box(ax, x, yc, ws, h, depth, color=MINT, n_slabs=1, zorder=8 + i)
        bc = draw_3d_box(ax, x + ws + 0.06, yc, wc, h, depth, color=TEAL, n_slabs=2, zorder=9 + i)
        dec_boxes.append((bs, bc))

        ax.text((bs["left"] + bc["right"]) / 2.0, bc["top"] + 0.12, f"{ch} × {res}", ha="center", va="bottom",
                fontsize=8.4, fontweight="bold", color=NAVY)
        ax.text((bs["left"] + bc["right_front"]) / 2.0, bc["bottom"] - 0.14, name, ha="center", va="top",
                fontsize=8.1, color=TEAL, fontweight="bold")

        # Symmetric Up-conv arrow from right side of previous block to bottom of next block
        if i == 0:
            p0 = (bot["right"] + 0.06, byc)
            p1 = ((bs["left"] + bc["right_front"]) / 2.0 - 0.10, bs["bottom"] - 0.38)
            draw_arrow(ax, p0, p1, color=AMBER, lw=1.9, rad=0.22)
            ax.text((p0[0] + p1[0]) / 2.0 + 0.42, (p0[1] + p1[1]) / 2.0 - 0.14, "ConvT 2×2",
                    ha="center", va="center", fontsize=7.0, color=AMBER, fontweight="bold", zorder=20,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#FEF3C7", ec=AMBER, lw=0.6))
        else:
            _, prev_c = dec_boxes[i - 1]
            p0 = (prev_c["right"] + 0.06, prev_c["mid_y"])
            p1 = ((bs["left"] + bc["right_front"]) / 2.0, bs["bottom"] - 0.38)
            draw_arrow(ax, p0, p1, color=AMBER, lw=1.9, rad=0.24)
            ax.text((p0[0] + p1[0]) / 2.0 + 0.42, (p0[1] + p1[1]) / 2.0 - 0.18, "ConvT 2×2",
                    ha="center", va="center", fontsize=7.0, color=AMBER, fontweight="bold", zorder=20,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#FEF3C7", ec=AMBER, lw=0.6))

    # Skip connections
    for i in range(4):
        eb = enc_boxes[3 - i]
        bs, _ = dec_boxes[i]
        y_skip = eb["mid_y"] + 0.12
        draw_arrow(ax, (eb["right"] + 0.08, y_skip), (bs["left"] - 0.08, y_skip),
                   color=TEAL, lw=1.45, ls="--", zorder=4)
        ax.text((eb["right"] + bs["left"]) / 2.0, y_skip + 0.13, "Skip (concat)",
                ha="center", va="bottom", fontsize=7.6, color=TEAL, fontweight="bold")

    # Final Conv 1x1 -> Output logits
    _, last_dec = dec_boxes[-1]
    out = draw_3d_box(ax, 17.12, 5.18, w=0.28, h=2.02, depth=0.50, color=PURPLE, n_slabs=1, zorder=15)
    draw_arrow(ax, (last_dec["right"] + 0.06, 5.18), (out["left"] - 0.06, 5.18), color=PURPLE, lw=1.8)
    ax.text((last_dec["right"] + out["left"]) / 2.0, 5.36, "1×1", ha="center", va="bottom",
            fontsize=7.8, color=PURPLE, fontweight="bold")
    ax.text(out["mid_x"] + 0.10, out["top"] + 0.14, "Logits\n4×256²", ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=PURPLE)
    ax.text(out["mid_x"] + 0.05, out["bottom"] - 0.18, "BG, RV\nMyo, LV", ha="center", va="top",
            fontsize=7.6, color=MUTED, fontweight="bold")

    # Legend bar at bottom
    leg_y = -1.10
    ax.add_patch(FancyBboxPatch((0.25, -1.52), 17.25, 0.86, boxstyle="round,pad=0.05,rounding_size=0.12",
                                fc=LIGHT_BG, ec="#CBD5E1", lw=1.0, zorder=1))
    draw_legend_chip(ax, 0.55, leg_y, BLUE, "Encodeur : 2× (Conv 3×3 + BN + ReLU)", n_slabs=2)
    draw_legend_chip(ax, 5.55, leg_y, NAVY, "Bottleneck (512×16²)", n_slabs=2)
    draw_legend_chip(ax, 8.85, leg_y, MINT, "Concat Skip", n_slabs=1)
    draw_legend_chip(ax, 11.15, leg_y, TEAL, "Décodeur : 2× (Conv 3×3 + BN + ReLU)", n_slabs=2)
    draw_legend_chip(ax, 15.80, leg_y, PURPLE, "Conv 1×1", n_slabs=1)

    fig.tight_layout(pad=0.15)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"arch_1_unet_paper32.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# HELPER: Compact 3D conv-block U-Net (used inside Mean Teacher & Post-Proc)
# ==============================================================================
def draw_mini_unet_3d(
    ax,
    x0: float,
    yc: float,
    color_enc: str,
    color_dec: str,
    color_bot: str = NAVY,
    scale: float = 1.0,
    levels: int = 5,
    ch_labels: list[str] | None = None,
    title: str = "",
    subtitle: str = "",
    zorder: int = 5,
) -> dict[str, float]:
    """Draw a compact horizontal 3D conv-block hourglass U-Net (levels = 5 for UNetPaper32, 4 for PostDAE).
    Returns left/right/top/bottom anchor box.
    """
    if ch_labels is None:
        ch_labels = ["32", "64", "128", "256", "512"] if levels == 5 else ["16", "32", "64", "128"]

    # Heights decrease toward bottleneck then expand back
    full_h = np.linspace(1.60, 0.56, levels) * scale
    full_w = np.linspace(0.26, 0.48, levels) * scale
    dep = 0.24 * scale
    gap = 0.20 * scale

    # Encoder blocks (0 .. levels-2), bottleneck (levels-1), decoder (levels-2 .. 0)
    seq_idx = list(range(levels)) + list(range(levels - 2, -1, -1))
    boxes = []
    cx = x0
    for k, lv in enumerate(seq_idx):
        h = full_h[lv]
        w = full_w[lv]
        if k < levels - 1:
            col = color_enc
        elif k == levels - 1:
            col = color_bot
        else:
            col = color_dec
        b = draw_3d_box(ax, cx, yc, w=w, h=h, depth=dep, color=col, n_slabs=2, lw=0.65, zorder=zorder + k)
        boxes.append((lv, b))
        ax.text(b["mid_x"], b["bottom"] - 0.08 * scale, ch_labels[lv], ha="center", va="top",
                fontsize=7.0 * max(0.95, scale), color=SLATE, fontweight="bold")
        cx = b["right"] + gap

    # Connect adjacent blocks with small arrows
    for k in range(len(boxes) - 1):
        b0 = boxes[k][1]
        b1 = boxes[k + 1][1]
        col = RED if k < levels - 1 else AMBER
        draw_arrow(ax, (b0["right"] + 0.02, yc), (b1["left"] - 0.02, yc), color=col, lw=1.2, head=4.2, zorder=zorder + 20)

    # Overhead dashed skip connections between matching levels
    for lv in range(levels - 1):
        eb = boxes[lv][1]
        db = boxes[len(boxes) - 1 - lv][1]
        y_top = eb["top"] + (0.14 + 0.15 * (levels - 2 - lv)) * scale
        xs = eb["mid_x_top"]
        xd = db["mid_x_top"]
        ax.plot([xs, xs, xd, xd], [eb["top"] + 0.02, y_top, y_top, db["top"] + 0.02],
                color=TEAL, lw=1.05, ls="--", zorder=zorder + 15)
        ax.annotate("", xy=(xd, db["top"] + 0.02), xytext=(xd, db["top"] + 0.10 * scale),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.05), zorder=zorder + 16)

    max_y = max(b["top"] for _, b in boxes) + (0.14 + 0.15 * (levels - 2)) * scale
    min_y = min(b["bottom"] for _, b in boxes) - 0.24 * scale
    left_x = boxes[0][1]["left"]
    right_x = boxes[-1][1]["right"]

    if title:
        ax.text((left_x + right_x) / 2.0, max_y + 0.26 * scale, title, ha="center", va="bottom",
                fontsize=9.6, fontweight="bold", color=NAVY)
    if subtitle:
        ax.text((left_x + right_x) / 2.0, max_y + 0.05 * scale, subtitle, ha="center", va="bottom",
                fontsize=7.8, color=MUTED)

    return {"left": left_x, "right": right_x, "top": max_y, "bottom": min_y, "mid_y": yc, "mid_x": (left_x + right_x) / 2.0}


# ==============================================================================
# FIGURE 2 — Mean Teacher (Student + EMA Teacher + Inpainting Warm-Start)
# ==============================================================================
def make_arch_2_mean_teacher() -> None:
    fig, ax = plt.subplots(figsize=(14.4, 7.6), dpi=300)
    ax.set_xlim(-0.2, 16.4)
    ax.set_ylim(-0.75, 8.05)
    ax.axis("off")

    ax.text(8.1, 7.72, "Apprentissage semi-supervisé : Pré-entraînement Inpainting + Mean Teacher",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=NAVY)
    ax.text(8.1, 7.34, "Exploitation des 204 coupes annotées (12 patients) + 1 004 coupes non-annotées (54 patients) — UNetPaper32 (200 ep, AMP + CosineLR)",
            ha="center", va="center", fontsize=9.4, color=MUTED)

    # --- Left Stage 0: Inpainting Warm-Start ---
    ax.add_patch(FancyBboxPatch((0.05, 4.75), 2.55, 2.15, boxstyle="round,pad=0.06,rounding_size=0.14",
                                fc="#EFF6FF", ec=BLUE, lw=1.8, zorder=2))
    ax.text(1.32, 6.62, "Étape 1 : Inpainting (SSL)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=NAVY)
    ax.text(1.32, 5.68, "• 1 208 images IRM\n• Masquage aléatoire (50 ep)\n• Perte L1 (90 % masqué)\n→ Poids initiaux anti-collapse\n  (0,024 → 0,897 Dice)",
            ha="center", va="center", fontsize=7.9, color=SLATE, linespacing=1.35)

    # --- Left Data inputs ---
    ax.add_patch(FancyBboxPatch((0.05, 2.50), 2.55, 1.65, boxstyle="round,pad=0.06,rounding_size=0.14",
                                fc=LIGHT_BG, ec=NAVY, lw=1.4, zorder=2))
    ax.text(1.32, 3.88, "Mini-batch mixte (bs = 16)", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=NAVY)
    draw_3d_box(ax, 0.30, 3.12, w=0.22, h=0.82, depth=0.20, color=BLUE, zorder=5)
    ax.text(0.68, 3.30, "204 annotées (x_L, y_L)", ha="left", va="center", fontsize=7.8, color=BLUE, fontweight="bold")
    draw_3d_box(ax, 0.30, 2.74, w=0.22, h=0.24, depth=0.14, color=TEAL, zorder=6)
    ax.text(0.68, 2.84, "1 004 non-annotées (x_U)", ha="left", va="center", fontsize=7.8, color=TEAL, fontweight="bold")

    # Perturbation badges
    ax.add_patch(FancyBboxPatch((2.98, 5.05), 1.65, 0.90, boxstyle="round,pad=0.04,rounding_size=0.10",
                                fc="#FEF2F2", ec=RED, lw=1.3, zorder=3))
    ax.text(3.80, 5.50, "Vue perturbée\n(aug + bruit\nσ = 0,03–0,05)", ha="center", va="center",
            fontsize=7.6, color=RED, fontweight="bold")

    ax.add_patch(FancyBboxPatch((2.98, 1.38), 1.65, 0.85, boxstyle="round,pad=0.04,rounding_size=0.10",
                                fc="#F0FDFA", ec=TEAL, lw=1.3, zorder=3))
    ax.text(3.80, 1.80, "Vue propre\n(même géométrie,\nsans bruit)", ha="center", va="center",
            fontsize=7.6, color=TEAL, fontweight="bold")

    # Arrows from data -> perturbation badges
    draw_arrow(ax, (2.64, 3.65), (2.96, 5.38), color=BLUE, lw=1.6, rad=-0.12)
    draw_arrow(ax, (2.64, 2.85), (2.96, 1.88), color=TEAL, lw=1.6, rad=0.12)
    # Warm-start arrow to Student & Teacher
    draw_arrow(ax, (2.64, 6.20), (5.00, 6.55), color=NAVY, lw=1.5, ls=":", rad=-0.08)
    ax.text(3.82, 6.62, "Warm-start θ₀", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)

    # --- Student UNetPaper32 (Top) ---
    ax.add_patch(FancyBboxPatch((4.95, 4.02), 6.90, 2.85, boxstyle="round,pad=0.06,rounding_size=0.14",
                                fc="#F8FAFF", ec=BLUE, lw=1.8, zorder=1))
    stu = draw_mini_unet_3d(
        ax, x0=5.72, yc=5.20, color_enc=BLUE, color_dec=SKY, color_bot=NAVY,
        scale=0.82, levels=5, ch_labels=["32", "64", "128", "256", "512"],
        title="Student — UNetPaper32 (θ_S, entraîné par gradient)",
        subtitle="DoubleConv 3×3 + BN + ReLU | MaxPool 2×2 | ConvT 2×2 + Skips",
        zorder=5,
    )
    draw_arrow(ax, (4.67, 5.50), (stu["left"] - 0.12, 5.25), color=BLUE, lw=1.7)

    # Student output logits block
    stu_out = draw_3d_box(ax, 12.15, 5.20, w=0.26, h=1.25, depth=0.24, color=PURPLE, zorder=10)
    draw_arrow(ax, (stu["right"] + 0.12, 5.20), (stu_out["left"] - 0.06, 5.20), color=BLUE, lw=1.6)
    ax.text(stu_out["mid_x"] + 0.05, stu_out["top"] + 0.10, "p_S\n4×256²", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=PURPLE)

    # --- Teacher UNetPaper32 (Bottom) ---
    ax.add_patch(FancyBboxPatch((4.95, 0.35), 6.90, 2.85, boxstyle="round,pad=0.06,rounding_size=0.14",
                                fc="#F0FDFA", ec=TEAL, lw=1.8, zorder=1))
    tea = draw_mini_unet_3d(
        ax, x0=5.72, yc=1.52, color_enc=TEAL, color_dec="#14B8A6", color_bot=NAVY,
        scale=0.82, levels=5, ch_labels=["32", "64", "128", "256", "512"],
        title="Teacher — UNetPaper32 (θ_T = EMA, stop-gradient)",
        subtitle="Poids lissés temporellement — utilisé en inférence finale",
        zorder=5,
    )
    draw_arrow(ax, (4.67, 1.80), (tea["left"] - 0.12, 1.56), color=TEAL, lw=1.7)

    # Teacher output block
    tea_out = draw_3d_box(ax, 12.15, 1.52, w=0.26, h=1.25, depth=0.24, color=TEAL, zorder=10)
    draw_arrow(ax, (tea["right"] + 0.12, 1.52), (tea_out["left"] - 0.06, 1.52), color=TEAL, lw=1.6)
    ax.text(tea_out["mid_x"] + 0.05, tea_out["bottom"] - 0.12, "p_T (cible)\n4×256²", ha="center", va="top",
            fontsize=8.0, fontweight="bold", color=TEAL)

    # --- EMA Arrow between Student and Teacher ---
    draw_arrow(ax, (5.80, 3.98), (5.80, 3.25), color=TEAL, lw=2.4, ls="--", head=7.0, zorder=18)
    ax.text(6.02, 3.62, "Mise à jour EMA (sans gradient) :  θ_T ← 0,99 · θ_T + 0,01 · θ_S",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=TEAL, zorder=20,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=TEAL, lw=1.1))

    # --- Right Losses & Backprop ---
    # L_sup box
    ax.add_patch(FancyBboxPatch((13.15, 5.15), 3.05, 1.65, boxstyle="round,pad=0.06,rounding_size=0.12",
                                fc="#EFF6FF", ec=BLUE, lw=1.6, zorder=3))
    ax.text(14.67, 6.48, "Perte supervisée L_sup", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLUE)
    ax.text(14.67, 5.75, "FocalCEDice (γ = 1,5)\nsur 204 coupes annotées\nvs Ground Truth (y_L)",
            ha="center", va="center", fontsize=7.9, color=SLATE, linespacing=1.35)

    # L_cons box
    ax.add_patch(FancyBboxPatch((13.15, 2.55), 3.05, 1.85, boxstyle="round,pad=0.06,rounding_size=0.12",
                                fc="#FEF3C7", ec=AMBER, lw=1.6, zorder=3))
    ax.text(14.67, 4.10, "Perte de consistance L_cons", ha="center", va="center", fontsize=8.8, fontweight="bold", color=AMBER)
    ax.text(14.67, 3.22, "λ(t) · MSE(p_S, p_T)\nsur 1 004 non-annotées\nRampe sigmoïde (30 ep)\nλ_max = 10",
            ha="center", va="center", fontsize=7.8, color=SLATE, linespacing=1.32)

    # Total loss + Backprop box
    ax.add_patch(FancyBboxPatch((13.15, 0.45), 3.05, 1.45, boxstyle="round,pad=0.06,rounding_size=0.12",
                                fc=NAVY, ec=NAVY, lw=1.5, zorder=3))
    ax.text(14.67, 1.42, "L_totale = L_sup + λ(t)·L_cons", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="white")
    ax.text(14.67, 0.85, "AdamW (lr = 1e-3, wd = 1e-4)\nRétropropagation → Student seul",
            ha="center", va="center", fontsize=7.6, color="#99F6E4", linespacing=1.3)

    # Arrows to losses
    draw_arrow(ax, (stu_out["right"] + 0.06, 5.60), (13.10, 5.95), color=BLUE, lw=1.6)
    draw_arrow(ax, (stu_out["right"] + 0.06, 4.85), (13.10, 3.85), color=AMBER, lw=1.6)
    draw_arrow(ax, (tea_out["right"] + 0.06, 1.80), (13.10, 3.10), color=TEAL, lw=1.6)
    draw_arrow(ax, (14.67, 5.10), (14.67, 4.46), color=NAVY, lw=1.3, ls=":")
    draw_arrow(ax, (14.67, 2.50), (14.67, 1.96), color=NAVY, lw=1.5)

    # Footer note
    ax.text(8.1, -0.35, "Résultat validation (4 patients / 74 coupes) : Dice = 0,9019 | IoU = 0,8243 | HD95 = 3,93 px  (Ensemble Top-3 HPO : 0,9098 Dice)",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.28", fc=LIGHT_BG, ec="#CBD5E1", lw=1.0))

    fig.tight_layout(pad=0.15)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"arch_2_mean_teacher.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIGURE 3 — UNetPaper32 + TTA + PostDAE_MaskOnly (483k) + LCC
# ==============================================================================
def make_arch_3_unet_postproc() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 6.8), dpi=300)
    ax.set_xlim(-0.2, 17.6)
    ax.set_ylim(-1.10, 6.95)
    ax.axis("off")

    ax.text(8.7, 6.62, "Pipeline d'inférence complet (Tâche 1) : UNetPaper32 + TTA + PostDAE + LCC",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=NAVY)
    ax.text(8.7, 6.24, "Combinaison livrée dans rendu_final/  |  Dice : 0,9019 → 0,9073   •   IoU : 0,8243 → 0,8329   •   Hausdorff : 6,91 → 4,79 px (-31 %)",
            ha="center", va="center", fontsize=9.5, color=TEAL, fontweight="bold")

    yc = 2.75

    # --- Input MRI ---
    inp = draw_3d_box(ax, 0.05, yc, w=0.22, h=1.80, depth=0.32, color=GRAY_SLAB, zorder=6)
    ax.text(inp["mid_x"] + 0.08, inp["top"] + 0.14, "IRM\n1×256²", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color=SLATE)

    # TTA fan-out pill
    ax.add_patch(FancyBboxPatch((0.68, yc - 0.56), 1.05, 1.12, boxstyle="round,pad=0.04,rounding_size=0.10",
                                fc="#EFF6FF", ec=BLUE, lw=1.3, zorder=5))
    ax.text(1.20, yc, "TTA\n4 vues\n(id, H,\nV, HV)", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=BLUE, zorder=10)
    draw_arrow(ax, (inp["right"] + 0.04, yc), (0.64, yc), color=NAVY, lw=1.5)

    # --- STAGE 1: UNetPaper32 (3D conv blocks) ---
    ax.add_patch(FancyBboxPatch((1.95, 0.72), 6.25, 4.35, boxstyle="round,pad=0.06,rounding_size=0.14",
                                fc="#F8FAFF", ec=BLUE, lw=1.8, zorder=1))
    ax.text(5.07, 4.82, "1. Segmentation : UNetPaper32 (7,76 M params, figé)",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLUE, zorder=10)
    u = draw_mini_unet_3d(
        ax, x0=2.66, yc=yc, color_enc=BLUE, color_dec=SKY, color_bot=NAVY,
        scale=0.76, levels=5, ch_labels=["32", "64", "128", "256", "512"],
        zorder=5,
    )
    ax.text(5.07, 1.00, "4 niveaux (MaxPool 2×2 / ConvT 2×2) + moyenne Softmax des 4 vues inversées",
            ha="center", va="center", fontsize=7.6, color=MUTED, zorder=10)
    draw_arrow(ax, (1.76, yc), (u["left"] - 0.12, yc), color=BLUE, lw=1.6)

    # Intermediate probabilities block p (4 x 256 x 256)
    prob = draw_3d_box(ax, 8.55, yc, w=0.28, h=1.80, depth=0.32, color=PURPLE, zorder=10)
    draw_arrow(ax, (u["right"] + 0.12, yc), (prob["left"] - 0.06, yc), color=PURPLE, lw=1.7)
    ax.text(prob["mid_x"] + 0.06, prob["bottom"] - 0.16, "Probas p\n4×256²", ha="center", va="top",
            fontsize=8.2, fontweight="bold", color=PURPLE, zorder=10)

    # --- STAGE 2: PostDAE_MaskOnly (mini U-Net 3 niveaux, 483k params) + Skip Résiduel ---
    ax.add_patch(FancyBboxPatch((9.25, 0.72), 5.15, 4.35, boxstyle="round,pad=0.06,rounding_size=0.14",
                                fc="#F0FDFA", ec=TEAL, lw=1.8, zorder=1))
    ax.text(11.82, 4.82, "2. Post-traitement neuronal : PostDAE (483 k params)",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=TEAL, zorder=10)
    pnet = draw_mini_unet_3d(
        ax, x0=10.10, yc=yc, color_enc=TEAL, color_dec="#14B8A6", color_bot=NAVY,
        scale=0.72, levels=4, ch_labels=["16", "32", "64", "128"],
        zorder=5,
    )
    ax.text(11.82, 1.00, "Mini U-Net 3 niveaux (corruptions synthétiques, split interne 10/2)\nTête Conv 1×1 initialisée à zéro → Δ logits",
            ha="center", va="center", fontsize=7.3, color=MUTED, linespacing=1.28, zorder=10)
    draw_arrow(ax, (prob["right"] + 0.05, yc), (pnet["left"] - 0.12, yc), color=TEAL, lw=1.6)

    # Residual summation node (+)
    plus_x, plus_y = 14.82, yc
    ax.add_patch(Circle((plus_x, plus_y), 0.24, facecolor="#FEF3C7", edgecolor=AMBER, lw=1.8, zorder=14))
    ax.text(plus_x, plus_y + 0.01, "+", ha="center", va="center", fontsize=14, fontweight="bold", color=AMBER, zorder=15)
    draw_arrow(ax, (pnet["right"] + 0.12, yc), (plus_x - 0.26, yc), color=TEAL, lw=1.7)
    ax.text((pnet["right"] + plus_x) / 2.0 - 0.10, yc - 0.28, "Δ logits", ha="center", va="top",
            fontsize=7.6, color=TEAL, fontweight="bold", zorder=10)

    # Prominent overhead Residual Skip connection from prob -> (+)
    y_res = 5.48
    px_top = prob["mid_x_top"]
    ax.plot([px_top, px_top, plus_x, plus_x], [prob["top"] + 0.05, y_res, y_res, plus_y + 0.28],
            color=AMBER, lw=2.2, zorder=12)
    ax.annotate("", xy=(plus_x, plus_y + 0.25), xytext=(plus_x, plus_y + 0.45),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=AMBER, lw=2.2), zorder=13)
    ax.text((px_top + plus_x) / 2.0, y_res + 0.10, "Skip résiduel anti-collapse :  log(p) + Δ  (identité si Δ = 0)",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=AMBER, zorder=15,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FEF3C7", ec=AMBER, lw=0.9))

    # --- STAGE 3: argmax + LCC 8-connexe -> Final Mask ---
    ax.add_patch(FancyBboxPatch((15.32, yc - 0.65), 1.18, 1.30, boxstyle="round,pad=0.05,rounding_size=0.10",
                                fc="#FEF2F2", ec=RED, lw=1.5, zorder=5))
    ax.text(15.91, yc, "argmax\n+\nLCC\n8-connexe\n(par classe)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=RED, zorder=10)
    draw_arrow(ax, (plus_x + 0.26, yc), (15.28, yc), color=AMBER, lw=1.7)

    # Final output mask block
    out = draw_3d_box(ax, 16.82, yc, w=0.26, h=1.80, depth=0.32, color=TEAL, zorder=10)
    draw_arrow(ax, (16.54, yc), (out["left"] - 0.06, yc), color=RED, lw=1.7)
    ax.text(out["mid_x"] + 0.08, out["top"] + 0.14, "Masque\nfinal", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color=NAVY)
    ax.text(out["mid_x"] + 0.06, out["bottom"] - 0.16, "BG, RV\nMyo, LV", ha="center", va="top",
            fontsize=7.6, color=MUTED, fontweight="bold")

    # Legend bar at bottom
    leg_y = -0.45
    ax.add_patch(FancyBboxPatch((0.2, -0.90), 17.0, 0.90, boxstyle="round,pad=0.05,rounding_size=0.12",
                                fc=LIGHT_BG, ec="#CBD5E1", lw=1.0, zorder=1))
    draw_legend_chip(ax, 0.45, leg_y, BLUE, "UNetPaper32 (Encodeur / Décodeur)", n_slabs=2)
    draw_legend_chip(ax, 5.20, leg_y, PURPLE, "Probabilités Softmax (4×256²)", n_slabs=1)
    draw_legend_chip(ax, 9.35, leg_y, TEAL, "PostDAE (3 niveaux, résiduel)", n_slabs=2)
    draw_legend_chip(ax, 13.70, leg_y, AMBER, "Skip log(p) + Δ", n_slabs=1)

    fig.tight_layout(pad=0.15)
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"arch_3_unet_postproc.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_arch_1_unet()
    make_arch_2_mean_teacher()
    make_arch_3_unet_postproc()
    for f in sorted(OUT_DIR.glob("*")):
        print(f"  - {f.name} ({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
