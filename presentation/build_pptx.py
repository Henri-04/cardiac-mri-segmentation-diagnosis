"""Build the 14-slide MTI 865 PowerPoint presentation matching presentation.tex."""
from __future__ import annotations

import re
from pathlib import Path
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
OUT_PPTX = HERE / "presentation.pptx"

# Cohesive palette matching presentation.tex
C_NAVY = RGBColor(0x0F, 0x29, 0x42)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_BLUE = RGBColor(0x25, 0x63, 0xEB)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_SLATE = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
C_TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)
C_AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TEAL_LIGHT = RGBColor(0x99, 0xF6, 0xE4)

FONT = "Calibri"
TOTAL_SLIDES = 14


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_rich_runs(p, text: str, font_size: float, color: RGBColor = C_SLATE,
                  bold_color: RGBColor | None = None, default_bold: bool = False) -> None:
    """Parse lightweight **bold** markup inside a paragraph."""
    tokens = re.split(r"(\*\*.*?\*\*)", text)
    for tok in tokens:
        if not tok:
            continue
        is_bold = default_bold
        col = color
        if tok.startswith("**") and tok.endswith("**"):
            tok = tok[2:-2]
            is_bold = True
            col = bold_color if bold_color is not None else C_NAVY
        run = p.add_run()
        run.text = tok
        run.font.name = FONT
        run.font.size = Pt(font_size)
        run.font.bold = is_bold
        run.font.color.rgb = col


def add_rect(slide, x: float, y: float, w: float, h: float, fill: RGBColor,
             line: RGBColor | None = None, line_pt: float = 1.0, rounded: bool = False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and shp.adjustments:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
    return shp


def add_textbox(slide, x: float, y: float, w: float, h: float, text: str = "",
                font_size: float = 13, color: RGBColor = C_SLATE, bold: bool = False,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        add_rich_runs(p, text, font_size, color=color, default_bold=bold)
    return tb


def add_bullets(slide, x: float, y: float, w: float, h: float, items: list[str],
                font_size: float = 13.0, space_after: float = 7.0,
                bullet: str = "▪ ", bullet_color: RGBColor = C_TEAL,
                numbered: bool = False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        prefix = f"{idx + 1}. " if numbered else bullet
        r0 = p.add_run()
        r0.text = prefix
        r0.font.name = FONT
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = bullet_color
        add_rich_runs(p, item, font_size, color=C_SLATE)
    return tb


def add_picture_fit(slide, img_name: str, x: float, y: float, max_w: float, max_h: float):
    path = FIG_DIR / img_name
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    cx = x + (max_w - w) / 2.0
    cy = y + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def add_chrome(slide, title: str, section: str, num: int, duration: str, key_msg: str | None = None):
    # Top navy header
    add_rect(slide, 0.0, 0.0, 13.333, 0.86, C_NAVY)
    add_rect(slide, 0.0, 0.86, 13.333, 0.055, C_TEAL)

    add_textbox(slide, 0.55, 0.16, 10.9, 0.56, title, font_size=21, color=C_WHITE, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, 11.55, 0.20, 1.25, 0.48, duration, font_size=12, color=C_TEAL_LIGHT,
                bold=True, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)

    # Key message banner
    if key_msg:
        add_rect(slide, 0.55, 1.03, 12.23, 0.50, C_TEAL_BG)
        add_rect(slide, 0.55, 1.03, 0.075, 0.50, C_TEAL)
        tb = slide.shapes.add_textbox(Inches(0.72), Inches(1.06), Inches(11.98), Inches(0.44))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = "Message clé : "
        r.font.name = FONT
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = C_TEAL
        add_rich_runs(p, key_msg, 12.5, color=C_NAVY)

    # Footer
    add_rect(slide, 0.55, 7.03, 12.23, 0.012, C_BORDER)
    add_textbox(slide, 0.55, 7.07, 4.8, 0.32, f"**MTI 865 — ÉTS**   |   {section}",
                font_size=10, color=C_MUTED)
    add_textbox(slide, 4.8, 7.07, 4.4, 0.32, "IRM cardiaque ACDC : Segmentation & Diagnostic",
                font_size=10, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_textbox(slide, 11.3, 7.07, 1.48, 0.32, f"**{num} / {TOTAL_SLIDES}**",
                font_size=10.5, color=C_NAVY, align=PP_ALIGN.RIGHT)


def add_styled_table(slide, x: float, y: float, w: float, h: float,
                     headers: list[str], rows: list[list[str]],
                     col_widths: list[float], highlight_rows: dict[int, RGBColor] | None = None,
                     font_size: float = 10.5):
    highlight_rows = highlight_rows or {}
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Header row
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, rdata in enumerate(rows):
        bg = highlight_rows.get(ri, C_WHITE if ri % 2 == 0 else C_LIGHT)
        is_hl = ri in highlight_rows
        for ci, val in enumerate(rdata):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            add_rich_runs(p, val, font_size, color=C_NAVY if is_hl else C_SLATE, default_bold=is_hl and ci == 0)
    return tbl_shape


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1 — Page de titre (0:15)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_rect(s, 0.0, 0.0, 13.333, 3.05, C_NAVY)
    add_rect(s, 0.0, 3.05, 13.333, 0.08, C_TEAL)

    add_textbox(s, 0.70, 0.36, 9.5, 0.35, "MTI 865 — APPRENTISSAGE PROFOND POUR LA VISION PAR ORDINATEUR",
                font_size=11.5, color=C_TEAL_LIGHT, bold=True)
    add_textbox(s, 10.8, 0.36, 1.85, 0.35, "ÉTS Montréal", font_size=11.5, color=C_TEAL_LIGHT,
                bold=True, align=PP_ALIGN.RIGHT)
    add_textbox(s, 0.70, 0.88, 11.9, 0.78, "Analyse d'IRM cardiaque ACDC",
                font_size=36, color=C_WHITE, bold=True)
    add_textbox(s, 0.70, 1.68, 11.9, 0.55, "Segmentation semi-supervisée et diagnostic automatique par transfert",
                font_size=19, color=C_TEAL_LIGHT)
    add_textbox(s, 0.70, 2.38, 11.9, 0.42, "Équipe MTI 865 (Henri, Dylan, Adrien et coéquipier)   |   Prof. Christian Desrosiers   |   Automne 2026",
                font_size=12.5, color=RGBColor(0xCB, 0xD5, 0xE1))

    add_picture_fit(s, "fig_s1_hearts_ed_es.png", 1.15, 3.30, 11.0, 3.60)
    add_textbox(s, 0.8, 6.96, 11.73, 0.38,
                "Reconstruction 3D de nos masques cardiaques prédits en Fin de Diastole (ED) et Fin de Systole (ES) sur plusieurs pathologies ACDC.",
                font_size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    set_notes(s, "Personne 1 (0:15) — Présenter le titre, l'équipe et le fil conducteur : partir d'IRM cardiaques ACDC pour segmenter puis diagnostiquer 5 pathologies.")

    # ------------------------------------------------------------------
    # SLIDE 2 — Introduction & problématique (1:00)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Introduction & Problématique", "Introduction", 2, "1 min 00",
               "Deux tâches liées sur IRM ciné-MR (challenge ACDC) avec un défi central : **très peu de données annotées**.")

    # Left card: Task 1
    add_rect(s, 0.55, 1.72, 5.95, 2.10, C_LIGHT, line=C_BORDER, rounded=True)
    add_rect(s, 0.55, 1.72, 5.95, 0.07, C_BLUE)
    add_textbox(s, 0.75, 1.86, 5.55, 0.36, "Tâche 1 — Segmentation semi-supervisée", font_size=14.5, color=C_NAVY, bold=True)
    add_bullets(s, 0.75, 2.26, 5.55, 1.45, [
        "Segmenter **4 classes** : Fond (BG), Ventricule Droit (RV), Myocarde (Myo), Ventricule Gauche (LV).",
        "Seulement **204 coupes annotées** (12 patients) + **1 004 non-annotées** (54 patients).",
    ], font_size=12.5, space_after=6, bullet_color=C_BLUE)

    # Right card: Task 2
    add_rect(s, 6.83, 1.72, 5.95, 2.10, C_LIGHT, line=C_BORDER, rounded=True)
    add_rect(s, 6.83, 1.72, 5.95, 0.07, C_AMBER)
    add_textbox(s, 7.03, 1.86, 5.55, 0.36, "Tâche 2 — Diagnostic automatique par transfert", font_size=14.5, color=C_NAVY, bold=True)
    add_bullets(s, 7.03, 2.26, 5.55, 1.45, [
        "Diagnostiquer **5 pathologies** (NOR, MINF, DCM, HCM, ARV) sur **66 patients**.",
        "Réutiliser et transférer les connaissances du réseau de segmentation de la Tâche 1.",
    ], font_size=12.5, space_after=6, bullet_color=C_AMBER)

    # Pipeline diagram
    add_picture_fit(s, "fig_s2_pipeline.png", 0.55, 3.96, 12.23, 2.48)
    add_textbox(s, 0.55, 6.52, 12.23, 0.40,
                "**Fil rouge :** démarche itérative (hypothèse → expérimentation → diagnostic d'erreur → solution technique ciblée).",
                font_size=12.5, color=C_NAVY, align=PP_ALIGN.CENTER)
    set_notes(s, "Personne 1 (1:00) — Poser les deux tâches et insister sur la rareté des labels (12 patients segmentés, 66 patients diagnostiqués) et sur notre démarche expérimentale.")

    # ------------------------------------------------------------------
    # SLIDE 3 — Exploration des données (EDA) (1:15)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Exploration des données (EDA)", "Exploration des données", 3, "1 min 15",
               "L'EDA révèle **4 contraintes physiques et statistiques** qui dictent directement nos choix techniques.")

    add_bullets(s, 0.55, 1.76, 5.45, 5.10, [
        "**Couverture :** 12 patients annotés (masques), 54 non-annotés — mais **66/66 ont un diagnostic** (val = 4 patients sans métadonnées)\n→ **5-fold CV stratifiée par patient**.",
        "**Déséquilibre :** ARV = **8 patients** (12 %) vs HCM = **16** (24 %)\n→ **Stratification + Macro-F1 / Recall**.",
        "**Géométrie :** le cœur n'occupe que **2,8 %** des pixels 256×256 (max 7,2 %, boîte max **85×81 px**)\n→ **Déséquilibre fond/objet + recadrage ROI 128×128**.",
        "**Volume & cycle :** appariement parfait ED/ES (66/66), profondeur variable **Z ∈ [6, 16]** et contrastes hétérogènes\n→ **Augmentations photométriques + agrégation volumique**.",
    ], font_size=12.5, space_after=11, bullet_color=C_TEAL)

    add_picture_fit(s, "fig_s3_eda.png", 6.12, 1.82, 6.66, 4.95)
    set_notes(s, "Personne 1 (1:15) — Montrer que chaque choix d'architecture/loss/validation découle directement d'un constat mesuré dans l'EDA (format Constat → Conséquence).")

    # ------------------------------------------------------------------
    # SLIDE 4 — Présentation des métriques (1:00)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Présentation des métriques d'évaluation", "Métriques", 4, "1 min 00",
               "Le Dice seul ne suffit pas en imagerie médicale : il **masque les faux positifs distants** et les défauts topologiques.")

    add_textbox(s, 0.55, 1.74, 6.0, 0.34, "Tâche 1 — Segmentation (hors fond BG ≈ 97 %)", font_size=14, color=C_NAVY, bold=True)
    add_bullets(s, 0.55, 2.10, 6.05, 2.40, [
        "**Recouvrement :** **Dice** et **IoU** (RV, Myo, LV + moyenne).",
        "**Contours :** **Hausdorff (HD)**, **HD95**, **ASD** (px) + **missed** (coupes où une classe est manquée ou hallucinée).",
        "**Sélection robuste :** moyenne sur les **10 dernières époques (last10_dice)** pour éviter de sur-optimiser un pic isolé sur 4 patients de validation.",
    ], font_size=12.3, space_after=7, bullet_color=C_BLUE)

    add_textbox(s, 0.55, 4.60, 6.0, 0.34, "Tâche 2 — Classification (5-fold CV stricte)", font_size=14, color=C_NAVY, bold=True)
    add_bullets(s, 0.55, 4.96, 6.05, 1.90, [
        "**Accuracy**, **Balanced Accuracy**, **Macro-F1**, **Recall par classe** et **matrice de confusion**.",
        "Évaluation stricte à la **dernière époque**, **zéro fuite patient** entre train et validation.",
    ], font_size=12.3, space_after=7, bullet_color=C_TEAL)

    add_picture_fit(s, "fig_s4_hd_vs_dice.png", 6.75, 1.85, 6.03, 4.35)
    add_textbox(s, 6.75, 6.26, 6.03, 0.62,
                "Un petit îlot faux positif isolé change à peine le Dice (-0,007), mais multiplie la distance de Hausdorff par 15 (3 → 45 px).",
                font_size=10.8, color=C_MUTED, align=PP_ALIGN.CENTER)
    set_notes(s, "Personne 1 (1:00) — Expliquer concrètement avec le schéma de droite pourquoi on suit HD, HD95 et missed en plus du Dice, et pourquoi on moyenne sur les 10 dernières époques.")

    # ------------------------------------------------------------------
    # SLIDE 5 — Segmentation (1/5) : Architecture & supervisé (0:55)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Segmentation (1/5) : Architecture & Apprentissage supervisé", "Segmentation", 5, "0 min 55",
               "Première découverte expérimentale : la **capacité du réseau** et les **augmentations** sont les deux plus gros leviers initiaux.")

    add_bullets(s, 0.55, 1.76, 5.75, 3.85, [
        "**UNet baseline du cours** (60k params, 50 ep) → **collapse sur le fond (Dice = 0)** : seulement 650 pas d'optimiseur.",
        "**UNet 300 ep** → plafonne à **0,66–0,69** (capacité trop faible).",
        "**UNetPaper32** (Ronneberger et al., padding=1, BatchNorm, 7,8 M params) → bond à **0,85–0,86 (+17 pts)**.",
        "**Preprocessing & Augmentations** (flips, affine ±20° / ±25 px / scale / shear, luminosité / contraste) → **0,90–0,91 (+5 pts)**.",
    ], font_size=12.5, space_after=9, bullet_color=C_BLUE, numbered=True)

    add_rect(s, 0.55, 5.66, 5.75, 1.15, C_AMBER_BG, line=C_AMBER, line_pt=1.0, rounded=True)
    add_textbox(s, 0.72, 5.74, 5.42, 1.00,
                "**Note sur la loss :** une fois la capacité suffisante, CCE, Dice et CCE+Dice convergent à ~1 pt près. Nous retenons **FocalCEDiceLoss** (Focal+Tversky réduit aussi missed à 10).",
                font_size=11.3, color=C_NAVY)

    add_picture_fit(s, "fig_s5_seg_progression.png", 6.48, 1.78, 6.30, 5.00)
    set_notes(s, "Personne 2 (0:55) — Décrire la progression en escalier : diagnostiquer le collapse (trop peu d'updates), débloquer la capacité (+17 pts) puis la généralisation par augmentations (+5 pts).")

    # ------------------------------------------------------------------
    # SLIDE 6 — Segmentation (2/5) : Semi-supervisé (1:00)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Segmentation (2/5) : Exploiter les 1 004 images non-annotées", "Segmentation", 6, "1 min 00",
               "Le pseudo-labeling naïf échoue par **confirmation bias** — l'**inpainting + Mean Teacher** débloque le semi-supervisé.")

    add_bullets(s, 0.55, 1.70, 12.23, 2.25, [
        "**Échec instructif — Pseudo-labeling (t = 0,9) :** 0,913 vs 0,914 (aucun gain). *Diagnostic :* le modèle est sur-confiant et garde **99 % des pixels**, ré-apprenant ses propres erreurs.",
        "**Solution retenue — Pipeline en 2 temps :** (1) **Inpainting auto-supervisé** sur les **1 208 images** (50 ep, perte L1) → empêche le collapse en Mean Teacher (ep500 sans warm-start chute à **0,024** vs **0,897**) ; (2) **Mean Teacher** (EMA α=0,99, consistance **MSE**, λ_max=10, rampe sigmoïde 30 ep).",
        "**Exploration 2.5D ([z-1, z, z+1]) :** réduit HD (**7,35 → 5,91 px**) et missed (**18 → 13**), mais le 2D ep200_warm reste notre meilleure base (**Dice 0,9019**, **HD95 3,93 px**).",
    ], font_size=12.0, space_after=6, bullet_color=C_TEAL)

    add_picture_fit(s, "fig_s6_semisup.png", 0.70, 4.02, 11.93, 2.92)
    set_notes(s, "Personne 2 (1:00) — Mettre en valeur la démarche scientifique : pourquoi le pseudo-labeling a stagné (99 % pixels retenus), puis comment l'inpainting stabilise Mean Teacher.")

    # ------------------------------------------------------------------
    # SLIDE 7 — Segmentation (3/5) : Random Search HPO (0:55)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Segmentation (3/5) : Optimisation d'hyperparamètres (Random Search)", "Segmentation", 7, "0 min 55",
               "Un Random Search en 2 phases (*Successive Halving*) identifie les HP critiques et offre un **Ensemble Top-3 à 0,9098 Dice**.")

    add_bullets(s, 0.55, 1.66, 12.23, 1.68, [
        "**Protocole :** Phase 1 (**20 configs × 90 ep**, sélection robuste last10_dice) → Phase 2 (**Top 4 × 200 ep**).",
        "**Découvertes clés :** **batch_size = 16** domine 32 (**5/5** du Top 5 : 13 updates/ep → meilleure dynamique EMA) ; **enc_lr_ratio = 1.0** > 0.3/0.5 ; **MSE > soft_kl** ; noise_std = 0,03–0,05.",
        "**Gain :** meilleur modèle seul **0,9058** (HD 5,16 px) et **Ensemble Top-3 (FocalCEDice + CCEDice) → 0,9098 Dice, 0,8371 IoU, 14 missed (-33 %)**.",
    ], font_size=11.8, space_after=4.5, bullet_color=C_BLUE)

    add_picture_fit(s, "fig_s7_hpo_sens.png", 0.55, 3.42, 6.20, 3.52)
    add_picture_fit(s, "fig_s7_hpo_comp.png", 6.90, 3.42, 5.88, 3.52)
    set_notes(s, "Personne 2 (0:55) — Souligner l'impact de batch_size=16 sur l'EMA et le gain de l'ensemble hétérogène FocalCEDice + CCEDice.")

    # ------------------------------------------------------------------
    # SLIDE 8 — Segmentation (4/5) : Post-traitement neuronal (1:00)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Segmentation (4/5) : Post-traitement morphologique & neuronal", "Post-traitement", 8, "1 min 00",
               "Combiner **TTA + post-traitement neuronal résiduel + LCC** coupe la distance de Hausdorff de **31–32 %** sans toucher au U-Net.")

    add_bullets(s, 0.55, 1.68, 5.80, 2.38, [
        "**Diagnostic sur ep200_warm :** îlots RV distants (HD_RV = 11,9 px), trous internes et sur-épaisseur Myo (HD_Myo = 6,75 px).",
        "**Piège contourné (anti-collapse sur l'identité) :** entraînement sur **corruptions synthétiques réalistes** + **split interne 10/2 patients** (zéro fuite sur Data/val) + **RefinerLoss** (pénalité distance euclidienne) + **tête résiduelle à zéro**.",
    ], font_size=11.6, space_after=6, bullet_color=C_TEAL)

    add_styled_table(
        s, 0.55, 4.18, 5.80, 2.15,
        headers=["Méthode (sur ep200_warm)", "Dice", "IoU", "HD", "HD95"],
        rows=[
            ["0. Brut", "0,9019", "0,8243", "6,91", "3,93"],
            ["ResidualRefiner + LCC (29k)", "0,9043", "0,8280", "4,84", "**3,46**"],
            ["ROIRefiner + LCC (128×128)", "0,9033", "0,8266", "**4,70**", "3,73"],
            ["PostDAE_MaskOnly + TTA + LCC *", "**0,9073**", "**0,8329**", "**4,79**", "3,68"],
        ],
        col_widths=[2.68, 0.78, 0.78, 0.78, 0.78],
        highlight_rows={3: C_TEAL_BG},
        font_size=10.2,
    )
    add_textbox(s, 0.55, 6.40, 5.80, 0.50,
                "*Retenu pour le rendu final (-31 % HD). ROIRefiner obtient le meilleur Myo (HD_Myo : 6,75 → 2,66 px).",
                font_size=10.0, color=C_MUTED)

    add_picture_fit(s, "fig_s8_worst_hd_top3.png", 6.50, 1.72, 6.28, 4.65)
    add_textbox(s, 6.50, 6.42, 6.28, 0.50,
                "Top 3 pires coupes en HD : suppression nette des îlots distants (43,9 → 3,1 px | 39,8 → 2,1 px | 19,6 → 2,3 px).",
                font_size=10.2, color=C_MUTED, align=PP_ALIGN.CENTER)
    set_notes(s, "Personne 3 (1:00) — Insister sur le piège anti-collapse (corruptions synthétiques + split interne 10/2, Data/val jamais touché) et la baisse spectaculaire de HD (-31 %).")

    # ------------------------------------------------------------------
    # SLIDE 9 — Segmentation (5/5) : Bilan & Reconstruction 3D (0:55)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Segmentation (5/5) : Bilan quantitatif & Reconstruction 3D", "Segmentation", 9, "0 min 55",
               "Validation qualitative en 3D : nos masques capturent fidèlement la **mécanique cardiaque (Diastole vs Systole)**.")

    add_styled_table(
        s, 0.55, 1.66, 12.23, 2.02,
        headers=["Étape de la démarche (Validation : 4 patients / 74 coupes)", "Dice", "IoU", "HD (px)", "missed"],
        rows=[
            ["1. UNet baseline du cours (300 ep)", "0,69", "—", "—", "—"],
            ["2. UNetPaper32 supervisé + augmentations", "0,90", "—", "—", "—"],
            ["3. Mean Teacher ep200_warm (brut)", "0,9019", "0,8243", "6,91", "21"],
            ["4. ep200_warm + TTA + PostDAE + LCC (modèle livré)", "**0,9073**", "**0,8329**", "**4,79 (-31 %)**", "20"],
            ["5. Ensemble Top-3 HPO (brut)", "**0,9098**", "**0,8371**", "5,56", "**14 (-33 %)**"],
        ],
        col_widths=[6.43, 1.45, 1.45, 1.55, 1.35],
        highlight_rows={3: C_TEAL_BG, 4: C_LIGHT},
        font_size=10.8,
    )

    add_picture_fit(s, "fig_s9_3d_gt_vs_pred.png", 0.55, 3.80, 5.95, 2.75)
    add_textbox(s, 0.55, 6.58, 5.95, 0.36,
                "**GT vs Prédiction 3D (patient001) :** Dice 3D = **0,935 (ED)** et **0,862 (ES)**.",
                font_size=11.0, color=C_NAVY, align=PP_ALIGN.CENTER)

    # Animated GIF embedded live in PowerPoint!
    add_picture_fit(s, "fig_s9_heartbeat.gif", 6.83, 3.80, 5.95, 2.75)
    add_textbox(s, 6.83, 6.58, 5.95, 0.36,
                "**Animation 3D ED ↔ ES :** NOR (EF_LV = 61 %) vs DCM (EF_LV = 17 %).",
                font_size=11.0, color=C_NAVY, align=PP_ALIGN.CENTER)
    set_notes(s, "Personne 3 (0:55) — Clôturer la Tâche 1 avec la synthèse chiffrée et montrer à droite la différence visuelle frappante entre un cœur sain qui se contracte (61 %) et un cœur DCM dilaté (17 %).")

    # ------------------------------------------------------------------
    # SLIDE 10 — Classification (1/3) : Stratégie de transfert (1:00)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Classification (1/3) : Pourquoi le transfert naïf échoue", "Classification", 10, "1 min 00",
               "L'encodeur seul sur 1 coupe ne suffit pas (57 %) : il faut les **features décodées**, le couple **ED/ES** et le **volume 3D**.")

    add_textbox(s, 0.55, 1.70, 5.70, 0.32, "Protocole commun : 5 folds stratifiés, 66 patients, dernière époque.",
                font_size=11.2, color=C_MUTED)
    add_bullets(s, 0.55, 2.08, 5.70, 4.75, [
        "**Encodeur gelé (down4 seul) :** **57,6 %** Acc / 54,5 % F1 *(23–46 % coupe par coupe)* → perd la géométrie fine, rate DCM et ARV.",
        "**U-Net complet gelé (up4) :** bond de **+15 pts → 72,7 %** Acc / 73,3 % F1 → prouve que le décodeur concentre l'information anatomique.",
        "**Fine-tuning partiel (up3 + up4) :** **77,3 %** Acc / 76,8 % F1 *(et Transfer_CNN ROI 128×128 + Attention-MIL : 72,7 %, 100 % neuronal)*.",
        "**Transfert par mesures issues du U-Net :** Transfer_Hybrid (**86,4 %**) et **Modèle final 9 mesures (87,9 % Acc / 87,2 % F1)**.",
    ], font_size=12.3, space_after=10, bullet_color=C_TEAL, numbered=True)

    add_picture_fit(s, "fig_s10_cls_progression.png", 6.38, 1.82, 6.40, 4.95)
    set_notes(s, "Personne 4 (1:00) — Expliquer le raisonnement : pourquoi l'encodeur seul échoue et comment chaque saut (+15 pts avec up4, +10 pts avec mesures cliniques) confirme notre hypothèse géométrique.")

    # ------------------------------------------------------------------
    # SLIDE 11 — Classification (2/3) : Modèle final 9 mesures (1:00)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Classification (2/3) : Modèle final retenu (9 mesures) & Résultats", "Classification", 11, "1 min 00",
               "Transférer le U-Net pour **mesurer le cœur** puis classer par une couche linéaire est le plus performant (**87,9 %**), stable (**±5,6 %**) et **100 % explicable**.")

    add_rect(s, 0.55, 1.66, 12.23, 0.52, C_LIGHT, line=C_BORDER, rounded=True)
    add_textbox(s, 0.70, 1.72, 11.95, 0.40,
                "**Pipeline livré :** IRM ED & ES  →  UNetPaper32 (figé)  →  MinArea50  →  Volumes (RV, Myo, LV)  →  **9 mesures**  →  Z-score  →  **Linear(9 → 5)**",
                font_size=12.0, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_bullets(s, 0.55, 2.26, 12.23, 0.95, [
        "**9 mesures :** EF_LV, EF_RV, RV/LV, Myo/LV, RV_ED, Myo_ED, LV_ED, RV_ES, LV_ES — **aucune métadonnée externe (taille/poids) requise** → robuste sur le jeu de test caché.",
        "**5-fold CV (66 patients) :** **Accuracy 87,9 % (58/66)**, **Macro-F1 87,2 %**, **Balanced Acc 86,8 %** — Recall : HCM 94 %, DCM 92 %, NOR 87 %, MINF 87 %, ARV 75 %.",
    ], font_size=11.6, space_after=4, bullet_color=C_TEAL)

    add_picture_fit(s, "fig_s11_cm_and_weights.png", 0.55, 3.26, 12.23, 3.66)
    set_notes(s, "Personne 4 (1:00) — Pointer la heatmap de droite : chaque poids retrouve exactement la cardiologie clinique (HCM = +Myo_ED/+Myo/LV, ARV = +RV_ED/+RV_ES, DCM = -EF_LV/-RV/LV, NOR = +EF_LV).")

    # ------------------------------------------------------------------
    # SLIDE 12 — Classification (3/3) : Interprétabilité (1:00)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Classification (3/3) : Interprétabilité (HiResCAM & t-SNE)", "Classification", 12, "1 min 00",
               "Nos réseaux hybrides regardent **les bonnes structures anatomiques** et organisent naturellement les 5 pathologies en clusters cohérents.")

    add_picture_fit(s, "fig_s12_gradcam_3cls.png", 0.55, 1.66, 6.50, 4.45)
    add_textbox(s, 0.55, 6.16, 6.50, 0.78,
                "**HiResCAM out-of-fold (Transfer_Hybrid, 86,4 %) :**\n**DCM** → cavité VG dilatée   |   **HCM** → paroi myocardique hypertrophiée   |   **ARV** → VD dilaté.",
                font_size=10.8, color=C_NAVY, align=PP_ALIGN.CENTER)

    add_picture_fit(s, "fig_s12_tsne_hybrid.png", 7.20, 1.66, 5.58, 4.45)
    add_textbox(s, 7.20, 6.16, 5.58, 0.78,
                "**t-SNE 2D (Procrustes OOF) + 4 patients Data/val sans label :**\n001→DCM, 012→MINF, 052→MINF, 061→NOR (**4/4 identiques** au modèle 9 mesures).",
                font_size=10.8, color=C_NAVY, align=PP_ALIGN.CENTER)
    set_notes(s, "Personne 4 (1:00) — Mentionner qu'on est passé de Grad-CAM standard à HiResCAM pour éviter l'annulation des gradients négatifs sur NOR/HCM, et souligner l'accord 4/4 sur les 4 patients Data/val sans métadonnées.")

    # ------------------------------------------------------------------
    # SLIDE 13 — Discussion : Limites & améliorations (1:15)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Discussion : Limites & Pistes d'amélioration", "Discussion", 13, "1 min 15",
               "Regard critique sur la validité statistique de nos résultats et **pistes concrètes** pour aller plus loin.")

    # Left card: Limites
    add_rect(s, 0.55, 1.74, 5.95, 5.05, C_RED_BG, line=C_RED, line_pt=1.2, rounded=True)
    add_textbox(s, 0.78, 1.90, 5.50, 0.42, "Limites identifiées", font_size=16, color=C_RED, bold=True)
    add_bullets(s, 0.78, 2.40, 5.50, 4.20, [
        "**Taille de validation réduite :** Data/val = seulement **4 patients** (74 coupes) en segmentation ; **66 patients** en classification (1 patient = 1,5 pt d'accuracy).",
        "**Chevauchement partiel (12/66) :** les 12 patients annotés de Tâche 1 entrent aussi dans la CV de Tâche 2 *(zéro fuite de diagnostic, mais masques légèrement meilleurs sur ces 12 cas)*.",
        "**Volumes en pixels (non en mL) :** absence d'espacement voxel (spacing) dans les PNG → limite les volumes absolus (DCM ↔ MINF).",
        "**Variance GPU :** ~±0,02 Dice entre seeds aléatoires.",
    ], font_size=12.4, space_after=10, bullet_color=C_RED)

    # Right card: Améliorations
    add_rect(s, 6.83, 1.74, 5.95, 5.05, C_TEAL_BG, line=C_TEAL, line_pt=1.2, rounded=True)
    add_textbox(s, 7.06, 1.90, 5.50, 0.42, "Améliorations envisagées", font_size=16, color=C_TEAL, bold=True)
    add_bullets(s, 7.06, 2.40, 5.50, 4.20, [
        "**Prétraitement & SSL :** normalisation par image (clipping 1–99 % + z-score), **déformations élastiques** et **CutMix** dans Mean Teacher.",
        "**LCC 3D volumique :** supprimer les faux positifs sur coupes vides d'apex/base que le LCC 2D ne peut pas détecter.",
        "**Features segmentaires (Bull's-Eye polaire 6 secteurs) :** distinguer l'atteinte localisée (**MINF**) de la dilatation homogène (**DCM**).",
        "**Encodeur pré-entraîné** (ResNet34-UNet) pour renforcer la généralisation inter-patients.",
    ], font_size=12.4, space_after=10, bullet_color=C_TEAL)
    set_notes(s, "Personne 4 (1:15) — Montrer la maturité critique : assumer explicitement la limite des 12/66 patients communs et l'absence de spacing physique, puis proposer des solutions ciblées.")

    # ------------------------------------------------------------------
    # SLIDE 14 — Conclusion (0:30)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    add_chrome(s, "Conclusion", "Conclusion", 14, "0 min 30",
               "Une démarche expérimentale rigoureuse qui répond aux deux tâches avec des modèles **sobres, performants et interprétables**.")

    cards = [
        (0.55, C_BLUE, "1. Segmentation (Tâche 1)",
         "Inpainting + Mean Teacher + TTA + PostDAE + LCC",
         "Dice : 0,9073   |   HD : -31 % (4,79 px)",
         "Ensemble Top-3 HPO : **0,9098 Dice**, 0,8371 IoU, 14 missed (-33 %)."),
        (4.78, C_TEAL, "2. Classification (Tâche 2)",
         "Transfert figé → 9 mesures → Linear(9 → 5)",
         "Accuracy : 87,9 %   |   Macro-F1 : 87,2 %",
         "5-fold CV sans métadonnées externes + validé par **HiResCAM** et **t-SNE**."),
        (9.01, C_AMBER, "3. Remise prête à l'emploi",
         "Dossier rendu_final/ autonome (34 Mo)",
         "2 notebooks clés en main + poids + sample/",
         "Inférence directe, reproductible et sans code d'entraînement superflu."),
    ]
    for cx, col, head, sub, metric, foot in cards:
        add_rect(s, cx, 1.85, 3.77, 3.35, C_LIGHT, line=C_BORDER, rounded=True)
        add_rect(s, cx, 1.85, 3.77, 0.10, col)
        add_textbox(s, cx + 0.18, 2.08, 3.42, 0.42, head, font_size=15, color=col, bold=True)
        add_textbox(s, cx + 0.18, 2.58, 3.42, 0.62, sub, font_size=12.2, color=C_NAVY, bold=True)
        add_rect(s, cx + 0.18, 3.32, 3.42, 0.62, C_WHITE, line=col, line_pt=1.0, rounded=True)
        add_textbox(s, cx + 0.22, 3.36, 3.34, 0.54, metric, font_size=12.0, color=C_NAVY, bold=True,
                    align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s, cx + 0.18, 4.08, 3.42, 0.95, foot, font_size=11.2, color=C_SLATE)

    add_textbox(s, 0.55, 5.62, 12.23, 0.60, "Merci de votre attention !",
                font_size=28, color=C_NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s, 0.55, 6.22, 12.23, 0.40, "Questions & discussion",
                font_size=15, color=C_TEAL, bold=True, align=PP_ALIGN.CENTER)

    set_notes(s, """Personne 4 (0:30) — Résumer en 3 points et ouvrir aux questions.

QUESTIONS PROBABLES DU JURY :
1) Anti-collapse / non-fuite du post-traitement neuronal ?
   → Corruptions synthétiques réalistes + split interne par patient sur Data/train (10/2) ; Data/val n'est jamais touché pendant l'entraînement ni la sélection d'époque.
2) Pourquoi le modèle 9 mesures n'utilise pas Height/Weight ?
   → Les ratios (EF_LV, EF_RV, RV/LV, Myo/LV) sont invariants d'échelle, 9 mesures atteignent déjà 87,9 % (meilleur que 86,4 % avec BSA) et fonctionnent sans Info-Pat sur un test caché.
3) Fuite sur les 12 patients communs entre segmentation et classification ?
   → Pas de fuite d'étiquette (le U-Net n'a jamais vu le diagnostic), mais masques légèrement meilleurs sur ces 12 patients — limite assumée en Slide 13.""")

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size // 1024} KB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
