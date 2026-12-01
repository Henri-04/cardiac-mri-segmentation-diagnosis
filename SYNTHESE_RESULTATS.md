# Synthèse des méthodes et résultats — Projet MTI 865 (ACDC)

Document récapitulatif de l’ensemble des expérimentations réalisées sur la branche `teacher_student_henri` pour partager les résultats avec l’équipe et préparer le **rapport scientifique** et la **présentation orale**.

---

## 1. Organisation du dépôt

Tous les notebooks ont été rangés par tâche dans `segmentation/` et `classification/` (chacun repositionne automatiquement le répertoire courant à la racine du projet pour que `src/`, `Data/` et `results/` fonctionnent directement).

```text
projet_cnn_mti865/
├── segmentation/
│   ├── exploration.ipynb            # Exploration initiale images/masques (Tâche 1)
│   ├── pretraining.ipynb            # Pré-entraînement auto-supervisé par inpainting (1208 images)
│   ├── clean_T_S.ipynb              # Mean Teacher 2D (UNetPaper32 + FocalCEDice + AMP)
│   ├── clean_T_S_25D.ipynb          # Mean Teacher 2.5D (pile de 3 coupes [z-1, z, z+1])
│   ├── random-search.ipynb          # HPO Random Search en 2 phases (20 essais → Top 4 + Ensemble Top-3)
│   ├── evaluation.ipynb             # Banc d’évaluation comparative de checkpoints
│   ├── analysis.ipynb               # Analyse des courbes sauvegardées (last-10 mean ± std)
│   ├── postprocessing.ipynb         # Post-traitement morphologique classique (OpenCV)
│   ├── neural_postprocessing.ipynb  # Banc comparatif de post-traitement neuronal (4 architectures + TTA + LCC)
│   └── heart_3d.ipynb               # Reconstruction 3D du cœur (ED vs ES, GT vs Pred, GIFs rotatif & battement)
├── classification/
│   ├── eda_classification.ipynb     # EDA dédiée à la Tâche 2 (justifie chaque choix d’architecture)
│   ├── classification.ipynb         # Diagnostic 5 classes par transfert (CardiacTransferNet + 5-fold CV + HiResCAM)
│   ├── diagnosis_features.ipynb     # Approche tabulaire par features cliniques (LogReg / Random Forest)
│   └── latent_space.ipynb           # Espace latent diagnostique (Procrustes OOF, PCA 2D, t-SNE 2D, voisins Data/val)
├── src/
│   ├── unet.py, losses.py, metrics.py, medical_datasets.py, training.py
│   ├── utils.py                     # Chargement modèles, TTA 4 vues, LCC / MinArea (SciPy)
│   ├── evaluation.py                # Évaluation unifiée (Dice, IoU, HD, HD95, ASD, missed) & tableaux Δ
│   ├── neural_postproc.py           # Corruptions synthétiques, RefinerLoss, ResidualRefiner, PostDAE, ROIRefiner
│   └── classification.py, features.py, plots.py, pseudo_labeling.py
└── results/
    ├── models/                      # Checkpoints (inpainting, Mean Teacher, HPO Top-4, postproc_*.pth)
    ├── neural_postprocessing/       # CSV & PNG du banc de post-traitement neuronal
    ├── hpo/                         # CSV & PNG du Random Search 2 phases
    ├── heart_3d/                    # Rendus 3D PNG & animations GIF (rotation + battement)
    ├── classification/              # CSV & PNG (courbes 5-fold, matrices de confusion, HiResCAM)
    └── latent_space/                # Embeddings .npz, projections PCA/t-SNE & voisins Data/val
```

---

## 2. Tâche 1 — Segmentation semi-supervisée (ACDC)

**Données** : `204` images annotées (`12` patients), `1004` images non-annotées (`54` patients), `74` images de validation (`4` patients). Classes foreground évaluées : **RV** (1), **Myo** (2), **LV** (3).

### 2.1 Pré-entraînement & apprentissage semi-supervisé (Mean Teacher)

- **Pré-entraînement auto-supervisé (`pretraining.ipynb`)** : reconstruction par *inpainting* (4 trous `40×40` dans la zone centrale, perte L1 pondérée 90 % masqué / 10 % visible, 50 époques sur les **1208 images** `Img` + `Img-Unlabeled`) → `UNetPaper32_inpainting_ep50.pth`. L’initialisation *warm-start* évite le collapse observé sans pré-entraînement (`ep500` sans `_warm` a collapsé à `0.024` Dice).
- **Mean Teacher (`clean_T_S.ipynb` & `clean_T_S_25D.ipynb`)** : `UNetPaper32` (7,8 M params), perte supervisée `FocalCEDiceLoss (γ=1.5)`, consistance non supervisée `MSE` (`λ_max=10`, rampe sigmoïde 30 époques, EMA `α=0.99`, perturbations géométriques + bruit photométrique sur le Student), **AdamW** + **CosineAnnealingLR** + précision mixte **AMP**.

| Modèle Mean Teacher (brut sur `Data/val`) | Dice mean | RV / Myo / LV | IoU mean | HD (px) | HD95 (px) | Missed |
|---|---:|---|---:|---:|---:|---:|
| `2D ep500_warm` (`bs=64`) | 0.8966 | 0.862 / 0.869 / 0.959 | 0.8156 | 7.35 | 5.02 | 18 |
| `2.5D ep210_warm` (`bs=16`, 3 coupes) | 0.8968 | 0.857 / 0.870 / 0.964 | 0.8164 | 5.91 | 4.16 | **13** |
| **`2D ep200_warm`** *(meilleure base individuelle)* | **0.9019** | **0.869 / 0.873 / 0.964** | **0.8243** | 6.91 | **3.93** | 21 |

> **Constats clés** : (1) le 2.5D réduit fortement les faux positifs sur coupes vides (`missed` `18 → 13`) et la HD (`7.35 → 5.91 px`) ; (2) à `500` époques le modèle surapprend légèrement par rapport à `200` époques (`0.8966` vs `0.9019`).

---

### 2.2 Post-traitement neuronal (`neural_postprocessing.ipynb`)

**Motivation** : réduire les erreurs de contours (HD / HD95 sur RV et Myo) et les faux positifs distants sans ré-entraîner le U-Net principal (`ep200_warm` figé).

**Protocole anti-fuite & anti-collapse sur l’identité** :
- **Split interne par patient sur `Data/train`** (10 patients entraînement / 2 patients validation interne) : `Data/val` n’est **jamais** utilisé pour entraîner ni sélectionner la meilleure époque.
- **Corruptions synthétiques réalistes** sur les masques GT (érosions/dilatations, décalages, trous, îlots faux positifs distants + calibration douce) mélangées à 30 % de prédictions bruitées du modèle de base.
- **Perte orientée Hausdorff (`RefinerLoss`)** : `FocalCEDiceLoss` + pénalité de distance euclidienne sur les faux positifs distants.
- **4 architectures résiduelles (tête initialisée à zéro)** comparées aux baselines `Brut`, `TTA (4 vues)` et `LCC (8-connexe)` :
  1. `ResidualRefiner` (~29k params) : CNN local dilaté (`3×3`, `d=1,2,4`) guidé par `(Image, probs)`.
  2. `PostDAE_MaskOnly` (~483k params) : mini U-Net 3 niveaux (prior anatomique global sur `probs` seuls).
  3. `PostDAE_ImgMask` (~483k params) : même mini U-Net conditionné par `(Image, probs)`.
  4. `ROIRefiner` (~483k params) : *Coarse-to-Fine* recadrant une ROI cardiaque `128×128` (met tout l’extérieur à fond).

| Méthode (sur `ep200_warm` figé, `Data/val`) | Dice | ΔDice | IoU | ΔIoU | HD (px) | ΔHD | HD95 (px) | ASD (px) | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_Brut` | 0.9019 | — | 0.8243 | — | 6.91 | — | 3.93 | 1.165 | 21 |
| `1_TTA` | 0.9058 | +0.0039 | 0.8303 | +0.0060 | 5.43 | -1.48 | 3.79 | 1.206 | 18 |
| `2_LCC` | 0.9025 | +0.0006 | 0.8253 | +0.0010 | 4.91 | -2.00 | 3.64 | 1.158 | 21 |
| `3_TTA+LCC` | 0.9072 | +0.0053 | 0.8326 | +0.0083 | 4.89 | -2.02 | 3.76 | 1.377 | 18 |
| **`PostDAE_MaskOnly_TTA+LCC`** *(meilleur Dice/IoU)* | **0.9073** | **+0.0054** | **0.8329** | **+0.0085** | 4.79 | -2.12 | 3.68 | 1.350 | 20 |
| **`ROIRefiner+LCC`** *(meilleure HD)* | 0.9033 | +0.0014 | 0.8262 | +0.0019 | **4.70** | **-2.21** | 3.49 | 1.135 | 17 |
| **`ResidualRefiner+LCC`** *(29k params, best HD95/ASD)* | 0.9014 | -0.0005 | 0.8233 | -0.0011 | 4.82 | -2.09 | **3.46** | **1.074** | 20 |
| `PostDAE_ImgMask_TTA+LCC` *(moins de missed)* | 0.9049 | +0.0030 | 0.8291 | +0.0048 | 4.84 | -2.06 | 3.62 | 1.231 | **16** |

> **Enseignements** :
> - La formulation **résiduelle initialisée à zéro** surpasse nettement la prédiction directe (testée en ablation : `0.901` vs `0.895`).
> - `PostDAE_MaskOnly` généralise mieux que la concaténation naïve `PostDAE_ImgMask` sur 10 patients (prior anatomique invariant au contraste), tandis que le guidage image est surtout efficace recadré sur le cœur (`ROIRefiner_TTA+LCC` obtient le **meilleur Myocarde** : `Dice_Myo = 0.8808`, `HD_Myo = 2.62 px` contre `6.74 px` en brut).

---

### 2.3 Optimisation d’hyperparamètres — Random Search en 2 phases (`random-search.ipynb`)

**Protocole** : *Successive Halving* sur `UNetPaper32` initialisé `inpainting_ep50` : **Phase 1** (`20` configs aléatoires × `90` époques, sélection robuste par moyenne des 10 dernières époques `last10_dice`) → **Phase 2** (`Top 4` × `200` époques complètes) + **Ensemble du Top-3**.

**Enseignements de la Phase 1 (20 essais)** :
- **`batch_size = 16`** domine largement `batch_size = 32` (**5/5** du Top 5 sont à `bs=16`, soit 13 steps/époque vs 7).
- **`enc_lr_ratio = 1.0`** bat `0.3` et `0.5` (**4/4** du Top 4 gardent le `lr` plein sur l’encodeur pré-entraîné).
- **`lr ∈ [1.0e-3, 1.9e-3]`**, consistance **`mse`** > `soft_kl`, et **`noise_std = 0.03–0.05`** (trop de bruit `0.10–0.15` dégrade la consistance).

| Méthode (comparaison finale sur `Data/val`) | Dice | ΔDice | IoU | ΔIoU | HD (px) | ΔHD | HD95 (px) | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_Baseline_ep200_Brut` | 0.9019 | — | 0.8243 | — | 6.91 | — | 3.93 | 21 |
| `1_Baseline_ep200 + TTA + PostDAE + LCC` | 0.9073 | +0.0054 | 0.8329 | +0.0085 | **4.79** | **-2.12** | 3.68 | 20 |
| `2_Best_HPO_4_T01_Brut` (`FocalCEDice`, `bs=16`, `lr=1e-3`, `mse`) | 0.9058 | +0.0039 | 0.8307 | +0.0063 | 5.16 | -1.75 | **3.62** | 20 |
| `3_Best_HPO_4_T01 + TTA + PostDAE + LCC` | 0.9053 | +0.0034 | 0.8296 | +0.0053 | 4.80 | -2.11 | 3.73 | 16 |
| **`4_Ensemble_Top3_Brut`** *(HPO_4_T01 + HPO_2_T12 + HPO_1_T19)* | **0.9098** | **+0.0079** | **0.8371** | **+0.0128** | 5.56 | -1.35 | 3.82 | **14** |
| `5_Ensemble_Top3 + TTA + PostDAE + LCC` | 0.9084 | +0.0065 | 0.8345 | +0.0102 | 5.22 | -1.69 | 4.08 | **14** |

> **Meilleur résultat global en segmentation** : l’**Ensemble Top-3 HPO** (combinant `FocalCEDiceLoss` et `CCEDiceLoss` issus du Random Search) atteint **`0.9098` Dice**, **`0.8371` IoU** (`+1.28 pt`) et coupe les coupes manquées d’un tiers (**`21 → 14`**). Pour la **distance de Hausdorff**, `Baseline/HPO + TTA + PostDAE/ROIRefiner + LCC` descend jusqu’à **`4.70–4.79 px`** (**-32 %**).

---

### 2.4 Reconstruction 3D (`heart_3d.ipynb`)

- Empilement des masques prédits (`ep200_warm + PostDAE_MaskOnly + TTA + LCC`) avec interpolation douce en Z (`LV` rouge, `Myo` vert translucide, `RV` cyan).
- **Fidélité 3D sur `Data/val` (`patient001`)** : **`Dice 3D = 0.935`** en ED (diastole) et **`0.862`** en ES (systole).
- Visuels prêts pour les slides dans `results/heart_3d/` : `hearts_3d_ed_vs_es.png` (`NOR`, `DCM`, `HCM`, `ARV`), `val_3d_gt_vs_pred_patient001.png`, `hearts_3d_rotation.gif` (rotation 360°) et `hearts_3d_heartbeat_NOR_vs_DCM.gif` (battement ED ↔ ES).

---

## 3. Tâche 2 — Diagnostic automatisé par apprentissage par transfert

**Objectif** : classer chaque patient en 5 groupes cliniques (`NOR`, `MINF`, `DCM`, `HCM`, `ARV`) en adaptant notre réseau de segmentation.

### 3.1 Analyse exploratoire en amont (`eda_classification.ipynb`)

| Constat EDA | Décision d’architecture justifiée |
|---|---|
| Les **54 patients** de `train/Img-Unlabeled` ont tous un diagnostic (`12 + 54 = 66` patients) ; les `4` patients de `val/Img` n’ont pas de métadonnées. | Exploiter les **66 patients** en **5-fold CV stratifiée par patient** (zéro fuite) + inférence qualitative sur `val/Img`. |
| Déséquilibre `ARV = 8 (12 %)` vs `HCM = 16 (24 %)` (rapport 1:2). | Stratification par classe, **poids inverses** dans `CrossEntropyLoss` + *label smoothing* (`0.05`), suivi du **Macro-F1 / Macro-Recall**. |
| Coupes `ED` et `ES` parfaitement appariées (`66/66`), profondeur variable `Z ∈ [6, 16]` (médiane `9`). | Entrée **appariée `(ED, ES)`** + différence de contraction, ré-échantillonnage **`Z = 8`**, agrégation volumique **Attention-MIL**. |
| Le cœur n’occupe que **`2,8 %`** des pixels `256×256` en moyenne (max `7,2 %`, boîte max `81×85 px`), fort écart de contraste inter-patients. | **Recadrage ROI `128×128`** autour du cœur, **encodeur `UNetPaper32` gelé** + guidage par les masques prédits. |
| `Height/Weight/BSA` seuls ne séparent pas les classes, mais les **biomarqueurs géométriques normalisés BSA** collent exactement aux définitions cliniques ACDC (et montrent la frontière `DCM ↔ MINF`). | Comparer **`Transfer_CNN`** (100 % neuronal) et **`Transfer_Hybrid`** (fusion end-to-end avec 14 biomarqueurs + *modality dropout* 25 %). |

---

### 3.2 Architecture `CardiacTransferNet` & progression des 3 approches (`classification.ipynb`)

Notre modèle réutilise **l’ensemble du réseau de segmentation `UNetPaper32` (`ep200_warm`)** :
1. **Branche Encodeur transféré (gelé)** : extrait `F_ED`, `F_ES` et **`F_ED − F_ES`** au niveau `down3` (`256×16×16`).
2. **Branche Guidée par les masques (`stem` léger)** : prend la ROI `128×128` (`[I_ED, I_ES, p_ED(3), p_ES(3), p_ED − p_ES(3)]`, 1re conv initialisée depuis `UNetPaper32.inc`).
3. **Fusion (`cam_conv`, cible HiResCAM)** → **`GAP + GMP`** (volumes + épaisseur locale) → **Attention-MIL** sur les `Z = 8` coupes → vecteur patient `pat_vec (128D)`.
4. **Entraînement** : **5-fold CV stratifiée**, **AMP + AdamW + CosineAnnealingLR**, évaluation **stricte à la dernière époque** (zéro biais de sélection d’époque).

| Approche | Réutilisation de `UNetPaper32` | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Remarques |
|---|---|---:|---:|---:|---:|---|
| **1. Transfert naïf 2D** (`UNetClassifier`) | Encodeur seul (1 coupe `256×256`) | ~23–46 % | — | — | — | Surapprend le thorax ; `DCM` & `ARV` à 0 % |
| **2. `Transfer_CNN`** *(100 % neuronal)* | Encodeur + 1re conv + masques ED/ES + ROI + Attention-MIL | **72.7 %** *(±5.4 %)* | 72.9 % | 72.8 % | **72.2 %** | Zéro feature manuelle ; fonctionne sans `Height/Weight` |
| **3. `Transfer_Hybrid`** *(SOTA ACDC)* | Idem + 14 biomarqueurs des masques (`+ modality dropout 25 %`) | **86.4 %** *(57/66)* | **86.7 %** | **85.6 %** | **85.8 %** | Meilleur équilibre sur les 5 classes + HiResCAM propres |

#### Détail par pathologie — `Transfer_Hybrid` (5-fold CV, 66 patients)

| Pathologie | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| **NOR** | 15 | **1.000** | 0.867 | **0.929** |
| **MINF** | 15 | 0.778 | **0.933** | 0.848 |
| **DCM** | 12 | 0.800 | 0.667 | 0.727 |
| **HCM** | 16 | 0.882 | **0.938** | **0.909** |
| **ARV** | 8 | **0.875** | **0.875** | **0.875** |

*(Quasi toutes les erreurs restantes sont `DCM ↔ MINF`, cliniquement proches car toutes deux à faible `LV_EF`.)*

---

### 3.3 Interprétabilité (HiResCAM) & Espace latent (`latent_space.ipynb`)

- **Class Activation Maps — HiResCAM** (Draelos & Carin, 2020, calculées **out-of-fold** dans `results/classification/gradcam_by_class.png`) :
  - **NOR** : focalisé sur la cavité du VG sain qui se contracte normalement.
  - **MINF** : focalisé sur la paroi hypocontractile du VG.
  - **DCM** : focalisé au cœur de la cavité du VG fortement dilatée.
  - **HCM** : focalisé **exactement sur la paroi myocardique hypertrophiée**.
  - **ARV** : focalisé **exactement sur le ventricule droit dilaté**.
- **Projection PCA 2D & t-SNE 2D (`latent_space.ipynb`)** : entraînement 5-fold à 120 époques + **alignement orthogonal de Procrustes** entre plis pour visualiser tous les embeddings *out-of-fold* dans un même repère (`results/latent_space/latent_space_pca_tsne.png`). Le t-SNE de `Transfer_Hybrid` sépare nettement les **5 clusters** et projette de façon très cohérente les **4 patients sans métadonnées de `Data/val`** :
  - `patient001` → **DCM** (`75 %`, plus proche voisin `patient013` DCM, `LV_EF=24 %`, `RV_EF=27 %`)
  - `patient012` → **MINF** (`79 %`, plus proche voisin `patient054` MINF, `LV_EF=20 %`, `RV_EF=64 %`)
  - `patient052` → **MINF** (`57 %`, plus proche voisin `patient045` MINF, `LV_EF=35 %`, `RV_EF=46 %`)
  - `patient061` → **NOR** (`74 %`, plus proche voisin `patient078` NOR, `LV_EF=65 %`, `RV_EF=51 %`)

---

## 4. Figures prêtes à intégrer au rapport et aux slides

| Section du rapport / slides | Fichier à utiliser |
|---|---|
| Post-traitement neuronal — courbes & barres comparatives | `results/neural_postprocessing/training_curves.png`, `metrics_comparison.png` |
| Post-traitement neuronal — amélioration visuelle sur pires HD | `results/neural_postprocessing/visual_worst_hd.png`, `visual_diff_PostDAE_MaskOnly_TTA+LCC.png` |
| Random Search — sensibilité hyperparamètres & bilan Ensemble Top-3 | `results/hpo/phase1_hp_sensitivity.png`, `phase2_top4_curves.png`, `final_hpo_comparison.png` |
| Présentation orale — cœurs 3D & animations GIF | `results/heart_3d/hearts_3d_ed_vs_es.png`, `val_3d_gt_vs_pred_patient001.png`, `hearts_3d_rotation.gif`, `hearts_3d_heartbeat_NOR_vs_DCM.gif` |
| Classification — courbes 5-fold & matrices de confusion | `results/classification/training_curves_5fold.png`, `confusion_matrices.png` |
| Interprétabilité — HiResCAM par pathologie & erreurs | `results/classification/gradcam_by_class.png`, `gradcam_errors.png` |
| Espace latent — PCA/t-SNE & voisins `Data/val` | `results/latent_space/latent_space_pca_tsne.png`, `val_nearest_neighbors_visual.png` |
