# Plan de présentation — MTI 865 (12–14 minutes)

Découpage en **14 slides calibré pour 13 minutes** (~50–60 s/slide), construit autour d’une démarche **« hypothèse → expérimentation → constat → solution technique »**.

---

## Vue d’ensemble du timing (13 min)

| Partie | Slides | Durée |
|---|---|---:|
| 1. Introduction | Slides 1–2 | 1 min 15 |
| 2. Exploration des données (EDA) | Slide 3 | 1 min 15 |
| 3. Présentation des métriques | Slide 4 | 1 min 00 |
| 4. Segmentation (Tâche 1) | Slides 5–9 | 4 min 45 |
| 5. Classification (Tâche 2) | Slides 10–12 | 3 min 00 |
| 6. Discussion (limites & améliorations) | Slide 13 | 1 min 15 |
| 7. Conclusion | Slide 14 | 0 min 30 |

---

## Détail slide par slide

### Slide 1 — Page de titre *(0:15)*
- **Contenu** : Titre (*Analyse d’IRM cardiaque ACDC : Segmentation semi-supervisée et diagnostic par transfert*), noms de l’équipe, MTI 865 — ÉTS.
- **Visuel** : Vignette 3D issue de `results/heart_3d/hearts_3d_ed_vs_es.png`.

### Slide 2 — Introduction & problématique *(1:00)*
- **Message clé** : Deux tâches liées sur IRM cine-MR (challenge ACDC) avec un défi central : **très peu de données annotées**.
- **Contenu** :
  - **Tâche 1** : segmenter 4 classes (`BG`, `RV`, `Myo`, `LV`) avec seulement **204 images annotées** (12 patients) + **1004 non-annotées** (54 patients).
  - **Tâche 2** : diagnostiquer **5 pathologies** (`NOR`, `MINF`, `DCM`, `HCM`, `ARV`) sur **66 patients** en transférant le réseau de segmentation.
  - **Fil rouge** : démarche itérative (identifier les vrais goulots d’étranglement par l’expérience avant de complexifier).
- **Visuel** : Schéma en 2 blocs `IRM (ED & ES) → [Tâche 1 : U-Net + Post-traitement] → Masques → [Tâche 2 : Transfert] → Diagnostic`.

---

### Slide 3 — Exploration des données (EDA) *(1:15)*
- **Message clé** : L’EDA révèle 4 contraintes physiques/statistiques qui dictent directement nos choix techniques.
- **Contenu** *(Constat → Conséquence)* :
  - **Couverture** : `12` patients annotés (masques), `54` non-annotés — mais **tous les 66 ont un diagnostic** (`val` = 4 patients sans métadonnées) → *5-fold CV stratifiée par patient*.
  - **Déséquilibre** : `ARV = 8` patients (12 %) vs `HCM = 16` (24 %) → *stratification + Macro-F1 / Recall*.
  - **Géométrie** : le cœur n’occupe que **2,8 %** des pixels `256×256` (max `7,2 %`, boîte max `81×85 px`) → *fort déséquilibre fond/objet + intérêt d’un recadrage ROI `128×128`*.
  - **Volume & cycle** : appariement parfait `ED/ES` (66/66), mais profondeur variable `Z ∈ [6, 16]` et fort écart de contraste inter-patients → *augmentations photométriques + agrégation volumique*.
- **Visuel** : 2 mini-graphiques tirés de `classification/eda_classification.ipynb` (répartition des 5 pathologies + scatter boîte englobante du cœur vs `128×128`).

---

### Slide 4 — Présentation des métriques *(1:00)*
- **Message clé** : Le Dice seul ne suffit pas en imagerie médicale — il masque les faux positifs distants et les erreurs topologiques.
- **Contenu** :
  - **Tâche 1 (Segmentation, hors fond `BG` qui vaut ~97 % des pixels)** :
    - *Recouvrement* : **Dice** et **IoU** (RV, Myo, LV + moyenne).
    - *Contours* : **Hausdorff (HD)**, **HD95**, **ASD** (en pixels) + **`missed`** (coupes où une structure est manquée ou hallucinée).
    - *Sélection robuste* : moyenne sur les **10 dernières époques** (`last10_dice`) pour ne pas choisir un pic isolé sur 4 patients de validation.
  - **Tâche 2 (Classification)** : **Accuracy**, **Balanced Accuracy**, **Macro-F1**, **Recall par classe** et **matrice de confusion** (en 5-fold CV stricte, dernière époque, zéro fuite patient).
- **Visuel** : Petit schéma illustrant pourquoi un petit îlot faux positif loin du cœur change à peine le Dice (`-0.005`) mais fait exploser la **HD** (`4 px → 45 px`).

---

### Slide 5 — Segmentation (1/5) : Architecture & apprentissage supervisé *(0:55)*
- **Message clé** : Première découverte expérimentale — la **capacité du réseau** et les **augmentations** sont les deux plus gros leviers initiaux.
- **Contenu** *(progression en escalier)* :
  1. `UNet` baseline du cours (60k params, 50 ep) → **collapse sur le fond (`Dice = 0`)** : seulement 650 pas d’optimiseur.
  2. `UNet` 300 ep → plafonne à `0.66–0.69` (capacité insuffisante).
  3. **`UNetPaper32`** (Ronneberger et al., `padding=1`, `BatchNorm`, 7,8 M params) → bond à **`0.85–0.86`** (+17 pts).
  4. **Preprocessing & Augmentations** (flips, affine ±20°/±25 px/scale/shear, luminosité/contraste) → **`0.90–0.91`** (+5 pts).
  - *Note sur la loss* : une fois le modèle assez large, `CCE`, `Dice` et `CCE+Dice` convergent à ~1 pt près ; on retient `FocalCEDiceLoss` (+ test `Focal+Tversky` qui coupe `missed` à 10).
- **Visuel** : Graphique en escalier `0.00 → 0.69 → 0.86 → 0.90+` montrant chaque saut de Dice.

### Slide 6 — Segmentation (2/5) : Exploiter les 1004 images non-annotées *(1:00)*
- **Message clé** : Le *pseudo-labeling* naïf échoue par *confirmation bias* — le **pré-entraînement inpainting + Mean Teacher** débloque le semi-supervisé.
- **Contenu** :
  - **Échec instructif — Pseudo-labeling (`t = 0.9`)** : `0.913` vs `0.914` (aucun gain). *Diagnostic* : le modèle est sur-confiant et garde **99 % des pixels**, donc il ré-apprend ses propres erreurs.
  - **Solution retenue — Pipeline en 2 temps** :
    1. **Pré-entraînement auto-supervisé par *inpainting*** (50 ep sur les **1208 images**, perte L1 90 % masqué) → évite le collapse en Mean Teacher (`ep500` sans warm-start collapse à `0.024` vs `0.897` avec warm-start).
    2. **Mean Teacher (`Student` + `Teacher EMA α=0.99`)** : consistance `MSE` (`λ_max=10`, rampe sigmoïde 30 ep) entre vue propre (Teacher) et vue perturbée (Student), **AMP + CosineAnnealingLR**.
  - **Exploration 2.5D (`[z-1, z, z+1]`)** : réduit fortement `HD` (`7.35 → 5.91 px`) et `missed` (`18 → 13`), mais le 2D `ep200_warm` reste notre meilleure base (`Dice 0.9019`, `HD95 3.93 px`).
- **Visuel** : Schéma `Inpainting (1208 imgs) → Warm-start → Mean Teacher (Student / EMA Teacher)`.

### Slide 7 — Segmentation (3/5) : Optimisation d’hyperparamètres (Random Search) *(0:55)*
- **Message clé** : Un Random Search en 2 phases (*Successive Halving*) identifie les hyperparamètres critiques et offre un **ensemble Top-3** à **0.9098 Dice**.
- **Contenu** :
  - **Protocole** : Phase 1 (`20` configs × `90` ep, sélection robuste `last10_dice`) → Phase 2 (`Top 4` × `200` ep).
  - **Découvertes clés** :
    - `batch_size = 16` domine largement `32` (**5/5** du Top 5 : 13 updates/époque → meilleure dynamique EMA).
    - `enc_lr_ratio = 1.0` > `0.3/0.5` (laisser tout l’encodeur s’adapter à `lr ∈ [1e-3, 1.9e-3]`).
    - Consistance **`MSE` > `soft_kl`** et bruit modéré (`noise_std = 0.03–0.05`).
  - **Gain** : meilleur modèle seul `0.9058` (`HD 5.16 px`) et **Ensemble Top-3 (`FocalCEDice` + `CCEDice`) → `0.9098` Dice, `0.8371` IoU, `14` missed (-33 %)**.
- **Visuel** : `results/hpo/phase1_hp_sensitivity.png` + `results/hpo/final_hpo_comparison.png`.

### Slide 8 — Segmentation (4/5) : Post-traitement morphologique & neuronal *(1:00)*
- **Message clé** : Combiner **TTA + post-traitement neuronal résiduel + LCC** coupe la distance de Hausdorff de **31–32 %** sans toucher au U-Net.
- **Contenu** :
  - **Diagnostic sur `ep200_warm`** : les erreurs restantes sont des îlots RV distants (`HD_RV = 11.9 px`), des trous internes et une sur-épaisseur du Myo (`HD_Myo = 6.75 px`).
  - **Piège contourné (anti-collapse sur l’identité)** : entraîner sur les prédictions `train` du U-Net apprendrait l’identité → entraînement sur **corruptions synthétiques réalistes** + **split interne par patient (10/2, zéro fuite sur `Data/val`)** + **`RefinerLoss`** (pénalité de distance euclidienne) + **tête résiduelle initialisée à zéro**.
  - **4 architectures comparées** : `ResidualRefiner` (29k), `PostDAE_MaskOnly`, `PostDAE_ImgMask`, `ROIRefiner` (Coarse-to-Fine `128×128`).
  - **Résultats** :
    - **`PostDAE_MaskOnly + TTA + LCC`** *(retenu pour le rendu)* : **Dice `0.9073`**, **IoU `0.8329`**, **HD `4.79 px` (-31 %)**.
    - **`ROIRefiner + LCC`** : meilleure **HD `4.70 px` (-32 %)** et meilleur Myo (`HD_Myo 6.75 → 2.66 px`).
- **Visuel** : `results/neural_postprocessing/visual_worst_hd.png` (2–3 lignes les plus parlantes) + mini-tableau comparatif.

### Slide 9 — Segmentation (5/5) : Bilan quantitatif & reconstruction 3D *(0:55)*
- **Message clé** : Validation qualitative en 3D — nos masques capturent fidèlement la mécanique cardiaque (Diastole vs Systole).
- **Contenu** :
  - Tableau récapitulatif compact : `UNet baseline (0.69)` → `UNetPaper32 aug (0.90)` → `Mean Teacher ep200_warm (0.902 / HD 6.91)` → **`+ TTA + PostDAE + LCC` (`0.9073 / HD 4.79 px`)** → **`Ensemble Top-3 HPO` (`0.9098 / IoU 0.8371`)**.
  - **Fidélité 3D sur `Data/val` (`patient001`)** : **`Dice 3D = 0.935` en ED** et **`0.862` en ES**.
- **Visuel** : `results/heart_3d/val_3d_gt_vs_pred_patient001.png` à gauche + GIF `results/heart_3d/hearts_3d_heartbeat_NOR_vs_DCM.gif` à droite (`NOR LV_EF=61%` vs `DCM LV_EF=17%`).

---

### Slide 10 — Classification (1/3) : Pourquoi le transfert naïf échoue & stratégie progressive *(1:00)*
- **Message clé** : L’encodeur seul sur 1 coupe ne suffit pas (57 %) — il faut exploiter **les features décodées haute résolution**, le **couple ED/ES** et le **volume complet**.
- **Contenu** *(progression en 4 étapes sur les mêmes 5 folds stratifiés, 66 patients, dernière époque)* :
  1. **Encodeur gelé (`down4` seul)** : `57.6 %` Acc / `54.5 %` F1 *(et 23–46 % coupe par coupe)* → perd la géométrie fine, rate `DCM` et `ARV`.
  2. **U-Net complet gelé (`up4`)** : bond de **+15 pts → `72.7 %` Acc / `73.3 %` F1** → prouve que le décodeur concentre l’information anatomique.
  3. **Fine-tuning partiel (`up3 + up4`)** : **`77.3 %` Acc / `76.8 %` F1** *(et `Transfer_CNN` avec ROI `128×128` + Attention-MIL : `72.7 %`, 100 % neuronal)*.
  4. **Transfert par mesures cliniques issues du U-Net** : **`Transfer_Hybrid` (`86.4 %`)** et **Modèle final 9 mesures (`87.9 %` Acc / `87.2 %` F1)**.
- **Visuel** : Barres horizontales `57.6 % → 72.7 % → 77.3 % → 86.4 % → 87.9 %`.

### Slide 11 — Classification (2/3) : Modèle final retenu (9 mesures) & résultats *(1:00)*
- **Message clé** : Transférer le U-Net pour **mesurer le cœur** puis classer par une couche linéaire simple est à la fois **le plus performant (87.9 %)**, **le plus stable (±5.6 %)** et **100 % explicable**.
- **Contenu** :
  - **Pipeline livré** : `Images ED & ES → UNetPaper32 (figé) → MinArea50 → Volumes (RV, Myo, LV) → 9 mesures → Normalisation → Linear(9 → 5)`.
  - **Les 9 mesures** : `EF_LV`, `EF_RV`, `RV/LV`, `Myo/LV`, `RV_ED`, `Myo_ED`, `LV_ED`, `RV_ES`, `LV_ES` (**aucune métadonnée externe taille/poids requise**, donc robuste sur le jeu de test caché).
  - **Résultats 5-fold CV (66 patients)** : **Accuracy `87.9 %` (58/66)**, **Macro-F1 `87.2 %`**, **Balanced Acc `86.8 %`** (`DCM 92 %`, `HCM 94 %`, `NOR 87 %`, `MINF 87 %`, `ARV 75 %`).
- **Visuel** : Matrice de confusion du modèle 9 mesures + carte des contributions linéaires par mesure (`contributions.png` de la branche `dylan`).

### Slide 12 — Classification (3/3) : Interprétabilité visuelle (HiResCAM & espace latent t-SNE) *(1:00)*
- **Message clé** : Nos réseaux neuronaux hybrides regardent **les bonnes structures anatomiques** et organisent naturellement les 5 pathologies en 5 clusters cohérents.
- **Contenu** :
  - **HiResCAM out-of-fold** (`Transfer_Hybrid`, `86.4 %`) :
    - `HCM` → focalisé **pile sur la paroi hypertrophiée du myocarde**.
    - `ARV` → focalisé **pile sur le ventricule droit dilaté**.
    - `DCM` → focalisé sur la cavité du VG dilatée.
  - **t-SNE 2D (alignement Procrustes out-of-fold)** : 5 clusters bien séparés + projection cohérente des **4 patients sans métadonnées de `Data/val`** (`001→DCM`, `012→MINF`, `052→MINF`, `061→NOR` — **4/4 identiques** entre `Transfer_Hybrid` et le modèle final 9 mesures).
- **Visuel** : `results/classification/gradcam_by_class.png` (`DCM`, `HCM`, `ARV`) + `results/latent_space/latent_space_pca_tsne.png` (panneau t-SNE `Transfer_Hybrid`).

---

### Slide 13 — Discussion : Limites & pistes d’amélioration *(1:15)*
- **Message clé** : Regard critique sur la validité statistique et pistes concrètes pour aller plus loin.
- **Limites identifiées** :
  - **Taille de la validation** : `Data/val` = seulement **4 patients** (74 coupes) pour la segmentation, et **66 patients** en classification (1 patient = 1,5 pt d’accuracy).
  - **12/66 patients** utilisés pour entraîner la segmentation servent aussi dans la CV de classification *(pas de fuite de diagnostic, mais masques légèrement meilleurs sur ces 12 patients)*.
  - **Volumes en pixels (non en mL)** : pas d’espacement voxel (`spacing`) dans les PNG, ce qui limite les volumes absolus (`DCM ↔ MINF`).
  - **Variance GPU** (~±0.02 Dice entre seeds).
- **Améliorations envisagées** :
  - **Normalisation par image** (clipping 1–99 % + z-score) + **déformations élastiques** + **CutMix** dans Mean Teacher.
  - **LCC 3D volumique** (supprime les faux positifs sur coupes vides d’apex/base que le LCC 2D ne voit pas).
  - **Features segmentaires (Bull’s-Eye polaire 6 secteurs)** pour mieux séparer `MINF` (localisé) de `DCM` (homogène), et **encodeur pré-entraîné** (ResNet34-UNet).

---

### Slide 14 — Conclusion *(0:30)*
- **Message clé** : Une démarche expérimentale rigoureuse qui répond aux deux tâches avec des modèles sobres, performants et interprétables.
- **Points clés à retenir** :
  1. **Tâche 1** : `Inpainting + Mean Teacher + TTA + PostDAE + LCC` → **Dice `0.9073`**, **HD `-31 %` (`4.79 px`)** (et **Ensemble Top-3 HPO → `0.9098` Dice, `0.8371` IoU**).
  2. **Tâche 2** : Transfert par mesures issues du U-Net (`9` mesures → couche linéaire) → **Accuracy `87.9 %` / Macro-F1 `87.2 %`** (5-fold CV, sans métadonnées externes) + validation visuelle par **HiResCAM** et **t-SNE**.
  3. **Remise prête à l’emploi** : dossier `rendu_final/` autonome (34 Mo), testable directement sur `./sample/`.

---

## Conseils & préparation aux questions du jury

### Répartition suggérée (équipe de 4)
- **Personne 1** : Intro + EDA + Métriques (Slides 1–4, ~3 min 30)
- **Personne 2** : Segmentation architecture + semi-supervisé + HPO (Slides 5–7, ~3 min)
- **Personne 3** : Post-traitement neuronal + 3D (Slides 8–9, ~2 min)
- **Personne 4** : Classification (progression + 9 mesures + HiResCAM/t-SNE) + Discussion/Conclusion (Slides 10–14, ~4 min 30)

### 3 questions probables & réponses courtes
1. **« Comment évitez-vous que votre post-traitement neuronal apprenne l’identité ou surapprenne sur `Data/val` ? »**  
   → Corruptions synthétiques réalistes + split interne par patient sur `Data/train` (10/2) ; `Data/val` n’est jamais touché pendant l’entraînement ni la sélection d’époque.
2. **« Pourquoi le modèle final à 9 mesures n’utilise-t-il pas `Height`/`Weight` ? »**  
   → Les ratios (`EF_LV`, `EF_RV`, `RV/LV`, `Myo/LV`) sont invariants d’échelle, les 9 mesures atteignent déjà 87,9 % (meilleur que 86,4 % avec BSA) et le modèle fonctionne sans fichier `Info-Pat` sur un jeu de test caché.
3. **« N’y a-t-il pas de fuite sur les 12 patients communs entre segmentation et classification ? »**  
   → Pas de fuite d’étiquette (le U-Net n’a jamais vu le diagnostic), mais ses masques peuvent être légèrement plus précis sur ces 12 patients — limite explicitement présentée en Slide 13.
