# MTI 865 — Remise finale (Segmentation & Classification)

### Equipe 3 :  BOST Henri - PANGUEL Adrien - SANSON Dylan
---
Dossier autonome contenant les définitions des modèles, les checkpoints sauvegardés et deux notebooks simples d'inférence pour les deux tâches du projet.

---

## 1. Contenu du dossier

```text
rendu_final/
├── README.md                     # Ce guide (installation, architecture, chargement)
├── requirements.txt              # Dépendances minimales
├── checkpoints/
│   ├── seg_unet.pth              # UNetPaper32 (Mean Teacher 2D + warm-start inpainting)
│   ├── seg_postproc.pth          # PostDAE_MaskOnly (post-traitement neuronal résiduel)
│   └── cls_final_model.pth       # Classifieur linéaire 9 mesures + statistiques de normalisation
├── src/
│   ├── __init__.py
│   ├── models.py                 # Définitions PyTorch : UNetPaper, PostDAE, SegmentationModel, CardiacDiagnosisModel
│   └── utils.py                  # Chargement d'images/patients, TTA, LCC / MinArea50, métriques
├── sample/                       # Exemple prêt à l'emploi (2 patients de validation : patient001 & patient061)
│   ├── Img/                      # 38 coupes IRM (ED + ES)
│   └── GT/                       # 38 masques vérité terrain
├── segmentation.ipynb            # Inférence & évaluation Tâche 1 (segmentation)
└── classification.ipynb          # Inférence & évaluation Tâche 2 (diagnostic)
```

---

## 2. Installation minimale

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Architecture des modèles

### Tâche 1 — Segmentation cardiaque (`SegmentationModel`)
Prédit 4 classes par pixel (`0 = BG`, `1 = RV`, `2 = Myo`, `3 = LV`) sur des coupes IRM `256×256` en niveaux de gris (`1` canal, valeurs dans `[0, 1]`) :

1. **Modèle principal (`UNetPaper`, 7,8 M params)** : architecture U-Net (Ronneberger et al., 2015) à 4 niveaux (`32 → 64 → 128 → 256 → 512`), convolutions `3×3` avec `padding=1` et `BatchNorm2d`, pré-entraîné par *inpainting* sur 1208 images puis entraîné en semi-supervisé (**Mean Teacher**, perte `FocalCEDiceLoss` + consistance `MSE`).
2. **Test-Time Augmentation (TTA)** : moyenne des probabilités softmax sur 4 vues (originale, flip H, flip V, rotation 180°).
3. **Post-traitement neuronal (`PostDAE`, 483k params)** : mini U-Net résiduel à 3 niveaux (`16 → 32 → 64 → 128`) entraîné sur des masques corrompus avec pénalité de distance euclidienne pour affiner les contours et réduire la distance de Hausdorff.
4. **Filtrage morphologique (`LCC`)** : conserve la plus grande composante connexe (8-connectée) par structure cardiaque.

> **Performances sur validation (74 coupes)** : **Dice = 0.9073** (`RV 0.880`, `Myo 0.877`, `LV 0.964`) | **IoU = 0.8329** | **HD = 4.79 px** | **HD95 = 3.68 px**.

### Tâche 2 — Diagnostic automatisé (`CardiacDiagnosisModel`)
Prédit le groupe diagnostique d'un patient parmi 5 classes (`NOR`, `MINF`, `DCM`, `HCM`, `ARV`) par transfert du réseau de segmentation figé :

```text
Coupes ED & ES ──► UNetPaper32 (figé) ──► MinArea50 ──► Volumes (RV, Myo, LV)
               ──► 9 mesures cliniques ──► Normalisation (mean/std) ──► Linear(9 → 5)
```

Les **9 mesures** extraites automatiquement des masques prédits sont : `EF_LV`, `EF_RV`, `RV/LV`, `Myo/LV`, `RV_ED`, `Myo_ED`, `LV_ED`, `RV_ES`, `LV_ES`. Le modèle ne nécessite **aucune métadonnée externe** (taille/poids) : si `MetaData` n'est pas fourni, la plus petite frame du patient est prise comme `ED` et la plus grande comme `ES`.

> **Performances en 5-fold CV stratifiée (66 patients)** : **Accuracy = 87.9 %** (58/66) | **Macro-F1 = 87.2 %** | **Balanced Accuracy = 86.8 %**.

---

## 4. Initialiser et charger les modèles en Python

Exécuter depuis le dossier `rendu_final/` :

### Tâche 1 — Segmentation

```python
import torch
from src.models import SegmentationModel
from src import utils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Chargement du modèle complet (UNetPaper32 + TTA + PostDAE + LCC)
seg_model = SegmentationModel.load(
    unet_ckpt="./checkpoints/seg_unet.pth",
    postproc_ckpt="./checkpoints/seg_postproc.pth",
    device=device,
    use_tta=True,
    use_lcc=True,
)

# Inférence sur une image (1, 1, 256, 256) dans [0, 1]
img = utils.load_image_tensor("./sample/Img/patient001_01_5.png").unsqueeze(0).to(device)
mask = seg_model.predict(img)[0]   # Tableau uint8 (256, 256) avec valeurs {0, 1, 2, 3}

# Optionnel : sauvegarder au format PNG ACDC (niveaux de gris 0, 85, 170, 255)
utils.save_mask_acdc(mask, "./prediction_patient001_01_5.png")
```

### Tâche 2 — Classification

```python
import torch
from src.models import CardiacDiagnosisModel
from src import utils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Chargement du modèle de diagnostic (UNetPaper32 + tête linéaire 9 mesures)
cls_model = CardiacDiagnosisModel.load(
    unet_ckpt="./checkpoints/seg_unet.pth",
    cls_ckpt="./checkpoints/cls_final_model.pth",
    device=device,
)

# Indexation automatique des patients d'un dossier (avec ou sans MetaData)
patients = utils.index_patients(["./sample/Img"], meta_dir=None)
pat = patients[0]

ed_imgs = torch.stack([utils.load_image_tensor(p) for p in pat["ed_paths"]])  # (Z, 1, 256, 256)
es_imgs = torch.stack([utils.load_image_tensor(p) for p in pat["es_paths"]])  # (Z, 1, 256, 256)

pred_class, probs, measures = cls_model.predict_patient(ed_imgs, es_imgs)
print(pat["name"], "->", pred_class, probs)
```

---

## 5. Lancer via les notebooks

Ouvrir et exécuter depuis `rendu_final/` :
- **`segmentation.ipynb`** : modifier `IMG_DIR` (et `GT_DIR = None` pour un jeu de test sans masques) puis *Run All*.
- **`classification.ipynb`** : modifier `IMG_DIRS` (et `META_DIR = None` si absent) puis *Run All*.
