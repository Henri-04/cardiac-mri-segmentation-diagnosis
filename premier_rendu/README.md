# MTI865 – Segmentation cardiaque IRM (ACDC) : premier rendu (inférence)

Version simplifiée du projet, **uniquement pour l'inférence** : elle charge notre meilleur modèle de segmentation, prédit les masques, calcule les métriques et affiche (ou exporte) les résultats.

**Tâche** : segmenter des coupes IRM cardiaques 2D en 4 classes :

| ID | Classe | Niveau de gris dans les masques |
|---|---|---|
| 0 | Fond (BG) | 0 |
| 1 | Ventricule droit (RV) | 85 |
| 2 | Myocarde (Myo) | 170 |
| 3 | Ventricule gauche (LV) | 255 |

---

## 1. Contenu

```
premier_rendu/
├── README.md
├── requirements.txt
├── inference.ipynb         # Notebook à lancer
├── src/
│   ├── unet.py             # Architecture du modèle (UNetPaper)
│   ├── datasets.py         # Chargement des images PNG (+ masques GT optionnels)
│   ├── inference.py        # Chargement des poids et prédiction
│   ├── metrics.py          # Dice, IoU, distance de Hausdorff (HD, HD95)
│   └── visualization.py    # Figures et export des masques
├── weights/
│   ├── UNetPaper32_best.pth  # Poids entraînés (~30 Mo)
│   └── config.json           # Configuration d'entraînement du modèle
└── sample_data/            # 8 images de validation pour un test rapide
    ├── Img/
    └── GT/
```

## 2. Installation

Python 3.9 ou plus récent. Un GPU n'est pas nécessaire (le modèle tourne aussi sur CPU).

```bash
cd premier_rendu
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Lancement

1. Ouvrir `inference.ipynb` (Jupyter ou VS Code) **depuis le dossier `premier_rendu/`**.
2. *Run All*.

Par défaut, le notebook utilise les 8 images de `sample_data/` et affiche les métriques et 4 prédictions.

Toutes les options sont dans la cellule **Configuration** :

| Paramètre | Rôle | Défaut |
|---|---|---|
| `DATA_DIR` | Dossier des données | `"sample_data"` |
| `IMG_FOLDER` | Sous-dossier des images | `"Img"` |
| `GT_FOLDER` | Sous-dossier des masques, ou `None` s'il n'y en a pas | `"GT"` |
| `N_DISPLAY` | Nombre d'images affichées | `4` |
| `EXPORT` | Sauvegarder les résultats | `False` |
| `OUTPUT_DIR` | Dossier d'export | `"outputs"` |

## 4. Utiliser d'autres données

Même format que le jeu ACDC fourni pour le cours :

```
mes_donnees/
├── Img/    # Images PNG en niveaux de gris
└── GT/     # (optionnel) Masques PNG de même nom, niveaux 0 / 85 / 170 / 255
```

- Mettre `DATA_DIR = "mes_donnees"` dans la configuration.
- Sans masques : `GT_FOLDER = None` (seules les prédictions sont affichées).
- La hauteur et la largeur des images doivent être **divisibles par 16** (les images ACDC font 256 × 256).

## 5. Sorties

**Dans le notebook** :
- Tableau global par classe : Dice, IoU, HD, HD95 (+ moyenne).
- Tableau par image.
- Figures : image | GT | prédiction | prédiction superposée à l'image.

**Avec `EXPORT = True`**, dans `outputs/` :

| Fichier | Contenu |
|---|---|
| `masks/*.png` | Masques prédits, même codage que les GT (0 / 85 / 170 / 255) |
| `figures/*.png` | Une figure par image |
| `metrics_global.csv` | Métriques globales par classe |
| `metrics_per_image.csv` | Métriques par image |
| `metrics.json` | Les deux tableaux au format JSON |

**Métriques** (le fond est exclu) :
- **Dice** = 2 |P ∩ G| / (|P| + |G|) et **IoU** = |P ∩ G| / |P ∪ G| : recouvrement, 1 = parfait. Dans le tableau global, les pixels de toutes les images sont cumulés avant le calcul.
- **HD** (distance de Hausdorff) : plus grand écart entre les contours prédits et réels, en pixels. **HD95** : 95e percentile de ces écarts, moins sensible aux pixels isolés. Calculées par image puis moyennées ; non définies si la classe manque dans la prédiction ou le GT.

## 6. Modèle

**Architecture** : U-Net de Ronneberger et al. (2015), adapté :
- convolutions avec `padding=1` (la sortie a la même taille que l'entrée) ;
- BatchNorm après chaque convolution ;
- 4 niveaux, de 32 à 512 canaux ; **7 762 564 paramètres** ;
- entrée : 1 canal (niveaux de gris) ; sortie : 4 cartes de scores, la classe prédite est celle de score maximal.

**Entraînement** (supervisé, 204 images annotées) :
- perte : entropie croisée catégorielle (implémentée à la main) ;
- optimiseur AdamW (lr 1e-3, weight decay 1e-4), batch 16, 300 époques ;
- augmentations : flips, luminosité, contraste, transformation affine (rotation, translation, échelle, cisaillement) ;
- modèle retenu : époque avec le meilleur Dice moyen en validation.

**Résultats de référence** (validation complète, 74 images, 4 patients) :

| RV | Myo | LV | **Moyenne** |
|---|---|---|---|
| 0.900 | 0.876 | 0.967 | **0.914** |

## 7. Limites

- `sample_data/` ne contient que 8 images (2 par patient de validation) : les métriques obtenues dessus ne sont pas comparables au 0.914 calculé sur les 74 images.
- Les distances de Hausdorff sont en pixels (la taille réelle des pixels n'est pas disponible dans les PNG).
- Le jeu de validation a aussi servi à choisir la meilleure époque : le score de référence est légèrement optimiste.
