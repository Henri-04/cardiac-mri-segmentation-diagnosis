# Synthèse des résultats, branche `dylan`

## 1. Classification (tâche 2)

66 patients (NOR 15, MINF 15, DCM 12, HCM 16, ARV 8). Validation croisée à 5 folds par patient, stratifiée, seed 42 : les quatre approches utilisent les mêmes folds. Réseau transféré : `UNetPaper32`, Mean Teacher du groupe (`ep200_warm`). Prédictions prises à la dernière epoch.

### Run retenu pour chaque approche

Meilleure macro F1 pour les approches 1 à 3. Pour les mesures, le groupe garde 9 mesures (sans `Myo_ES/ED`) : même accuracy qu'avec 10, macro F1 presque égale (0.872 contre 0.874).

| Approche | Patients bien classés | Accuracy | Macro F1 | Rappel macro | Écart-type entre folds |
|---|---|---|---|---|---|
| 1. Encodeur gelé | 38/66 | 0.576 | 0.545 | 0.545 | 0.149 |
| 2. UNet complet gelé | 48/66 | 0.727 | 0.733 | 0.711 | 0.187 |
| 3. Fine-tuning (`up3` + `up4`) | 51/66 | 0.773 | 0.768 | 0.753 | 0.121 |
| 4. Neuf mesures (modèle final) | 58/66 | 0.879 | 0.872 | 0.868 | 0.056 |

### Rappel par maladie

| Approche | NOR | MINF | DCM | HCM | ARV |
|---|---|---|---|---|---|
| 1. Encodeur gelé | 0.667 | 0.600 | 0.333 | 0.750 | 0.375 |
| 2. UNet complet gelé | 0.733 | 0.800 | 0.583 | 0.813 | 0.625 |
| 3. Fine-tuning (`up3` + `up4`) | 0.733 | 0.867 | 0.667 | 0.875 | 0.625 |
| 4. Neuf mesures (modèle final) | 0.867 | 0.867 | 0.917 | 0.938 | 0.750 |

Un autre run de l'encodeur gelé a un patient de plus (39/66) mais une macro F1 plus basse (0.515) : il ne trouve aucun ARV.

### Encodeur gelé et UNet complet gelé : tous les runs

`aug` : versions augmentées par patient, `gamma` : focal loss (0 = cross-entropy), `poids` : poids par maladie, `do` : dropout. Le dernier run (`up4`) est le UNet complet gelé, avec lr 1e-2 (les autres : 1e-3).

| Couches | aug | gamma | poids | epochs | wd | do | Accuracy | Macro F1 | NOR | MINF | DCM | HCM | ARV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| down4 | 0 | 0.0 | non | 200 | 0.01 | 0.5 | 0.485 | 0.430 | 0.667 | 0.467 | 0.250 | 0.688 | 0.125 |
| down4 | 0 | 0.0 | non | 20 | 0.01 | 0.5 | 0.500 | 0.448 | 0.600 | 0.467 | 0.250 | 0.813 | 0.125 |
| down4 | 0 | 0.0 | non | 50 | 0.01 | 0.5 | 0.500 | 0.460 | 0.600 | 0.467 | 0.250 | 0.750 | 0.250 |
| down4 | 0 | 0.0 | non | 200 | 0.1 | 0.5 | 0.485 | 0.430 | 0.667 | 0.467 | 0.250 | 0.688 | 0.125 |
| down4 | 0 | 0.0 | non | 200 | 1 | 0.5 | 0.485 | 0.430 | 0.667 | 0.467 | 0.250 | 0.688 | 0.125 |
| down4 | 0 | 0.0 | non | 200 | 10 | 0.5 | 0.500 | 0.477 | 0.600 | 0.467 | 0.250 | 0.688 | 0.375 |
| down4 | 0 | 0.0 | non | 200 | 0.01 | 0.8 | 0.530 | 0.500 | 0.600 | 0.533 | 0.250 | 0.750 | 0.375 |
| down4 | 0 | 0.0 | non | 200 | 0.01 | 0.9 | 0.515 | 0.483 | 0.600 | 0.467 | 0.333 | 0.750 | 0.250 |
| down4 | 8 | 0.0 | non | 200 | 0.01 | 0.5 | 0.591 | 0.512 | 0.600 | 0.733 | 0.583 | 0.750 | 0.000 |
| down4 | 8 | 0.0 | non | 200 | 1 | 0.5 | 0.591 | 0.512 | 0.600 | 0.733 | 0.583 | 0.750 | 0.000 |
| down4 | 8 | 0.0 | oui | 200 | 0.01 | 0.5 | 0.576 | 0.501 | 0.533 | 0.733 | 0.583 | 0.750 | 0.000 |
| down4 | 8 | 2.0 | non | 200 | 0.01 | 0.5 | 0.576 | 0.504 | 0.600 | 0.667 | 0.583 | 0.750 | 0.000 |
| down4 | 8 | 2.0 | oui | 200 | 0.01 | 0.5 | 0.591 | 0.515 | 0.600 | 0.733 | 0.583 | 0.750 | 0.000 |
| down4 | 8 | 5.0 | oui | 200 | 0.01 | 0.5 | 0.576 | 0.504 | 0.600 | 0.667 | 0.583 | 0.750 | 0.000 |
| down2-down3-down4 | 0 | 0.0 | non | 200 | 0.01 | 0.5 | 0.576 | 0.545 | 0.667 | 0.600 | 0.333 | 0.750 | 0.375 |
| down2-down3-down4 | 8 | 0.0 | non | 200 | 0.01 | 0.5 | 0.576 | 0.523 | 0.600 | 0.667 | 0.500 | 0.750 | 0.125 |
| down2-down3-down4 | 8 | 2.0 | oui | 200 | 0.01 | 0.5 | 0.561 | 0.511 | 0.600 | 0.600 | 0.500 | 0.750 | 0.125 |
| down2 | 8 | 0.0 | non | 200 | 0.01 | 0.5 | 0.394 | 0.345 | 0.400 | 0.400 | 0.167 | 0.688 | 0.125 |
| down3 | 8 | 0.0 | non | 200 | 0.01 | 0.5 | 0.530 | 0.461 | 0.467 | 0.600 | 0.583 | 0.750 | 0.000 |
| up4 | 8 | 0.0 | non | 200 | 0.01 | 0.0 | 0.727 | 0.733 | 0.733 | 0.800 | 0.583 | 0.813 | 0.625 |

### Fine-tuning : réglages comparés

Départ (UNet gelé) : 0.727 d'accuracy, 0.733 de macro F1.

| Réglage (20 epochs) | Accuracy | Macro F1 | Loss de validation finale |
|---|---|---|---|
| Tête seule plus longtemps (contrôle) | 0.712 | 0.713 | 0.71 |
| `up4`, lr du UNet 1e-4 | 0.727 | 0.717 | 0.75 |
| `up3` + `up4`, lr du UNet 1e-4 (retenu) | 0.773 | 0.768 | 0.74 |
| `up4`, lr du UNet 1e-3 | 0.788 | 0.791 | 0.78 |

La dernière ligne n'est pas retenue : sa loss d'entraînement démarre à 3.29. Seul le réglage retenu a un run complet enregistré. Le gain (3 patients) vient surtout d'un fold et reste à confirmer.

### Mesures : runs

| Run | Accuracy | Macro F1 | NOR | MINF | DCM | HCM | ARV |
|---|---|---|---|---|---|---|---|
| 10 mesures, 200 epochs | 0.848 | 0.845 | 0.867 | 0.800 | 0.833 | 0.875 | 0.875 |
| 10 mesures, 300 epochs | 0.879 | 0.874 | 0.867 | 0.867 | 0.917 | 0.875 | 0.875 |
| 9 mesures (sans `Myo_ES/ED`), 300 epochs : modèle final | 0.879 | 0.872 | 0.867 | 0.867 | 0.917 | 0.938 | 0.750 |

Limites : peu de patients (un patient = 1.5 point), réglages comparés sur les mêmes folds que le score, 12 des 66 patients utilisés pour entraîner la segmentation.

## 2. Segmentation (tâche 1)

### Variantes du Mean Teacher du groupe (`clean_T_S.ipynb`)

UNetPaper32 préentraîné par inpainting, AdamW, 200 epochs. Métriques sur la validation (74 images), sans post-traitement ; HD en pixels.

| Loss | Dice | RV | Myo | LV | IoU | HD | HD95 | Missed |
|---|---|---|---|---|---|---|---|---|
| Focal CE + Dice, poids 1 (modèle du groupe) | 0.902 | 0.869 | 0.873 | 0.964 | 0.824 | 6.91 | 3.93 | 21 |
| Focal CE + Dice, poids 2 | 0.900 | 0.866 | 0.871 | 0.962 | 0.821 | 6.46 | 4.22 | 19 |
| Focal CE + Tversky (0.7 / 0.3) | 0.899 | 0.851 | 0.879 | 0.966 | 0.820 | 5.48 | 3.82 | 10 |

Un troisième essai (Tversky 0.5 / 0.5) a été lancé mais n'a pas de métriques finales enregistrées. Aucune variante ne dépasse le modèle du groupe au Dice.

### Post-traitements (`postprocessing.ipynb`, modèle du groupe)

| Recette | Dice | IoU | HD | HD95 | Missed |
|---|---|---|---|---|---|
| Brut | 0.9019 | 0.8243 | 6.91 | 3.93 | 21 |
| LCC (plus grande composante) | 0.9025 | 0.8253 | 4.91 | 3.64 | 21 |
| **MinArea50** | **0.9037** | **0.8271** | **4.78** | **3.49** | **13** |
| LCC + FillHoles | 0.9024 | 0.8252 | 4.90 | 3.63 | 21 |
| LCC + Close3 | 0.9024 | 0.8251 | 4.90 | 3.63 | 21 |
| LCC + Open3 + Close3 | 0.9023 | 0.8249 | 4.99 | 3.67 | 19 |
| LCC + FillHoles + Close3 | 0.9024 | 0.8251 | 4.90 | 3.63 | 21 |

### Premiers essais (`unet_ronneberger/`)

Anciens runs, avec un autre code de métriques (MONAI) : **à ne pas comparer** aux tableaux ci-dessus.

**Ablation** (`tableau_final.xlsx`)

| Run | Dice | RV | Myo | LV | IoU | HD |
|---|---|---|---|---|---|---|
| Base_test | 0.856 | 0.803 | 0.821 | 0.943 | 0.711 | 7.94 |
| Base_Augmented | 0.899 | 0.868 | 0.871 | 0.957 | 0.796 | 5.61 |
| Base_Augmented_WD1e-5 | 0.892 | 0.871 | 0.854 | 0.950 | 0.777 | 6.27 |
| Base_Augmented_WD1e-4 | 0.900 | 0.872 | 0.868 | 0.960 | 0.792 | 5.84 |
| Base_Aug_MT3 | 0.905 | 0.881 | 0.878 | 0.956 | 0.805 | 6.99 |
| Base_Aug_MT10 | 0.909 | 0.877 | 0.884 | 0.968 | 0.784 | 6.10 |
| Base_Aug_MT30 | 0.903 | 0.876 | 0.868 | 0.963 | 0.780 | 6.03 |

**Mean Teacher et variantes** (`experiences_Base_RS.xlsx`)

| Run | Dice | RV | Myo | LV | IoU | HD |
|---|---|---|---|---|---|---|
| Base_Aug_MT30_amp | 0.915 | 0.899 | 0.882 | 0.964 | 0.820 | 4.51 |
| Base_Aug_MT30_cos_size100 | 0.912 | 0.901 | 0.878 | 0.957 | 0.791 | 7.58 |
| Base_Aug_MT30_cos_size10 | 0.914 | 0.887 | 0.891 | 0.963 | 0.798 | 5.14 |
| Base_Aug_MT30_cos | 0.908 | 0.882 | 0.878 | 0.964 | 0.790 | 4.84 |
| Base_Aug_MT30_cos_size1 | 0.905 | 0.885 | 0.875 | 0.955 | 0.794 | 6.21 |
| Base_Aug_MT30_amp_size100 | 0.908 | 0.875 | 0.881 | 0.970 | 0.813 | 5.79 |
| Base_Aug_MT30_amp_size10 | 0.905 | 0.884 | 0.870 | 0.960 | 0.812 | 5.21 |
| Base_Aug_MT30_cos_size100_ent0.1 | 0.899 | 0.856 | 0.876 | 0.965 | 0.806 | 6.07 |
| Base_Aug_MT30_cos_pretrain | 0.889 | 0.853 | 0.872 | 0.944 | 0.754 | 6.82 |
