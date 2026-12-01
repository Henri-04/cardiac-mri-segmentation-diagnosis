# MTI865 : segmentation et diagnostic cardiaque (ACDC), branche `dylan`

- **Tâche 1** : segmentation semi-supervisée d'IRM cardiaques (BG, RV, Myo, LV).
- **Tâche 2** : diagnostic de chaque patient (NOR, MINF, DCM, HCM, ARV) par transfert du réseau de segmentation.

Tous les résultats sont dans [SYNTHESE_RESULTATS.md](SYNTHESE_RESULTATS.md). Les notebooks sont enregistrés avec leurs sorties.

## Organisation

```text
classification/
├── classification_patient.ipynb     # 1. encodeur gelé + GAP + couche linéaire
├── classification_unet.ipynb        # 2. UNet complet gelé (dernière couche du décodeur)
├── classification_finetuning.ipynb  # 3. fine-tuning de up3 et up4
├── classification_mesures.ipynb     # 4. 9 mesures calculées sur les masques prédits (modèle final)
└── prediction.ipynb                 # prédire la maladie de nouveaux patients
segmentation/
├── pretraining.ipynb                # préentraînement par inpainting (notebook du groupe)
├── clean_T_S.ipynb                  # Mean Teacher (notebook du groupe) avec Focal Tversky et poids de la Dice
├── postprocessing.ipynb             # post-traitements OpenCV
└── unet_ronneberger/                # premiers essais (UNet Ronneberger, random search, Mean Teacher), archive
src/                                 # code commun : UNet, losses, métriques, données, figures
results/                             # sorties (non versionnées, sauf les 2 fichiers de poids utiles)
```

## Prédire de nouveaux patients

1. Installer : `pip install -r requirements.txt` (les poids nécessaires sont dans le dépôt)
2. Ouvrir `classification/prediction.ipynb` et mettre le dossier des images dans `test_dir`.
3. Lancer toutes les cellules : le résultat est `results/predictions_classification.csv`.

Images : PNG 256×256 nommés `patientXXX_YY_ZZ.png`, avec deux instants YY par patient (le plus petit est ED). Pas besoin des fichiers `.cfg`.

## Lancer un notebook d'entraînement

1. Installer : `pip install -r requirements.txt`
2. Mettre les données dans `Data/` (`train/Img`, `train/GT`, `train/Img-Unlabeled`, `val/Img`, `val/GT`) et les fichiers `Info-PatXXX.cfg` dans `../MetaData/`.
3. Le modèle de segmentation du groupe, utilisé pour la classification, est dans `results/models/` :
   `UNetPaper32_FocalCEDiceLoss_AdamW_lr0.001_ep200_wd0.0001_aug_MT_mse_a0.99_l10_warm.pth`
4. Lancer toutes les cellules. La première se place à la racine du projet.

`unet_ronneberger/` est gardé comme trace des premiers essais : il n'est pas prévu pour être relancé depuis ce dossier (chemins et poids d'origine).
