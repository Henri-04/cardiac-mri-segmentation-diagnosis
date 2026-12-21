# Cardiac MRI Semi-Supervised Segmentation & Diagnosis (ACDC)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Course](https://img.shields.io/badge/ÉTS%20Montréal-MTI865-C8102E)

End-to-end deep learning pipeline for short-axis cardiac cine-MRI analysis on an adapted version of the [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/) dataset, under a low-label regime (12 labeled patients vs. 54 unlabeled patients):

1. **Task 1 — Semi-supervised segmentation** of the right ventricle (RV), myocardium (MY), and left ventricle (LV) using a 32-channel U-Net initialized via inpainting pretraining, trained with Mean Teacher, and refined with a 3-step post-processing pipeline (`TTA + residual Post-DAE + 8-connected LCC`).
2. **Task 2 — Automated 5-class cardiac diagnosis** (`NOR`, `MINF`, `DCM`, `HCM`, `ARV`) via transfer learning from the frozen segmentation network, extracting 9 volumetric/functional clinical measures fed to a 50-parameter linear classifier.

> **Standalone inference package (course submission):** see [`rendu_final/`](rendu_final/) (includes pre-trained checkpoints, model definitions, 2-patient sample data, and French instructions in [`rendu_final/README.md`](rendu_final/README.md)).  
> **Technical report (French, IEEE format):** [`docs/Rapport_MTI865_A26.pdf`](docs/Rapport_MTI865_A26.pdf).

<p align="center">
  <img src="figures/hearts_3d_heartbeat_NOR_vs_DCM.gif" alt="3D cardiac reconstruction NOR vs DCM across ED and ES" width="760"/>
  <br/>
  <em>3D reconstruction stacked from predicted 2D masks (end-diastole ↔ end-systole): healthy heart (NOR, LV EF = 61%) vs. dilated cardiomyopathy (DCM, LV EF = 17%).</em>
</p>

---

## Dataset & Constraints

Each patient has two cardiac phases — **end-diastole (ED)** and **end-systole (ES)** — stored as 6 to 16 grayscale `256 × 256` PNG slices (no physical voxel spacing metadata).

| Split | Patients | 2D Slices | Segmentation Masks | Diagnosis Labels |
| :--- | :---: | :---: | :---: | :---: |
| Labeled training | 12 | 204 | Yes | Yes |
| Unlabeled training | 54 | 1,004 | No | Yes |
| Validation | 4 | 74 | Yes | No |
| **Total available** | **70** | **1,282** | **278** | **66** |

Two main constraints shaped our modeling choices:
- **Scarcity of masks:** only 16.9% of training slices are annotated.
- **Class imbalance:** across the 204 annotated training slices, background accounts for **97.18%** of pixels while all three cardiac structures combined cover **2.82%** (`0.98%` RV, `1.03%` MY, `0.81%` LV). In classification, `ARV` has only 8 patients vs. 16 for `HCM` (`15 NOR`, `15 MINF`, `12 DCM`, `16 HCM`, `8 ARV`).

*Note: The full `Data/` directory is not redistributed in this repository. A small 2-patient validation sample (`rendu_final/sample/`, 38 slices) is included so both inference notebooks can be run immediately.*

---

## Task 1 — Semi-Supervised Cardiac Segmentation

### Pipeline Overview

We deliberately kept a compact **32-channel U-Net** (7.76M parameters vs. ~31M for the original 64-channel U-Net, with `BatchNorm2d` and `padding=1`) to limit overfitting on 12 annotated patients and isolate the effect of each training component:

1. **Inpainting pretraining (SSL):** reconstruct 4 random `40 × 40` masked central squares across all 1,208 training slices using weighted L1 loss (`0.9` masked / `0.1` unmasked, 50 epochs). Without this initialization, long Mean Teacher runs can collapse to background (`Dice ≈ 0.02`).
2. **Supervised stabilization:** `FocalCE (γ = 1.5) + Dice` loss, affine/flip/contrast augmentations, `AdamW`, and cosine learning-rate decay (`1e-3 → 1e-5`).
3. **Semi-supervised learning:** compared a custom mutual-information loss (spatial consistency + entropy minimization + KL to class priors), **Mean Teacher 2D** (EMA `α = 0.99`, MSE consistency with Gaussian noise, sigmoid ramp-up `λ_max = 10`), and a **2.5D** variant (`[z-1, z, z+1]` input), followed by a 2-phase random hyperparameter search.
4. **3-step post-processing (frozen U-Net):** 4-view dihedral **TTA** → residual **Post-DAE** (3-level U-Net, 483k params, zero-initialized residual logits `log(p) + Δ`, trained on a strict internal 10/2 patient split with synthetic mask corruptions and distance-weighted false-positive penalty) → 8-connected **LCC** per cardiac structure.

<p align="center">
  <img src="figures/fig2_arch_seg_finale.png" alt="Final segmentation inference pipeline" width="900"/>
</p>

### Validation Results (74 slices, 4 patients)

| Stage / Configuration | Dice | IoU | HD (px) | HD95 (px) |
| :--- | :---: | :---: | :---: | :---: |
| Supervised U-Net — CE (no aug.) | 0.8532 | 0.7484 | 16.61 | 9.02 |
| Supervised U-Net — CE + Dice (no aug.) | 0.8611 | 0.7599 | 14.36 | 8.59 |
| Supervised U-Net — Stabilized (`FocalCE+Dice` + Aug. + Pretrain + Cosine) | 0.9051 | 0.8299 | 6.11 | 4.42 |
| Semi-supervised — Mutual Information loss (pretrained) | 0.9000 | 0.8208 | 6.80 | 4.83 |
| Semi-supervised — Mean Teacher 2.5D (3-slice input) | 0.8968 | 0.8164 | 5.91 | 4.16 |
| Semi-supervised — Mean Teacher 2D (baseline, raw) | 0.9019 | 0.8243 | 6.91 | 3.93 |
| Semi-supervised — Mean Teacher 2D (best random search, raw) | 0.9058 | 0.8307 | 5.16 | **3.62** |
| Semi-supervised — Top-3 Ensemble (raw, 3× inference cost) | **0.9098** | **0.8371** | 5.56 | 3.82 |
| **Final deployed model — Mean Teacher 2D + TTA + Post-DAE (mask-only) + LCC** | **0.9073** | **0.8329** | **4.79** | **3.68** |

Per-structure scores of the final deployed pipeline: **RV** (`Dice 0.8801`, `HD 9.62 px`), **MY** (`Dice 0.8774`, `HD 2.89 px`), **LV** (`Dice 0.9643`, `HD 1.86 px`). Post-processing reduces average Hausdorff distance by **30.7%** (`6.91 → 4.79 px`) without retraining the U-Net. We kept a single model + post-processing for the final deliverable rather than the 3-model ensemble to keep inference time and memory 3× lower while achieving a better Hausdorff distance.

<p align="center">
  <img src="figures/fig3_postproc_effet.png" alt="Qualitative effect of post-processing" width="760"/>
</p>

<details>
<summary>Training stabilization curves (baseline vs. stabilized supervised U-Net)</summary>
<br/>
<p align="center">
  <img src="figures/fig1_stabilisation_courbes.png" alt="Training stabilization curves" width="480"/>
</p>
</details>

---

## Task 2 — Cardiac Diagnosis via Transfer Learning

With only 66 labeled patients, training a deep 3D classifier from scratch overfits quickly. We compared four transfer strategies from the frozen Mean Teacher U-Net using the exact same **5-fold patient-level stratified cross-validation** and the same linear classification head (`AdamW`, cross-entropy):

<p align="center">
  <img src="figures/fig4_arch_classif_finale.png" alt="Final classification architecture" width="900"/>
</p>

### 5-Fold Stratified Cross-Validation Results (66 patients)

| Transfer Method | Features | Accuracy | Macro-F1 | NOR (15) | MINF (15) | DCM (12) | HCM (16) | ARV (8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Frozen encoder (`down2`–`down4`, GAP) | 1,792 | 0.576 | 0.545 | 0.667 | 0.545 | 0.381 | 0.800 | 0.333 |
| 2. Full frozen U-Net (`up4`, GAP + aug.) | 64 | 0.727 | 0.733 | 0.786 | 0.667 | 0.700 | 0.743 | 0.769 |
| 3. Decoder fine-tuning (`up3` + `up4`) | 64 | 0.773 | 0.768 | 0.759 | 0.765 | 0.800 | 0.800 | 0.714 |
| **4. Clinical measures from predicted masks** | **9** | **0.879** | **0.872** | **0.867** | **0.867** | **0.917** | **0.909** | **0.800** |

The 9 extracted features are `EF_LV`, `EF_RV`, `RV/LV`, `Myo/LV`, `V_RV(ED)`, `V_MY(ED)`, `V_LV(ED)`, `V_RV(ES)`, and `V_LV(ES)` (computed directly from the predicted masks after removing blobs `< 50 px`, with **no external height/weight metadata**). Repeating the 5-fold CV across **10 random seeds** yields `87.0 ± 1.2%` accuracy and `0.865 ± 0.013` Macro-F1, confirming low split sensitivity.

### Interpretability

- **Linear weights:** each class aligns with expected clinical criteria (`NOR`: high `EF_LV`, `HCM`: elevated `Myo/LV` and `V_MY(ED)`, `ARV`: elevated `V_RV(ED)` and `RV/LV`, `DCM`: reduced `EF_LV` & `EF_RV` with LV dilation, `MINF`: reduced `EF_LV` with preserved `EF_RV`).
- **2D t-SNE** of the 9 standardized measures separates the 5 diagnostic classes cleanly, with the 8 cross-validation errors occurring almost exclusively on class boundaries.
- **HiResCAM** computed on `up4` (via differentiable soft-volume relaxation, which reproduces `66/66` hard predictions identically) confirms that activations focus on the relevant anatomy (thickened myocardium in `HCM`, dilated RV in `ARV`, poorly contracting cavities in `DCM`/`MINF`).

<p align="center">
  <img src="figures/fig5_cam_classif.png" alt="HiResCAM maps across the 5 diagnostic classes" width="900"/>
</p>

<p align="center">
  <img src="figures/fig7_tsne_classif.png" alt="2D t-SNE of the 9 clinical measures" width="520"/>
</p>

<details>
<summary>Linear head weights heatmap (5 classes × 9 clinical measures)</summary>
<br/>
<p align="center">
  <img src="figures/fig8_weights_classif.png" alt="Linear head weights heatmap" width="560"/>
</p>
</details>

---

## Quickstart (Inference)

The `rendu_final/` folder is self-contained and includes the three final checkpoints (~32 MB total) plus 2 sample patients (`rendu_final/sample/`).

```bash
git clone https://github.com/Henri-04/cardiac-mri-segmentation-diagnosis.git
cd cardiac-mri-segmentation-diagnosis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You can then run either inference notebook directly:
- `rendu_final/segmentation.ipynb` — slice-level segmentation + metrics
- `rendu_final/classification.ipynb` — patient-level diagnosis + clinical measures

Or call the models directly in Python (from `rendu_final/`):

```python
import torch
from src.models import SegmentationModel, CardiacDiagnosisModel
from src import utils

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Segmentation (UNetPaper32 + 4-view TTA + Post-DAE + 8-connected LCC)
seg = SegmentationModel.load(
    unet_ckpt="./checkpoints/seg_unet.pth",
    postproc_ckpt="./checkpoints/seg_postproc.pth",
    device=device,
)
img = utils.load_image_tensor("./sample/Img/patient001_01_5.png").unsqueeze(0).to(device)
mask = seg.predict(img)[0]  # uint8 (256, 256) with labels {0: BG, 1: RV, 2: MY, 3: LV}

# 2. Diagnosis (frozen U-Net -> 9 clinical measures -> Linear(9 -> 5))
cls = CardiacDiagnosisModel.load(
    unet_ckpt="./checkpoints/seg_unet.pth",
    cls_ckpt="./checkpoints/cls_final_model.pth",
    device=device,
)
pat = utils.index_patients(["./sample/Img"], meta_dir=None)[0]
ed = torch.stack([utils.load_image_tensor(p) for p in pat["ed_paths"]])
es = torch.stack([utils.load_image_tensor(p) for p in pat["es_paths"]])
pred_class, probs, measures = cls.predict_patient(ed, es)
print(pred_class, probs, measures)
```

---

## Repository Structure

```text
.
├── README.md                                  # Project overview (this file)
├── requirements.txt                           # Python dependencies
├── pyproject.toml                             # Project metadata
├── docs/
│   └── Rapport_MTI865_A26.pdf                 # Technical report (French, IEEE format)
├── figures/                                   # Report figures & 3D cardiac GIF
├── rendu_final/                               # Standalone inference bundle (course submission)
│   ├── checkpoints/                           # seg_unet.pth, seg_postproc.pth, cls_final_model.pth
│   ├── sample/                                # 2 validation patients (38 slices + GT)
│   ├── src/                                   # Self-contained models.py & utils.py
│   ├── segmentation.ipynb                     # Task 1 inference notebook
│   ├── classification.ipynb                   # Task 2 inference notebook
│   └── README.md                              # Detailed French submission guide
├── src/                                       # Shared training, losses, metrics, datasets, post-proc
├── segmentation/                              # Task 1 experiments (matching report Section IV-A–D)
│   ├── exploration.ipynb                      # Dataset analysis & class imbalance
│   ├── pretraining.ipynb                      # Inpainting self-supervised pretraining
│   ├── unet_paper_baseline.ipynb              # Supervised U-Net baseline (CE)
│   ├── unet_paper_baseline_warm_cosine.ipynb  # Stabilized supervised U-Net (FocalCE+Dice, Aug, Cosine)
│   ├── mutual_information.py                  # Semi-supervised mutual-information loss on U-Net
│   ├── clean_T_S.ipynb                        # Mean Teacher 2D
│   ├── clean_T_S_25D.ipynb                    # Mean Teacher 2.5D (3-slice context)
│   ├── random-search.ipynb                    # 2-phase hyperparameter search + Top-3 ensemble
│   ├── postprocessing.ipynb                   # Morphological post-processing (LCC, MinArea50, TTA)
│   ├── neural_postprocessing.ipynb            # Residual Post-DAE training & ablation
│   ├── evaluation.ipynb                       # Unified validation evaluation benchmark
│   └── heart_3d.ipynb                         # 3D volumetric reconstruction & animations
└── classification/                            # Task 2 experiments (matching report Section IV-E–F)
    ├── classification_patient.ipynb           # M1: Frozen encoder + linear head
    ├── classification_unet.ipynb              # M2: Full frozen U-Net (up4) + linear head
    ├── classification_finetuning.ipynb        # M3: Decoder fine-tuning (up3, up4)
    ├── classification_mesures.ipynb           # M4: 9 clinical measures + linear head (final model)
    └── interpretability.py                    # 10×5-fold CV, t-SNE, linear weights, HiResCAM
```

To reproduce the training notebooks, place the ACDC course dataset under `Data/` with the structure `Data/train/{Img,GT,Img-Unlabeled}`, `Data/val/{Img,GT}`, and `Data/MetaData/`.

---

## Limitations & Future Work

- **Small evaluation sets:** segmentation is validated on 4 patients (74 slices) and classification on 66 patients (only 8 `ARV` cases), so small metric differences should be interpreted cautiously.
- **2D slice-by-slice segmentation:** 2D LCC cannot remove a lone false positive on an empty apex/base slice; moving to a 3D or spatio-temporal (ED/ES) architecture with 3D connected-component filtering would address this.
- **Unscaled pixel volumes & global features:** PNG slices omit physical voxel spacing (`mm`), so volumes are measured in pixels rather than `mL`, and regional myocardial wall thickness/motion (helpful to separate `MINF` from `DCM`) is not modeled.
- **Probability calibration:** applying temperature scaling to the classification head would be an important next step for clinical use, where well-calibrated uncertainty is preferable to overconfident errors.

---

## Authors & Acknowledgments

**Team 3 — MTI865 (Deep Learning for Computer Vision), ÉTS Montréal**  
Henri Bost · Adrien Panguel · Dylan Sanson

Course taught by Prof. José Dolz. Long training runs and hyperparameter searches were executed on the Fir cluster of the Digital Research Alliance of Canada (Compute Canada).

### Key References
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Tarvainen & Valpola, *Mean teachers are better role models*, NeurIPS 2017.
- Bernard et al., *Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?*, IEEE TMI 2018.
- Larrazabal et al., *Post-DAE: Anatomically Plausible Segmentation via Post-Processing With Denoising Autoencoders*, IEEE TMI 2020.
- Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods 2021.
