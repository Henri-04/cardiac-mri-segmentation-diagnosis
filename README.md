# MTI865 – Cardiac MRI Segmentation and Diagnosis (ACDC)

Course project for MTI865 (Deep Learning for Computer Vision, ÉTS). Branch `adrien`.

- **Task 1:** semi-supervised segmentation of cardiac MRI slices into 4 classes: background (BG), right ventricle (RV), myocardium (Myo), left ventricle (LV).
- **Task 2:** diagnostic classification of each patient into 5 groups (NOR, MINF, DCM, HCM, ARV) using the segmentation network: (A) transfer learning of its encoder, (B) clinical features computed from its predicted masks, (A + B) both combined. Final method: **B with a small neural network (MLP), 84% ± 4% (repeated 10 × 5-fold CV)**, using the final team segmentation model; random forest (84%) and logistic regression (83%) as classical baselines.

---

## 1. Data

```
data/
├── train/
│   ├── GT/              # 204 annotated masks (24 scans)
│   ├── Img/             # 204 images
│   ├── Img-Unlabeled/   # 1004 images without annotation (108 scans)
│   └── Pseudo/          # Generated pseudo-labels, one folder per (teacher, threshold)
├── val/
│   ├── GT/              # 74 annotated masks (8 scans)
│   └── Img/             # 74 images
└── metadata/            # 66 files "Info-PatXXX": ED, ES, Group, Height, NbFrame, Weight
```

- File names: `patientXXX_YY_ZZ.png` → `XXX` patient, `YY` frame of the cardiac cycle, `ZZ` slice position.
- Each patient has **2 frames**: **ED** (end-diastole, heart relaxed, largest volume) and **ES** (end-systole, heart contracted, smallest volume). Their frame numbers are given in the metadata. Checked: all 66 patients have exactly their ED and ES frames, with the same slice positions in both.
- Images and masks are 256×256 grayscale PNGs (mode `L`).
- Mask gray levels `0, 85, 170, 255` are converted to class IDs `0, 1, 2, 3` with `round(mask * 3)` after `ToTensor()`.
- Class mapping (standard ACDC): `0 = BG`, `1 = RV`, `2 = Myo`, `3 = LV`.
- **Diagnosis labels** (`Group` in the metadata) exist for the **66 patients of `train/`** (`Img` + `Img-Unlabeled`). The **4 patients of `val/`** (001, 012, 052, 061) have **no metadata**. The ACDC files write the abnormal right ventricle group as `RV`; it is renamed `ARV` to avoid confusion with the RV structure.
- **No test set is provided**: for segmentation, the validation set is used both for model selection and for reporting (see Limitations).

The `data/` and `results/` folders are kept in git as empty structures (`.gitkeep`); their contents are ignored.

---

## 2. Setup

### Local (WSL + VSCode)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ipykernel torch torchvision matplotlib numpy scipy scikit-learn segmentation-models-pytorch
```

### Alliance cluster (Fir)
1. Clone the repo **from a login node** (compute nodes have slow or no internet access).
2. Copy `data/` once (e.g. `rsync` from WSL to `fir.alliancecan.ca`). The home folder is shared between login and compute nodes.
3. Request a GPU interactively:
   ```bash
   salloc --account=def-josedolz --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=4 --mem=16G --time=2:00:00
   ```
4. Connect VSCode **directly to the compute node** (so the notebook kernel runs on the GPU), with this entry in the local `~/.ssh/config`:
   ```
   Host fc*
       User adrienp8
       ProxyJump fir
   ```
   Then *Remote-SSH: Connect to Host…* and type the node name (e.g. `fc11020`). The connection only works while the `salloc` job is alive.
5. Python environment: `~/envs/mti865` (kernel "mti865" in VSCode). Install packages **from a login node**:
   ```bash
   source ~/envs/mti865/bin/activate
   pip install scipy scikit-learn segmentation-models-pytorch
   # ImageNet weights of the ResNet encoder, cached in the home folder (compute nodes have no internet)
   python -c "import segmentation_models_pytorch as smp; smp.Unet('resnet34', encoder_weights='imagenet')"
   ```

---

## 3. Project structure

```
projet_cnn_mti865/
├── data/                   # Dataset (not in git)
├── src/
│   ├── medical_datasets.py # MedicalDatasets (image + GT or pseudo-label), UnlabeledDataset (image only)
│   ├── unet.py             # UNet (small baseline) and UNetPaper (Ronneberger et al. 2015)
│   ├── losses.py           # CategoricalCrossEntropy, DiceLoss, CCEDiceLoss (written by hand, support ignore_index)
│   ├── metrics.py          # evaluate(): loss + Dice + IoU per class; hausdorff(): HD, HD95, missed slices
│   ├── postprocessing.py   # Anatomical post-processing rules (connected components, hole filling), selected by mode
│   ├── cropping.py         # CenterCropModel: fixed crop -> model -> prediction pasted back into the full image
│   ├── mean_teacher.py     # Mean Teacher training (EMA teacher, consistency loss, ramp-up)
│   ├── training.py         # Config -> loss, optimizer, scheduler, model (UNet, UNetPaper, ResNetUNet), datasets; run_Training(), find_max_batch()
│   ├── evaluation.py       # evaluate_model(): reload a checkpoint, all metrics (+ post-processing), row in summary.csv
│   ├── pseudo_labeling.py  # generate_pseudo_labels(): teacher predictions + confidence threshold
│   ├── classification.py   # Labels / phases loading, patient split, slice and ED+ES datasets, UNetClassifier
│   ├── features.py         # Metadata loading, segmentation of ED/ES slices, clinical features (B) and frozen-encoder features (A) per patient
│   ├── plots.py            # plot_curves(), save_predictions(), save_all_predictions()
│   └── utils.py            # set_seed()
├── exploration.ipynb       # Data exploration and sanity checks
├── train.ipynb             # Segmentation: config -> (pseudo-labels) -> training -> evaluation -> predictions
├── classification.ipynb    # Diagnosis (A): transfer learning of the encoder -> confusion matrix
├── diagnosis_features.ipynb# Diagnosis (B): features from predicted masks -> classifiers -> cross-validation
├── analysis.ipynb          # Last-10 metric for all runs, re-evaluation of all runs, post-processing ablation
├── mnms2_domain_shift.ipynb# External validation of the best model on M&Ms-2 (run on Kaggle)
└── results/                # Outputs (not in git)
    ├── configs/            # Full config of each segmentation run (.json)
    ├── models/             # Best checkpoint of each run (.pth), segmentation and classification
    ├── curves/             # Loss and Dice per epoch (.npz)
    ├── plots/              # Training curves (.png)
    ├── predictions/        # Image / GT / prediction figures
    ├── summary.csv         # One row per run and post-processing mode: settings + Dice, IoU, HD, HD95, missed
    ├── features.csv        # One row per patient: diagnosis + clinical features (approach B), supervised reference model
    └── features_{seg_run}.csv  # Same, for another segmentation model (e.g. the final team model)
```

---

## 4. How to run an experiment

### Segmentation (`train.ipynb`)
1. Edit **only** the configuration cell (model, base channels, loss, optimizer, lr, weight decay, epochs, augmentation, pseudo-label teacher and threshold, seed).
2. If `pseudo_teacher` is set, run the pseudo-label generation cell: the teacher is rebuilt from its saved config and labels the 1004 unlabeled images.
3. Run the training cell: the best epoch (highest mean val Dice) is saved, with the curves and the plot.
4. Run the evaluation cell: reloads the checkpoint, computes Dice, IoU, HD and HD95 per class, writes a row in `results/summary.csv`, and saves the predictions.

### Mean Teacher (`train.ipynb`)
Set `"semi_method": "mean_teacher"` with `mt_ema_decay`, `mt_consistency`, `mt_rampup_epochs`, `mt_noise_std` in the config; the training cell then calls `mean_teacher.run_MeanTeacher(config)` instead of `training.run_Training(config)`. Run name suffix: `_mt{consistency}`. The student is saved as `{run_name}.pth`, the best teacher as `{run_name}_teacher.pth`, and the teacher's val Dice curve as `results/curves/{run_name}_teacher_dices.npy`.

### Evaluating a checkpoint trained elsewhere (e.g. the team model)
Put the `.pth` in `results/models/` and call `evaluation.evaluate_model(config)` with a hand-written config (`model_name`, `base_channels`, ...). `eval_loss_name` sets the loss used only for the val loss (e.g. `"CustomCCE"` when the training loss is not implemented here). Without a curves file, `best_epoch` and the last-10 columns are left empty.

### Re-evaluation and post-processing (`analysis.ipynb`)
- `evaluation.evaluate_model(config, save_figures=False, postprocess=mode)` re-evaluates a saved run without retraining.
- `mode` is `None` (raw), `"largest"`, `"fill"`, `"all"`, `"heart"`, `"heart_fill"` or `"heart_size"` (final rule). Each mode gets its own row in `summary.csv`, with a suffix (`_ppL`, `_ppF`, `_pp`, `_ppH`, `_ppHF`, `_ppHS`).

Run names encode what varies, e.g. `UNetPaper32_CustomCCE_AdamW_lr0.001_ep100_wd0.0001_aug_pl0.9` or `resnet34UNet_imagenet_CustomCCE_AdamW_lr0.001_ep300_wd0.0001_aug` (`model_name = "ResNetUNet"`, with `encoder_name` and `encoder_weights` = `"imagenet"` or `None` for from scratch).

### External validation on M&Ms-2 (`mnms2_domain_shift.ipynb`, on Kaggle)
1. Attach the M&Ms-2 dataset and the checkpoint of the best model (`.pth`) as notebook inputs.
2. Run all cells: exploration (labels, orientation, voxel sizes), model loading, evaluation of the 360 patients (ED and ES), summary per vendor, phase and disease.
3. Output: `/kaggle/working/mnms2_results.csv` (one row per patient and phase: intersection, total and Dice per class).

### Classification, approach A (`classification.ipynb`)
1. Run the data cells (labels, patient split, ED/ES pairing check, paired datasets).
2. Edit the configuration cell (segmentation run to transfer from, `in_channels` 1 or 2, frozen or fine-tuned encoder, lr, epochs).
3. Run the training cell: the best epoch on **patient-level accuracy** is saved, and the confusion matrix is printed.

### Classification, approach B (`diagnosis_features.ipynb`)
1. Run all cells (no training of a neural network: a few seconds on GPU).
2. `seg_run` selects the segmentation model used to produce the masks.
3. Outputs: `results/features_{seg_run}.csv`, mean features per group, 5-fold accuracy and confusion matrices, feature importance.
4. The last two sections run approach A (frozen encoder features, `global` vs `heart` pooling) and approach A + B on the same patients and folds.

---

## 5. Methodology and choices — Task 1 (segmentation)

### Evaluation
- **Metric:** Dice per class (RV, Myo, LV) on **hard predictions** (`argmax`), intersections and totals accumulated over the whole validation set, then mean of the 3 foreground classes.
- **Background is excluded** from the reported Dice: it covers ~95% of the pixels and its Dice is always close to 1. Background errors are already reflected in the foreground Dice (false positives / false negatives).
- **Model selection on val Dice, not val loss:** each loss has its own scale, so val losses cannot be compared across runs. Val Dice is the same criterion for every model. The loss is only used for training (gradients); the Dice is used to select and compare.
- **Two numbers per run:**
  - **Best:** val Dice of the best epoch (the saved checkpoint). It is the maximum of a noisy curve over 300 epochs, chosen on the same 74 images, so it is **optimistic**.
  - **Last-10 mean ± std:** mean val Dice over the last 10 epochs. More robust: it measures what the model gives at the end of training, without picking a lucky epoch. Used as the **main comparison metric**.
- **IoU** per class, accumulated like the Dice (`IoU = |P ∩ G| / (|P| + |G| − |P ∩ G|)`). It is a monotonic function of the Dice (`IoU = Dice / (2 − Dice)`), so it gives the same ranking; reported for comparison with other work.
- **Hausdorff distance (HD) and HD95**, computed on the best checkpoint only (slower than the Dice):
  - Computed **per image and per class**, between the predicted and true contours (contour = mask minus its erosion), in both directions, then averaged over the images. A distance between contours cannot be pooled over the dataset like the Dice.
  - **HD** = maximum contour distance: very sensitive to a single stray pixel far from the heart. **HD95** = 95th percentile of the distances: more robust. **Lower is better.**
  - **In pixels**, not mm: the pixel size is not stored in the PNGs.
  - **Missed slices:** if a class is in the GT but not in the prediction (or the reverse), the distance is undefined. These slices are **counted separately** (`hd_missed`) instead of getting an arbitrary value, and are excluded from the HD mean. HD must therefore always be read together with `missed`: a model that misses a class entirely on hard slices could otherwise look better.

### Anatomical post-processing (`postprocessing.py`)
Applied to the hard predictions (`argmax`) at evaluation time, slice by slice (2D), with no retraining. Removed pixels are assigned to **background**. Connected components use 8-connectivity, so diagonal pixels of the thin Myo ring stay connected. Rules tested:
- **Largest component per class (`largest`):** for RV, Myo and LV, keep only the largest connected component.
- **Fill holes (`fill`):** pixels fully enclosed by the LV (or RV) are assigned to it. In ACDC, papillary muscles and trabeculations are **included in the LV cavity**, so holes there are systematic errors. **Never applied to the Myo**: its "hole" is the LV.
- **Largest heart component (`heart`):** keep only the largest connected component of the foreground (RV ∪ Myo ∪ LV together).
- **Large heart components (`heart_size`, final rule):** remove a foreground component only if it is smaller than **20% of the largest one**. The ratio was fixed a priori, not tuned on val.

Order: components are removed first, then holes are filled. The rules are kept fixed and simple, because tuning them on the 4-patient val set and reporting val scores would be optimistic.

### Losses (written by hand in `losses.py`)
- **CategoricalCrossEntropy:** log-softmax with the max trick for numerical stability. Checked against `torch.nn.CrossEntropyLoss` (identical values up to ~1e-7).
- **DiceLoss:** soft Dice on softmax probabilities, computed per class over the whole batch, background excluded by default, `loss = 1 - mean Dice`.
- **CCEDiceLoss:** weighted sum of both (1.0 / 1.0).
- All three support `ignore_index = -100` (used for low-confidence pseudo-label pixels).

### Models
- **UNet (baseline):** small UNet derived from the course template, 4 → 64 channels, one convolution per block, unpadded convolutions with bilinear resizing on the skips, dropout in the last encoder block. **60,604 parameters.** Input changed from RGB to grayscale (1 channel): the 3 RGB channels were identical copies.
- **UNetPaper:** UNet from Ronneberger et al. (2015), adapted: `padding=1` (output size = input size, no resizing needed), BatchNorm after each convolution, width controlled by `base_channels` (`c → 16c`). With `base_channels=32`: **7,762,564 parameters**. Widths 16 (1.9M parameters) and 64 (31.0M) were also tested (see section 6, "Width study").
- **ResNetUNet:** UNet decoder on a **ResNet34 encoder**, from `segmentation_models_pytorch` (`smp.Unet`), 1 input channel, 4 output classes (raw logits). **24,430,532 parameters.** Two versions, same everything else:
  - **ImageNet-pretrained encoder** (`encoder_weights="imagenet"`): with 1 input channel, smp sums the 3 RGB filters of the first convolution. Inputs stay in [0, 1], not normalized with ImageNet statistics (BatchNorm adapts during fine-tuning).
  - **From scratch** (`encoder_weights=None`): isolates the effect of pretraining from the effect of the architecture.

### Augmentation (training set only)
Random vertical / horizontal flips, brightness and contrast (image only), and affine transform (rotation ±20°, translation ±25 px, scale 0.8–1.2, shear ±10°), each with probability 0.5. Same geometric transform on image and mask: bilinear interpolation for the image, **nearest** for the mask (to keep discrete class IDs). Pixels coming from outside the image are filled with 0 (background), consistent with the black borders already present in ACDC slices.

### Preprocessing: fixed centre crop (optional, `crop_box` in the config)
- **Idea:** the heart covers ~5% of the image. Cutting a fixed square around the region where hearts are and enlarging it to 256×256 shows the heart bigger and with less background.
- **Crop chosen from the training masks only:** the union of the heart bounding boxes of the 204 training slices (rows 90–201, cols 75–193, 112×119 px), plus a 10 px margin, rounded up to a multiple of 16: `crop_box = [73, 62, 144]` (top, left, side), i.e. a **zoom ×1.78**. The same square is used for every image, so nothing depends on the ground truth at test time. Check (not used for the choice): 100% of the val heart pixels fall inside it.
- **Training:** in `MedicalDatasets`, the crop is applied **before** the augmentation (bilinear for the image, nearest for the mask). The validation during training is done in the cropped space.
- **Evaluation on full images:** `CenterCropModel` crops the full image, runs the model, resizes the logits back to 144×144 and pastes them into a full 256×256 output (background outside the crop). Dice, HD95, post-processing and M&Ms-2 therefore work unchanged and are comparable with the other runs. The val loss of a crop model is not comparable (fixed background outside the crop).

### Regularization
Data augmentation, BatchNorm, dropout (baseline UNet), weight decay (AdamW), and early stopping (best epoch on val Dice).

### Optimizers and learning-rate schedule
- **Adam / AdamW** (lr 1e-3), **SGD** and **SGD + Nesterov** (momentum 0.9, lr 1e-3, 1e-2, 1e-1), all with weight decay 1e-4 except the first Adam runs.
- Each optimizer is tested at its own typical lr range (Adam ~1e-3, SGD ~1e-2–1e-1).
- **Cosine annealing** (`CosineAnnealingLR`, `T_max` = number of epochs, `eta_min` = 1% of the initial lr), stepped once per epoch.

### Semi-supervised learning: pseudo-labeling
1. **Teacher:** best supervised model (`UNetPaper32`, CCE, AdamW, wd 1e-4, augmentation, val Dice 0.914).
2. **Generation:** the teacher predicts the 1004 unlabeled images. For each pixel, the max softmax probability is the confidence; pixels below the threshold (0.9) are marked **ignore**. Pseudo-labels are saved as PNGs with raw class IDs `0–3` and `255` for ignored pixels (decoded with `round(x * 255)`, then `255 → ignore_index`).
3. **Student:** same settings as the teacher, trained from scratch on 204 labeled + 1004 pseudo-labeled images (100 epochs, i.e. more optimizer steps than the 300-epoch supervised runs). Ignored pixels do not contribute to the loss.

This is **offline self-training**: a single round, a frozen teacher, a student with the same setup as the teacher, and pseudo-labels that dominate the training set (1004 vs 204 images).

### Semi-supervised learning: Mean Teacher (`mean_teacher.py`)
Online teacher–student method (Tarvainen and Valpola, 2017), trained in a single run:
- **Student** (UNetPaper32) trained by gradient descent; **teacher** = exponential moving average (EMA) of the student weights, `teacher = 0.99 × teacher + 0.01 × student` after each step (smaller decay in the first steps). The teacher copies the student's BatchNorm statistics.
- **Each step:** one labeled batch + one unlabeled batch (16 + 16 images, same augmentation as the labeled images). The student does **one forward pass on both, without noise**; the teacher sees the unlabeled images **with Gaussian noise** (σ = 0.1, clipped to ±0.2).
- **Loss = supervised CCE (labeled) + λ(t) × MSE(student softmax, teacher softmax) (unlabeled)**, with λ ramped up by a sigmoid from 0 to λ_max = 0.1 over the first 100 epochs.
- The student is selected on val Dice and saved (as in the SSL4MIS reference implementation); the teacher is evaluated and saved separately.
- **Pitfall found:** a first version passed the labeled and noisy unlabeled images through the student separately, and the teacher only saw noisy images. Their BatchNorm statistics were computed on noisy images and did not match the clean images seen at evaluation: the teacher was much worse than the student (last-10 0.810 vs 0.856). Fixed with the single clean student forward and the BatchNorm statistics copied from the student.

### Final team model (trained by the team, evaluated here)
`UNetPaper32_FocalCEDiceLoss_AdamW_lr0.001_ep200_wd0.0001_aug_MT_mse_a0.99_l10_warm`, from the team's training pipeline (Henri, Dylan):
- **Warm start** from `UNetPaper32_inpainting_ep50`: UNetPaper32 pre-trained for 50 epochs by **inpainting** (self-supervised, reconstructing masked regions of the images).
- **Mean Teacher** with MSE consistency, EMA decay 0.99, consistency weight λ = 10; **Focal CE + Dice loss**; AdamW, lr 1e-3, wd 1e-4, augmentation, 200 epochs.
- Saved checkpoint: the **teacher**, selected on val Dice. Same architecture and layer names as our `UNetPaper` (loads with `strict=True`), so it is evaluated with exactly the same pipeline as our runs (ACDC val and M&Ms-2).

---

## 6. Results — Task 1 (validation set)

RV / Myo / LV / Best = val Dice of the best epoch (saved checkpoint). **Last-10** = mean ± std of the mean val Dice over the last 10 epochs (main comparison metric).

| Model | Loss | Optimizer, lr | Sched. | Aug. | Semi-sup. | RV | Myo | LV | Best | **Last-10** |
|---|---|---|---|---|---|---|---|---|---|---|
| UNet (60k) | CCE | Adam, 1e-3 | – | – | – | 0.556 | 0.508 | 0.752 | 0.605 | 0.531 ± 0.023 |
| UNet (60k) | Dice | Adam, 1e-3 | – | – | – | 0.660 | 0.611 | 0.808 | 0.693 | 0.635 ± 0.035 |
| UNet (60k) | CCE + Dice | Adam, 1e-3 | – | – | – | 0.555 | 0.629 | 0.810 | 0.665 | 0.590 ± 0.035 |
| UNet (60k) | CCE | SGD, 1e-3 | – | – | – | 0.058 | 0.053 | 0.100 | 0.070 | 0.000 ± 0.000 |
| UNet (60k) | Dice | SGD, 1e-3 | – | – | – | 0.073 | 0.021 | 0.131 | 0.075 | 0.074 ± 0.000 |
| UNet (60k) | CCE + Dice | SGD, 1e-3 | – | – | – | 0.000 | 0.000 | 0.539 | 0.180 | 0.133 ± 0.029 |
| UNetPaper32 | CCE | Adam, 1e-3 | – | – | – | 0.820 | 0.802 | 0.931 | 0.851 | 0.777 ± 0.014 |
| UNetPaper32 | Dice | Adam, 1e-3 | – | – | – | 0.805 | 0.824 | 0.928 | 0.852 | 0.837 ± 0.009 |
| UNetPaper32 | CCE + Dice | Adam, 1e-3 | – | – | – | 0.807 | 0.830 | 0.942 | 0.860 | 0.840 ± 0.004 |
| UNetPaper32 | CCE | Adam, 1e-3 | – | ✔ | – | 0.880 | 0.872 | 0.959 | 0.903 | 0.866 ± 0.011 |
| UNetPaper32 | Dice | Adam, 1e-3 | – | ✔ | – | 0.883 | 0.877 | 0.963 | 0.908 | 0.886 ± 0.013 |
| UNetPaper32 | CCE + Dice | Adam, 1e-3 | – | ✔ | – | 0.872 | 0.872 | 0.956 | 0.900 | 0.868 ± 0.017 |
| UNetPaper32 | CCE | **AdamW, 1e-3** | – | ✔ | – | 0.900 | 0.876 | 0.967 | **0.914** | **0.892 ± 0.008** |
| UNetPaper16 | CCE | AdamW, 1e-3 | – | ✔ | – | 0.861 | 0.863 | 0.954 | 0.893 | 0.864 ± 0.007 |
| UNetPaper64 | CCE | AdamW, 1e-3 | – | ✔ | – | 0.857 | 0.880 | 0.960 | 0.899 | 0.878 ± 0.014 |
| ResNet34-UNet, scratch (24.4M) | CCE | AdamW, 1e-3 | – | ✔ | – | 0.870 | 0.861 | 0.959 | 0.897 | 0.879 ± 0.012 |
| ResNet34-UNet, ImageNet (24.4M) | CCE | AdamW, 1e-3 | – | ✔ | – | 0.884 | 0.866 | 0.963 | 0.905 | 0.876 ± 0.015 |
| UNetPaper32, crop 144 (zoom ×1.78) | CCE | AdamW, 1e-3 | – | ✔ | – | 0.864 | 0.857 | 0.955 | 0.892 | 0.859 ± 0.010 |
| UNetPaper32 | Dice | AdamW, 1e-3 | – | ✔ | – | 0.882 | 0.878 | 0.957 | 0.906 | 0.869 ± 0.021 |
| UNetPaper32 | CCE + Dice | AdamW, 1e-3 | – | ✔ | – | 0.857 | 0.883 | 0.964 | 0.901 | 0.855 ± 0.019 |
| UNetPaper32 | CCE | SGD, 1e-3 | – | ✔ | – | 0.264 | 0.230 | 0.804 | 0.433 | 0.365 ± 0.058 |
| UNetPaper32 | CCE | SGD, 1e-2 | – | ✔ | – | 0.844 | 0.846 | 0.953 | 0.881 | 0.860 ± 0.015 |
| UNetPaper32 | CCE | SGD, 1e-1 | – | ✔ | – | 0.864 | 0.879 | 0.958 | 0.900 | 0.888 ± 0.006 |
| UNetPaper32 | CCE | SGD Nesterov, 1e-3 | – | ✔ | – | 0.336 | 0.317 | 0.788 | 0.480 | 0.395 ± 0.042 |
| UNetPaper32 | CCE | SGD Nesterov, 1e-2 | – | ✔ | – | 0.776 | 0.846 | 0.940 | 0.854 | 0.840 ± 0.007 |
| UNetPaper32 | CCE | SGD Nesterov, 1e-1 | – | ✔ | – | 0.869 | 0.874 | 0.964 | 0.902 | 0.869 ± 0.024 |
| UNetPaper32 | CCE | AdamW, 1e-3 | cosine | ✔ | – | 0.862 | 0.864 | 0.953 | 0.893 | 0.875 ± 0.002 |
| UNetPaper32 | CCE | SGD Nesterov, 1e-1 | cosine | ✔ | – | 0.865 | 0.860 | 0.947 | 0.891 | 0.877 ± 0.001 |
| UNetPaper32 | CCE | AdamW, 1e-3 | – | ✔ | Pseudo-labels (t = 0.9) | 0.895 | 0.875 | 0.969 | 0.913 | 0.882 ± 0.015 |

All runs: 300 epochs (pseudo-labeling: 100), batch size 16, seed 42. Weight decay 1e-4 for AdamW and all UNetPaper32 SGD runs. Full table in `results/summary.csv`.

### Main findings
1. **Model capacity was the main bottleneck:** best 0.66–0.69 → 0.85–0.86, last-10 0.53–0.64 → 0.78–0.84 (UNet 60k → UNetPaper32 7.8M). Slices that the small model missed almost entirely are now correctly segmented.
2. **Augmentation helps for every loss:** +0.04 to +0.06 on the best epoch, +0.03 to +0.09 on the last-10 mean (e.g. CCE 0.777 → 0.866, Dice 0.837 → 0.886), well above run-to-run noise.
3. **Loss choice matters little once the model is large enough:** the 3 losses are within ~0.01–0.03 of each other with UNetPaper32, while they differed with the small UNet.
4. **Weight decay 1e-4 (AdamW) has no clear effect** on top of augmentation: +0.011 for CCE, but −0.002 and +0.001 for the two other losses (within noise).
5. **The best-epoch score overestimates the model by ~0.02–0.05:** it is the highest peak of a noisy curve, selected on the same 74 val images. The last-10 mean is a more honest comparison metric.
6. **SGD works only with a proper learning rate:** at lr 1e-3 it is far from converged (best epoch = 300, ~0.4 Dice); at lr 1e-1 it matches the Adam family (last-10 0.888 vs 0.892 for AdamW). The failure of the first SGD runs came from the learning rate, not from SGD itself.
7. **Nesterov momentum has no consistent effect** (+0.05, −0.03, +0.002 on the best epoch for lr 1e-3, 1e-2, 1e-1: mixed signs, within noise).
8. **The cosine scheduler mainly brings stability:** the last-10 std drops from ±0.008–0.024 to ±0.001–0.002, so the final epoch can be used directly without picking a lucky one. It slightly helps SGD + Nesterov (0.869 → 0.877) but not AdamW (0.892 → 0.875). A possible explanation: with a tiny final lr the model fits the training set ever more closely (train loss ~0.005), losing the regularizing noise of a larger lr. With a single seed, these differences are at the edge of the noise.
9. **Ranking on the last-10 mean:** the best configurations (AdamW, SGD 1e-1, Dice loss, pseudo-labels, cosine runs) are all within ~0.02 of each other. The reference **UNetPaper32 + CCE + AdamW (wd 1e-4) + augmentation** stays first on both metrics (best 0.914, last-10 0.892). **Further tuning of the optimizer and scheduler is unlikely to bring gains beyond noise.**
10. **Pseudo-labeling (threshold 0.9) gives no gain** (0.913 vs 0.914, within noise). Analysis:
   - **The threshold filters almost nothing:** 99.0% of the pixels are kept. Networks are often overconfident, so the teacher's errors are learned as if they were true (*confirmation bias*).
   - **Pseudo-labels dominate** the training set (1004 vs 204 images, 5:1).
   - **The student overfits after ~60 epochs:** train loss ~0.003 while val loss rises (0.013 → 0.020).
   - **Pseudo-labels contain less heart than real masks** (97.9% BG vs ~95%), suggesting more slices with little heart in the unlabeled set, or under-segmentation by the teacher.
11. **LV is the easiest class** (large, round, well contrasted); **RV and Myo** remain the hardest.
12. **Capacity is saturated around width 32:** UNetPaper16 and UNetPaper64 are both slightly below UNetPaper32 (see "Width study" below).
13. **A ResNet34 encoder, pretrained or not, does not beat UNetPaper32** (see "ResNet encoder" below).
14. **A fixed centre crop with zoom does not help either** (see "Fixed centre crop" below). For the crop run, RV / Myo / LV / Best are computed on the full images (`CenterCropModel`); the last-10 is computed in the cropped space.

### Width study (UNetPaper + CCE + AdamW (wd 1e-4) + augmentation)

Same settings as the reference, only `base_channels` changes.

| | UNetPaper16 | **UNetPaper32 (reference)** | UNetPaper64 |
|---|---|---|---|
| Parameters | 1.9M | 7.8M | 31.0M |
| **Last-10** | 0.864 ± 0.007 | **0.892 ± 0.008** | 0.878 ± 0.014 |
| Best epoch (Dice) | 0.893 (ep 286) | **0.914** (ep 249) | 0.899 (ep 299) |
| Dice RV / Myo / LV | 0.861 / 0.863 / 0.954 | 0.900 / 0.876 / 0.967 | 0.857 / 0.880 / 0.960 |
| HD95 (px), raw | 4.91 | **4.66** | 5.14 |
| Missed slices, raw | 17 | **5** | 14 |
| With `heart_size`: Dice / HD / HD95 / missed | 0.895 / 5.81 / 4.21 / 13 | 0.914 / 5.84 / 4.39 / 6 | 0.899 / 6.03 / 4.54 / 13 |

1. **Performance plateaus from width 16 upwards:** the 3 widths are within ~0.03 of each other, i.e. within run-to-run noise. Width 32 is the best compromise and stays the reference.
2. **4× fewer parameters (16) cost only ~0.03 Dice**, with every class slightly lower and 3× more missed slices (17 vs 5). The **RV loses the most** (−0.04 Dice): the hardest class needs the most capacity.
3. **4× more parameters (64) bring no gain:** with only 204 labeled images, the extra capacity is not usable. Width 64 is also less stable (last-10 std ±0.014 vs ±0.008).
4. **Width 64 is not clearly undertrained** despite its best epoch at 299: its train loss (~0.006) matches the other widths, and its last epochs fluctuate between 0.85 and 0.90 without a clear upward trend.
5. **Post-processing helps the weaker models more:** `heart_size` raises width 16 by +0.003 Dice and −0.7 px HD95 (missed 17 → 13), and fixes the Myo of width 64 (Myo HD95 3.45 → 1.84 px).

### ResNet encoder: pretrained vs from scratch (CCE + AdamW (wd 1e-4) + augmentation)

Same settings as the reference; only the model changes.

| | **UNetPaper32 (reference)** | ResNet34-UNet, scratch | ResNet34-UNet, ImageNet |
|---|---|---|---|
| Parameters | 7.8M | 24.4M | 24.4M |
| **Last-10** | **0.892 ± 0.008** | 0.879 ± 0.012 | 0.876 ± 0.015 |
| Best epoch (Dice) | **0.914** (ep 249) | 0.897 (ep 266) | 0.905 (ep 189) |
| Dice RV / Myo / LV | 0.900 / 0.876 / 0.967 | 0.870 / 0.861 / 0.959 | 0.884 / 0.866 / 0.963 |
| HD / HD95 (px), raw | 6.32 / 4.66 | 7.29 / 4.85 | 5.49 / **4.00** |
| Missed slices, raw | **5** | 15 | 14 |
| With `heart_size`: Dice / HD95 | 0.914 / 4.39 | 0.897 / 4.87 | 0.906 / **3.83** |
| Mean val Dice, epochs 11–20 | – | 0.21 (collapse on epochs 1–14) | **0.59** (no collapse) |

1. **Pretraining has no effect on the final Dice:** last-10 0.876 (ImageNet) vs 0.879 (scratch). The +0.008 on the best epoch is within noise.
2. **Pretraining clearly speeds up the start of training:** from scratch, the model predicts only background for 14 epochs (the same early collapse as UNetPaper16 and 64); pretrained, it learns from epoch 2. Both reach ~0.78–0.80 by epoch 50, so the advantage disappears over 300 epochs.
3. **Pretraining may give sharper contours:** HD95 4.00 px vs 4.85 px (scratch), the lowest of all models, with slightly better RV and Myo Dice. With a single seed and a 0.85 px gap, this is a lead, not a conclusion. Both ResNet versions miss more slices than the reference (14–15 vs 5).
4. **The ResNet architecture itself brings nothing:** from scratch, it is slightly below UNetPaper32 (0.879 vs 0.892) with 3× more parameters, and less stable (last-10 std ±0.012–0.015 vs ±0.008). This confirms the width study: with 204 labeled images, more capacity does not help.
5. **Conclusion:** ImageNet features (natural RGB photos) mainly help convergence speed on grayscale MRI, not final accuracy. This is consistent with the literature, where UNets trained from scratch (e.g. nnU-Net) remain among the best methods on ACDC. **UNetPaper32 stays the reference model.**

### Fixed centre crop (UNetPaper32 + CCE + AdamW (wd 1e-4) + augmentation)

Same settings as the reference; only the input changes (fixed 144×144 square enlarged to 256×256, zoom ×1.78). Metrics on the **full** val images.

| | **Reference (full image)** | Crop 144 (zoom ×1.78) |
|---|---|---|
| **Dice, best epoch** | **0.914** (ep 249) | 0.892 (ep 176) |
| Dice RV / Myo / LV | 0.900 / 0.876 / 0.967 | 0.864 / 0.857 / 0.955 |
| Last-10 (val during training) | **0.892 ± 0.008** | 0.859 ± 0.010 (cropped space) |
| HD / HD95 (px), raw | 6.32 / 4.66 | 6.31 / **4.30** |
| Missed slices, raw | **5** | 14 |
| With `heart_size`: Dice / HD95 | **0.914** / 4.39 | 0.893 / **4.13** |

1. **The Dice drops by ~0.02–0.03 on every class** (best 0.914 → 0.892, last-10 0.892 → 0.859). This is at the edge of the run-to-run noise, but the direction is the same for all three classes, and **RV and Myo, the classes the zoom was meant to help, do not benefit**.
2. **HD95 is slightly lower (4.30 vs 4.66 px), but missed slices almost triple (14 vs 5).** Missed slices are excluded from the HD mean, so this gain is not reliable (same pattern as the ResNet runs).
3. **The evaluation pipeline is consistent:** the Dice on full images (0.892) matches the Dice computed in the cropped space during training (0.888), so the crop contains every heart and the paste-back works.
4. **Probable cause:** the zoom creates no new information (the crop is only interpolated), while the receptive field of the UNet now covers ~1.78× less anatomy. Context around the heart helps to separate RV and Myo from neighbouring structures. The background was not the bottleneck: on full images, the reference already reaches LV 0.967.
5. **Conclusion:** with 256×256 inputs and a UNet that already sees the whole heart, cropping and zooming brings no gain. A two-stage version (crop following the predicted heart, larger zoom) would likely suffer from the same loss of context and was not pursued. **The full image is kept.** A crop **without** zoom (144×144 at native size) would tell whether the zoom or the crop itself is responsible (not tested).

### Boundary metrics: IoU, HD, HD95 (raw predictions, best checkpoint)

| Run (UNetPaper32) | Dice | IoU | HD (px) | HD95 (px) | Missed |
|---|---|---|---|---|---|
| CCE, AdamW, aug (reference) | **0.914** | **0.844** | 6.32 | 4.66 | **5** |
| CCE, AdamW, aug, pseudo-labels | 0.913 | 0.843 | 6.15 | 4.20 | 11 |
| CCE, SGD Nesterov 1e-1, aug | 0.902 | 0.825 | 6.22 | 4.15 | 16 |
| Dice, Adam, aug | 0.908 | 0.834 | 5.82 | **3.73** | 10 |
| Dice, AdamW, aug | 0.906 | 0.830 | 5.82 | 3.83 | 16 |
| Dice, Adam, no aug | 0.852 | 0.746 | 13.69 | 8.35 | 21 |

All runs in `results/summary.csv`.

1. **Dice and HD do not rank the models the same way:** the reference has the best Dice and the fewest missed slices, the Dice-loss runs have the tightest contours (lowest HD95). The two metrics measure different errors (overlap vs boundary).
2. **Augmentation helps contours even more than overlap:** for the Dice loss, HD 13.69 → 5.82 px with augmentation (Dice +0.05). Without augmentation, the model predicts stray blobs far from the heart.
3. **RV has by far the largest HD95** (~7–9 px vs ~2 px for Myo and LV on the best models), consistent with its lower Dice.

### Post-processing ablation (val set, best checkpoint)

| Run | Mode | Dice | HD (px) | HD95 (px) | HD95 RV / Myo / LV | Missed |
|---|---|---|---|---|---|---|
| CCE, AdamW, aug (reference) | raw | 0.9142 | 6.32 | 4.66 | 9.31 / 1.83 / 2.83 | 5 |
| | largest | 0.9146 | 5.61 | 4.35 | 8.60 / **2.94** / 1.52 | 5 |
| | heart | 0.9120 | 5.89 | 4.43 | 9.93 / 1.83 / 1.52 | 7 |
| | **heart_size** | 0.9144 | 5.84 | 4.39 | 9.82 / 1.83 / 1.52 | 6 |
| CCE, AdamW, aug, pseudo-labels | raw | 0.9130 | 6.15 | 4.20 | 9.22 / 1.81 / 1.55 | 11 |
| | largest | 0.9142 | 4.90 | 3.74 | 7.82 / **2.00** / 1.39 | 11 |
| | heart | 0.9134 | 5.16 | 3.59 | 7.41 / 1.80 / 1.55 | 11 |
| | **heart_size** | 0.9134 | 5.16 | 3.59 | 7.41 / 1.80 / 1.55 | 12 |
| Dice, Adam, aug | raw | 0.9078 | 5.82 | 3.73 | 7.35 / 2.12 / 1.73 | 10 |
| | largest | 0.9086 | 5.35 | 4.01 | 7.01 / **3.30** / 1.73 | 10 |
| | heart | 0.9050 | 5.50 | 3.78 | 7.47 / 2.12 / 1.73 | 10 |
| | **heart_size** | 0.9082 | 5.46 | 3.75 | 7.38 / 2.12 / 1.73 | 9 |
| Dice, AdamW, aug | raw | 0.9059 | 5.82 | 3.83 | 6.88 / 2.70 / 1.92 | 16 |
| | largest | 0.9062 | 5.19 | 3.97 | **8.62** / 1.83 / 1.44 | 16 |
| | heart | 0.9044 | 4.78 | 3.44 | 6.70 / 1.72 / 1.92 | 17 |
| | **heart_size** | 0.9056 | 4.81 | 3.47 | 6.77 / 1.72 / 1.92 | 16 |
| Dice, Adam, no aug | raw | 0.8521 | 13.69 | 8.35 | 15.77 / 6.21 / 3.09 | 21 |
| | largest | 0.8523 | 11.59 | 9.72 | **17.24** / **8.80** / 3.11 | 21 |
| | heart | 0.8494 | 9.37 | 6.15 | 9.03 / 6.30 / 3.12 | **28** |
| | **heart_size** | 0.8502 | 9.49 | 6.27 | 9.38 / 6.30 / 3.12 | **27** |

Hole filling (`fill`, alone or combined) gave the same numbers as the rule without it on all augmented models, so it is not shown. Bold in the per-class column = degraded compared with raw.

1. **Hole filling has no effect once the model is trained with augmentation:** those models predict compact masks without holes. Only the model without augmentation benefits slightly (Dice +0.0013, LV HD95 3.09 → 2.67 px).
2. **Largest component per class lowers HD on every model** (distant islands removed) and always helps the LV (a compact blob), **but it damages the Myo:** Myo HD95 1.83 → 2.94 px on the reference. The Myo is a thin ring; when it is predicted with a gap (common on basal slices), it splits into 2 large arcs, and keeping only the largest deletes real myocardium. The RV is sometimes damaged for the same reason (it can be in 2 pieces on basal slices).
3. **Largest heart component fixes the Myo** (a broken arc still touches the LV or RV, so it stays in the heart component), and gives the best HD95 on 3 of 5 runs, **but it lowers the Dice and increases missed slices** (5 → 7, 21 → 28): when the predicted RV does not touch the Myo, it is a separate, smaller component and the whole real RV is deleted.
4. **The size threshold (`heart_size`, 20%) is the best compromise:** on the 4 augmented models, Dice equal to raw (±0.0004), **HD −0.4 to −1.0 px**, HD95 equal or lower, no class degraded, missed within ±1 of raw. It is kept as the **final rule**.
5. **Post-processing cannot fix a weak model:** without augmentation, `heart_size` still increases missed slices (21 → 27), because that model predicts small real structures (often the RV on apical slices) detached from the heart. Lowering the threshold to fix this model would be tuning on val.
6. **Lesson for anatomical rules:** they must respect the topology of each structure (the Myo is a ring, the RV can be detached from the LV+Myo blob), otherwise they remove correct pixels. Overall, post-processing improves **boundary quality**, not overlap: the Dice gain is ≤ 0.001 on the good models.
7. **Caveat:** 4 val patients and a single seed per model. Differences of ±1 missed slice or ±0.3 px are within noise.

### Semi-supervised: Mean Teacher (UNetPaper32 + CCE + AdamW (wd 1e-4) + augmentation)

| | Supervised reference | Pseudo-labels 0.9 | Mean Teacher: student | Mean Teacher: teacher |
|---|---|---|---|---|
| **Last-10** | **0.892 ± 0.008** | 0.882 ± 0.015 | 0.844 ± 0.025 | 0.849 ± 0.009 |
| Best epoch (Dice) | **0.914** | 0.913 | 0.891 (ep 224) | 0.896 (ep 247) |
| HD95 (px), raw | 4.66 | 4.20 | 5.37 | – |
| Missed slices, raw | **5** | 11 | 22 | – |

1. **The method behaves as expected once fixed:** from epoch 100, the teacher is above the student (~0.85–0.88 vs 0.80–0.86) and **much more stable** (last-10 std ±0.009 vs ±0.025): averaging the weights smooths out the student's oscillations.
2. **No gain over the supervised model** (best −0.02, last-10 −0.04, more missed slices). With a single seed, part of this is noise, but the direction is clear.
3. **Slow start:** the student stays near 0 for ~20 epochs and the teacher, which lags behind, until ~epoch 40.
4. **Probable reason:** with 204 labeled slices, the supervised model is already close to the ceiling of a 2D model on ACDC (0.914). Semi-supervised methods mainly help when labels are very scarce (ACDC benchmarks use 3–7 labeled patients). With λ_max = 0.1, the consistency loss is also only ~8% of the supervised loss.

### Final team model vs supervised reference (ACDC val)

| | **Supervised reference** (CCE) | **Team model** (inpainting + Mean Teacher, Focal CE + Dice) |
|---|---|---|
| **Dice, raw** | **0.914** | 0.902 |
| Dice RV / Myo / LV (`heart_size`) | **0.900** / 0.876 / 0.968 | 0.870 / 0.874 / 0.964 |
| HD / HD95 (px), raw | 6.32 / 4.66 | 6.91 / **3.93** |
| Missed slices, raw | **5** | 21 |
| With `heart_size`: Dice / HD / HD95 / missed | **0.914** / 5.84 / 4.39 / 6 | 0.903 / **5.12** / **3.66** / 20 |

1. **Equivalent on Dice:** −0.012, below the noise threshold (~0.02). The only clear gap is the RV (0.870 vs 0.900); Myo and LV are equal.
2. **Sharper contours but more missed slices:** HD95 3.66 vs 4.39 px with `heart_size`, but 20 vs 6 missed slices, which are excluded from the HD mean, so the HD advantage is not fully reliable.
3. Both checkpoints were selected on the best val Dice, on the same 4 val patients, with one seed each: the comparison is fair, but neither number is robust. The decisive comparison is the external validation below.

### External validation (M&Ms-2)

**Goal:** check whether the best supervised model (UNetPaper32 + CCE + AdamW + augmentation, trained on ACDC only) still works on data from other centres and scanners, without any retraining.

**Dataset:** M&Ms-2 (Multi-Centre, Multi-Vendor & Multi-Disease), 360 patients with ground-truth masks of the short-axis ED and ES volumes (720 volumes). Vendors: Siemens 219, Philips 88, GE 53 patients. ACDC was acquired at a single centre (Dijon) on Siemens scanners.

| Disease code (M&Ms-2) | Meaning | In ACDC? |
|---|---|---|
| NOR | Normal | ✔ |
| HCM | Hypertrophic cardiomyopathy | ✔ |
| LV | Dilated left ventricle | ≈ (DCM) |
| RV | Dilated right ventricle | ≈ (ARV) |
| ARR | Arrhythmogenesis | ✗ |
| CIA | Inter-atrial communication | ✗ |
| TRI | Tricuspid regurgitation | ✗ |
| FALL | Tetralogy of Fallot (congenital) | ✗ |

**Preprocessing, fixed a priori (not tuned on M&Ms-2):**
- **Labels converted** to the ACDC convention: M&Ms uses 1 = LV, 3 = RV, i.e. LV and RV swapped (checked visually).
- **Orientation kept as is** (no transposition).
- **Intensities min-max scaled** to [0, 1] per volume, like the ACDC PNG export.
- **Slices padded to a square, then resized to 256×256** (keeps the proportions of non-square images such as 256×208).
- Raw predictions (no post-processing). Dice **pooled over all slices**, same definition as our ACDC val Dice.

**Results**

| | RV | Myo | LV | Mean | Volumes |
|---|---|---|---|---|---|
| ACDC val (reference) | 0.900 | 0.876 | 0.967 | **0.914** | 74 slices |
| **M&Ms-2, all patients** | 0.630 | 0.662 | 0.845 | **0.712** | 720 |
| M&Ms-2, ED | 0.659 | 0.633 | 0.863 | 0.719 | 360 |
| M&Ms-2, ES | 0.582 | 0.690 | 0.812 | 0.694 | 360 |

Per vendor, all patients vs normal (NOR) patients only:

| Vendor | Mean Dice, all patients | Mean Dice, NOR only | RV / Myo / LV, NOR only |
|---|---|---|---|
| GE | 0.805 (106 volumes) | **0.837** (36) | 0.838 / 0.783 / 0.889 |
| Philips | 0.817 (176) | **0.819** (70) | 0.831 / 0.740 / 0.887 |
| Siemens | 0.667 (438) | **0.790** (44) | 0.772 / 0.728 / 0.870 |

Per disease (all vendors, sorted):

| Disease | RV | Myo | LV | Mean | Volumes |
|---|---|---|---|---|---|
| NOR | 0.809 | 0.744 | 0.881 | **0.811** | 150 |
| HCM | 0.757 | 0.721 | 0.854 | 0.777 | 120 |
| RV | 0.684 | 0.697 | 0.881 | 0.754 | 60 |
| ARR | 0.681 | 0.698 | 0.877 | 0.752 | 70 |
| CIA | 0.628 | 0.681 | 0.843 | 0.717 | 70 |
| LV | 0.568 | 0.637 | 0.861 | 0.689 | 120 |
| TRI | 0.566 | 0.637 | 0.841 | 0.681 | 60 |
| FALL | 0.343 | 0.427 | 0.677 | **0.482** | 70 |

Per-volume mean Dice: median 0.751, interquartile range 0.641–0.822, minimum 0.011. The 5 worst volumes are all tetralogy of Fallot (Siemens).

**Main findings**
1. **The model generalizes reasonably to normal hearts from other centres and vendors:** mean Dice 0.79–0.84 on NOR patients, i.e. a drop of ~0.08–0.12 compared with ACDC. The vendor itself matters little (GE, Philips and Siemens within 0.05 on NOR patients).
2. **The large drop comes from pathologies absent from ACDC, not from the vendor.** Siemens first looked like the worst vendor (0.667), but it contains almost all the severe cases (all 35 FALL, 59 of 60 LV, 23 of 30 TRI patients). Vendor and disease are confounded; comparing vendors on NOR patients only removes this effect.
3. **Congenital anatomy is the main failure:** tetralogy of Fallot drops to 0.48 (RV 0.34), because of a very abnormal anatomy (huge RV) never seen in training. Diseases close to ACDC groups (HCM, dilated RV) stay at 0.75–0.78.
4. **LV is the most robust class** (0.845); **RV and Myo drop the most**, as they were already the hardest classes on ACDC. RV is worse at ES (0.582) than ED (0.659), when it is smallest.
5. **The model is fairly robust to orientation:** on one patient, transposing the slices only cost 0.01–0.035 Dice, probably thanks to the flips and rotations of the augmentation.
6. **Preprocessing matters under domain shift:** a first version (99th-percentile intensity clipping, direct resize of non-square images) gave 0.687 overall (Siemens 0.638). Visual inspection showed a saturated blood pool on Siemens images and stretched hearts; fixing both gave 0.712 (Siemens 0.667).

**Team model vs supervised reference on M&Ms-2** (same notebook, same preprocessing, raw predictions)

| M&Ms-2 (720 volumes) | Supervised reference | **Team model** | Difference |
|---|---|---|---|
| **Mean Dice, all patients** | 0.712 | **0.788** | **+0.076** |
| RV / Myo / LV | 0.630 / 0.662 / 0.845 | **0.766 / 0.729 / 0.870** | +0.136 / +0.067 / +0.025 |
| ED / ES | 0.719 / 0.694 | **0.796 / 0.769** | +0.08 |
| Per vendor: GE / Philips / Siemens | 0.805 / 0.817 / 0.667 | 0.804 / **0.844 / 0.772** | 0 / +0.03 / +0.105 |
| Normal hearts only: GE / Philips / Siemens | **0.837** / 0.819 / 0.790 | 0.790 / **0.827** / 0.791 | −0.05 / +0.01 / 0 |
| Per-volume median / minimum | 0.751 / 0.011 | **0.800 / 0.324** | |

| Mean Dice per disease | NOR | HCM | RV | ARR | CIA | LV | TRI | FALL |
|---|---|---|---|---|---|---|---|---|
| Supervised reference | **0.811** | 0.777 | 0.754 | 0.752 | 0.717 | 0.689 | 0.681 | 0.482 |
| **Team model** | 0.805 | **0.827** | **0.811** | **0.794** | **0.803** | **0.764** | **0.779** | **0.727** |

7. **The team model is clearly more robust:** +0.076 mean Dice over 720 volumes, in the same direction for every disease. This is far more solid than the ±0.012 difference on the 4 ACDC val patients.
8. **Equivalent on normal hearts** (~0.79–0.83 for both): the vendor change affects both models the same way (GE is even slightly worse for the team model).
9. **The whole gain comes from pathologies:** +0.04 to +0.10 on 7 diseases and **+0.245 on tetralogy of Fallot** (0.48 → 0.73). The **RV gains the most** (+0.136), the structure most deformed in M&Ms-2 diseases (FALL, TRI, dilated RV). No complete failure anymore (worst volume 0.011 → 0.324).
10. **Conclusion:** semi-supervised learning + self-supervised pre-training **do not improve the in-domain score** (ACDC val), but they **clearly improve generalization** to other centres, vendors and unseen pathologies, which is the expected benefit of using the unlabeled images. **The team model is kept as the final model.** Which component explains the gain (inpainting pre-training, Mean Teacher with λ = 10, or the Focal CE + Dice loss) is not isolated: it would need an ablation on M&Ms-2.

---

## 7. Methodology — Task 2 (classification)

### Data split
Only the 66 `train/` patients have a diagnosis. They are split **by patient** (all slices of a patient on the same side, no leakage) and **stratified by class**: **53 train / 13 val patients**.

| Split | NOR | MINF | DCM | HCM | ARV | Total |
|---|---|---|---|---|---|---|
| Train | 12 | 12 | 10 | 13 | 6 | 53 |
| Val | 3 | 3 | 2 | 3 | 2 | 13 |

### Diagnostic groups (ACDC definitions)
The groups are defined by clinical measurements, mostly computed from the ED and ES volumes:
- **NOR:** normal subjects.
- **MINF:** previous myocardial infarction, LV ejection fraction < 40% and abnormal contraction of several myocardial segments.
- **DCM:** dilated cardiomyopathy, LV ED volume > 100 mL/m² and LV ejection fraction < 40%.
- **HCM:** hypertrophic cardiomyopathy, high LV mass, myocardium thickness > 15 mm in some segments at ED, normal ejection fraction.
- **ARV:** abnormal right ventricle, RV volume > 110 mL/m² or RV ejection fraction < 40%.

**Ejection fraction (EF)** = (V_ED − V_ES) / V_ED: the share of blood pumped out at each heartbeat.

### Approach A — Model: `UNetClassifier` (transfer learning)
- **Encoder** of the trained `UNetPaper32` (CCE, AdamW, wd 1e-4, aug., Dice 0.914), with its weights.
- **Head:** global average pooling → dropout 0.5 → linear layer (512 → 5).
- **Frozen encoder:** only the head learns (tests whether the segmentation features already contain diagnostic information). **Fine-tuned:** all weights learn.
- **Patient-level prediction:** average of the slice probabilities of a patient, then argmax. Best epoch selected on **patient-level accuracy**.

### Inputs
- **Single slice:** one 2D image (1 channel).
- **ED + ES pair:** the ED and ES slices at the **same position** stacked as 2 channels, so the network can see the contraction. The first convolution is adapted from 1 to 2 input channels (pretrained weights copied to both channels and divided by 2) and stays trainable even when the encoder is frozen.

### Approach A, second version — frozen encoder features (`features.extract_encoder_features`)
Fine-tuning a network on 53 patients overfits (results below), so the encoder is instead **frozen and used as a feature extractor**, followed by a simple classifier:
1. **Encoder of the final team segmentation model** (UNetPaper32, inpainting + Mean Teacher). No diagnosis label was used to train it (it only learned to segment), so there is no leakage.
2. **Per slice:** deepest encoder level (`inc` → `down1`–`down4`), **512 feature maps of 16×16**.
3. **Pooling, two variants:** `global` (average over the whole image) or `heart` (average only where the model itself segments the heart, RV + Myo + LV; the segmentation is downsampled to 16×16 with area interpolation to weight each cell).
4. **Per patient:** pooled over all slices of each phase → one 512-value vector for ED and one for ES. Patient vector **[ED, ES, ED − ES]** (1536 values); the difference captures the contraction.
5. **Classifiers:** logistic regression with strong L2 regularization (`C = 0.1`, many more features than patients) and random forest (300 trees), **same 5-fold cross-validation (same folds) as approach B**.

### Approach A + B — combination
The 10 clinical features (standardized) + the 1536 encoder features (`heart` pooling) compressed to **10 PCA components**. The scaler and the PCA are fitted **inside each training fold** (`ColumnTransformer` in a pipeline), to avoid leakage. The number of components is fixed a priori (as many as the clinical features), not tuned: with 66 patients, trying many variants would overfit the cross-validation.

### Approach B — Clinical features from the predicted masks
Following the strategy of the best ACDC methods (segmentation, then domain-specific features, then a classifier):
1. **Segment** every ED and ES slice of each patient with a segmentation model: first the supervised reference (`UNetPaper32`, CCE, AdamW, wd 1e-4, aug., Dice 0.914), then the **final team model** (inpainting + Mean Teacher), so that the whole pipeline uses the final segmentation model. No network is trained for the diagnosis.
2. **Volume proxy:** number of pixels of each class (RV, Myo, LV), summed over all slices of a phase.
3. **10 features per patient:**
   - Ejection fractions: `LV_EF`, `RV_EF` (scale-invariant)
   - Ratios between structures: `RV_LV_ratio_ED`, `Myo_LV_ratio_ED`, `Myo_ES_ED_ratio` (scale-invariant)
   - Volumes normalized by body surface area (Mosteller formula, from height and weight): `LV_ED_bsa`, `LV_ES_bsa`, `RV_ED_bsa`, `RV_ES_bsa`, `Myo_ED_bsa` (approximate: in pixels, since pixel size and slice thickness are not available in the PNGs)
4. **Classifiers** (all on standardized features where needed):
   - **Logistic regression:** a linear model, i.e. a neural network with no hidden layer (classical baseline).
   - **Random forest:** vote of 300 decision trees, each trained on a random subset of patients and features (classical baseline, robust on small tables, gives feature importances).
   - **MLP (final classifier):** small neural network 10 → 32 → 32 → 5, ReLU, Adam (lr 1e-3), L2 regularization `alpha = 1e-2` (scikit-learn `MLPClassifier`). With 66 patients the result depends on the weight initialization, so the cross-validation is repeated for **5 seeds** and the mean is reported.
   - Why not a deep network on the features: the problem after segmentation is a small table (66 patients × 10 features); a large network would overfit (as fine-tuning did in approach A). The best ACDC methods also classify their segmentation features with small models (e.g. Isensee et al.: an ensemble of an MLP and a random forest).
5. **Evaluation:** 5-fold stratified cross-validation by patient on the 66 labeled patients (every patient tested exactly once), plus the same 53 / 13 split as approach A for a direct comparison. **Final numbers: repeated cross-validation, 10 × 5-fold** (`RepeatedStratifiedKFold`, 50 splits, identical for every classifier and feature set, so comparisons are **paired**). For each repetition, the mean accuracy over its 5 folds; reported: mean ± std over the 10 repetitions. For the MLP, the seed changes with each repetition. A single 5-fold split depends on how the 66 patients happen to be divided and was optimistic by up to ~0.02.
6. **Optional myocardium thickness features** (`extract_features(..., thickness=True)`, 14 features in total), computed from the predicted Myo masks: on each slice, a distance transform of the Myo gives, for each pixel, the distance to the wall border; on the medial line of the wall (local maxima of the distance, the "ridge"), the local thickness is 2 × that distance. Collected over all slices of a phase:
   - `Myo_thick_max_ED`: 95th percentile of the local thickness at ED (thickest segments; HCM is defined by > 15 mm in some segments). The 95th percentile avoids single noisy pixels.
   - `Myo_thick_mean_ED`: mean wall thickness at ED.
   - `Myo_thick_ratio_ED`: max ÷ mean, i.e. **localized** thickening (scale-invariant).
   - `Myo_thickening`: mean thickness ES ÷ ED, i.e. systolic wall thickening, weak in infarcted (MINF) and dilated (DCM) hearts (scale-invariant).
   - Thicknesses are in **pixels** (no pixel size in the PNGs), so the 15 mm threshold corresponds to a different number of pixels from one patient to another; the two ratios are the most reliable.
   - **Decision rule fixed before the repeated CV:** the thickness features count as a real improvement only if the 14 features beat the 10 features **for all three classifiers, in at least 8 of the 10 repetitions**.

---

## 8. Results — Task 2 (chance level = 20%)

### Approach A — fine-tuning the encoder (13 val patients, supervised reference model)

| Run | Input | Encoder | lr | Best patient acc |
|---|---|---|---|---|
| 1 | single slice | frozen | 1e-4 | 0.231 |
| A | single slice | frozen | 1e-3 | 0.462 |
| B | single slice | fine-tuned | 1e-4 | 0.385 |
| C | ED + ES | frozen | 1e-3 | 0.385 |
| D | ED + ES | fine-tuned | 1e-4 | 0.385 |

All runs: 50 epochs, batch size 32, AdamW (wd 1e-4), seed 42.

### Main findings
1. **Transferring the encoder alone does not work with 53 patients:** all runs are between 0.23 and 0.46, within noise of each other (1 patient = 7.7%).
2. **Frozen encoder:** weak signal only (e.g. MINF and HCM partly recognized), very noisy val accuracy.
3. **Fine-tuning always overfits:** train loss falls (→ 0.4–0.5) while val loss rises from the first epochs; the network memorizes the training patients.
4. **ED + ES did not help.**
5. **DCM and ARV are never correctly predicted**, in any run. These groups are defined by **whole-heart volumes and ejection fractions**, which a network looking at one 2D position at a time cannot measure.

### Approach B — features from the predicted masks (supervised reference model)

**Mean features per group** (sanity check): the clinical criteria appear directly in the measurements.

| Feature | NOR | MINF | DCM | HCM | ARV |
|---|---|---|---|---|---|
| LV_EF | 0.63 | 0.31 | **0.19** | 0.69 | 0.54 |
| RV_EF | 0.53 | 0.56 | 0.22 | 0.64 | **0.33** |
| RV_LV_ratio_ED | 1.07 | 0.64 | 0.69 | 0.88 | **2.12** |
| Myo_LV_ratio_ED | 0.67 | 0.65 | 0.51 | **1.27** | 0.65 |
| Myo_ES_ED_ratio | 1.18 | 1.15 | 1.06 | 0.98 | 1.10 |
| LV_ED_bsa | 3019 | 4497 | **6722** | 3134 | 3198 |
| LV_ES_bsa | 1114 | 3084 | **5502** | 986 | 1448 |
| RV_ED_bsa | 3216 | 2802 | 4520 | 2710 | **5645** |
| RV_ES_bsa | 1536 | 1264 | 3559 | 1009 | **3669** |
| Myo_ED_bsa | 2015 | 2813 | 3509 | **3858** | 1901 |

**Classification:**

| Classifier | 5-fold CV (66 patients) | Same split as approach A (13 val patients) |
|---|---|---|
| Logistic regression | **0.833 ± 0.102** | 1.000 |
| Random forest | **0.834 ± 0.100** | 0.846 |

**Confusion matrices (5-fold CV, rows = true, cols = predicted, order NOR / MINF / DCM / HCM / ARV):**

Logistic regression:
```
NOR   [13  0  0  2  0]
MINF  [ 1 12  2  0  0]
DCM   [ 0  1 11  0  0]
HCM   [ 3  0  0 13  0]
ARV   [ 2  0  0  0  6]
```
Random forest:
```
NOR   [15  0  0  0  0]
MINF  [ 1 12  2  0  0]
DCM   [ 0  3  9  0  0]
HCM   [ 2  0  0 14  0]
ARV   [ 2  1  0  0  5]
```

**Feature importance (random forest):** Myo_LV_ratio_ED 0.161, LV_EF 0.158, LV_ES_bsa 0.153, RV_LV_ratio_ED 0.134, RV_ES_bsa 0.100, RV_EF 0.089, LV_ED_bsa 0.058, RV_ED_bsa 0.055, Myo_ED_bsa 0.049, Myo_ES_ED_ratio 0.042.

### Main findings (approach B)
1. **83% accuracy (5-fold CV) vs 23–46% for approach A.** Using the segmentation network to *measure* the heart works far better than asking a network to learn the diagnosis from pixels with 53 patients.
2. **The features match the clinical definitions:** lowest LV EF and largest LV for DCM, low LV EF for MINF, high Myo/LV ratio and normal EF for HCM, high RV/LV ratio and low RV EF for ARV.
3. **The most important features are the defining quantities** (Myo/LV ratio, LV EF, LV ES volume, RV/LV ratio).
4. **The 5-fold result is the reliable number.** The 1.000 on 13 patients is partly luck (1 patient = 7.7%).
5. **Remaining errors are explainable:**
   - **NOR ↔ HCM:** HCM is defined by **local** wall thickness (> 15 mm in some segments); the Myo/LV ratio is a **global** average, so mild or localized hypertrophy looks normal.
   - **ARV → NOR:** some ARV patients have an RV only moderately enlarged, close to normal ratios.
   - **MINF ↔ DCM:** both have a low EF; they are separated by dilation and by **segmental** abnormal contraction (infarct regions), which global measurements do not capture.
6. **Segmentation bias revealed by the features:** the myocardium's mass does not change during the heartbeat, so `Myo_ES_ED_ratio` should be ~1. Values of 1.06–1.18 suggest the model predicts a slightly thicker myocardium at ES, where the contracted wall is harder to delineate.

### Final pipeline: team segmentation model (approaches B, A and A + B)

All rows: same 66 patients, same 5-fold cross-validation (same folds), segmentation and encoder from the **final team model**.

| Approach | Logistic regression | Random forest |
|---|---|---|
| A, first version (fine-tuning, 13 val patients, reference model) | 0.23–0.46 | |
| A, frozen encoder, `global` pooling | 0.519 ± 0.163 | 0.504 ± 0.149 |
| A, frozen encoder, `heart` pooling | 0.727 ± 0.035 | 0.654 ± 0.103 |
| B, 10 clinical features (reference model, for comparison) | 0.833 ± 0.102 | 0.834 ± 0.100 |
| **B, 10 clinical features (team model)** | 0.820 ± 0.072 | **0.863 ± 0.059** |
| **B, 10 clinical features (team model), MLP** (mean over 5 seeds) | **0.858 ± 0.012** (seeds 0.848–0.879) | |
| A + B (10 clinical + 10 PCA components) | 0.622 ± 0.125 | 0.878 ± 0.079 |

Same split as approach A (13 val patients), approach B with the team model: LR 0.923, RF 0.769 (one patient = 7.7%).

**Mean features per group (team model):**

| Feature | NOR | MINF | DCM | HCM | ARV |
|---|---|---|---|---|---|
| LV_EF | 0.62 | 0.31 | **0.18** | 0.63 | 0.50 |
| RV_EF | 0.41 | 0.41 | 0.17 | 0.50 | **0.25** |
| RV_LV_ratio_ED | 1.10 | 0.69 | 0.70 | 0.94 | **2.51** |
| Myo_LV_ratio_ED | 0.72 | 0.68 | 0.57 | **1.35** | 0.81 |
| Myo_ES_ED_ratio | 1.19 | 1.17 | 1.08 | 1.08 | 1.11 |
| LV_ED_bsa | 3081 | 4610 | **6886** | 3220 | 3397 |
| LV_ES_bsa | 1173 | 3200 | **5646** | 1200 | 1724 |
| RV_ED_bsa | 3414 | 3095 | 4653 | 2947 | **7156** |
| RV_ES_bsa | 2040 | 1840 | 3899 | 1506 | **5117** |
| Myo_ED_bsa | 2210 | 3027 | 3911 | **4219** | 2442 |

**Confusion matrices (5-fold CV, rows = true, cols = predicted, order NOR / MINF / DCM / HCM / ARV):**

B, MLP, seed 0 (final method):
```
NOR   [13  0  0  1  1]
MINF  [ 0 12  2  1  0]
DCM   [ 0  0 12  0  0]
HCM   [ 1  1  0 14  0]
ARV   [ 1  0  0  0  7]
```
B, random forest:
```
NOR   [13  0  0  1  1]
MINF  [ 2 13  0  0  0]
DCM   [ 0  1 11  0  0]
HCM   [ 1  0  0 15  0]
ARV   [ 1  2  0  0  5]
```
A, `heart` pooling, logistic regression:
```
NOR   [11  2  0  2  0]
MINF  [ 0 11  3  0  1]
DCM   [ 0  3  9  0  0]
HCM   [ 1  0  0 14  1]
ARV   [ 3  2  0  0  3]
```
A + B, random forest:
```
NOR   [14  0  0  1  0]
MINF  [ 1 14  0  0  0]
DCM   [ 0  2 10  0  0]
HCM   [ 1  0  0 15  0]
ARV   [ 1  1  1  0  5]
```

**Feature importance (random forest, team model):** LV_ES_bsa 0.171, Myo_LV_ratio_ED 0.163, LV_EF 0.146, RV_LV_ratio_ED 0.133, RV_ES_bsa 0.118, RV_EF 0.077, RV_ED_bsa 0.065, Myo_ED_bsa 0.052, LV_ED_bsa 0.047, Myo_ES_ED_ratio 0.029.

### Myocardium thickness features (14 features)

**Mean of the new features per group (team model):**

| Feature | NOR | MINF | DCM | HCM | ARV |
|---|---|---|---|---|---|
| Myo_thick_max_ED (px) | 6.97 | 8.07 | 7.24 | **12.23** | 6.63 |
| Myo_thick_mean_ED (px) | 5.06 | 5.44 | 5.43 | **7.53** | 4.71 |
| Myo_thick_ratio_ED | 1.37 | 1.48 | 1.33 | **1.63** | 1.42 |
| Myo_thickening (ES ÷ ED) | **1.60** | 1.23 | **1.14** | 1.43 | 1.38 |

Single 5-fold split (same folds as above): LR 0.820 → 0.849, RF 0.863 → 0.895, MLP (5 seeds) 0.858 ± 0.012 → 0.835 ± 0.009. Random forest with 14 features: HCM 14/16 (2 still predicted NOR), MINF 14/15, ARV 6/8. Feature importance (RF): `Myo_thickening` 6th (0.085) and `Myo_thick_max_ED` 7th (0.071) of 14.

### Repeated cross-validation (10 × 5-fold): final numbers

| Classifier | 10 features | 14 features | Difference (14 − 10) | 14 better in |
|---|---|---|---|---|
| Logistic regression | 0.826 ± 0.029 | 0.846 ± 0.020 | +0.020 ± 0.017 | 8/10 repetitions |
| Random forest | 0.843 ± 0.027 | **0.869 ± 0.023** | +0.026 ± 0.027 | 8/10 repetitions |
| **MLP (final classifier)** | **0.844 ± 0.039** | 0.833 ± 0.032 | −0.011 ± 0.039 | 2/10 repetitions |

### Main findings (final pipeline)
1. **Approach B is unchanged with the team model** (RF 0.834 → 0.863, LR 0.833 → 0.820: ±0.03, i.e. ±2 patients, within noise). The random forest is more stable across folds than before (±0.059 vs ±0.100).
2. **The MLP matches the random forest and beats the logistic regression (single 5-fold split):** 0.858 vs 0.863 (less than half a patient) and +0.04 over the linear model, probably because the hidden layers model non-linear thresholds (e.g. "EF < 40% **and** dilated LV" for DCM). It is **stable across initializations** (±0.012 over 5 seeds), so the L2 regularization is sufficient. Its errors are distributed differently: **ARV 7/8** (vs 5/8 for the random forest) and DCM 12/12, but MINF 12/15 (vs 13/15); with only 8 ARV patients, this is encouraging but not conclusive. **Final method: B with the MLP (86%)**, a neural network consistent with the course; the three classifiers being equivalent within noise shows that **the diagnostic information is in the features extracted from the segmentation, not in the choice of classifier.**
3. **The clinical patterns are preserved:** lowest LV EF and largest LV for DCM, high Myo/LV ratio for HCM, and an even clearer RV/LV ratio for ARV (2.51 vs 2.12).
4. **Systematic difference: RV EF is lower for every group** (NOR 0.53 → 0.41), because the team model predicts a larger RV at ES (`RV_ES_bsa` NOR 1536 → 2040). A healthy RV EF is usually ~0.5–0.6, so the team model probably over-segments the RV at ES (possibly on basal slices). It does not hurt the classification (`RV_EF` importance 0.089 → 0.077).
5. **Transfer learning of the encoder works once frozen and pooled over the heart:** 0.727 (LR), vs 0.23–0.46 with fine-tuning. A frozen encoder + a simple classifier suits 66 patients much better than training a network.
6. **Pooling over the predicted heart is the key for approach A:** +0.21 over global pooling (0.519 → 0.727) and much more stable (±0.035 vs ±0.163). Over the whole image, the heart (~5% of the pixels) is drowned in the background.
7. **Approach A stays 0.10–0.14 below B.** HCM is well recognized (14/16: the thick myocardium leaves a clear trace in the features), but **ARV is poorly recognized (3/8)**: its criterion is the size of the RV relative to the LV, which averaging over the whole heart erases, while `RV_LV_ratio_ED` encodes it directly. The encoder learned to *recognize* structures, not to *measure* them.
8. **Combining A and B brings no significant gain:** RF 0.878 vs 0.863, i.e. one more patient correct (58 vs 57 of 66). The logistic regression even drops (0.820 → 0.622): it gives weight to every feature, including the 10 noisy PCA components, and overfits with 66 patients, 20 features and 5 classes; the random forest ignores the uninformative features. **The clinical features already contain the information that matters.**
9. **Remaining errors** (B, random forest): MINF ↔ DCM (both have a low LV EF), NOR ↔ HCM (local vs global wall thickness), ARV only 5/8.
10. **The thickness features are physiologically valid:** HCM has a ~75% thicker wall at its thickest point (12.2 vs ~7 px) and the most localized thickening (ratio 1.63); a healthy wall thickens by 60% during contraction (1.60) while infarcted (1.23) and dilated (1.14) walls barely thicken. The thickness computation from the predicted masks is therefore correct.
11. **But they bring no significant overall gain:** with repeated CV, they help the logistic regression (+0.020) and the random forest (+0.026), in 8/10 repetitions each, but **slightly hurt the MLP** (−0.011, 2/10): with 14 features and 66 patients, the network has more room to overfit, while the random forest selects the useful features. The decision rule fixed beforehand is not met: the 10 original features already carry most of the information. The NOR ↔ HCM confusion is not removed either (thicknesses in pixels blur the 15 mm threshold). They are reported as an extension, not adopted in the final pipeline; "random forest + 14 features" (0.869) is the best observed combination but was not chosen, since selecting it after seeing the results would be optimistic.
12. **The single 5-fold split was optimistic:** the random forest with 10 features drops from 0.863 to 0.843 with repeated CV. The repeated-CV numbers are the reliable ones. With 10 features, the three classifiers are equivalent (0.826–0.844): **the diagnostic information is in the features, not in the classifier.**
13. **Final method:** approach B, MLP on the 10 clinical features, **0.844 ± 0.039** (repeated 10 × 5-fold CV), using the final team segmentation model.
14. **Compared with the literature:** the best ACDC challenge methods reach 92–96% accuracy (Bernard et al., 2018; e.g. Isensee et al.: 94% in cross-validation on the training set, 92% on the test set), with 100 training patients, 3D volumes in mL, the whole cardiac cycle and more features (e.g. wall thickness in mm). 84% with 66 patients and 10 features computed from 2D PNG pixel counts is a reasonable result for this setup.

---

## 9. Difficulties encountered

- **Collapse to background:** with the small UNet and 50 epochs, the model predicted background everywhere (val Dice = 0) while the CCE kept decreasing. The final CCE matched the loss of a predictor that only outputs class frequencies. Only ~650 optimizer steps had been done (204 images / batch 16 = 13 steps per epoch). Fixed by training longer (300 epochs), then by a larger model.
- **Early collapse at the start of training:** UNetPaper16, UNetPaper64 and the from-scratch ResNet34-UNet predicted only background for the first epochs (val Dice ~0 for epochs 4–17, 1–13 and 1–14), then recovered. Same phenomenon as above, but transient with 300 epochs. The ImageNet-pretrained encoder avoided it.
- **Non-reproducibility on GPU:** even with a fixed seed, some CUDA operations (e.g. bilinear upsampling backward) are non-deterministic. We chose speed (`cudnn.benchmark = True`), so two runs with the same seed can differ by **~0.02–0.05 in val Dice**. Differences smaller than that are treated as noise.
- **Val loss more sensitive than train loss:** small weight differences are amplified in `eval()` mode, where BatchNorm uses its running statistics.
- **Slow training despite the GPU:** data loading took **92%** of each epoch. Mitigated with `num_workers=4`.
- **SGD with lr 1e-3 failed** (val Dice 0.07–0.18 on the small UNet, ~0.4 on UNetPaper32). Re-tested with lr 1e-2 and 1e-1: at 1e-1, SGD matches the Adam family. SGD needs a much higher learning rate than Adam.
- **Optimistic "best epoch" scores:** selecting the best of 300 noisy epochs on 74 val images inflated the scores by ~0.02–0.05. Detected when the cosine runs looked worse on the best epoch while being much more stable. Added the last-10 mean ± std as the main comparison metric.
- **Experiment tracking:** results were first only printed. Added per-run configs, checkpoints, curves and a `summary.csv` with a consistent naming convention, so runs don't overwrite each other.
- **Cluster workflow:** slow `git clone` from compute nodes (clone from a login node instead), and the VSCode notebook kernel running on the login node instead of the GPU node (fixed with a direct SSH connection to the compute node).
- **Deprecated PyTorch functions:** `nn.init.kaiming_normal` → `kaiming_normal_`, `F.upsample` → `F.interpolate` (same behavior).
- **Pseudo-label encoding:** real masks use gray levels `0, 85, 170, 255`, where 255 already means LV. Pseudo-labels needed a fifth value for "ignore", so they are stored as raw IDs `0–3` + `255` and decoded differently.
- **Missing diagnosis labels for `val/`:** the classification validation set was first empty. Solved by splitting the 66 labeled `train/` patients by patient.
- **Preprocessing for the external validation (M&Ms-2):** different label convention (LV and RV swapped), NIfTI volumes of various sizes and resolutions, and a first intensity normalization (99th percentile) that saturated the blood pool on Siemens images. Found by inspecting the worst volumes visually, not from the Dice; fixed with min-max scaling and padding to a square before resizing.
- **No GPU on Kaggle without phone verification:** the M&Ms-2 evaluation ran on CPU (inference only, ~10 minutes for 720 volumes).
- **Transfer learning of the encoder failed for diagnosis** (approach A, 5 runs near chance level): the frozen encoder underfits, the fine-tuned one memorizes the 53 training patients, and ED + ES inputs did not help. Analysed and solved with approach B.

---

## 10. Limitations

- **No independent test set:** the reported segmentation Dice is computed on the validation set that is also used to select the best epoch, so it is slightly optimistic.
- **Single seed per configuration:** given the ~0.02–0.05 run-to-run variation, rankings within that margin are not conclusive. Reporting mean ± std over several seeds would be more rigorous. The last-10 mean reduces, but does not remove, this noise.
- **Hausdorff distances in pixels:** the pixel size is not in the PNGs and varies between patients, so HD / HD95 are not in mm and not comparable with the ACDC challenge. Slices where a class is missed are excluded from the HD mean and reported separately.
- **Post-processing evaluated on the val set used for model selection:** the rules and the 20% ratio were fixed a priori to limit this bias, but the reported gains remain val gains.
- **External validation (M&Ms-2) is approximate:** the exact preprocessing of the ACDC PNGs is unknown, so it is only approximated (min-max scaling, padding, resize to 256×256). M&Ms-2 short-axis masks were re-segmented with the help of long-axis views, so part of the drop may come from different annotation protocols. Evaluated with a single model and seed, without post-processing.
- **Team model compared with a single checkpoint per model:** one training seed each, and the three ingredients of the team model (inpainting pre-training, Mean Teacher with λ = 10, Focal CE + Dice) were changed together, so the M&Ms-2 gain cannot be attributed to one of them.
- **Task 2 accuracy is probably slightly optimistic:** the segmentation model was trained on the labeled slices of the same 66 patients used for the diagnosis, so its masks (and the features) are better on them than on truly new patients. Retraining the segmentation inside each fold would fix it but is too expensive here.
- **2D pooled Dice:** Dice is computed over all 2D slices pooled together, not per 3D volume and per cardiac phase (ED / ES) as in the ACDC challenge, so the numbers are not directly comparable with the challenge leaderboard.
- **Classification validated on 13 patients only:** one patient = 7.7% accuracy, and selecting the best of 50 noisy epochs favours lucky ones. Cross-validation by patient would be more reliable.
- **Segmentation model already saw some classification patients:** it was trained on the GT of `train/Img` (12 of the 66 labeled patients). It never saw their diagnosis (no label leakage), but its masks, and therefore their features, are likely slightly better for these patients.
- **Volumes in pixels, not mL:** pixel size and slice thickness vary between ACDC patients and are not in the PNGs, so absolute volumes are approximate. Ejection fractions and ratios are scale-invariant and not affected.
- **66 patients for approach B:** the 5-fold accuracy has a ±0.10 standard deviation across folds.
- **Not directly comparable with the ACDC challenge:** different evaluation set (cross-validation on 66 training patients vs the official 50-patient test set) and volumes in pixels.

---

## 11. Next steps

- [x] Semi-supervised learning with pseudo-labeling (threshold 0.9): implemented, no gain.
- [ ] Optional pseudo-labeling variants: stricter threshold (0.99), lower weight on the pseudo-label loss, student initialized from the teacher.
- [x] Task 2, approach A: transfer learning of the segmentation encoder (single slice and ED + ES): implemented, near chance level.
- [x] Task 2, approach B: clinical features from the predicted masks + classifiers, 5-fold CV: **83%** (reference model), **86%** (team model, random forest; final method).
- [x] Task 2, approach A (second version): frozen encoder of the team model, features pooled over the predicted heart, 5-fold CV: **73%** (logistic regression).
- [x] Task 2, approach A + B (clinical + 10 PCA components of the encoder features): 88% (random forest), not significantly better than B.
- [x] Task 2, MLP classifier on the clinical features: equivalent to the random forest; kept as the final classifier.
- [x] Task 2, myocardium thickness features (4 features): physiologically valid, small gain for LR / RF but not for the MLP; not adopted.
- [x] Task 2, repeated 10 × 5-fold cross-validation: final numbers, **MLP 0.844 ± 0.039** (10 features).
- [ ] Task 2: train the final classifier on all 66 patients and predict the 4 unlabeled val patients (001, 012, 052, 061).
- [ ] Optional: segmental contraction features (for MINF vs DCM).
- [x] IoU, Hausdorff distance (HD) and HD95 as additional segmentation metrics.
- [x] Anatomical post-processing with ablation: final rule `heart_size` (HD −0.4 to −1.0 px, Dice unchanged).
- [x] External validation on M&Ms-2 (360 patients): Dice 0.712 overall, 0.79–0.84 on normal hearts.
- [ ] Optional: M&Ms-2 evaluation with `heart_size` post-processing and with HD95; segmentation of FALL patients as a known failure case.
- [x] Widths `base_channels` 16 and 64: plateau, width 32 kept.
- [ ] Optional: stronger weight decay (1e-3, 1e-2), several seeds for the final configurations.
- [x] UNet with a ResNet34 encoder, ImageNet-pretrained and from scratch: no gain over UNetPaper32; pretraining only speeds up the start of training.
- [ ] Optional: compare the pretrained and from-scratch ResNet34-UNet on M&Ms-2 (robustness to new scanners).
- [x] Fixed centre crop with zoom ×1.78 (crop chosen from the training masks): no gain (Dice 0.892 vs 0.914), full image kept.
- [ ] Optional: same crop without zoom (144×144 at native size), to separate the effect of the zoom from the effect of the crop.
- [ ] Optional: per-image intensity normalization (z-score or percentile clipping), evaluated on ACDC and M&Ms-2.
- [x] Mean Teacher (λ_max 0.1, EMA 0.99): works once the BatchNorm issue is fixed (teacher more stable than student), but no gain over the supervised model on ACDC val.
- [x] Final team model (inpainting warm start + Mean Teacher, Focal CE + Dice) evaluated with our pipeline: equivalent on ACDC val (0.902 vs 0.914), **clearly more robust on M&Ms-2 (0.788 vs 0.712)**. Kept as the final model.
- [ ] Optional: ablation on M&Ms-2 (our Mean Teacher run, pseudo-label run, inpainting-only model) to attribute the robustness gain.

---

## 12. Ideas backlog (Task 1)

Current focus: **supervised training first**, then semi-supervised.
Verdict: ✅ good idea · ➖ possible but low value or costly · ⚠️ needs a correction or clarification. Priority: 1 = do first.

### A. Supervised training: model and training choices

| Idea | Verdict | Why | Priority |
|---|---|---|---|
| Architecture variations (width 16/32/64, depth, dropout in UNetPaper) | ✅ (widths done) | Widths 16 and 64 tested: plateau, width 32 kept (see section 6). Depth and dropout not tested. | – |
| **Anatomical post-processing** (fill holes inside LV, keep the largest connected component per class, remove RV/Myo islands far from the heart) | ✅ (done) | Final rule `heart_size`: HD −0.4 to −1.0 px, Dice unchanged. Per-class largest component damages the Myo; hole filling has no effect with augmentation. See section 6. | – |
| **LR scheduler** (cosine annealing) | ✅ (done) | Much more stable end of training (std ±0.001–0.002); small gain for SGD, none for AdamW. | – |
| **Dice per class plotted per epoch** (keep the mean too) | ✅ | Trivial: already saved in the `.npz`. Shows which class is learned when (e.g. the "steps" in the Dice-loss run). | 1 |
| **Understand loss spikes** (e.g. `UNetPaper32_DiceLoss_Adam_lr0.001_ep300`) | ✅ | Likely causes: constant lr with Adam, small batches where a class is absent (unstable Dice gradient), BatchNorm statistics with batch 16. Log the gradient norm; try gradient clipping and a scheduler. | 2 |
| **ROI cropping / zoom on the heart** | ✅ (fixed crop done) | Fixed centre crop 144 px + zoom ×1.78, chosen from the training masks: Dice 0.892 vs 0.914, no gain (loss of context). Two-stage version not pursued. See section 6. | – |
| Class imbalance in the loss (class-weighted CE, focal loss) | ✅ | Background already excluded from the Dice loss and the metric. Weighting CE is a one-line change; effect likely small given current results. | 3 |
| Exclude background | ✅ (done) | Already done in `DiceLoss` and in the reported Dice. CE must keep BG (it is a real class to predict). | – |
| **Label smoothing** | ✅ | Easy regularizer (targets 0.9 / 0.033 instead of 1 / 0): better calibrated confidences, useful later for pseudo-label thresholds. Small expected gain on Dice. Needs adding to the custom CE. | 3 |
| SGD and SGD + Nesterov with lr 1e-3, 1e-2, 1e-1 | ✅ (done) | At lr 1e-1, SGD matches AdamW; Nesterov has no consistent effect. | – |
| **Last-10 mean ± std** as comparison metric | ✅ (done) | The best epoch overestimates by ~0.02–0.05. | – |
| Upsampling types (transposed conv, bilinear + conv, nearest + conv, max-unpooling "bed of nails") | ✅ | Easy to test in `_Up`. Transposed conv can create checkerboard artifacts. Moderate expected effect. | 3 |
| UNet with a ResNet encoder (pretrained) | ✅ (done) | ResNet34-UNet, ImageNet vs scratch: no Dice gain over UNetPaper32 (last-10 0.876 / 0.879 vs 0.892); pretraining avoids the early collapse and may sharpen contours (HD95 4.00 px). See section 6. | – |
| Other architectures (allowed by the teacher, if we experiment) | ✅ | Only with a clear question to answer (e.g. attention, residual blocks), not copy-paste. | 4 |
| Losses (CCE, Dice, CCE + Dice) | ✅ (done) | Effect within noise once the model is large enough. | – |
| Random search for hyperparameters | ➖ | Useful on 2–3 parameters (lr, weight decay, width) with short runs. Risk: **overfitting the val set** (only 8 scans / 4 patients). | 4 |
| Grid search | ➖ | Too expensive (each run = minutes × number of combinations) for a small gain. | 5 |
| Softmax temperature T as **post-processing** | ⚠️ | **T does not change the argmax**, so the segmentation (and the Dice) is identical for any T. T is useful elsewhere: calibration, pseudo-label confidence thresholds, sharpening targets (T < 1) in consistency training. Move to section D. | – |
| Monte Carlo dropout | ➖ | Gives an **uncertainty** estimate (several stochastic predictions), not better accuracy. Most useful in section D to choose reliable pseudo-labels. Needs dropout in UNetPaper. | 4 |
| Temporal data | ⚠️ | Each patient has **only 2 frames (ED, ES)**, not a full cine sequence: little temporal modelling possible. A related, more promising idea: **2.5D input** (neighbouring slices as extra channels). | 3 |

### B. Evaluation and analysis

| Idea | Verdict | Why | Priority |
|---|---|---|---|
| **IoU, Hausdorff (HD) and HD95** on val | ✅ (done) | HD measures far-away errors that Dice misses; HD95 (95th percentile) is robust to a single outlier pixel. IoU = Dice / (2 − Dice), same ranking. Per class, per image, in pixels. Handle empty masks. **Shared code with the team.** | 1 |
| Compute these every ~50 epochs | ✅ | HD is slower than Dice; every 50 epochs + on the final model is enough. | 2 |
| Save image / GT / prediction to compare models | ✅ (done) | `save_all_predictions()` already does it. | – |
| **Same seed for all comparisons** | ✅ | Yes: same seed, same split, same epochs, change one thing at a time. But `cudnn.benchmark=True` makes runs non-reproducible (~0.02–0.05 Dice), so for key results run **3 seeds** and report mean ± std. | 1 |
| Re-check the data analysis | ✅ | Quick and needed for the report: pixel proportion per class, slices without heart (apex / base), intensity range per patient, patients per split, ED/ES per patient. | 2 |
| State-of-the-art comparison (ACDC paper, nnU-Net) | ✅ | Needed for the report, and a source of ideas (nnU-Net: deep supervision, patch-based training, careful augmentation and post-processing). | 2 |

### C. Efficiency (speed and memory)

| Idea | Verdict | Why | Priority |
|---|---|---|---|
| **Mixed precision** (`torch.autocast`, bf16 on H100) | ✅ | ~2× less activation memory and faster, a few lines of code. Allows batch 64 on the current slice. Does not improve accuracy by itself. | 2 |
| "Divide VRAM by 2" (Henri) | ⚠️ | To clarify with Henri. If it means half precision, it is the same as mixed precision above. | – |
| Use 100% of the GPU | ⚠️ | We use a MIG slice (`1g.10gb` ≈ 1/7 of an H100). A full H100 is possible (`--gpus-per-node=h100:1`) but the queue is longer. **Data loading was 92% of the epoch**: first cache the dataset in RAM and use more CPU workers, otherwise a bigger GPU will mostly wait. | 3 |
| Bigger batch size | ⚠️ | Batch 32 is the max on the slice (64 = out of memory). A larger batch is not automatically better (fewer updates, less regularizing noise). Compare 8 / 16 / 32. | 3 |

### D. Semi-supervised (after the supervised phase)

| Idea | Verdict | Why | Priority |
|---|---|---|---|
| Pseudo-labels, method 1: **iterative self-training** (add only unlabeled images above a confidence threshold, e.g. 95%, retrain, re-predict, repeat) | ✅ | Classic curriculum approach; addresses our finding that threshold 0.9 kept 99% of the pixels. Re-predict **every few epochs**, not every batch (too costly). | 1 |
| Pseudo-labels, method 2: **online pseudo-labels with λ-weighted loss** | ✅ ⚠️ | Good (Lee, 2013). Correction: λ should weight the **pseudo-labeled** part (loss = L_labeled + λ · L_pseudo), not the labeled part. Addresses the 5:1 imbalance we observed. | 1 |
| **Ramp-up** of λ (0 at the start, increasing over epochs) | ✅ | Prevents learning wrong pseudo-labels early, when the model is still poor. Standard with methods 2 and consistency. | 1 |
| **Consistency regularization** (same prediction for two augmentations of the same unlabeled image) | ✅ (done) | Mean Teacher implemented (`mean_teacher.py`): no gain on ACDC val. The team model (inpainting + Mean Teacher, λ = 10) is clearly more robust on M&Ms-2. See section 6. | – |
| **KL divergence** between the two predictions | ✅ | It is one way to write the consistency term above (KL or MSE between softmax outputs), not a separate method. | 2 |
| Softmax temperature T | ✅ | Here it is useful: T < 1 **sharpens** the pseudo-targets, T > 1 softens them; also changes which pixels pass a confidence threshold. | 3 |
| Self-supervised pre-training: inpainting, jigsaw ("casse-tête") | ✅ (inpainting done by the team) | Inpainting pre-training is the warm start of the final team model. Jigsaw not tested. | – |
| Pre-training by colorization | ⚠️ | The images are **grayscale**: there is no color to predict. Not applicable. | – |
| Monte Carlo dropout for pseudo-label selection | ✅ | Keep only pixels where several stochastic predictions agree: more reliable than one softmax confidence. | 3 |

### Suggested order for the supervised phase
1. ~~Scheduler, SGD with proper lr~~ (done: no gain beyond noise; optimizer tuning stops here).
2. ~~Shared metrics (Dice + IoU + HD + HD95)~~ (done). Dice-per-class curves still to plot.
3. ~~Post-processing (no retraining)~~ (done: `heart_size`).
4. ~~Architecture variations (width 16 / 64) and ResNet encoder~~ (done: no gain, UNetPaper32 kept).
5. ~~ROI cropping~~ (done: fixed crop, no gain). Label smoothing, upsampling, batch size, mixed precision.
6. 3 seeds for the final configurations.

---

## 13. References

- O. Bernard et al., *Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?*, IEEE Transactions on Medical Imaging, 2018. (Official ACDC challenge paper.)
- O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- F. Isensee et al., *Automatic Cardiac Disease Assessment on cine-MRI via Time-Series Segmentation and Domain Specific Features*, STACOM 2017.
- F. Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods, 2021.
- A. Tarvainen, H. Valpola, *Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results*, NeurIPS 2017.
- X. Luo, *SSL4MIS: Semi-supervised learning for medical image segmentation*, GitHub, 2020: https://github.com/HiLab-git/SSL4MIS
- K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016. (ResNet.)
- P. Iakubovskii, *Segmentation Models Pytorch*, GitHub, 2019: https://github.com/qubvel/segmentation_models.pytorch
- M. Khened, V. A. Kollerathu, G. Krishnamurthi, *Fully Convolutional Multi-scale Residual DenseNets for Cardiac Segmentation and Automated Cardiac Diagnosis using Ensemble of Classifiers*, Medical Image Analysis, 2019.
- ACDC challenge website (dataset and group definitions): https://www.creatis.insa-lyon.fr/Challenge/acdc/
- C. Martín-Isla et al., *Deep Learning Segmentation of the Right Ventricle in Cardiac MRI: The M&Ms-2 Challenge*, IEEE Journal of Biomedical and Health Informatics, 2023. (M&Ms-2 dataset used for the external validation.)