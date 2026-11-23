# MTI865 – Cardiac MRI Segmentation and Diagnosis (ACDC)

Course project for MTI865 (Deep Learning for Computer Vision, ÉTS). Branch `adrien`.

- **Task 1:** semi-supervised segmentation of cardiac MRI slices into 4 classes: background (BG), right ventricle (RV), myocardium (Myo), left ventricle (LV).
- **Task 2:** diagnostic classification of each patient into 5 groups (NOR, MINF, DCM, HCM, ARV) by transfer learning from the segmentation network. *(in progress)*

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
pip install ipykernel torch torchvision matplotlib numpy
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

---

## 3. Project structure

```
projet_cnn_mti865/
├── data/                   # Dataset (not in git)
├── src/
│   ├── medical_datasets.py # MedicalDatasets (image + GT or pseudo-label), UnlabeledDataset (image only)
│   ├── unet.py             # UNet (small baseline) and UNetPaper (Ronneberger et al. 2015)
│   ├── losses.py           # CategoricalCrossEntropy, DiceLoss, CCEDiceLoss (written by hand, support ignore_index)
│   ├── metrics.py          # evaluate(): loss + Dice per class on a loader
│   ├── pseudo_labeling.py  # generate_pseudo_labels(): teacher predictions + confidence threshold
│   ├── classification.py   # Labels / phases loading, patient split, slice and ED+ES datasets, UNetClassifier
│   ├── plots.py            # plot_curves(), save_predictions(), save_all_predictions()
│   └── utils.py            # set_seed()
├── exploration.ipynb       # Data exploration and sanity checks
├── train.ipynb             # Segmentation: config -> (pseudo-labels) -> training -> evaluation -> predictions
├── classification.ipynb    # Diagnosis: data split, ED/ES check, config -> training -> confusion matrix
└── results/                # Outputs (not in git)
    ├── configs/            # Full config of each segmentation run (.json)
    ├── models/             # Best checkpoint of each run (.pth), segmentation and classification
    ├── curves/             # Loss and Dice per epoch (.npz)
    ├── plots/              # Training curves (.png)
    ├── predictions/        # Image / GT / prediction figures
    └── summary.csv         # One row per segmentation run: settings + Dice per class
```

---

## 4. How to run an experiment

### Segmentation (`train.ipynb`)
1. Edit **only** the configuration cell (model, base channels, loss, optimizer, lr, weight decay, epochs, augmentation, pseudo-label teacher and threshold, seed).
2. If `pseudo_teacher` is set, run the pseudo-label generation cell: the teacher is rebuilt from its saved config and labels the 1004 unlabeled images.
3. Run the training cell: the best epoch (highest mean val Dice) is saved, with the curves and the plot.
4. Run the evaluation cell: reloads the checkpoint, computes the Dice per class, writes a row in `results/summary.csv`, and saves the predictions.

Run names encode what varies, e.g. `UNetPaper32_CustomCCE_AdamW_lr0.001_ep100_wd0.0001_aug_pl0.9`.

### Classification (`classification.ipynb`)
1. Run the data cells (labels, patient split, ED/ES pairing check, paired datasets).
2. Edit the configuration cell (segmentation run to transfer from, `in_channels` 1 or 2, frozen or fine-tuned encoder, lr, epochs).
3. Run the training cell: the best epoch on **patient-level accuracy** is saved, and the confusion matrix is printed.

---

## 5. Methodology and choices — Task 1 (segmentation)

### Evaluation
- **Metric:** Dice per class (RV, Myo, LV) on **hard predictions** (`argmax`), intersections and totals accumulated over the whole validation set, then mean of the 3 foreground classes.
- **Background is excluded** from the reported Dice: it covers ~95% of the pixels and its Dice is always close to 1. Background errors are already reflected in the foreground Dice (false positives / false negatives).
- **Model selection on val Dice, not val loss:** each loss has its own scale, so val losses cannot be compared across runs. Val Dice is the same criterion for every model. The loss is only used for training (gradients); the Dice is used to select and compare.

### Losses (written by hand in `losses.py`)
- **CategoricalCrossEntropy:** log-softmax with the max trick for numerical stability. Checked against `torch.nn.CrossEntropyLoss` (identical values up to ~1e-7).
- **DiceLoss:** soft Dice on softmax probabilities, computed per class over the whole batch, background excluded by default, `loss = 1 - mean Dice`.
- **CCEDiceLoss:** weighted sum of both (1.0 / 1.0).
- All three support `ignore_index = -100` (used for low-confidence pseudo-label pixels).

### Models
- **UNet (baseline):** small UNet derived from the course template, 4 → 64 channels, one convolution per block, unpadded convolutions with bilinear resizing on the skips, dropout in the last encoder block. **60,604 parameters.** Input changed from RGB to grayscale (1 channel): the 3 RGB channels were identical copies.
- **UNetPaper:** UNet from Ronneberger et al. (2015), adapted: `padding=1` (output size = input size, no resizing needed), BatchNorm after each convolution, width controlled by `base_channels` (`c → 16c`). With `base_channels=32`: **7,762,564 parameters**.

### Augmentation (training set only)
Random vertical / horizontal flips, brightness and contrast (image only), and affine transform (rotation ±20°, translation ±25 px, scale 0.8–1.2, shear ±10°), each with probability 0.5. Same geometric transform on image and mask: bilinear interpolation for the image, **nearest** for the mask (to keep discrete class IDs). Pixels coming from outside the image are filled with 0 (background), consistent with the black borders already present in ACDC slices.

### Regularization
Data augmentation, BatchNorm, dropout (baseline UNet), weight decay (AdamW), and early stopping (best epoch on val Dice).

### Semi-supervised learning: pseudo-labeling
1. **Teacher:** best supervised model (`UNetPaper32`, CCE, AdamW, wd 1e-4, augmentation, val Dice 0.914).
2. **Generation:** the teacher predicts the 1004 unlabeled images. For each pixel, the max softmax probability is the confidence; pixels below the threshold (0.9) are marked **ignore**. Pseudo-labels are saved as PNGs with raw class IDs `0–3` and `255` for ignored pixels (decoded with `round(x * 255)`, then `255 → ignore_index`).
3. **Student:** same settings as the teacher, trained from scratch on 204 labeled + 1004 pseudo-labeled images (100 epochs, i.e. more optimizer steps than the 300-epoch supervised runs). Ignored pixels do not contribute to the loss.

---

## 6. Results — Task 1 (validation set, Dice)

| Model | Loss | Optimizer | Aug. | Semi-sup. | RV | Myo | LV | **Mean** |
|---|---|---|---|---|---|---|---|---|
| UNet (60k) | CCE | Adam | – | – | 0.556 | 0.508 | 0.752 | 0.605 |
| UNet (60k) | Dice | Adam | – | – | 0.660 | 0.611 | 0.808 | 0.693 |
| UNet (60k) | CCE + Dice | Adam | – | – | 0.555 | 0.629 | 0.810 | 0.665 |
| UNetPaper32 | CCE | Adam | – | – | 0.820 | 0.802 | 0.931 | 0.851 |
| UNetPaper32 | Dice | Adam | – | – | 0.805 | 0.824 | 0.928 | 0.852 |
| UNetPaper32 | CCE + Dice | Adam | – | – | 0.807 | 0.830 | 0.942 | 0.860 |
| UNetPaper32 | CCE | Adam | ✔ | – | 0.880 | 0.872 | 0.959 | 0.903 |
| UNetPaper32 | Dice | Adam | ✔ | – | 0.883 | 0.877 | 0.963 | 0.908 |
| UNetPaper32 | CCE + Dice | Adam | ✔ | – | 0.872 | 0.872 | 0.956 | 0.900 |
| UNetPaper32 | CCE | AdamW, wd 1e-4 | ✔ | – | 0.900 | 0.876 | 0.967 | **0.914** |
| UNetPaper32 | Dice | AdamW, wd 1e-4 | ✔ | – | 0.882 | 0.878 | 0.957 | 0.906 |
| UNetPaper32 | CCE + Dice | AdamW, wd 1e-4 | ✔ | – | 0.857 | 0.883 | 0.964 | 0.901 |
| UNetPaper32 | CCE | AdamW, wd 1e-4 | ✔ | Pseudo-labels (t = 0.9) | 0.895 | 0.875 | 0.969 | 0.913 |

Supervised runs: lr 1e-3, 300 epochs, batch size 16, seed 42. Semi-supervised run: 100 epochs. Full table in `results/summary.csv`.

### Main findings
1. **Model capacity was the main bottleneck:** 0.66–0.69 (UNet, 60k) → 0.85–0.86 (UNetPaper32, 7.8M). Slices that the small model missed almost entirely are now correctly segmented.
2. **Augmentation gives about +0.05** for every loss (0.85–0.86 → 0.90–0.91), well above run-to-run noise.
3. **Loss choice matters little once the model is large enough:** the 3 losses are within ~0.01 of each other with UNetPaper32, while they differed with the small UNet.
4. **Weight decay 1e-4 (AdamW) has no significant effect** on top of augmentation (differences within noise).
5. **Pseudo-labeling (threshold 0.9) gives no gain** (0.913 vs 0.914, within noise). Analysis:
   - **The threshold filters almost nothing:** 99.0% of the pixels are kept. Networks are often overconfident, so the teacher's errors are learned as if they were true (*confirmation bias*).
   - **Pseudo-labels dominate** the training set (1004 vs 204 images, 5:1).
   - **The student overfits after ~60 epochs:** train loss ~0.003 while val loss rises (0.013 → 0.020).
   - **Pseudo-labels contain less heart than real masks** (97.9% BG vs ~95%), suggesting more slices with little heart in the unlabeled set, or under-segmentation by the teacher.
6. **LV is the easiest class** (large, round, well contrasted); **RV and Myo** remain the hardest.

---

## 7. Methodology — Task 2 (classification)

### Data split
Only the 66 `train/` patients have a diagnosis. They are split **by patient** (all slices of a patient on the same side, no leakage) and **stratified by class**: **53 train / 13 val patients**.

| Split | NOR | MINF | DCM | HCM | ARV | Total |
|---|---|---|---|---|---|---|
| Train | 12 | 12 | 10 | 13 | 6 | 53 |
| Val | 3 | 3 | 2 | 3 | 2 | 13 |

### Model: `UNetClassifier` (transfer learning)
- **Encoder** of the trained `UNetPaper32` (CCE, AdamW, wd 1e-4, aug., Dice 0.914), with its weights.
- **Head:** global average pooling → dropout 0.5 → linear layer (512 → 5).
- **Frozen encoder:** only the head learns (tests whether the segmentation features already contain diagnostic information). **Fine-tuned:** all weights learn.
- **Patient-level prediction:** average of the slice probabilities of a patient, then argmax. Best epoch selected on **patient-level accuracy**.

### Inputs
- **Single slice:** one 2D image (1 channel).
- **ED + ES pair:** the ED and ES slices at the **same position** stacked as 2 channels, so the network can see the contraction. The first convolution is adapted from 1 to 2 input channels (pretrained weights copied to both channels and divided by 2) and stays trainable even when the encoder is frozen.

---

## 8. Results — Task 2 (13 val patients, chance level = 20%)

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

---

## 9. Difficulties encountered

- **Collapse to background:** with the small UNet and 50 epochs, the model predicted background everywhere (val Dice = 0) while the CCE kept decreasing. The final CCE matched the loss of a predictor that only outputs class frequencies. Only ~650 optimizer steps had been done (204 images / batch 16 = 13 steps per epoch). Fixed by training longer (300 epochs), then by a larger model.
- **Non-reproducibility on GPU:** even with a fixed seed, some CUDA operations (e.g. bilinear upsampling backward) are non-deterministic. We chose speed (`cudnn.benchmark = True`), so two runs with the same seed can differ by **~0.02–0.05 in val Dice**. Differences smaller than that are treated as noise.
- **Val loss more sensitive than train loss:** small weight differences are amplified in `eval()` mode, where BatchNorm uses its running statistics.
- **Slow training despite the GPU:** data loading took **92%** of each epoch. Mitigated with `num_workers=4`.
- **SGD with lr 1e-3 failed** (val Dice 0.07–0.18). SGD typically needs a much higher learning rate than Adam; the learning rate was not tuned, so no conclusion is drawn on SGD.
- **Experiment tracking:** results were first only printed. Added per-run configs, checkpoints, curves and a `summary.csv` with a consistent naming convention, so runs don't overwrite each other.
- **Cluster workflow:** slow `git clone` from compute nodes (clone from a login node instead), and the VSCode notebook kernel running on the login node instead of the GPU node (fixed with a direct SSH connection to the compute node).
- **Deprecated PyTorch functions:** `nn.init.kaiming_normal` → `kaiming_normal_`, `F.upsample` → `F.interpolate` (same behavior).
- **Pseudo-label encoding:** real masks use gray levels `0, 85, 170, 255`, where 255 already means LV. Pseudo-labels needed a fifth value for "ignore", so they are stored as raw IDs `0–3` + `255` and decoded differently.
- **Missing diagnosis labels for `val/`:** the classification validation set was first empty. Solved by splitting the 66 labeled `train/` patients by patient.

---

## 10. Limitations

- **No independent test set:** the reported segmentation Dice is computed on the validation set that is also used to select the best epoch, so it is slightly optimistic.
- **Single seed per configuration:** given the ~0.02–0.05 run-to-run variation, rankings within that margin are not conclusive. Reporting mean ± std over several seeds would be more rigorous.
- **2D pooled Dice:** Dice is computed over all 2D slices pooled together, not per 3D volume and per cardiac phase (ED / ES) as in the ACDC challenge, so the numbers are not directly comparable with the challenge leaderboard.
- **Classification validated on 13 patients only:** one patient = 7.7% accuracy, and selecting the best of 50 noisy epochs favours lucky ones. Cross-validation by patient would be more reliable.
- **Encoder already saw some classification-val images:** the segmentation encoder was trained on `train/Img`, which includes some of the 13 classification-val patients. It never saw their diagnosis (no label leakage), but it saw their images.

---

## 11. Next steps

- [x] Semi-supervised learning with pseudo-labeling (threshold 0.9): implemented, no gain.
- [ ] Optional pseudo-labeling variants: stricter threshold (0.99), lower weight on the pseudo-label loss, student initialized from the teacher.
- [ ] **Task 2 — classification from segmentation outputs:** segment all ED and ES slices with the best UNetPaper32, compute per-patient features (LV and RV ejection fractions, RV/LV and Myo/LV volume ratios, ED volumes normalized by body surface area from height and weight), then a simple classifier (logistic regression / random forest) with 5-fold cross-validation by patient.
- [ ] Hausdorff distance as a second segmentation metric.
- [ ] Optional: stronger weight decay (1e-3, 1e-2), widths `base_channels` 16 and 64, several seeds for the final configurations.
- [ ] Optional: UNet with a pretrained ResNet encoder.