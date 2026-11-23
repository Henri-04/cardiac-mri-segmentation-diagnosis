# MTI865 – Cardiac MRI Segmentation (ACDC)

Course project for MTI865 (Deep Learning for Computer Vision, ÉTS). Branch `adrien`.

- **Task 1:** semi-supervised segmentation of cardiac MRI slices into 4 classes: background (BG), right ventricle (RV), myocardium (Myo), left ventricle (LV).
- **Task 2:** diagnostic classification (NOR, MINF, DCM, HCM, ARV) by transfer learning from the segmentation network. *(not started yet)*

---

## 1. Data

```
data/
├── train/
│   ├── GT/              # 204 annotated masks (24 scans)
│   ├── Img/             # 204 images
│   └── Img-Unlabeled/   # 1004 images without annotation (108 scans)
└── val/
    ├── GT/              # 74 annotated masks (8 scans)
    └── Img/             # 74 images
```

- File names: `patientXXX_YY_ZZ.png` → `XXX` subject, `YY` cardiac phase, `ZZ` slice position.
- Images and masks are 256×256 grayscale PNGs (mode `L`).
- Mask gray levels `0, 85, 170, 255` are converted to class IDs `0, 1, 2, 3` with `round(mask * 3)` after `ToTensor()`.
- Class mapping (standard ACDC): `0 = BG`, `1 = RV`, `2 = Myo`, `3 = LV`.
- **No test set is provided**: the validation set is used both for model selection and for reporting (see Limitations).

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
│   ├── medical_datasets.py # Dataset class (loading, augmentation, mask -> class IDs)
│   ├── unet.py             # UNet (small baseline) and UNetPaper (Ronneberger et al. 2015)
│   ├── losses.py           # CategoricalCrossEntropy, DiceLoss, CCEDiceLoss (written by hand)
│   ├── metrics.py          # evaluate(): loss + Dice per class on a loader
│   ├── plots.py            # plot_curves(), save_predictions(), save_all_predictions()
│   └── utils.py            # set_seed()
├── exploration.ipynb       # Data exploration and sanity checks
├── train.ipynb             # Experiments: config -> training -> evaluation -> predictions
└── results/                # Outputs (not in git)
    ├── configs/            # Full config of each run (.json)
    ├── models/             # Best checkpoint of each run (.pth)
    ├── curves/             # Loss and Dice per epoch (.npz)
    ├── plots/              # Training curves (.png)
    ├── predictions/        # Image / GT / prediction figures
    └── summary.csv         # One row per run: settings + Dice per class
```

---

## 4. How to run an experiment

In `train.ipynb`:
1. Edit **only** the configuration cell (model, base channels, loss, optimizer, lr, weight decay, epochs, augmentation, seed).
2. Run the training cell: the best epoch (highest mean val Dice) is saved, with the curves and the plot.
3. Run the evaluation cell: reloads the checkpoint, computes the Dice per class, writes a row in `results/summary.csv`, and saves the predictions.

Run names encode what varies, e.g. `UNetPaper32_CCEDiceLoss_AdamW_lr0.001_ep300_wd0.0001_aug`.

---

## 5. Methodology and choices

### Evaluation
- **Metric:** Dice per class (RV, Myo, LV) on **hard predictions** (`argmax`), intersections and totals accumulated over the whole validation set, then mean of the 3 foreground classes.
- **Background is excluded** from the reported Dice: it covers ~95% of the pixels and its Dice is always close to 1. Background errors are already reflected in the foreground Dice (false positives / false negatives).
- **Model selection on val Dice, not val loss:** each loss has its own scale, so val losses cannot be compared across runs. Val Dice is the same criterion for every model. The loss is only used for training (gradients); the Dice is used to select and compare.

### Losses (written by hand in `losses.py`)
- **CategoricalCrossEntropy:** log-softmax with the max trick for numerical stability. Checked against `torch.nn.CrossEntropyLoss` (identical values up to ~1e-7).
- **DiceLoss:** soft Dice on softmax probabilities, computed per class over the whole batch, background excluded by default, `loss = 1 - mean Dice`.
- **CCEDiceLoss:** weighted sum of both (1.0 / 1.0).

### Models
- **UNet (baseline):** small UNet derived from the course template, 4 → 64 channels, one convolution per block, unpadded convolutions with bilinear resizing on the skips, dropout in the last encoder block. **60,604 parameters.** Input changed from RGB to grayscale (1 channel): the 3 RGB channels were identical copies.
- **UNetPaper:** UNet from Ronneberger et al. (2015), adapted: `padding=1` (output size = input size, no resizing needed), BatchNorm after each convolution, width controlled by `base_channels` (`c → 16c`). With `base_channels=32`: **7,762,564 parameters**.

### Augmentation (training set only)
Random vertical / horizontal flips, brightness and contrast (image only), and affine transform (rotation ±20°, translation ±25 px, scale 0.8–1.2, shear ±10°), each with probability 0.5. Same geometric transform on image and mask: bilinear interpolation for the image, **nearest** for the mask (to keep discrete class IDs). Pixels coming from outside the image are filled with 0 (background), consistent with the black borders already present in ACDC slices.

### Regularization
Data augmentation, BatchNorm, dropout (baseline UNet), weight decay (AdamW), and early stopping (best epoch on val Dice).

---

## 6. Results (validation set, Dice)

| Model | Loss | Optimizer | Aug. | RV | Myo | LV | **Mean** |
|---|---|---|---|---|---|---|---|
| UNet (60k) | CCE | Adam | – | 0.556 | 0.508 | 0.752 | 0.605 |
| UNet (60k) | Dice | Adam | – | 0.660 | 0.611 | 0.808 | 0.693 |
| UNet (60k) | CCE + Dice | Adam | – | 0.555 | 0.629 | 0.810 | 0.665 |
| UNetPaper32 | CCE | Adam | – | 0.820 | 0.802 | 0.931 | 0.851 |
| UNetPaper32 | Dice | Adam | – | 0.805 | 0.824 | 0.928 | 0.852 |
| UNetPaper32 | CCE + Dice | Adam | – | 0.807 | 0.830 | 0.942 | 0.860 |
| UNetPaper32 | CCE | Adam | ✔ | 0.880 | 0.872 | 0.959 | 0.903 |
| UNetPaper32 | Dice | Adam | ✔ | 0.883 | 0.877 | 0.963 | 0.908 |
| UNetPaper32 | CCE + Dice | Adam | ✔ | 0.872 | 0.872 | 0.956 | 0.900 |
| UNetPaper32 | CCE | AdamW, wd 1e-4 | ✔ | 0.900 | 0.876 | 0.967 | **0.914** |
| UNetPaper32 | Dice | AdamW, wd 1e-4 | ✔ | 0.882 | 0.878 | 0.957 | 0.906 |
| UNetPaper32 | CCE + Dice | AdamW, wd 1e-4 | ✔ | 0.857 | 0.883 | 0.964 | 0.901 |

All runs: lr 1e-3, 300 epochs, batch size 16, seed 42. Full table in `results/summary.csv`.

### Main findings
1. **Model capacity was the main bottleneck:** 0.66–0.69 (UNet, 60k) → 0.85–0.86 (UNetPaper32, 7.8M). Slices that the small model missed almost entirely are now correctly segmented.
2. **Augmentation gives about +0.05** for every loss (0.85–0.86 → 0.90–0.91), well above run-to-run noise.
3. **Loss choice matters little once the model is large enough:** the 3 losses are within ~0.01 of each other with UNetPaper32, while they differed with the small UNet.
4. **Weight decay 1e-4 (AdamW) has no significant effect** on top of augmentation (differences within noise).
5. **LV is the easiest class** (large, round, well contrasted); **RV and Myo** remain the hardest.

---

## 7. Difficulties encountered

- **Collapse to background:** with the small UNet and 50 epochs, the model predicted background everywhere (val Dice = 0) while the CCE kept decreasing. The final CCE matched the loss of a predictor that only outputs class frequencies. Only ~650 optimizer steps had been done (204 images / batch 16 = 13 steps per epoch). Fixed by training longer (300 epochs), then by a larger model.
- **Non-reproducibility on GPU:** even with a fixed seed, some CUDA operations (e.g. bilinear upsampling backward) are non-deterministic. We chose speed (`cudnn.benchmark = True`), so two runs with the same seed can differ by **~0.02–0.05 in val Dice**. Differences smaller than that are treated as noise.
- **Val loss more sensitive than train loss:** small weight differences are amplified in `eval()` mode, where BatchNorm uses its running statistics.
- **Slow training despite the GPU:** data loading took **92%** of each epoch. Mitigated with `num_workers=4`.
- **SGD with lr 1e-3 failed** (val Dice 0.07–0.18). SGD typically needs a much higher learning rate than Adam; the learning rate was not tuned, so no conclusion is drawn on SGD.
- **Experiment tracking:** results were first only printed. Added per-run configs, checkpoints, curves and a `summary.csv` with a consistent naming convention, so runs don't overwrite each other.
- **Cluster workflow:** slow `git clone` from compute nodes (clone from a login node instead), and the VSCode notebook kernel running on the login node instead of the GPU node (fixed with a direct SSH connection to the compute node).
- **Deprecated PyTorch functions:** `nn.init.kaiming_normal` → `kaiming_normal_`, `F.upsample` → `F.interpolate` (same behavior).

---

## 8. Limitations

- **No independent test set:** the reported Dice is computed on the validation set that is also used to select the best epoch, so it is slightly optimistic.
- **Single seed per configuration:** given the ~0.02–0.05 run-to-run variation, rankings within that margin are not conclusive. Reporting mean ± std over several seeds would be more rigorous.
- **2D pooled Dice:** Dice is computed over all 2D slices pooled together, not per 3D volume and per cardiac phase (ED / ES) as in the ACDC challenge, so the numbers are not directly comparable with the challenge leaderboard.

---

## 9. Next steps

- [ ] **Semi-supervised learning** with the 1004 unlabeled images (planned: pseudo-labeling with a confidence threshold, retraining on labeled + pseudo-labeled data).
- [ ] Optional: stronger weight decay (1e-3, 1e-2), widths `base_channels` 16 and 64, several seeds for the final configurations.
- [ ] **Task 2:** diagnostic classification by transfer learning from the segmentation encoder.
- [ ] Optional: UNet with a pretrained ResNet encoder.