"""
Analyse complète du modèle final de classification (rendu_final/checkpoints/cls_final_model.pth) :
1. Validation croisée 5 plis (seed=42) + 10x validation croisée stratifiée répétée (seeds 42..51).
2. Projection t-SNE 2D & PCA 2D des 9 mesures cliniques (66 patients + 4 patients Data/val).
3. Heatmap des poids / contributions cliniques de la tête linéaire Linear(9, 5).
4. HiResCAM sur le modèle final exact (relaxation différentiable soft-volumes -> 9 mesures -> Linear(9, 5))
   pour un patient représentatif de chaque pathologie (NOR, MINF, DCM, HCM, ARV).
"""
import os
import sys
import json
import random
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from rendu_final.src.models import CardiacDiagnosisModel, DIAG_CLASSES, MEASURE_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = os.path.join(ROOT, "results/interpretability")
os.makedirs(OUT_DIR, exist_ok=True)

UNET_CKPT = os.path.join(ROOT, "rendu_final/checkpoints/seg_unet.pth")
CLS_CKPT = os.path.join(ROOT, "rendu_final/checkpoints/cls_final_model.pth")
META_DIR = os.path.join(ROOT, "Data/MetaData")
IMG_DIRS = [
    os.path.join(ROOT, "Data/train/Img"),
    os.path.join(ROOT, "Data/train/Img-Unlabeled"),
]
VAL_IMG_DIR = os.path.join(ROOT, "Data/val/Img")

CLASS_COLORS = {
    "NOR": "#2ca02c",
    "MINF": "#ff7f0e",
    "DCM": "#1f77b4",
    "HCM": "#d62728",
    "ARV": "#9467bd",
}

to_tensor = transforms.ToTensor()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_labeled_patients():
    patients = []
    for fname in sorted(os.listdir(META_DIR)):
        if not fname.endswith(".cfg"):
            continue
        info = {}
        with open(os.path.join(META_DIR, fname)) as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    info[k.strip()] = v.strip()
        group = "ARV" if info["Group"] == "RV" else info["Group"]
        patients.append({
            "name": "patient" + fname[8:11],
            "label": DIAG_CLASSES.index(group),
            "group": group,
            "ED": int(info["ED"]),
            "ES": int(info["ES"]),
        })
    return patients


def load_patient_stack(patient_name, frame, dirs):
    files = []
    prefix = f"{patient_name}_{frame:02d}_"
    for d in dirs:
        for fn in os.listdir(d):
            if fn.startswith(prefix) and fn.lower().endswith(".png"):
                z = int(os.path.splitext(fn)[0].rsplit("_", 1)[1])
                files.append((z, os.path.join(d, fn)))
    files.sort(key=lambda x: x[0])
    imgs = [to_tensor(Image.open(p).convert("L")) for _, p in files]
    return torch.stack(imgs)  # (Z, 1, 256, 256)


def load_val_patients():
    by_pat = defaultdict(set)
    for fn in sorted(os.listdir(VAL_IMG_DIR)):
        if not fn.lower().endswith(".png"):
            continue
        parts = os.path.splitext(fn)[0].rsplit("_", 2)
        if len(parts) == 3:
            by_pat[parts[0]].add(int(parts[1]))
    val_pats = []
    for pat in sorted(by_pat):
        frames = sorted(by_pat[pat])
        # En ACDC, le premier instant (01) est toujours ED et le second ES
        val_pats.append({"name": pat, "ED": frames[0], "ES": frames[1]})
    return val_pats


def macro_f1_score(y_true, y_pred, num_classes=5):
    f1s = []
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)), f1s


def run_stratified_kfold(X_np, y_np, k=5, seed=42, lr=1e-2, wd=1e-2, epochs=300):
    set_seed(seed)
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for c in range(len(DIAG_CLASSES)):
        ids = [i for i, yc in enumerate(y_np) if yc == c]
        rng.shuffle(ids)
        for j, idx in enumerate(ids):
            folds[j % k].append(idx)

    X_t = torch.tensor(X_np, dtype=torch.float32)
    y_t = torch.tensor(y_np, dtype=torch.long)
    oof_preds = np.zeros(len(y_np), dtype=int)
    oof_probs = np.zeros((len(y_np), len(DIAG_CLASSES)), dtype=float)
    fold_accs = []
    fold_weights = []

    for f in range(k):
        val_ids = sorted(folds[f])
        train_ids = sorted([i for i in range(len(y_np)) if i not in val_ids])

        mu = X_t[train_ids].mean(dim=0)
        sd = X_t[train_ids].std(dim=0)
        X_tr = ((X_t[train_ids] - mu) / sd).to(DEVICE)
        y_tr = y_t[train_ids].to(DEVICE)
        X_va = ((X_t[val_ids] - mu) / sd).to(DEVICE)

        set_seed(seed + f + 1)
        head = nn.Linear(X_np.shape[1], len(DIAG_CLASSES)).to(DEVICE)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
        crit = nn.CrossEntropyLoss()

        head.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = crit(head(X_tr), y_tr)
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            logits = head(X_va)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            preds = probs.argmax(axis=1)
        oof_preds[val_ids] = preds
        oof_probs[val_ids] = probs
        fold_accs.append(float((preds == y_np[val_ids]).mean()))
        fold_weights.append(head.weight.detach().cpu().numpy())

    acc = float((oof_preds == y_np).mean())
    mf1, per_cls_f1 = macro_f1_score(y_np, oof_preds, len(DIAG_CLASSES))
    return {
        "acc": acc,
        "macro_f1": mf1,
        "per_class_f1": per_cls_f1,
        "fold_acc_std": float(np.std(fold_accs)),
        "oof_preds": oof_preds,
        "oof_probs": oof_probs,
    }


def pca_2d(Z_lab, Z_val):
    mu = Z_lab.mean(axis=0, keepdims=True)
    sd = Z_lab.std(axis=0, keepdims=True) + 1e-6
    X_lab = (Z_lab - mu) / sd
    X_val = (Z_val - mu) / sd
    _, S, Vt = np.linalg.svd(X_lab, full_matrices=False)
    var_ratio = (S ** 2) / (S ** 2).sum()
    return X_lab @ Vt[:2].T, X_val @ Vt[:2].T, var_ratio[:2]


def tsne_2d(Z_all, perplexity=12.0, n_iter=1200, lr=120.0, seed=42):
    X = (Z_all - Z_all.mean(0, keepdims=True)) / (Z_all.std(0, keepdims=True) + 1e-6)
    n = X.shape[0]
    sq_dists = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)

    P = np.zeros((n, n), dtype=np.float64)
    target_H = np.log(perplexity)
    for i in range(n):
        d_i = np.delete(sq_dists[i], i)
        lo, hi, beta = 1e-5, 1e4, 1.0
        for _ in range(50):
            p = np.exp(-d_i * beta)
            p /= (p.sum() + 1e-12)
            H = -np.sum(p * np.log(p + 1e-12))
            if abs(H - target_H) < 1e-5:
                break
            if H > target_H:
                lo = beta
                beta = 2 * beta if hi == 1e4 else 0.5 * (beta + hi)
            else:
                hi = beta
                beta = 0.5 * (beta + lo)
        P[i, np.arange(n) != i] = p

    P = np.maximum((P + P.T) / (2.0 * n), 1e-12)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Y = (X @ Vt[:2].T).astype(np.float64)
    Y = Y / (Y.std() + 1e-6) * 0.1
    vel = np.zeros_like(Y)

    for it in range(n_iter):
        P_eff = P * 4.0 if it < 150 else P
        dist_y = np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
        inv = 1.0 / (1.0 + dist_y)
        np.fill_diagonal(inv, 0.0)
        Q = np.maximum(inv / (inv.sum() + 1e-12), 1e-12)
        pq_diff = (P_eff - Q) * inv
        grad = 4.0 * np.sum(pq_diff[:, :, None] * (Y[:, None, :] - Y[None, :, :]), axis=1)
        momentum = 0.5 if it < 250 else 0.8
        vel = momentum * vel - lr * grad
        Y = Y + vel
        Y -= Y.mean(axis=0, keepdims=True)
    return Y


def soft_forward_measures(model, ed_imgs, es_imgs):
    """Relaxation différentiable exacte : softmax -> volumes souples -> 9 mesures -> Linear(9,5)."""
    logits_ed = model.seg_model(ed_imgs)
    logits_es = model.seg_model(es_imgs)
    probs_ed = F.softmax(logits_ed, dim=1)
    probs_es = F.softmax(logits_es, dim=1)

    rv_ed = probs_ed[:, 1].sum()
    myo_ed = probs_ed[:, 2].sum()
    lv_ed = probs_ed[:, 3].sum()
    rv_es = probs_es[:, 1].sum()
    lv_es = probs_es[:, 3].sum()

    eps = 1e-6
    measures = torch.stack([
        (lv_ed - lv_es) / (lv_ed + eps),
        (rv_ed - rv_es) / (rv_ed + eps),
        rv_ed / (lv_ed + eps),
        myo_ed / (lv_ed + eps),
        rv_ed, myo_ed, lv_ed,
        rv_es, lv_es,
    ])
    cls_logits = model.forward(measures)
    return cls_logits, measures, logits_ed.detach(), logits_es.detach()


def compute_hirescam_patient(model, ed_imgs, es_imgs, target_class, layer_name="up4"):
    """Calcule HiResCAM sur la couche cible de UNetPaper32 pour le modèle final 9 mesures."""
    model.eval()
    target_layer = getattr(model.seg_model, layer_name)
    acts, grads = [], []

    def fwd_hook(mod, inp, out):
        acts.append(out)
        out.register_hook(lambda g: grads.append(g))

    h = target_layer.register_forward_hook(fwd_hook)
    model.zero_grad(set_to_none=True)

    with torch.enable_grad():
        cls_logits, measures, logits_ed, logits_es = soft_forward_measures(model, ed_imgs, es_imgs)
        probs = F.softmax(cls_logits, dim=-1).detach().cpu().numpy()
        score = cls_logits[target_class]
        score.backward()

    h.remove()

    # acts = [act_ed, act_es], grads = [grad_es, grad_ed] (ordre inverse en backprop)
    act_ed, act_es = acts[0].detach(), acts[1].detach()
    grad_es, grad_ed = grads[0].detach(), grads[1].detach()

    # HiResCAM : ReLU(sum_k grad_k * act_k)
    cam_ed = F.relu((grad_ed * act_ed).sum(dim=1)).cpu().numpy()  # (Z_ed, H, W)
    cam_es = F.relu((grad_es * act_es).sum(dim=1)).cpu().numpy()  # (Z_es, H, W)

    # Redimensionner à 256x256 si couche intermédiaire, puis lissage léger pour lisibilité
    if cam_ed.shape[-1] != 256:
        cam_ed = F.interpolate(torch.tensor(cam_ed)[:, None], size=(256, 256), mode="bilinear", align_corners=False)[:, 0].numpy()
        cam_es = F.interpolate(torch.tensor(cam_es)[:, None], size=(256, 256), mode="bilinear", align_corners=False)[:, 0].numpy()

    cam_ed = np.stack([ndimage.gaussian_filter(c, sigma=2.5) for c in cam_ed])
    cam_es = np.stack([ndimage.gaussian_filter(c, sigma=2.5) for c in cam_es])

    # Normalisation commune sur ED et ES (99.5e percentile pour éviter écrasement par 1 pixel)
    vmax = float(np.percentile(np.concatenate([cam_ed.ravel(), cam_es.ravel()]), 99.5)) + 1e-8
    cam_ed = np.clip(cam_ed / vmax, 0.0, 1.0)
    cam_es = np.clip(cam_es / vmax, 0.0, 1.0)

    mask_ed = logits_ed.argmax(dim=1).cpu().numpy()
    mask_es = logits_es.argmax(dim=1).cpu().numpy()
    return cam_ed, cam_es, mask_ed, mask_es, probs, measures.detach().cpu().numpy()


def crop_heart_roi(img, mask, cam, size=136):
    ys, xs = np.where(mask > 0)
    if len(ys) > 0:
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
    else:
        cy, cx = 128, 128
    half = size // 2
    y0 = max(0, min(256 - size, cy - half))
    x0 = max(0, min(256 - size, cx - half))
    return img[y0:y0+size, x0:x0+size], mask[y0:y0+size, x0:x0+size], cam[y0:y0+size, x0:x0+size]


def main():
    print(f"Device: {DEVICE}")
    model = CardiacDiagnosisModel.load(UNET_CKPT, CLS_CKPT, device=DEVICE)
    patients = load_labeled_patients()
    val_pats = load_val_patients()
    print(f"Loaded {len(patients)} labeled patients, {len(val_pats)} unlabeled Data/val patients")

    # 1. Extraction des 9 mesures (hard + vérification soft) pour tous les patients
    X_hard, X_soft = [], []
    hard_preds, soft_preds = [], []
    ed_stacks, es_stacks = {}, {}

    for p in patients:
        ed = load_patient_stack(p["name"], p["ED"], IMG_DIRS)
        es = load_patient_stack(p["name"], p["ES"], IMG_DIRS)
        ed_stacks[p["name"]] = ed
        es_stacks[p["name"]] = es

        with torch.no_grad():
            m_hard = model.extract_measures(ed.to(DEVICE), es.to(DEVICE))
            l_hard = model.forward(m_hard)
            l_soft, m_soft, _, _ = soft_forward_measures(model, ed.to(DEVICE), es.to(DEVICE))

        X_hard.append(m_hard.cpu().numpy())
        X_soft.append(m_soft.cpu().numpy())
        hard_preds.append(int(l_hard.argmax().item()))
        soft_preds.append(int(l_soft.argmax().item()))

    X_hard = np.stack(X_hard)
    X_soft = np.stack(X_soft)
    y_np = np.array([p["label"] for p in patients])
    hard_preds = np.array(hard_preds)
    soft_preds = np.array(soft_preds)

    agree = float((hard_preds == soft_preds).mean())
    acc_hard_all = float((hard_preds == y_np).mean())
    acc_soft_all = float((soft_preds == y_np).mean())
    print(f"Final model on 66 patients | Hard acc={acc_hard_all:.3f} | Soft acc={acc_soft_all:.3f} | Agreement={agree*100:.1f}% ({(hard_preds==soft_preds).sum()}/66)")

    # Extraction des 9 mesures sur les 4 patients Data/val
    X_val = []
    val_preds = []
    for vp in val_pats:
        ed = load_patient_stack(vp["name"], vp["ED"], [VAL_IMG_DIR])
        es = load_patient_stack(vp["name"], vp["ES"], [VAL_IMG_DIR])
        pred_cls, probs_dict, meas_dict = model.predict_patient(ed, es)
        X_val.append(np.array([meas_dict[k] for k in MEASURE_NAMES], dtype=np.float32))
        val_preds.append((vp["name"], pred_cls, probs_dict[pred_cls], meas_dict))
        print(f"  Val {vp['name']}: pred={pred_cls} ({probs_dict[pred_cls]*100:.1f}%) | EF_LV={meas_dict['EF_LV']:.2f}, RV/LV={meas_dict['RV/LV']:.2f}, Myo/LV={meas_dict['Myo/LV']:.2f}")
    X_val = np.stack(X_val)

    # 2. Validation croisée 5 plis (seed=42) + 10x répétée (seeds 42..51)
    cv_s42 = run_stratified_kfold(X_hard, y_np, k=5, seed=42)
    print(f"\n[CV 5-fold seed=42] Acc={cv_s42['acc']:.3f} | Macro-F1={cv_s42['macro_f1']:.3f} | fold std={cv_s42['fold_acc_std']:.3f}")

    rep_accs, rep_f1s, rep_cls_f1 = [], [], []
    for s in range(42, 52):
        r = run_stratified_kfold(X_hard, y_np, k=5, seed=s)
        rep_accs.append(r["acc"])
        rep_f1s.append(r["macro_f1"])
        rep_cls_f1.append(r["per_class_f1"])
    rep_cls_f1 = np.array(rep_cls_f1)
    print(f"[CV 10x5-fold (seeds 42..51)] Acc={np.mean(rep_accs):.3f} ± {np.std(rep_accs):.3f} | Macro-F1={np.mean(rep_f1s):.3f} ± {np.std(rep_f1s):.3f}")
    for c, name in enumerate(DIAG_CLASSES):
        print(f"  {name}: F1 = {rep_cls_f1[:, c].mean():.3f} ± {rep_cls_f1[:, c].std():.3f}")

    # 3. Figure t-SNE + PCA des 9 mesures cliniques (format IEEE lisible 1x2 ou 1 colonne)
    pca_lab, pca_val, pca_var = pca_2d(X_hard, X_val)
    tsne_all = tsne_2d(np.vstack([X_hard, X_val]), perplexity=12.0, n_iter=1200, lr=120.0, seed=42)
    tsne_lab, tsne_val = tsne_all[:len(patients)], tsne_all[len(patients):]

    # Silhouette score simple (sans sklearn) dans l'espace standardisé 9D
    mu_all = X_hard.mean(0, keepdims=True)
    sd_all = X_hard.std(0, keepdims=True) + 1e-6
    X_std = (X_hard - mu_all) / sd_all
    dmat = np.sqrt(np.sum((X_std[:, None, :] - X_std[None, :, :]) ** 2, axis=-1))
    sils = []
    for i in range(len(y_np)):
        same = (y_np == y_np[i]) & (np.arange(len(y_np)) != i)
        a_i = dmat[i, same].mean()
        b_i = min(dmat[i, y_np == c].mean() for c in range(len(DIAG_CLASSES)) if c != y_np[i])
        sils.append((b_i - a_i) / max(a_i, b_i))
    sil_score = float(np.mean(sils))
    print(f"\nPCA var explained: PC1={pca_var[0]*100:.1f}%, PC2={pca_var[1]*100:.1f}% (total={(pca_var[0]+pca_var[1])*100:.1f}%)")
    print(f"Silhouette score (9D standardized clinical space): {sil_score:.3f}")

    # --- Plot Figure A: t-SNE 2D (single-column IEEE friendly!) ---
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    oof_err = (cv_s42["oof_preds"] != y_np)
    for c, name in enumerate(DIAG_CLASSES):
        mask = (y_np == c)
        pts = tsne_lab[mask]
        ax.scatter(pts[:, 0], pts[:, 1], s=62, color=CLASS_COLORS[name], alpha=0.88,
                   edgecolors="white", linewidth=0.7, label=f"{name} ({mask.sum()})", zorder=3)
        cx, cy = pts.mean(axis=0)
        ax.scatter(cx, cy, s=110, color=CLASS_COLORS[name], marker="D",
                   edgecolors="black", linewidth=1.0, zorder=4)

    if oof_err.any():
        ax.scatter(tsne_lab[oof_err, 0], tsne_lab[oof_err, 1], s=140, facecolors="none",
                   edgecolors="black", linewidths=1.3, linestyle="--",
                   label=f"Erreurs OOF ({oof_err.sum()})", zorder=5)

    for i, (pname, pcls, pconf, _) in enumerate(val_preds):
        ax.scatter(tsne_val[i, 0], tsne_val[i, 1], s=210, marker="*",
                   color=CLASS_COLORS[pcls], edgecolors="black", linewidth=1.0, zorder=6)
        offsets = {0: (7, 5), 1: (7, 4), 2: (9, 5), 3: (7, 5)}
        dx, dy = offsets.get(i, (7, 5))
        ax.annotate(
            f"P{pname[-3:]}→{pcls} ({pconf:.0%})",
            (tsne_val[i, 0], tsne_val[i, 1]),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="black", alpha=0.88),
            zorder=7,
        )

    ax.set_title("t-SNE 2D des 9 mesures cliniques (modèle final, 66 + 4 patients)", fontsize=10.5)
    ax.set_xlabel("Dimension t-SNE 1", fontsize=9.5)
    ax.set_ylabel("Dimension t-SNE 2", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.0, ncol=2, frameon=True, framealpha=0.92)
    fig.tight_layout()
    tsne_path = os.path.join(OUT_DIR, "fig_cls_final_tsne.png")
    fig.savefig(tsne_path, dpi=220)
    plt.close(fig)

    # --- Plot Figure B: Heatmap des poids de la tête linéaire Linear(9, 5) ---
    W = model.head.weight.detach().cpu().numpy()  # (5, 9)
    W_centered = W - W.mean(axis=0, keepdims=True)
    lim = float(np.abs(W_centered).max())
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    im = ax.imshow(W_centered, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Poids centré (logit)", fontsize=8.5)
    ax.set_xticks(range(len(MEASURE_NAMES)))
    ax.set_xticklabels(MEASURE_NAMES, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(DIAG_CLASSES)))
    ax.set_yticklabels(DIAG_CLASSES, fontsize=9.0, fontweight="bold")
    for r in range(len(DIAG_CLASSES)):
        for c in range(len(MEASURE_NAMES)):
            val = W_centered[r, c]
            txt_col = "white" if abs(val) > 0.58 * lim else "black"
            ax.text(c, r, f"{val:+.2f}", ha="center", va="center", fontsize=7.6, color=txt_col)
    ax.set_title("Poids de la couche linéaire finale par pathologie (9 mesures)", fontsize=10.2)
    fig.tight_layout()
    weights_path = os.path.join(OUT_DIR, "fig_cls_final_weights.png")
    fig.savefig(weights_path, dpi=220)
    plt.close(fig)

    # 4. HiResCAM sur le modèle final exact (1 patient représentatif bien classé par pathologie)
    # Choix d'un patient bien classé (OOF et soft) à forte confiance pour chaque pathologie
    selected = []
    for c, cname in enumerate(DIAG_CLASSES):
        best_p = None
        best_conf = -1.0
        for idx, p in enumerate(patients):
            if p["name"] == "patient094":
                continue  # artefact de repliement FOV sur les bords
            if p["label"] == c and cv_s42["oof_preds"][idx] == c and soft_preds[idx] == c:
                conf = float(cv_s42["oof_probs"][idx, c])
                if conf > best_conf:
                    best_conf = conf
                    best_p = (idx, p, conf)
        selected.append(best_p)

    # Figure 2 lignes (ED / ES) x 5 colonnes (NOR, MINF, DCM, HCM, ARV) pour largeur pleine IEEE (figure*)
    fig, axes = plt.subplots(2, 5, figsize=(12.2, 5.2))
    hirescam_info = []
    for col, (idx, p, oof_conf) in enumerate(selected):
        ed = ed_stacks[p["name"]].to(DEVICE)
        es = es_stacks[p["name"]].to(DEVICE)
        cam_ed, cam_es, mask_ed, mask_es, soft_p, meas = compute_hirescam_patient(
            model, ed, es, target_class=p["label"], layer_name="up4"
        )
        # Choisir la coupe médio-ventriculaire (plus grande surface cardiaque en ED)
        areas = [(m > 0).sum() for m in mask_ed]
        z_ed = int(np.argmax(areas))
        z_es = min(z_ed, len(mask_es) - 1)

        im_ed_np = ed[z_ed, 0].cpu().numpy()
        im_es_np = es[z_es, 0].cpu().numpy()

        # Recadrage commun centré sur le cœur en ED
        ys, xs = np.where(mask_ed[z_ed] > 0)
        cy, cx = (int(np.mean(ys)), int(np.mean(xs))) if len(ys) > 0 else (128, 128)
        size = 128
        y0 = max(0, min(256 - size, cy - size // 2))
        x0 = max(0, min(256 - size, cx - size // 2))

        for row, (phase_lbl, im_2d, mk_2d, cm_2d) in enumerate([
            ("ED (diastole)", im_ed_np, mask_ed[z_ed], cam_ed[z_ed]),
            ("ES (systole)", im_es_np, mask_es[z_es], cam_es[z_es]),
        ]):
            ax = axes[row, col]
            im_c = im_2d[y0:y0+size, x0:x0+size]
            mk_c = mk_2d[y0:y0+size, x0:x0+size]
            cm_c = cm_2d[y0:y0+size, x0:x0+size]

            ax.imshow(im_c, cmap="gray", vmin=0, vmax=max(float(im_c.max()), 0.5))
            # Superposition HiResCAM avec transparence proportionnelle à l'activation
            rgba = plt.cm.inferno(cm_c)
            rgba[..., 3] = np.clip(cm_c * 0.78, 0.0, 0.78)
            ax.imshow(rgba)

            # Contours fins RV (cyan), Myo (vert), LV (jaune)
            for cls_id, col_hex in [(1, "#00e5ff"), (2, "#39ff14"), (3, "#ffe600")]:
                if (mk_c == cls_id).any():
                    ax.contour((mk_c == cls_id).astype(float), levels=[0.5], colors=[col_hex], linewidths=0.9, alpha=0.85)

            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(
                    f"{p['group']} ({p['name'][-3:]})\n"
                    f"EF_LV={meas[0]:.2f} | RV/LV={meas[2]:.2f}",
                    fontsize=9.2, fontweight="bold", pad=5,
                )
            if col == 0:
                ax.set_ylabel(phase_lbl, fontsize=9.8, fontweight="bold")

        hirescam_info.append({
            "group": p["group"],
            "patient": p["name"],
            "oof_conf": round(oof_conf, 3),
            "soft_conf": round(float(soft_p[p["label"]]), 3),
            "EF_LV": round(float(meas[0]), 3),
            "EF_RV": round(float(meas[1]), 3),
            "RV_LV": round(float(meas[2]), 3),
            "Myo_LV": round(float(meas[3]), 3),
            "cam_ed_mean_on_rv": round(float(cam_ed[mask_ed == 1].mean()) if (mask_ed == 1).any() else 0.0, 3),
            "cam_ed_mean_on_myo": round(float(cam_ed[mask_ed == 2].mean()) if (mask_ed == 2).any() else 0.0, 3),
            "cam_ed_mean_on_lv": round(float(cam_ed[mask_ed == 3].mean()) if (mask_ed == 3).any() else 0.0, 3),
            "cam_es_mean_on_rv": round(float(cam_es[mask_es == 1].mean()) if (mask_es == 1).any() else 0.0, 3),
            "cam_es_mean_on_lv": round(float(cam_es[mask_es == 3].mean()) if (mask_es == 3).any() else 0.0, 3),
        })

    # Barre de couleur & légende contours
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.925, 0.14, 0.015, 0.72])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Activation HiResCAM (normalisée)", fontsize=9)

    fig.suptitle(
        "Cartes HiResCAM du modèle final (couche up4 → 9 mesures → Linear) par pathologie\n"
        "Contours : cyan = RV, vert = myocarde (MY), jaune = LV",
        fontsize=10.8, y=0.985,
    )
    fig.subplots_adjust(left=0.05, right=0.91, top=0.82, bottom=0.04, wspace=0.06, hspace=0.08)
    cam_path = os.path.join(OUT_DIR, "fig_cls_final_hirescam.png")
    fig.savefig(cam_path, dpi=220)
    plt.close(fig)

    summary = {
        "soft_vs_hard_agreement": agree,
        "hard_acc_all66": acc_hard_all,
        "soft_acc_all66": acc_soft_all,
        "cv_5fold_seed42": {
            "acc": cv_s42["acc"],
            "macro_f1": cv_s42["macro_f1"],
            "fold_acc_std": cv_s42["fold_acc_std"],
            "per_class_f1": dict(zip(DIAG_CLASSES, cv_s42["per_class_f1"])),
        },
        "cv_10x5fold_seeds42_51": {
            "acc_mean": float(np.mean(rep_accs)),
            "acc_std": float(np.std(rep_accs)),
            "macro_f1_mean": float(np.mean(rep_f1s)),
            "macro_f1_std": float(np.std(rep_f1s)),
            "per_class_f1_mean": dict(zip(DIAG_CLASSES, rep_cls_f1.mean(axis=0).tolist())),
            "per_class_f1_std": dict(zip(DIAG_CLASSES, rep_cls_f1.std(axis=0).tolist())),
        },
        "pca_var_explained": [float(pca_var[0]), float(pca_var[1])],
        "silhouette_9d": sil_score,
        "val_predictions": [
            {"patient": pn, "pred": pc, "conf": round(pconf, 4)}
            for pn, pc, pconf, _ in val_preds
        ],
        "hirescam_patients": hirescam_info,
        "figures": {
            "tsne": tsne_path,
            "weights": weights_path,
            "hirescam": cam_path,
        },
    }
    out_json = os.path.join(OUT_DIR, "final_cls_interpretability.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll classification interpretability results saved to {out_json}")


if __name__ == "__main__":
    main()
