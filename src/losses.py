import torch
import torch.nn as nn
import torch.nn.functional as F

class CategoricalCrossEntropy(nn.Module):
    def __init__(self, ignore_index=-100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, outputs, masks):
        # outputs : (N, C, H, W) -> raw logits
        # masks   : (N, H, W)    -> ground-truth class indices (0 to C-1) or no class (ignore_index)

        # ------------------------------------------------------------------
        # STEP 1: Compute log(y_pred) for every pixel and every class
        # Uses the Log-Sum-Exp trick to combine Softmax and log() safely:
        # log(exp(y_i) / sum_k(exp(y_k))) = (y_i - max) - log(sum_k(exp(y_k - max)))
        # ------------------------------------------------------------------
        max_logits, _ = torch.max(outputs, dim=1, keepdim=True)
        shifted_logits = outputs - max_logits # numerical stability
        log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=1, keepdim=True))
        log_probs = shifted_logits - log_sum_exp  # Shape: (N, C, H, W)

        # ------------------------------------------------------------------
        # STEP 2: Extract -log(y_pred) for the ground-truth class at each pixel
        # ------------------------------------------------------------------
        valid_mask = (masks != self.ignore_index)  # True for valid pixels, False for ignored ones
        safe_masks = torch.where(valid_mask, masks, torch.zeros_like(masks))

        # Gather the log-probability corresponding to the true class
        log_y_pred = log_probs.gather(dim=1, index=safe_masks.unsqueeze(1)).squeeze(1)

        # Apply the negative sign: -log(y_pred)
        pixel_losses = -log_y_pred  # Shape: (N, H, W)

        # ------------------------------------------------------------------
        # STEP 3: Compute the global mean over all valid pixels in the batch
        # (Equivalent to averaging over H*W pixels, then over N batch images)
        # ------------------------------------------------------------------
        pixel_losses = pixel_losses * valid_mask.float()
        total_valid_pixels = valid_mask.sum()
        loss = pixel_losses.sum() / total_valid_pixels

        return loss


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, ignore_index=-100, include_background=False):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.include_background = include_background

    def forward(self, outputs, masks):
        # outputs : (N, C, H, W) -> raw logits
        # masks   : (N, H, W)    -> ground-truth class indices (0 to C-1) or no class (ignore_index)

        # ------------------------------------------------------------------
        # STEP 1: Convert raw logits to probabilities p in [0, 1] using Softmax
        # (Using the max-shift trick for numerical stability)
        # ------------------------------------------------------------------
        max_logits, _ = torch.max(outputs, dim=1, keepdim=True)
        exp_logits = torch.exp(outputs - max_logits)
        probs = exp_logits / torch.sum(exp_logits, dim=1, keepdim=True)

        # ------------------------------------------------------------------
        # STEP 2: Handle ignore_index and One-Hot encode the ground-truth masks
        # ------------------------------------------------------------------
        valid_mask = (masks != self.ignore_index)
        safe_masks = torch.where(valid_mask, masks, torch.zeros_like(masks))

        # One-hot encode: (N, H, W) -> (N, H, W, C) -> permute to (N, C, H, W)
        one_hot_masks = torch.zeros_like(probs)
        one_hot_masks.scatter_(dim=1, index=safe_masks.unsqueeze(1), value=1.0)

        # Zero out ignored pixels in both predictions and ground truth
        valid_mask_4d = valid_mask.unsqueeze(1).float()
        probs = probs * valid_mask_4d
        one_hot_masks = one_hot_masks * valid_mask_4d

        # ------------------------------------------------------------------
        # STEP 3: Compute intersection and union per class across (N, H, W)
        # ------------------------------------------------------------------
        # Sum over batch (dim=0), height (dim=2), and width (dim=3), keeping classes (dim=1)
        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot_masks, dim=dims)
        cardinality = torch.sum(probs + one_hot_masks, dim=dims)

        # Dice coefficient per class: (2 * intersection + smooth) / (cardinality + smooth)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        # ------------------------------------------------------------------
        # STEP 4: Optionally drop the background, average over classes, loss = 1 - Dice
        # ------------------------------------------------------------------
        if not self.include_background:
            dice_per_class = dice_per_class[1:]                            # Keep RV, Myo, LV only

        loss = 1.0 - dice_per_class.mean()

        return loss


class CCEDiceLoss(nn.Module):
    def __init__(self, cce_weight=1.0, dice_weight=1.0, include_background=False):
        super().__init__()
        self.cce = CategoricalCrossEntropy()
        self.dice = DiceLoss(include_background=include_background)
        self.cce_weight = cce_weight
        self.dice_weight = dice_weight

    def forward(self, outputs, masks):
        # outputs : (N, C, H, W) -> raw logits
        # masks   : (N, H, W)    -> ground-truth class indices (0 to C-1) or no class (ignore_index)

        # Compute each loss separately
        cce_loss = self.cce(outputs, masks)
        dice_loss = self.dice(outputs, masks)

        # Weighted sum of the two losses
        loss = self.cce_weight * cce_loss + self.dice_weight * dice_loss

        return loss

class FocalCEDiceLoss(nn.Module):
    def __init__(self, gamma=1.5, smooth=1e-5, lambda_focal=1.0, lambda_dice=1.0):
        super().__init__()
        self.gamma = gamma
        self.smooth = smooth
        self.lambda_focal = lambda_focal
        self.lambda_dice = lambda_dice

    def forward(self, logits, targets):
        # targets: (B, H, W) long
        targets = targets.long()

        # 1. Focal Cross-Entropy (sans sous-pondérer le fond)
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal_ce = (((1.0 - pt) ** self.gamma) * ce).mean()

        # 2. Soft Dice par image (pénalise fort les FP sur coupes sans VD)
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.size(1)).permute(0, 3, 1, 2).float()

        # Classes foreground uniquement (1: RV, 2: Myo, 3: LV)
        p_fg = probs[:, 1:]
        t_fg = one_hot[:, 1:]

        inter = (p_fg * t_fg).sum(dim=(2, 3))
        denom = p_fg.sum(dim=(2, 3)) + t_fg.sum(dim=(2, 3))
        dice_loss = (1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)).mean()

        return self.lambda_focal * focal_ce + self.lambda_dice * dice_loss

class FocalTverskyLoss(nn.Module):
    # Focal CE + Tversky calculée sur tout le batch (alpha : faux positifs, beta : faux négatifs)
    def __init__(self, gamma=1.5, alpha=0.7, beta=0.3, lambda_tversky=1.0, smooth=1e-5):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.lambda_tversky = lambda_tversky
        self.smooth = smooth

    def forward(self, logits, targets):
        targets = targets.long()

        # 1. Focal Cross-Entropy (comme FocalCEDiceLoss)
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal_ce = (((1.0 - pt) ** self.gamma) * ce).mean()

        # 2. Tversky sur le batch, sans le fond
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=logits.size(1)).permute(0, 3, 1, 2).float()
        p = probs[:, 1:]
        t = one_hot[:, 1:]

        tp = (p * t).sum(dim=(0, 2, 3))            # bien prédits
        fp = (p * (1.0 - t)).sum(dim=(0, 2, 3))    # prédits en trop
        fn = ((1.0 - p) * t).sum(dim=(0, 2, 3))    # manqués

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        tversky_loss = (1.0 - tversky).mean()

        return focal_ce + self.lambda_tversky * tversky_loss