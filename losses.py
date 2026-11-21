import torch
import torch.nn as nn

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