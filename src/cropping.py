import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterCropModel(nn.Module):
    # Full image -> fixed crop -> resized to crop_out -> model -> logits resized back -> pasted into a full image
    # Outside the crop, every pixel is background. Lets the usual evaluation run on full images
    def __init__(self, model, crop_box, crop_out=256):
        super().__init__()
        self.model = model
        self.crop_box = crop_box
        self.crop_out = crop_out

    def forward(self, x):
        top, left, side = self.crop_box
        crop = x[..., top:top + side, left:left + side]
        crop = F.interpolate(crop, size=(self.crop_out, self.crop_out), mode="bilinear", align_corners=False)
        logits = self.model(crop)
        logits = F.interpolate(logits, size=(side, side), mode="bilinear", align_corners=False)

        out = torch.zeros(x.shape[0], logits.shape[1], x.shape[-2], x.shape[-1], device=x.device)
        out[:, 0] = 10.0                                         # Outside the crop: background
        out[..., top:top + side, left:left + side] = logits
        return out