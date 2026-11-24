import torch
from torch import nn


def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNetClassic(nn.Module):
    def __init__(self, num_classes, base=32, dropout=0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(dropout)

        self.enc1 = double_conv(1, base)
        self.enc2 = double_conv(base, base * 2)
        self.enc3 = double_conv(base * 2, base * 4)
        self.enc4 = double_conv(base * 4, base * 8)
        self.bottleneck = double_conv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = double_conv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = double_conv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = double_conv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = double_conv(base * 2, base)

        self.final = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)                    # (B, 32,  256, 256)
        e2 = self.enc2(self.pool(e1))        # (B, 64,  128, 128)
        e3 = self.enc3(self.pool(e2))        # (B, 128, 64,  64)
        e4 = self.enc4(self.pool(e3))        # (B, 256, 32,  32)
        b = self.dropout(self.bottleneck(self.pool(e4)))   # (B, 512, 16,  16)

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))   # (B, 256, 32,  32)
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))  # (B, 128, 64,  64)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))  # (B, 64,  128, 128)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))  # (B, 32,  256, 256)

        return self.final(d1)                                 # (B, 4,   256, 256)
