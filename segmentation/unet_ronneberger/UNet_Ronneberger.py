import torch
from torch import nn


# ---------------------------------------------------------------------------
# UNetClassic : même réseau qu'Adrien (UNetPaper, premier rendu), mêmes noms de couches
# (inc, down1..4, up1..4, final) et convolutions sans biais (la BatchNorm qui suit a déjà un biais).
# Les poids s'échangent donc directement avec src/unet.py du premier rendu.
# ---------------------------------------------------------------------------

class _DoubleConv(nn.Module):
    # Deux fois (convolution 3x3 -> BatchNorm -> ReLU)
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class _Down(nn.Module):
    # Encodeur : max-pooling (taille / 2) puis double convolution
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(self.pool(x))


class _Up(nn.Module):
    # Décodeur : convolution transposée (taille x 2), concaténation avec le skip, double convolution
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetClassic(nn.Module):
    def __init__(self, num_classes, base=32, dropout=0.0):
        super().__init__()
        c = base
        self.dropout = nn.Dropout(dropout)   # au bottleneck, pour le MC Dropout (0 = désactivé, pas de poids)
        # Encodeur
        self.inc = _DoubleConv(1, c)
        self.down1 = _Down(c, 2 * c)
        self.down2 = _Down(2 * c, 4 * c)
        self.down3 = _Down(4 * c, 8 * c)
        self.down4 = _Down(8 * c, 16 * c)
        # Décodeur
        self.up1 = _Up(16 * c, 8 * c)
        self.up2 = _Up(8 * c, 4 * c)
        self.up3 = _Up(4 * c, 2 * c)
        self.up4 = _Up(2 * c, c)
        # Convolution 1x1 : un score par classe
        self.final = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)                        # (B, 32,  256, 256)
        x2 = self.down1(x1)                     # (B, 64,  128, 128)
        x3 = self.down2(x2)                     # (B, 128, 64,  64)
        x4 = self.down3(x3)                     # (B, 256, 32,  32)
        x5 = self.dropout(self.down4(x4))       # (B, 512, 16,  16)
        x = self.up1(x5, x4)                    # (B, 256, 32,  32)
        x = self.up2(x, x3)                     # (B, 128, 64,  64)
        x = self.up3(x, x2)                     # (B, 64,  128, 128)
        x = self.up4(x, x1)                     # (B, 32,  256, 256)
        return self.final(x)                    # (B, 4,   256, 256)


# ---------------------------------------------------------------------------
# Ancienne version (avec biais, noms enc/dec) : gardée seulement pour recharger les anciens runs
# (config "architecture": "UNet_Ronneberger").
# ---------------------------------------------------------------------------

def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNetClassicV1(nn.Module):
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
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.dropout(self.bottleneck(self.pool(e4)))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final(d1)
