import torch
import torch.nn as nn


# U-Net de Ronneberger et al. (2015), adapté :
#   - padding=1 dans les convolutions -> la sortie a la même taille que l'entrée
#   - BatchNorm après chaque convolution
#   - largeur réglable avec base_channels (c -> 2c -> 4c -> 8c -> 16c)
# Les noms des couches (inc, down1..4, up1..4, final) doivent rester identiques
# à ceux de l'entraînement pour pouvoir charger les poids.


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
    # Décodeur : convolution transposée (taille x 2), concaténation avec le skip de l'encodeur,
    # puis double convolution
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetPaper(nn.Module):
    def __init__(self, num_classes, in_channels=1, base_channels=32):
        super().__init__()
        c = base_channels
        # Encodeur
        self.inc = _DoubleConv(in_channels, c)
        self.down1 = _Down(c, 2 * c)
        self.down2 = _Down(2 * c, 4 * c)
        self.down3 = _Down(4 * c, 8 * c)
        self.down4 = _Down(8 * c, 16 * c)
        # Décodeur
        self.up1 = _Up(16 * c, 8 * c)
        self.up2 = _Up(8 * c, 4 * c)
        self.up3 = _Up(4 * c, 2 * c)
        self.up4 = _Up(2 * c, c)
        # Convolution 1x1 : une carte de scores (logits) par classe
        self.final = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x):
        # x : (N, 1, H, W) avec H et W divisibles par 16 (4 max-poolings)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.final(x)  # (N, num_classes, H, W)
