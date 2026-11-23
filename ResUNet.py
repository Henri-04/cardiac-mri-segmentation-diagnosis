import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    """Bloc résiduel (Conv 3x3 + BN + ReLU)x2 avec raccourci 1x1 (Séance 8)."""
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        # Projection 1x1 si le nombre de canaux change entre l'entrée et la sortie
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv_block(x) + self.shortcut(x))


class _Down(nn.Module):
    """Descente : MaxPool 2x2 suivi d'un bloc résiduel."""
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            _ResBlock(in_channels, out_channels, dropout_p=dropout_p),
        )

    def forward(self, x):
        return self.pool_conv(x)


class _Up(nn.Module):
    """Montée : Convolution transposée 2x2 + concaténation skip connection + bloc résiduel."""
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = _ResBlock(in_channels, out_channels, dropout_p=dropout_p)

    def forward(self, x_dec, x_enc):
        x_dec = self.up(x_dec)
        # Sécurité si les dimensions d'entrée ne sont pas des multiples exacts de 16
        diff_y = x_enc.size(2) - x_dec.size(2)
        diff_x = x_enc.size(3) - x_dec.size(3)
        if diff_y != 0 or diff_x != 0:
            x_dec = F.pad(x_dec, [diff_x // 2, diff_x - diff_x // 2,
                                  diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x_enc, x_dec], dim=1)
        return self.conv(x)


class ResUNet(nn.Module):
    def __init__(self, num_classes=4, in_channels=1, base_channels=32, dropout_p=0.2):
        super().__init__()
        c = base_channels

        # Encodeur
        self.inc = _ResBlock(in_channels, c)
        self.down1 = _Down(c, 2 * c)
        self.down2 = _Down(2 * c, 4 * c)
        self.down3 = _Down(4 * c, 8 * c, dropout_p=dropout_p)
        self.down4 = _Down(8 * c, 16 * c, dropout_p=dropout_p)  # Goulot d'étranglement

        # Décodeur
        self.up1 = _Up(16 * c, 8 * c)
        self.up2 = _Up(8 * c, 4 * c)
        self.up3 = _Up(4 * c, 2 * c)
        self.up4 = _Up(2 * c, c)

        # Couche de prédiction pixel par pixel
        self.final = nn.Conv2d(c, num_classes, kernel_size=1)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, return_features=False):
        # Descente
        x1 = self.inc(x)       # [B, 32, 256, 256]
        x2 = self.down1(x1)    # [B, 64, 128, 128]
        x3 = self.down2(x2)    # [B, 128, 64, 64]
        x4 = self.down3(x3)    # [B, 256, 32, 32]
        x5 = self.down4(x4)    # [B, 512, 16, 16]

        # Remontée
        d4 = self.up1(x5, x4)  # [B, 256, 32, 32]
        d3 = self.up2(d4, x3)  # [B, 128, 64, 64]
        d2 = self.up3(d3, x2)  # [B, 64, 128, 128]
        d1 = self.up4(d2, x1)  # [B, 32, 256, 256]

        logits = self.final(d1)  # [B, num_classes, 256, 256]

        if return_features:
            return logits, x5
        return logits