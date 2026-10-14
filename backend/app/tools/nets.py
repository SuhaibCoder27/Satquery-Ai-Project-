"""Small U-Net architectures used by the optional fine-tuned change-detection and SAR-flood models.

The training notebooks (05_sar_flood_sen1floods11, 04_change_levircd) embed this exact source, so a
``state_dict`` exported from Kaggle/Colab loads here unchanged. Importing this module requires PyTorch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def conv_block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, in_ch: int, base: int = 16) -> None:
        super().__init__()
        self.b1 = conv_block(in_ch, base)
        self.b2 = conv_block(base, base * 2)
        self.b3 = conv_block(base * 2, base * 4)
        self.b4 = conv_block(base * 4, base * 8)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.b1(x)
        f2 = self.b2(F.max_pool2d(f1, 2))
        f3 = self.b3(F.max_pool2d(f2, 2))
        f4 = self.b4(F.max_pool2d(f3, 2))
        return [f1, f2, f3, f4]


class Decoder(nn.Module):
    def __init__(self, n_classes: int, base: int = 16) -> None:
        super().__init__()
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = conv_block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = conv_block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = conv_block(base * 2, base)
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3, f4 = feats
        x = self.d3(torch.cat([self.up3(f4), f3], 1))
        x = self.d2(torch.cat([self.up2(x), f2], 1))
        x = self.d1(torch.cat([self.up1(x), f1], 1))
        return self.head(x)


class UNet(nn.Module):
    """Plain U-Net (used for SAR flood: 2 input channels VV/VH, 1 output logit = water)."""

    def __init__(self, in_ch: int = 2, n_classes: int = 1, base: int = 16) -> None:
        super().__init__()
        self.encoder = Encoder(in_ch, base)
        self.decoder = Decoder(n_classes, base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class SiameseUNet(nn.Module):
    """Siamese U-Net for change detection: shared encoder, |f_before - f_after| skip features."""

    def __init__(self, in_ch: int = 3, n_classes: int = 1, base: int = 16) -> None:
        super().__init__()
        self.encoder = Encoder(in_ch, base)
        self.decoder = Decoder(n_classes, base)

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        fa, fb = self.encoder(before), self.encoder(after)
        return self.decoder([torch.abs(x - y) for x, y in zip(fa, fb, strict=True)])


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_rgb(x: torch.Tensor) -> torch.Tensor:
    """``x``: float tensor (B, 3, H, W) with values in 0..255."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x / 255.0 - mean) / std


def normalize_sar(x: torch.Tensor) -> torch.Tensor:
    """``x``: float tensor (B, 2, H, W) of VV/VH backscatter in dB. Clipped to [-30, 5] dB and scaled to 0..1."""
    return (x.clamp(-30.0, 5.0) + 30.0) / 35.0
