from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models import create_model
from timm.models.registry import register_model


class DecoderBlock(nn.Module):
    """
    Decoder block with 2× upsampling and a two-layer fusion conv block.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, scale: int = 2):
        super().__init__()
        # 1) learnable upsampling
        self.up = nn.ConvTranspose2d(
            in_ch, out_ch, kernel_size=scale, stride=scale, bias=False
        )
        # 2) two-layer fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # if sizes don’t match, resample x to skip’s H×W
        if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
            x = F.interpolate(
                x,
                size=(skip.size(2), skip.size(3)),
                mode="bilinear",
                align_corners=False,
            )
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class UpsampleBlock(nn.Module):
    """
    Simple upsampling block: conv-transpose followed by a conv-BN-ReLU.
    """

    def __init__(self, in_ch: int, out_ch: int, scale: int = 2):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_ch, out_ch, kernel_size=scale, stride=scale, bias=False
        )
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.conv(x)


class MobileNetV2_GLCM(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        out_chans: int = 3,
        encoder_name: str = "mobilenetv2_100",
        decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 32),
    ):
        super().__init__()
        # 1) Encoder
        self.encoder = create_model(
            encoder_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        # enc_ch = [f["num_chs"] for f in self.encoder.feature_info]
        enc_ch = [24, 32, 96, 320]

        # 2) Decoder
        self.dec3 = DecoderBlock(
            in_ch=enc_ch[3],  # 320
            skip_ch=enc_ch[2],  # 96
            out_ch=decoder_channels[0],  # 256
        )
        self.dec2 = DecoderBlock(
            in_ch=decoder_channels[0],  # 256
            skip_ch=enc_ch[1],  # 32
            out_ch=decoder_channels[1],  # 128
        )
        self.dec1 = DecoderBlock(
            in_ch=decoder_channels[1],  # 128
            skip_ch=enc_ch[0],  # 24
            out_ch=decoder_channels[2],  # 64
        )

        # 3) Final upsample + head
        self.up0 = UpsampleBlock(
            in_ch=decoder_channels[2], out_ch=decoder_channels[3]  # 64  # 32
        )
        self.up1 = UpsampleBlock(
            in_ch=decoder_channels[3], out_ch=decoder_channels[3]  # 32  # 32
        )
        self.head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], out_chans, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        c1, c2, c3, c4 = self.encoder(x)
        x = self.dec3(c4, c3)
        x = self.dec2(x, c2)
        x = self.dec1(x, c1)
        x = self.up0(x)
        x = self.up1(x)
        return self.head(x)


@register_model
def mobilenetv2_glcm(
    pretrained: bool = False,
    num_classes: int = 3,
    encoder_name: str = "mobilenetv2_100",
    decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 32),
    **kwargs,
):
    """
    Factory for MobileNetV2_GLCM:
      - pretrained: load encoder weights if True
      - num_classes: number of output channels (3 for ASM,CON,CORR)
      - encoder_name: timm backbone variant
      - decoder_channels: tuple for each upsampling stage
    All other kwargs (drop_rate, cache_dir, pretrained_cfg, etc.) are ignored.
    """
    return MobileNetV2_GLCM(
        pretrained=pretrained,
        out_chans=num_classes,
        encoder_name=encoder_name,
        decoder_channels=decoder_channels,
    )
