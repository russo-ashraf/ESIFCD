import torch
import torch.nn as nn
from timm.models import create_model
from timm.models.registry import register_model
from typing import Tuple

class DecoderBlock(nn.Module):
    """
    Decoder block with 2× upsampling and a two-layer fusion conv block.
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, scale: int = 2):
        super().__init__()
        # 1) learnable upsampling
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=scale, stride=scale, bias=False)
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
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)

class UpsampleBlock(nn.Module):
    """
    Simple upsampling block: conv-transpose followed by a conv-BN-ReLU.
    """
    def __init__(self, in_ch: int, out_ch: int, scale: int = 2):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=scale, stride=scale, bias=False)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.conv(x)

class EfficientNetB0_GLCM(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        out_chans: int = 3,
        encoder_name: str = "efficientnet_b0",
        decoder_channels: Tuple[int,int,int,int] = (256, 128, 64, 32),
    ):
        super().__init__()
        # create the backbone, ask for 4 feature outputs
        out_idxs = (1, 2, 3, 4)
        self.encoder = create_model(
            encoder_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_idxs,
        )
        # grab every stage's channel count
        all_chs = [f["num_chs"] for f in self.encoder.feature_info]
        # now select only the four you care about
        c1, c2, c3, c4 = [all_chs[i] for i in out_idxs]

        # build decoder to match those channel sizes
        self.dec3 = DecoderBlock(in_ch=c4, skip_ch=c3, out_ch=decoder_channels[0])
        self.dec2 = DecoderBlock(in_ch=decoder_channels[0], skip_ch=c2, out_ch=decoder_channels[1])
        self.dec1 = DecoderBlock(in_ch=decoder_channels[1], skip_ch=c1, out_ch=decoder_channels[2])

        # final upsample + head
        self.up0 = UpsampleBlock(in_ch=decoder_channels[2], out_ch=decoder_channels[3])
        self.up1 = UpsampleBlock(in_ch=decoder_channels[3], out_ch=decoder_channels[3])
        self.head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], out_chans, kernel_size=3, padding=1),
            nn.Sigmoid()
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
def efficientnet_b0_glcm(
    pretrained: bool = False,
    num_classes: int = 3,
    decoder_channels: Tuple[int,int,int,int] = (256, 128, 64, 32),
    **kwargs
):
    return EfficientNetB0_GLCM(
        pretrained=pretrained,
        out_chans=num_classes,
        encoder_name="efficientnet_b0",
        decoder_channels=decoder_channels
    )