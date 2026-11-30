"""PACE normalization layout for ESIFCD revision 5."""

import torch
from torch import nn

from .buildingblocks_common import ADFU, CRAM
from .buildingblocks_common import BatchNormDWConv as DWConv
from .buildingblocks_common import ExchangeUnit, LayerNorm2d, TexDiffFusion

__all__ = [
    "LayerNorm2d",
    "CRAM",
    "ADFU",
    "ExchangeUnit",
    "TexDiffFusion",
    "DWConv",
    "PACE",
]


class PACE(nn.Module):
    """
    MobileViT-inspired block: 
    Patch-Aware Context Encoder (PACE) for change-detection.
    """

    def __init__(self, in_dim, transformer_dim, patch=2, depth=2, heads=4, mlp=2):
        super().__init__()
        self.p = patch
        tf_dim = transformer_dim
        # local → transformer channels (DW + PW)
        self.local_proj = DWConv(in_dim, tf_dim)
        self.proj_norm = nn.LayerNorm(patch * patch * tf_dim)
        # linear proj token-in / token-out
        self.token_fc = nn.Linear(patch * patch * tf_dim, tf_dim, bias=False)

        # transformer encoder
        layer = nn.TransformerEncoderLayer(
            d_model=tf_dim,
            nhead=heads,
            dim_feedforward=tf_dim * mlp,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, depth)
        self.transformer_norm = nn.LayerNorm(tf_dim)
        self.transformer_norm2 = nn.BatchNorm2d(tf_dim)
        # projection back to in_dim
        self.reproj = DWConv(tf_dim, in_dim)
        # self.reproj_norm = nn.BatchNorm2d(in_dim)
        # fusion conv (dense 3×3) to mix skip + global
        self.fuse = nn.Conv2d(2 * in_dim, in_dim, 3, padding=1, bias=False)

    def forward(self, x):  # x: (B,C,H,W)
        y = self.local_proj(x)  # (B,D,H,W)

        B, D, H, W = y.shape
        p = self.p

        # patchify (no interpolation)
        n = (H // p) * (W // p)
        y = (
            y.view(B, D, H // p, p, W // p, p)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(B, n, p * p * D)
        )  # (B,n,patch²·D)
        y = self.proj_norm(y)
        # tokens → transformer → tokens
        y = self.token_fc(y)
        y = self.transformer(y)
        y = self.transformer_norm(y)
        # unpatchify (reshape back)
        y = y.view(B, H // p, W // p, D).permute(0, 3, 1, 2)  # (B,D,H/p,W/p)
        y = y.repeat_interleave(p, 2).repeat_interleave(p, 3)  # exact folding
        y = self.transformer_norm2(y)
        y = self.reproj(y)  # (B,C,H,W)
        # y = self.reproj_norm(y)
        # skip-fusion & final conv
        z = torch.cat([x, y], dim=1)  # (B,2C,H,W)
        return self.fuse(z)
