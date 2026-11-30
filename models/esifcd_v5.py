"""Decoder with bounded logits used by the CDD Meta checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F

from utils.buildingblocks_v2 import ADFU, CRAM, PACE, LayerNorm2d
from utils.replk_largekernel import ReparamLargeKernelConv

from .esifcd_common import SDH
from .esifcd_common import ESIFGLCMWrapper as ESIFGLCMWrapper
from .esifcd_common import MetaCNNGate as MetaCNNGate
from .esifcd_common import add_encode_branches as add_encode_branches
from .esifcd_common import pooled_mask as pooled_mask
from .esifcd_common import unpack_backbone as unpack_backbone

__all__ = [
    "ESIFCD",
    "ESIFGLCMWrapper",
    "MetaCNNGate",
    "add_encode_branches",
    "pooled_mask",
    "unpack_backbone",
]


class ESIFCD(nn.Module):
    def __init__(self, backbone: nn.Module, fusion="gate", aux=True):
        super().__init__()
        self.backbone = backbone
        self.aux = aux
        # Channel defs after projection
        ch_half = 32
        ch_qtr_in = 72
        ch_qtr = 80  # project 72→80
        ch_eig_in = 40
        ch_eig = 80
        ch_sxt_in = 480  # fusion diff
        ch_sxt = 240

        self.bn_24_t = nn.BatchNorm2d(24)
        self.bn_24_s = nn.BatchNorm2d(24)
        self.bn_80_t = nn.BatchNorm2d(80)
        self.bn_80_s = nn.BatchNorm2d(80)
        # Aligners / projections
        self.align_half = nn.Identity()
        self.align_qtr = nn.Sequential(
            nn.Conv2d(ch_qtr_in, ch_qtr, 1, bias=False), LayerNorm2d(ch_qtr)
        )
        self.align_eig = nn.Sequential(
            nn.Conv2d(ch_eig_in, ch_eig, 1, bias=False), LayerNorm2d(ch_eig)
        )
        self.align_sxt = nn.Sequential(
            nn.Conv2d(ch_sxt_in, ch_sxt, 1, bias=False), LayerNorm2d(ch_sxt)
        )

        # HRNet‑like exchanges on 4 scales (½,¼,⅛,1⁄16)
        self.cram1 = CRAM([ch_half, ch_qtr, ch_eig, ch_sxt])
        self.cram2 = CRAM([ch_half, ch_qtr, ch_eig, ch_sxt])
        self.cram3 = CRAM([ch_half, ch_qtr, ch_eig, ch_sxt])

        self.pace_half = PACE(
            in_dim=32, transformer_dim=32, patch=2, depth=2, heads=2, mlp=2
        )
        self.pace_qtr = PACE(
            in_dim=80, transformer_dim=160, patch=1, depth=2, heads=2, mlp=2
        )
        self.pace_eig = PACE(
            in_dim=80, transformer_dim=80, patch=1, depth=2, heads=2, mlp=2
        )
        self.pace_sxt = PACE(
            in_dim=240, transformer_dim=160, patch=1, depth=2, heads=2, mlp=2
        )
        self.bn_pace_half = nn.BatchNorm2d(32)
        self.bn_pace_qtr = nn.BatchNorm2d(80)
        self.bn_pace_eig = nn.BatchNorm2d(80)
        self.bn_pace_sxt = nn.BatchNorm2d(240)

        self.rlkb_sxt = ReparamLargeKernelConv(
            240, 240, kernel_size=7, stride=1, groups=240, small_kernel=3
        )
        self.rlkb_eig = ReparamLargeKernelConv(
            80, 80, kernel_size=9, stride=1, groups=80, small_kernel=3
        )
        self.rlkb_qtr = ReparamLargeKernelConv(
            80, 80, kernel_size=13, stride=1, groups=80, small_kernel=5
        )
        self.rlkb_half = ReparamLargeKernelConv(
            32, 32, kernel_size=13, stride=1, groups=32, small_kernel=5
        )

        self.proj_sxt2eig = nn.Conv2d(240, 80, kernel_size=1)
        self.bn_sxt2eig = nn.BatchNorm2d(80)
        self.proj_qtr2half = nn.Conv2d(80, 32, kernel_size=1)
        self.bn_qtr2half = nn.BatchNorm2d(32)

        # DiffBlocks
        self.fusion = fusion
        self.diff_stem = ADFU(c=32, fusion=self.fusion)
        self.diff_c2 = ADFU(c=24, fusion=self.fusion)
        self.diff_s1 = ADFU(c=24, fusion=self.fusion)
        self.diff_t1 = ADFU(c=24, fusion=self.fusion)
        self.diff_c3 = ADFU(c=40, fusion=self.fusion)
        self.diff_c4 = ADFU(c=80, fusion=self.fusion)
        self.diff_s2 = ADFU(c=80, fusion=self.fusion)
        self.diff_t2 = ADFU(c=80, fusion=self.fusion)
        self.diff_fuse = ADFU(c=240, fusion=self.fusion)
        # Aux heads
        self.aux_sxt = SDH(80)
        self.aux_eig = SDH(ch_eig)
        self.aux_qtr = SDH(32)
        self.aux_half = SDH(ch_half)
        self.aux_deep = nn.Sequential(
            nn.Conv2d(1920, 480, kernel_size=1, bias=False),
            LayerNorm2d(480),
            nn.GELU(),
            nn.Conv2d(480, 240, kernel_size=1, bias=False),
            LayerNorm2d(240),
            nn.GELU(),
        )
        # nn.Conv2d(4, 1, 1),
        # # LayerNorm2d(1),
        # # nn.GELU()
        # )
        self.head = nn.Conv2d(4, 1, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        img_a, img_b = x[:, :3], x[:, 3:]

        (
            a_stem,
            a_c2,
            a_c3,
            a_c4,
            a_s1,
            a_s2,
            a_t1,
            a_t2,
            a_fuse,
            a_incf,
            a_deep,
            a_tex,
        ) = self.backbone.encode_branches(img_a)
        (
            b_stem,
            b_c2,
            b_c3,
            b_c4,
            b_s1,
            b_s2,
            b_t1,
            b_t2,
            b_fuse,
            b_incf,
            b_deep,
            b_tex,
        ) = self.backbone.encode_branches(img_b)

        a_t1 = self.bn_24_t(a_t1)
        a_s1 = self.bn_24_s(a_s1)
        b_t1 = self.bn_24_t(b_t1)
        b_s1 = self.bn_24_s(b_s1)

        a_t2 = self.bn_80_t(a_t2)
        a_s2 = self.bn_80_s(a_s2)
        b_t2 = self.bn_80_t(b_t2)
        b_s2 = self.bn_80_s(b_s2)

        diff_stem = self.diff_stem(a_stem, b_stem)  # (B,32,128,128)
        diff_c2 = self.diff_c2(a_c2, b_c2)  # (B,24, 64, 64)
        diff_s1 = self.diff_s1(a_s1, b_s1)  # (B,24, 64, 64)
        diff_t1 = self.diff_t1(a_t1, b_t1)  # (B,24, 64, 64)
        diff_c3 = self.diff_c3(a_c3, b_c3)  # (B,40, 32, 32)
        diff_c4 = self.diff_c4(a_c4, b_c4)  # (B,80, 16, 16)
        diff_s2 = self.diff_s2(a_s2, b_s2)  # (B,80, 16, 16)
        diff_t2 = self.diff_t2(a_t2, b_t2)  # (B,80, 16, 16)

        b, c, h, w = diff_t2.shape
        a_fuse_map = a_fuse.transpose(1, 2).reshape(b, c * 3, h, w)  # (B,240,16,16)
        b_fuse_map = b_fuse.transpose(1, 2).reshape(b, c * 3, h, w)
        diff_fuse = self.diff_fuse(a_fuse_map, b_fuse_map)  # (B,240,16,16)
        diff_inc = torch.abs(a_incf - b_incf).permute(0, 3, 1, 2)
        diff_deep = torch.abs(a_deep - b_deep)  # (B,1536,8,8)  ← keeps aux only
        diff_deep = torch.cat([diff_inc, diff_deep], dim=1)
        # ½-scale feature
        diff_half = diff_stem  # (B,32,128,128)

        # ¼-scale: concat cnn + spectral-1 + texture-1 (24+24+24=72 → 80)
        merge_qtr = torch.cat([diff_c2, diff_s1, diff_t1], dim=1)  # (B,72,64,64)
        diff_qtr = self.align_qtr(merge_qtr)  # (B,80,64,64)

        # ⅛-scale: cnn stage-3 diff
        diff_eig = self.align_eig(diff_c3)  # (B,80,32,32)

        # 1⁄16-scale: concat cnn4 + spectral-2 + texture-2 + fuse diff
        merge_sxt = torch.cat(
            [diff_c4, diff_s2, diff_t2, diff_fuse], dim=1
        )  # (B,480,16,16)
        diff_sxt = self.align_sxt(merge_sxt)
        aux_deep = F.interpolate(
            self.aux_deep(diff_deep),
            scale_factor=2,
            mode="bilinear",
            align_corners=True,
        )
        diff_sxt = diff_sxt + aux_deep
        feats = [diff_half, diff_qtr, diff_eig, diff_sxt]  # sizes: ½,¼,⅛,1⁄16

        feats = self.cram1(feats)
        feats = self.cram2(feats)
        feats = self.cram3(feats)

        half, qtr, eig, sxt = feats

        sxt = self.pace_sxt(sxt)
        sxt = self.bn_pace_sxt(sxt)  # 16×16
        sxt = self.rlkb_sxt(sxt)
        sxt = self.proj_sxt2eig(sxt)
        sxt = self.bn_sxt2eig(sxt)
        aux_sxt = F.interpolate(
            sxt, scale_factor=2, mode="bilinear", align_corners=True
        )
        aux_sxt = self.aux_sxt(aux_sxt)
        sxt_up = F.interpolate(
            aux_sxt, size=(H, W), mode="bilinear", align_corners=True
        )

        eig = self.pace_eig(eig)  # 32×32
        eig = self.bn_pace_eig(eig)
        eig = self.rlkb_eig(eig)
        aux_eig = self.aux_eig(eig)
        aux_eig = torch.clamp(aux_eig, -6, 6) + torch.clamp(aux_sxt, -6, 6)
        aux_eig = F.interpolate(
            aux_eig, scale_factor=2, mode="bilinear", align_corners=True
        )
        eig_up = F.interpolate(
            aux_eig, size=(H, W), mode="bilinear", align_corners=True
        )

        qtr = self.pace_qtr(qtr)  # 64×64
        qtr = self.bn_pace_qtr(qtr)
        qtr = self.rlkb_qtr(qtr)
        qtr = self.proj_qtr2half(qtr)
        qtr = self.bn_qtr2half(qtr)
        aux_qtr = self.aux_qtr(qtr)
        aux_qtr = torch.clamp(aux_qtr, -6, 6) + torch.clamp(aux_eig, -6, 6)
        aux_qtr = F.interpolate(
            aux_qtr, scale_factor=2, mode="bilinear", align_corners=True
        )
        qtr_up = F.interpolate(
            aux_qtr, size=(H, W), mode="bilinear", align_corners=True
        )

        half = self.pace_half(half)  # 128×128
        half = self.bn_pace_half(half)
        aux_half = self.rlkb_half(half)
        aux_half = self.aux_half(aux_half)
        aux_half = torch.clamp(aux_half, -6, 6) + torch.clamp(aux_qtr, -6, 6)
        half_up = F.interpolate(
            aux_half, scale_factor=2, mode="bilinear", align_corners=True
        )
        logits = torch.cat([half_up, qtr_up, eig_up, sxt_up], dim=1)
        logits = self.head(logits)

        sxt_up = torch.clamp(sxt_up, -6, 6)
        eig_up = torch.clamp(eig_up, -6, 6)
        qtr_up = torch.clamp(qtr_up, -6, 6)
        half_up = torch.clamp(half_up, -6, 6)
        logits = torch.clamp(logits, -6, 6)

        if self.aux:
            return logits, (half_up, qtr_up, eig_up, sxt_up)
        return torch.sigmoid(logits)
