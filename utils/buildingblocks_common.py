"""Feature exchange, difference fusion, and depthwise helpers shared by PACE revisions."""

import torch
from torch import nn
from torch.nn import functional as F


class DWConv(nn.Sequential):
    def __init__(self, cin, cout, ks=3, stride=1, act=True):
        pad = ks // 2
        layers = [
            nn.Conv2d(cin, cin, ks, stride, pad, groups=cin, bias=False),
            LayerNorm2d(cin),
        ]
        if act:
            layers.append(nn.GELU())
        layers.extend([nn.Conv2d(cin, cout, 1, bias=False), LayerNorm2d(cout)])
        if act:
            layers.append(nn.GELU())
        super().__init__(*layers)


class BatchNormDWConv(nn.Sequential):
    def __init__(self, cin, cout, ks=3, stride=1, act=True):
        pad = ks // 2
        layers = [
            nn.Conv2d(cin, cin, ks, stride, pad, groups=cin, bias=False),
            nn.BatchNorm2d(cin),
        ]
        if act:
            layers.append(nn.GELU())
        layers.extend([nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)])
        if act:
            layers.append(nn.GELU())
        super().__init__(*layers)


class LayerNorm2d(nn.Module):
    """Channel‑wise LayerNorm that works on (B,C,H,W) without permute."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        # mean & variance across channel dim only ✅
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).float().pow(2).mean(dim=1, keepdim=True)
        std = torch.sqrt(var + self.eps)
        x_hat = (x - mu) / std.to(x.dtype)
        return self.weight[:, None, None] * x_hat + self.bias[:, None, None]


class CRAM(nn.Module):
    """
    Cross-Resolution Aggregation Module (CRAM) - manual 4-stage implementation
    Scales: half (128×128,C=channels[0]), qtr (64×64,C=channels[1]),
            eig (32×32,C=channels[2]), sxt (16×16,C=channels[3])
    No loops; explicit per-scale ops using one DW-conv + fixed pooling
    Args:
        channels: list of 4 ints [C_half, C_qtr, C_eig, C_sxt]
    """

    def __init__(self, channels):
        super().__init__()
        assert len(channels) == 4, "CRAM requires a list of 4 channel dims"
        c0, c1, c2, c3 = channels
        # Alignment layers: per source→target 1×1 conv + LN
        self.align_00 = nn.Identity()
        self.align_01 = nn.Sequential(nn.Conv2d(c1, c0, 1, bias=False), LayerNorm2d(c0))
        self.align_02 = nn.Sequential(nn.Conv2d(c2, c0, 1, bias=False), LayerNorm2d(c0))
        self.align_03 = nn.Sequential(nn.Conv2d(c3, c0, 1, bias=False), LayerNorm2d(c0))

        self.align_10 = nn.Sequential(nn.Conv2d(c0, c1, 1, bias=False), LayerNorm2d(c1))
        self.align_11 = nn.Identity()
        self.align_12 = nn.Identity()
        self.align_13 = nn.Sequential(nn.Conv2d(c3, c1, 1, bias=False), LayerNorm2d(c1))

        self.align_20 = nn.Sequential(nn.Conv2d(c0, c2, 1, bias=False), LayerNorm2d(c2))
        self.align_21 = nn.Identity()
        self.align_22 = nn.Identity()
        self.align_23 = nn.Sequential(nn.Conv2d(c3, c2, 1, bias=False), LayerNorm2d(c2))

        self.align_30 = nn.Sequential(nn.Conv2d(c0, c3, 1, bias=False), LayerNorm2d(c3))
        self.align_31 = nn.Sequential(nn.Conv2d(c1, c3, 1, bias=False), LayerNorm2d(c3))
        self.align_32 = nn.Sequential(nn.Conv2d(c2, c3, 1, bias=False), LayerNorm2d(c3))
        self.align_33 = nn.Identity()

        # One depth-wise conv per source scale
        self.down0 = nn.Sequential(
            nn.Conv2d(c0, c0, 3, stride=2, padding=1, groups=c0, bias=False),
            LayerNorm2d(c0),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c1, 3, stride=2, padding=1, groups=c1, bias=False),
            LayerNorm2d(c1),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c2, 3, stride=2, padding=1, groups=c2, bias=False),
            LayerNorm2d(c2),
        )

    def forward(self, feats):
        half, qtr, eig, sxt = feats
        c0, c1, c2, c3 = [
            m[0].in_channels if isinstance(m, nn.Sequential) else None
            for m in [self.down0, self.down1, self.down2, None]
        ]

        # -- target: half --
        h0 = half
        h1 = F.interpolate(qtr, size=h0.shape[-2:], mode="nearest")
        h2 = F.interpolate(eig, size=h0.shape[-2:], mode="nearest")
        h3 = F.interpolate(sxt, size=h0.shape[-2:], mode="nearest")
        out_half = (
            self.align_00(h0)
            + self.align_01(h1)
            + self.align_02(h2)
            + self.align_03(h3)
        )

        # -- target: qtr --
        q0 = self.align_10(self.down0(half))
        q1 = qtr
        q2 = F.interpolate(eig, size=q1.shape[-2:], mode="nearest")
        q3 = F.interpolate(sxt, size=q1.shape[-2:], mode="nearest")
        out_qtr = q0 + self.align_11(q1) + self.align_12(q2) + self.align_13(q3)

        # -- target: eig --
        e0 = F.avg_pool2d(self.align_20(self.down0(half)), 2, 2)
        e1 = self.align_21(self.down1(qtr))
        e2 = eig
        e3 = F.interpolate(sxt, size=e2.shape[-2:], mode="nearest")
        out_eig = e0 + e1 + self.align_22(e2) + self.align_23(e3)

        # -- target: sxt --
        s0 = F.avg_pool2d(self.align_30(self.down0(half)), 4, 4)
        s1 = F.avg_pool2d(self.align_31(self.down1(qtr)), 2, 2)
        s2 = self.align_32(self.down2(eig))
        s3 = sxt
        out_sxt = s0 + s1 + s2 + self.align_33(s3)

        return [out_half, out_qtr, out_eig, out_sxt]


class ADFU(nn.Module):
    """
    Adaptive Difference Fusion Unit
    
    Args
    ----
    c       : channel count of each input feature map
    k       : kernel size for depth-wise conv (default 3)
    fusion  : 'sum' | 'gate' | 'attn'
    """

    def __init__(self, c: int, k: int = 3, fusion: str = "attn"):
        super().__init__()
        pad = k // 2
        self.fusion = fusion.lower()

        # ----- learnable diff branch (depthwise-separable conv + GELU) -----
        self.learn = nn.Sequential(
            nn.Conv2d(
                2 * c, 2 * c, k, padding=pad, groups=2 * c, bias=False
            ),  # depthwise
            LayerNorm2d(2 * c),
            nn.GELU(),
            nn.Conv2d(2 * c, c, 1, bias=False),  # pointwise
            LayerNorm2d(c),
            nn.GELU(),
        )

        # ----- fusion heads -----
        if self.fusion == "gate":
            self.gate = nn.Sequential(
                nn.Conv2d(2 * c, c, 1, bias=False), LayerNorm2d(c), nn.GELU()
            )
        elif self.fusion == "attn":
            self.post = nn.Sequential(
                nn.Conv2d(2 * c, c, 1, bias=False), LayerNorm2d(c), nn.GELU()
            )
        elif self.fusion != "sum":
            raise ValueError("fusion must be 'sum', 'gate', or 'attn'")

    def forward(self, a, b):
        # 1) absolute diff
        d_abs = torch.abs(a - b)
        # 2) learned diff
        d_conv = self.learn(torch.cat([a, b], dim=1))

        # 3) fuse
        if self.fusion == "sum":
            return 0.5 * (d_abs + d_conv)

        elif self.fusion == "gate":
            g = torch.sigmoid(self.gate(torch.cat([d_abs, d_conv], 1)))
            return g * d_abs + (1.0 - g) * d_conv

        else:  # 'attn'
            return self.post(torch.cat([d_abs, d_conv], 1))


class ExchangeUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        L = len(channels)
        self.align = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Identity()
                        if i == j
                        else nn.Sequential(
                            nn.Conv2d(channels[j], channels[i], 1, bias=False),
                            LayerNorm2d(channels[i]),
                        )
                        for j in range(L)
                    ]
                )
                for i in range(L)
            ]
        )

    def forward(self, feats):
        outs = []
        for i, fi in enumerate(feats):
            size = fi.shape[-2:]
            acc = 0
            for j, fj in enumerate(feats):
                x = fj
                if j < i:
                    for _ in range(i - j):
                        x = F.avg_pool2d(x, 2, 2)
                elif j > i:
                    x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
                x = self.align[i][j](x)
                acc = acc + x
            outs.append(acc)
        return outs


class TexDiffFusion(nn.Module):
    """
    Fuse three texture diff maps into a single 1×H×W map.
    Inputs
    ------
    diff_tex : (B,  3,256,256)   # original GLCM texture diff
    diff_t1  : (B, 24, 56, 56)   # texture stage-1 diff
    diff_t2  : (B, 80, 14, 14)   # texture stage-2 diff
    Output
    ------
    fused_tex: (B,  1,256,256)   # per-pixel texture gate
    """

    def __init__(self):
        super().__init__()
        # 1×1 projections → single-channel, plus LN+GELU
        self.proj_tex = nn.Sequential(
            nn.Conv2d(3, 1, 1, bias=False), LayerNorm2d(1), nn.GELU()
        )
        self.proj_t1 = nn.Sequential(
            nn.Conv2d(24, 1, 1, bias=False), LayerNorm2d(1), nn.GELU()
        )
        self.proj_t2 = nn.Sequential(
            nn.Conv2d(80, 1, 1, bias=False), LayerNorm2d(1), nn.GELU()
        )

        # Final fusion  (3→1)  + LN (keeps scale stable)
        self.fuse = nn.Sequential(
            nn.Conv2d(3, 1, 1, bias=False), LayerNorm2d(1), nn.GELU()
        )

    def forward(self, diff_tex, diff_t1, diff_t2):
        B, _, H, W = diff_tex.shape  # H=W=256

        # project to 1-channel
        t0 = self.proj_tex(diff_tex)  # (B,1,256,256)

        t1 = self.proj_t1(diff_t1)  # (B,1,56,56)
        t1 = F.interpolate(t1, size=(H, W), mode="bilinear", align_corners=True)

        t2 = self.proj_t2(diff_t2)  # (B,1,14,14)
        t2 = F.interpolate(t2, size=(H, W), mode="bilinear", align_corners=True)

        # concat and fuse
        tex_stack = torch.cat([t0, t1, t2], dim=1)  # (B,3,256,256)
        fused_tex = self.fuse(tex_stack)  # (B,1,256,256)

        return fused_tex
