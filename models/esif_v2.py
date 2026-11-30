"""ESIF RGB, spectral and texture feature encoder."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch._dynamo
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_
from torch import Tensor, nn
from torchvision.ops import StochasticDepth
from torchvision.ops.misc import Conv2dNormActivation, SqueezeExcitation
from torchvision.utils import _log_api_usage_once

try:
    # timm ≥ 0.6.13
    from timm.models.layers.helpers import to_2tuple
except ImportError:
    try:
        # timm 0.4–0.6
        from timm.layers.helpers import to_2tuple
    except ImportError:
        # fallback if neither location exists
        def to_2tuple(x):
            return (x, x) if isinstance(x, int) else tuple(x)


from timm.models.registry import register_model

# _make_divisible
try:
    # timm ≥0.6.13
    from timm.models.layers.helpers import _make_divisible
except ImportError:
    try:
        # timm 0.4–0.6.x
        from timm.layers.helpers import _make_divisible
    except ImportError:
        # fallback implementation
        def _make_divisible(v, divisor, min_value=None):
            if min_value is None:
                min_value = divisor
            new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v


# handle_legacy_interface
try:
    # timm ≥0.6.x
    from timm.models._model_config import handle_legacy_interface
except ImportError:
    try:
        # older timm
        from timm.models.registry import handle_legacy_interface
    except ImportError:
        # no-op stub
        def handle_legacy_interface(*args, **kwargs):
            def decorator(fn):
                return fn

            return decorator


__all__ = ["ESIF", "esifv2"]

################################################################################
#                                LKA blocks                                 #
################################################################################
class GELUWithInplace(nn.Module):
    def __init__(self, inplace: bool = False, *args, **kwargs):
        super().__init__()
        # ignore inplace (and any other) args

    def forward(self, x):
        return F.gelu(x)


class DWConv(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class LKAMlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.dw = DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.dw(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class LKA(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(
            dim, dim, 7, stride=1, padding=9, dilation=3, groups=dim
        )
        self.conv1 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        u = x
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)
        return u * attn


class LKAAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj_1 = nn.Conv2d(dim, dim, 1)
        self.act = nn.GELU()
        self.spatial = LKA(dim)
        self.proj_2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.proj_1(x)
        x = self.act(x)
        x = self.spatial(x)
        x = self.proj_2(x)
        return x + shortcut


class LKABlock(nn.Module):
    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = LKAAttention(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = LKAMlp(dim, mlp_ratio, drop)
        layer_scale = 1e-2
        self.ls1 = nn.Parameter(torch.ones(dim) * layer_scale)
        self.ls2 = nn.Parameter(torch.ones(dim) * layer_scale)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.ls1.view(1, -1, 1, 1) * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.ls2.view(1, -1, 1, 1) * self.mlp(self.norm2(x)))
        return x


################################################################################
#                               SpectFormer Modules                              #
################################################################################
class PatchEmbedS(nn.Module):
    """
    2D Image to Patch Embedding with dynamic positional embedding interpolation.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size

        # Calculate the number of patches for the original image size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        # The convolution layer that projects the image into patches
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        # The learnable positional embedding, initialized for the original 224x224 size
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape

        # Project the image into patches (embedding)
        # Shape: [B, embed_dim, H_patches, W_patches]
        x = self.proj(x)

        # --- FIX: Interpolate positional embedding if input size is different ---
        if (H, W) != self.img_size:
            # Get the new grid size
            new_grid_size = (H // self.patch_size[0], W // self.patch_size[1])

            # Reshape the positional embedding to a 2D grid for interpolation
            # Shape: [1, num_patches, embed_dim] -> [1, grid_h, grid_w, embed_dim]
            pos_embed_reshaped = self.pos_embed.reshape(
                1, self.grid_size[0], self.grid_size[1], -1
            )
            # Permute to [1, embed_dim, grid_h, grid_w] for F.interpolate
            pos_embed_reshaped = pos_embed_reshaped.permute(0, 3, 1, 2)

            # Interpolate to the new grid size
            pos_embed_resized = F.interpolate(
                pos_embed_reshaped,
                size=new_grid_size,
                mode="bicubic",  # Bicubic is a common choice for high-quality interpolation
                align_corners=False,
            )

            # Flatten the resized embedding back to the sequence format
            # Shape: [1, embed_dim, new_grid_h, new_grid_w] -> [1, new_num_patches, embed_dim]
            pos_embed_final = pos_embed_resized.permute(0, 2, 3, 1).flatten(1, 2)
        else:
            # Use the original positional embedding if sizes match
            pos_embed_final = self.pos_embed

        # Flatten the patch embedding to a sequence and add the positional embedding
        # Shape: [B, embed_dim, H_patches, W_patches] -> [B, num_patches, embed_dim]
        x = x.flatten(2).transpose(1, 2)
        x = x + pos_embed_final

        return x


class Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# @disable
def _complex_filter(x_fft, final_weight):
    return x_fft * torch.view_as_complex(final_weight)


class SpectralGatingNetwork(nn.Module):
    """
    Spectral Gating Network with dynamic interpolation of frequency-domain weights.
    """

    def __init__(self, dim: int, h: int, w: int):
        super().__init__()
        # Store the original spatial dimensions from pretraining
        self.h = h
        self.w = w

        self.weight = nn.Parameter(
            torch.randn(h, w, dim, 2, dtype=torch.float32) * 0.02
        )

    def forward(
        self, x: Tensor, spatial_size: Optional[Tuple[int, int]] = None
    ) -> Tensor:
        B, N, C = x.shape

        if spatial_size:
            a, b = spatial_size
        else:
            side_len = int(math.sqrt(N))
            a, b = side_len, side_len

        # Reshape the input sequence to a 2D feature map
        x_spatial = x.view(B, a, b, C)

        # Transform to the frequency domain using Real FFT
        x_fft = torch.fft.rfft2(x_spatial.to(torch.float32), dim=(1, 2), norm="ortho")
        # Current frequency domain shape: [B, a, b//2 + 1, C]

        # Get the current weight
        current_weight = self.weight

        # --- FIX: Interpolate frequency weights if input size is different ---
        # Get the spatial dimensions of the input in the frequency domain
        a_fft, b_fft = x_fft.shape[1], x_fft.shape[2]

        # Get the expected dimensions of the weights from pretraining
        h_fft, w_fft = self.h, self.w // 2 + 1

        # Check if the current feature map size differs from the pretraining size
        if h_fft != a_fft or w_fft != b_fft:
            # To interpolate, we treat the real and imaginary parts as channels.
            # Permute to shape: [dim, 2, h, w_fft]
            weight_reshaped = current_weight.permute(2, 3, 0, 1)

            # Interpolate the weights to match the input's frequency domain size
            weight_resized = F.interpolate(
                weight_reshaped,
                size=(a_fft, b_fft),  # target size
                mode="bicubic",
                align_corners=False,
            )

            # Permute back to the original layout: [a_fft, b_fft, dim, 2]
            final_weight = weight_resized.permute(2, 3, 0, 1).contiguous()
        else:
            # If sizes match, no interpolation is needed
            final_weight = current_weight

        # Perform the element-wise multiplication in the frequency domain.
        # The weight tensor is viewed as a complex number to match the FFT output.
        x_filtered = _complex_filter(x_fft, final_weight)

        # Transform back to the spatial domain using Inverse Real FFT
        x_out = torch.fft.irfft2(x_filtered, s=(a, b), dim=(1, 2), norm="ortho")

        # Reshape back to the original sequence format
        return x_out.reshape(B, N, C)


class SpectBlock(nn.Module):
    def __init__(
        self, dim: int, mlp_ratio: float, drop: float, drop_path: float, h: int, w: int
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.filter = SpectralGatingNetwork(dim, h, w)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio, drop)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.mlp(self.norm2(self.filter(self.norm1(x)))))
        return x


################################################################################
#                      InceptionFormer Modules                         #
################################################################################
class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=224,
        kernel_size=16,
        stride=16,
        padding=0,
        in_chans=3,
        embed_dim=768,
    ):
        super().__init__()
        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride)
        padding = to_2tuple(padding)
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.norm = nn.BatchNorm2d(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)
        return x


class HighMixer(nn.Module):
    def __init__(self, dim: int, drop: float = 0.0, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.cnn_in = dim // 2
        self.pool_in = dim // 2
        self.cnn_dim = self.cnn_in * 2
        self.pool_dim = self.pool_in * 2
        self.drop = nn.Dropout2d(drop)
        self.conv1 = nn.Conv2d(self.cnn_in, self.cnn_dim, 1, bias=False)
        self.proj1 = nn.Conv2d(
            self.cnn_dim,
            self.cnn_dim,
            kernel_size,
            stride,
            padding,
            groups=self.cnn_dim,
            bias=False,
        )
        self.mid_gelu1 = nn.GELU()
        self.maxpool = nn.MaxPool2d(kernel_size, stride=stride, padding=padding)
        self.proj2 = nn.Conv2d(self.pool_in, self.pool_dim, 1)
        self.mid_gelu2 = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        cx = x[:, : self.cnn_in].contiguous()
        cx = self.conv1(cx)
        cx = self.proj1(cx)
        cx = self.mid_gelu1(cx)
        px = x[:, self.cnn_in :].contiguous()
        px = self.maxpool(px)
        px = self.proj2(px)
        px = self.mid_gelu2(px)
        out = torch.cat((cx, px), dim=1)
        return self.drop(out)


class LowMixer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        pool_size: int = 2,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dim = dim
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.pool = (
            nn.AvgPool2d(pool_size, stride=pool_size)
            if pool_size > 1
            else nn.Identity()
        )
        self.uppool = (
            nn.Upsample(scale_factor=pool_size) if pool_size > 1 else nn.Identity()
        )

    def _att(self, q, k, v, B, N, C):
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(2, 3).reshape(B, C, N)
        return x

    def forward(self, x: Tensor) -> Tensor:
        B, _, _, _ = x.shape
        xa = self.pool(x)
        xa = xa.permute(0, 2, 3, 1).view(B, -1, self.dim)
        B, N, C = xa.shape
        qkv = (
            self.qkv(xa)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        xa = self._att(q, k, v, B, N, C)
        xa = xa.view(B, C, int(math.sqrt(N)), int(math.sqrt(N)))
        xa = self.uppool(xa)
        return xa


class Mixer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        attention_head: int = 1,
        pool_size: int = 2,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.low_dim = attention_head * self.head_dim
        self.high_dim = dim - self.low_dim
        self.high_mixer = HighMixer(self.high_dim, drop=attn_drop)
        self.low_mixer = LowMixer(
            self.low_dim,
            num_heads=attention_head,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            pool_size=pool_size,
        )
        self.conv_fuse = nn.Conv2d(
            self.low_dim + self.high_dim * 2,
            self.low_dim + self.high_dim * 2,
            3,
            1,
            1,
            groups=self.low_dim + self.high_dim * 2,
            bias=False,
        )
        self.proj = nn.Conv2d(self.low_dim + self.high_dim * 2, dim, 1)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor) -> Tensor:
        B, H, W, C = x.shape
        x = x.permute(0, 3, 1, 2)
        hx = self.high_mixer(x[:, : self.high_dim])
        lx = self.low_mixer(x[:, self.high_dim :])
        x = torch.cat((hx, lx), dim=1)
        x = x + self.conv_fuse(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        return x


class IncBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer=nn.LayerNorm,
        attention_head: int = 1,
        pool_size: int = 2,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-5,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Mixer(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            attention_head=attention_head,
            pool_size=pool_size,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, mlp_ratio, drop)
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.ls1 = nn.Parameter(layer_scale_init_value * torch.ones(dim))
            self.ls2 = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        if self.use_layer_scale:
            x = x + self.drop_path(self.ls1 * self.attn(self.norm1(x)))
            x = x + self.drop_path(self.ls2 * self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


################################################################################
#                         EfficientNet MBConv Modules                      #
################################################################################
@dataclass
class _MBConvConfig:
    expand_ratio: float
    kernel: int
    stride: int
    input_channels: int
    out_channels: int
    num_layers: int
    block: Callable[..., nn.Module]

    @staticmethod
    def adjust_channels(
        ch: int, width_mult: float, min_val: Optional[int] = None
    ) -> int:
        return _make_divisible(ch * width_mult, 8, min_val)


class MBConvConfig(_MBConvConfig):
    def __init__(
        self,
        expand_ratio,
        kernel,
        stride,
        input_ch,
        out_ch,
        num_layers,
        width_mult=1.0,
        depth_mult=1.0,
        block: Optional[Callable[..., nn.Module]] = None,
    ):
        input_ch = self.adjust_channels(input_ch, width_mult)
        out_ch = self.adjust_channels(out_ch, width_mult)
        num_layers = self.adjust_depth(num_layers, depth_mult)
        if block is None:
            block = MBConv
        super().__init__(
            expand_ratio, kernel, stride, input_ch, out_ch, num_layers, block
        )

    @staticmethod
    def adjust_depth(n: int, d: float) -> int:
        return int(math.ceil(n * d))


class MBConv(nn.Module):
    def __init__(
        self,
        cnf: MBConvConfig,
        sd_prob: float,
        norm_layer: Callable[..., nn.Module],
        se_layer: Callable[..., nn.Module] = SqueezeExcitation,
        drop: float = 0.0,
    ):
        super().__init__()
        if not (1 <= cnf.stride <= 2):
            raise ValueError("illegal stride")
        self.use_res = cnf.stride == 1 and cnf.input_channels == cnf.out_channels
        # act = nn.SiLU
        act = GELUWithInplace
        expanded = cnf.adjust_channels(cnf.input_channels, cnf.expand_ratio)
        layers = []
        if expanded != cnf.input_channels:
            layers.append(
                Conv2dNormActivation(
                    cnf.input_channels,
                    expanded,
                    1,
                    norm_layer=norm_layer,
                    activation_layer=act,
                )
            )
        layers.append(
            Conv2dNormActivation(
                expanded,
                expanded,
                cnf.kernel,
                stride=cnf.stride,
                groups=expanded,
                norm_layer=norm_layer,
                activation_layer=act,
            )
        )
        squeeze = max(1, cnf.input_channels // 4)
        # layers.append(se_layer(expanded, squeeze, activation=partial(nn.SiLU,inplace=False)))
        layers.append(
            se_layer(
                expanded, squeeze, activation=partial(GELUWithInplace, inplace=False)
            )
        )
        layers.append(
            Conv2dNormActivation(
                expanded,
                cnf.out_channels,
                1,
                norm_layer=norm_layer,
                activation_layer=None,
            )
        )
        self.block = nn.Sequential(*layers)
        self.sd = StochasticDepth(sd_prob, "row")
        self.drop = nn.Dropout2d(drop)

    def forward(self, x: Tensor) -> Tensor:
        res = self.block(x)
        if self.use_res:
            res = self.drop(res)
            res = self.sd(res) + x
        return res


################################################################################
#                         Texture Feature Module                               #
################################################################################
class TextureFeatures(nn.Module):
    def __init__(
        self, k1, k2, in_ch, mid_ch, out_ch, s1, s2, sd_prob, drop: float = 0.0
    ):
        super().__init__()
        self.pre = Conv2dNormActivation(
            in_ch,
            mid_ch * 2,
            1,
            norm_layer=nn.BatchNorm2d,
            activation_layer=GELUWithInplace,
        )
        # activation_layer=nn.SiLU)
        depth = Conv2dNormActivation(
            mid_ch * 2, mid_ch * 2, k1, s1, groups=mid_ch, padding=1
        )
        point = Conv2dNormActivation(mid_ch * 2, mid_ch, 1, padding=1)
        self.depthwise_point = nn.Sequential(depth, point)
        self.norm = nn.BatchNorm2d(mid_ch)
        # self.act = nn.SiLU(inplace=False)
        self.act = GELUWithInplace()
        self.drop = nn.Dropout2d(drop)
        self.pool = nn.AvgPool2d(2, 2)
        self.mb = MBConv(
            MBConvConfig(6, k2, s2, mid_ch, out_ch, 1),
            sd_prob,
            nn.BatchNorm2d,
            SqueezeExcitation,
            drop=drop,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.pre(x)
        x = self.act(self.norm(self.depthwise_point(x)))
        x = self.drop(x)
        x = self.pool(x)
        x = self.mb(x)
        return x


################################################################################
#                                 ESIF Model                                   #
################################################################################
class ESIF(nn.Module):
    """Encode an RGB image and its three-channel GLCM texture map."""

    def __init__(
        self,
        inverted_residual_setting: Sequence[MBConvConfig],
        drop1: float,
        drop2: float,
        num_classes: int = 1000,
        sd_prob: float = 0.2,
        norm_layer: Callable[..., nn.Module] = None,
    ):
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        _log_api_usage_once(self)
        # Texture branch
        self.tex_down = Conv2dNormActivation(
            3, 32, 3, 2, norm_layer=norm_layer, activation_layer=GELUWithInplace
        )
        # activation_layer=nn.SiLU)
        self.tex_stage1 = TextureFeatures(
            5, 3, 32, 16, 24, 1, 1, sd_prob=0.0833, drop=drop1
        )
        self.tex_stage2 = TextureFeatures(
            5, 3, 24, 48, 80, 1, 1, sd_prob=0.166, drop=drop1
        )
        self.tex_lka1 = LKABlock(24, drop=drop1)
        self.tex_lka2 = LKABlock(80, drop=drop1)
        self.tex_pool2 = nn.AvgPool2d(2, 2)
        # CNN branch
        self.stem = Conv2dNormActivation(
            3, 32, 3, 2, norm_layer=norm_layer, activation_layer=GELUWithInplace
        )
        # activation_layer=nn.SiLU)
        mb_stages = []
        total = sum(c.num_layers for c in inverted_residual_setting)
        idx = 0
        for cnf in inverted_residual_setting:
            stage = []
            for _ in range(cnf.num_layers):
                conf = copy.copy(cnf)
                if stage:
                    conf.input_channels = conf.out_channels
                    conf.stride = 1
                stage.append(
                    conf.block(conf, sd_prob * idx / total, norm_layer, drop=drop1)
                )
                idx += 1
            mb_stages.append(nn.Sequential(*stage))
        self.mbconv_stages = nn.ModuleList(mb_stages)
        # SpectFormer branch
        self.embed_dim0 = 24
        patch0 = 4
        img0 = 224
        h0 = img0 // patch0
        w0 = h0 // 2 + 1
        self.patch_embed0 = PatchEmbedS(img0, patch0, 3, self.embed_dim0)
        self.Spec0 = SpectBlock(
            self.embed_dim0, mlp_ratio=4.0, drop=drop2, drop_path=drop2, h=h0, w=w0
        )
        self.LKA0 = LKABlock(self.embed_dim0, drop=drop1)
        self.norms0 = nn.LayerNorm(self.embed_dim0)
        img1 = img0 // patch0
        patch1 = 4
        self.embed_dim = 80
        h1 = img1 // patch1
        w1 = h1 // 2 + 1
        self.patch_embed1 = PatchEmbedS(img1, patch1, self.embed_dim0, self.embed_dim)
        self.Spec1 = SpectBlock(
            self.embed_dim, mlp_ratio=4.0, drop=drop2, drop_path=drop2, h=h1, w=w1
        )
        self.LKA1 = LKABlock(self.embed_dim, drop=drop1)
        self.norms1 = nn.LayerNorm(self.embed_dim)
        # Fusion norm
        self.fusion_norm = nn.LayerNorm(240)
        # Remaining MBConv stages 4 & 5
        self.remaining_stages = nn.ModuleList(self.mbconv_stages[4:])
        # InceptionFormer tail

        attention_heads = [1] * 3 + [3] * 3 + [7] * 4 + [9] * 5 + [11] * 3
        depths = [3, 3, 9, 3]
        st4_idx = sum(depths[:3])
        depth = sum(depths)

        self.patch_embed4 = PatchEmbed(
            kernel_size=3, stride=2, padding=1, in_chans=320, embed_dim=384
        )
        self.num_patches4 = 7
        self.pos_embed4 = nn.Parameter(
            torch.zeros(1, self.num_patches4, self.num_patches4, 384)
        )

        self.blocks4 = nn.Sequential(
            *[
                IncBlock(
                    384,
                    num_heads=12,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    drop=drop2,
                    attn_drop=drop2,
                    drop_path=drop2,
                    norm_layer=nn.LayerNorm,
                    attention_head=attention_heads[i],
                    pool_size=1,
                )
                for i in range(st4_idx, depth)
            ]
        )

        self.lastconv_layer = Conv2dNormActivation(
            384, 1536, 1, norm_layer=norm_layer, activation_layer=GELUWithInplace
        )
        # activation_layer=nn.SiLU)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(drop1), nn.Linear(1536, num_classes))

    # ---- helper ----
    def _get_pos_embed(self, pos, num_def, H, W):
        if H * W == num_def * num_def:
            return pos
        else:
            return F.interpolate(
                pos.permute(0, 3, 1, 2), size=(H, W), mode="bilinear"
            ).permute(0, 2, 3, 1)

    # ---- forward ----
    def forward(self, x: Tensor) -> Tensor:
        rgb = x[:, :3]
        tex = x[:, 3:6]
        # Texture
        tex = torch.clamp(tex, -10000.0, 10000.0)
        tex = self.tex_down(tex)
        tex = self.tex_lka1(self.tex_stage1(tex))
        tex = self.tex_lka2(self.tex_stage2(self.tex_pool2(tex)))
        # CNN first 4 stages
        cnn = self.stem(rgb)
        for i in range(4):
            cnn = self.mbconv_stages[i](cnn)
        # Spect
        B, C, H, W = x.shape
        h0, w0 = H // 4, W // 4
        s = self.patch_embed0(rgb)
        s = self.Spec0(s)
        s = s.transpose(1, 2).reshape(B, self.embed_dim0, h0, w0)
        s = self.LKA0(s)
        s_flat = s.flatten(2).transpose(1, 2)
        s_norm = self.norms0(s_flat).transpose(1, 2).reshape(B, self.embed_dim0, h0, w0)
        h1, w1 = h0 // 4, w0 // 4
        s = self.patch_embed1(s_norm)
        s = self.Spec1(s)
        s = s.transpose(1, 2).reshape(B, self.embed_dim, h1, w1)
        s = self.LKA1(s)
        s_flat = s.flatten(2).transpose(1, 2)
        s = self.norms1(s_flat).transpose(1, 2).reshape(B, self.embed_dim, h1, w1)
        # Fusion
        x_fused = torch.cat([cnn, tex, s], dim=1)
        B, C, H, W = x_fused.shape
        x_reshaped = x_fused.flatten(2).transpose(1, 2)
        x_normed = self.fusion_norm(x_reshaped)
        x_fused = x_normed.transpose(1, 2).reshape(B, C, H, W)
        for stage in self.remaining_stages:
            x_fused = stage(x_fused)
        # InceptionFormer tail
        x_token = self.patch_embed4(x_fused)
        B, H, W, C = x_token.shape
        x_token = x_token + self._get_pos_embed(
            self.pos_embed4, self.num_patches4, H, W
        )
        x_token = self.blocks4(x_token)
        x_token = x_token.permute(0, 3, 1, 2)
        x_token = self.lastconv_layer(x_token)
        x_token = self.avgpool(x_token).flatten(1)
        x_token = self.classifier(x_token)
        return x_token


################################################################################
#                     Public factory & pretrained weights                      #
################################################################################

_ESIF_v2_URL = ""


def _esif_conf():
    cnf = partial(MBConvConfig)
    return [
        cnf(1, 3, 1, 32, 16, 1),
        cnf(6, 3, 2, 16, 24, 2),
        cnf(6, 5, 2, 24, 40, 2),
        cnf(6, 3, 2, 40, 80, 3),
        cnf(6, 5, 1, 240, 112, 3),
        cnf(6, 3, 1, 112, 320, 1),
    ]


@register_model
@register_model
def esifv2(pretrained: bool = False, progress: bool = True, **kwargs):
    # ────────────────────────────
    # Drop timm internals this model doesn't use
    # ────────────────────────────
    for _k in (
        "pretrained_cfg",
        "pretrained_cfg_overlay",
        "cache_dir",
        "in_chans",
        "drop1",
        "drop2",
        "bn_tf",
    ):
        kwargs.pop(_k, None)
    # ────────────────────────────
    # Build the ESIF architecture
    # ────────────────────────────
    model = ESIF(_esif_conf(), drop1=0.1, drop2=0.2, **kwargs)

    # ────────────────────────────
    # Load ImageNet weights if requested
    # ────────────────────────────
    if pretrained:
        from torch.hub import load_state_dict_from_url

        state_dict = load_state_dict_from_url("", progress=progress)
        model.load_state_dict(state_dict)
    return model
