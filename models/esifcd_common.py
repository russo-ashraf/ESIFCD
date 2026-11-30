"""Layers and feature adapters shared by all checkpoint revisions."""

import torch
from torch import nn
from torch.nn import functional as F


class ESIFGLCMWrapper(nn.Module):
    """Wraps an ESIF model (6‑channel input) with a frozen GLCM generator."""

    def __init__(self, esif_base: nn.Module, glcm_model: nn.Module):
        super().__init__()
        self.esif = esif_base
        self.glcm = glcm_model.eval()  # freeze
        for p in self.glcm.parameters():
            p.requires_grad = False

    def forward(self, x):
        # This forward is used for single-image tasks like ImageNet pretraining.
        # It's kept for compatibility with pretrained weights.
        with torch.no_grad():
            tex = self.glcm(x)
        x6 = torch.cat([x, tex], dim=1)
        return self.esif(x6)

    def encode_branches(self, x):
        """Return the encoder features and generated texture for one RGB image."""
        # x: B, 3, H, W
        with torch.no_grad():
            tex = self.glcm(x)  # B, 3, H, W
        x6 = torch.cat([x, tex], dim=1)  # B, 6, H, W
        return (*self.esif.encode_branches(x6), tex)


def unpack_backbone(backbone, x):
    out = backbone(x)
    if isinstance(out, tuple):
        logits, aux = out
    else:
        logits, aux = out, ()
    return logits, aux


class MetaCNNGate(nn.Module):
    """Learn a per-pixel mixture of the primary and auxiliary logit maps."""

    def __init__(self, backbone, C=32):
        super().__init__()
        self.backbone = backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        Hh = 1 + (4 if backbone.aux else 0)

        self.fe = nn.Sequential(  # small feature extractor
            nn.Conv2d(Hh, C, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, C, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.w_head = nn.Conv2d(C, Hh, 1, bias=True)  # per-head weights logits

    def forward(self, x):
        logits, aux = unpack_backbone(self.backbone, x)
        heads = [logits, *aux]  # [B, Hh, H, W]

        # Clamp inputs for fp16 safety (preserve logit semantics)
        stack = torch.cat(heads, dim=1)  # (B,Hh,H,W)
        stack = torch.clamp(stack, -6, 6)

        h = self.fe(stack)
        w_logits = self.w_head(h)  # (B,Hh,H,W)
        w = torch.softmax(w_logits, dim=1)  # weights sum to 1 per pixel

        # Combine the bounded logits with the per-pixel head weights.
        out = (w * stack).sum(dim=1, keepdim=True)  # (B,1,H,W)
        return out


def add_encode_branches(esif_model: nn.Module):
    """Expose the intermediate features in the decoder's expected order."""
    hooks = {}

    def _save(name):
        def fn(module, inp, out):
            hooks[name] = out

        return fn

    esif_model.stem.register_forward_hook(_save("cnn_stem"))
    esif_model.mbconv_stages[1].register_forward_hook(_save("cnn2"))
    esif_model.mbconv_stages[2].register_forward_hook(_save("cnn3"))
    esif_model.mbconv_stages[3].register_forward_hook(_save("cnn4"))
    esif_model.LKA0.register_forward_hook(_save("spect1"))
    esif_model.LKA1.register_forward_hook(_save("spect2"))
    esif_model.tex_lka1.register_forward_hook(_save("tex1"))
    esif_model.tex_lka2.register_forward_hook(_save("tex2"))
    esif_model.fusion_norm.register_forward_hook(_save("fuse"))
    esif_model.blocks4.register_forward_hook(_save("incf"))
    esif_model.lastconv_layer.register_forward_hook(_save("last_conv"))

    def encode_branches(x):
        hooks.clear()
        _ = esif_model(x)
        return (
            hooks["cnn_stem"],
            hooks["cnn2"],
            hooks["cnn3"],
            hooks["cnn4"],
            hooks["spect1"],
            hooks["spect2"],
            hooks["tex1"],
            hooks["tex2"],
            hooks["fuse"],
            hooks["incf"],
            hooks["last_conv"],
        )

    esif_model.encode_branches = encode_branches
    return esif_model


def SDH(in_channels: int) -> nn.Module:
    """Project a stage's difference features to a one-channel change map."""
    return nn.Sequential(nn.Conv2d(in_channels, 1, kernel_size=3, padding=1),)


def pooled_mask(mask: torch.Tensor, stride: int) -> torch.Tensor:
    """
    Down-sample a binary H×W mask to H/stride × W/stride
    using max-pool so any positive pixel survives.
    Assumes mask is shape (B,1,H,W) in {0,1}.
    """
    if stride == 1:
        return mask  # full-res
    # If H or W not divisible by stride, pad with zeros (background)
    pad_h = (stride - mask.shape[-2] % stride) % stride
    pad_w = (stride - mask.shape[-1] % stride) % stride
    mask_padded = F.pad(mask, (0, pad_w, 0, pad_h), mode="constant", value=0)
    return F.max_pool2d(mask_padded, kernel_size=stride, stride=stride)


class GlobalLocalFuse(nn.Module):
    def __init__(self, backbone):
        """
        backbone:        ESIFCD (or similar) that returns (logits, aux_tuple)
        aux_heads:       number of aux heads (so total Hh = 1 + aux_heads)
        """
        super().__init__()
        self.backbone = backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        Hh = 1 + (4 if backbone.aux else 0)

        self.global_mlp = nn.Sequential(
            nn.Linear(Hh, 32), nn.ReLU(inplace=True), nn.Linear(32, Hh)
        )

        self.gl_fuse = nn.Sequential(
            nn.Conv2d(Hh, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x):
        logits, aux = unpack_backbone(self.backbone, x)
        head_list = [logits] + list(aux)

        # compute per-head avg confidence
        P = torch.stack([torch.sigmoid(h.squeeze(1)) for h in head_list], dim=0)
        conf = P.mean(dim=(2, 3)).transpose(0, 1)
        gw = F.softmax(self.global_mlp(conf), dim=1)

        # reshape for broadcasting to spatial dims
        gw = gw.unsqueeze(-1).unsqueeze(-1)

        maps = [h.squeeze(1) for h in head_list]
        heads = torch.stack(maps, dim=1)
        weighted = heads * gw

        gl_fuse = self.gl_fuse(weighted)
        return gl_fuse
