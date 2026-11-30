# load_seg_checkpoint.py
from collections import OrderedDict

import torch


def load_partial_segmentation_weights(model, seg_ckpt_path, map_location="cpu"):
    """
    Load only the ESIFCD‐specific layers from a segmentation checkpoint:
      - align_* (align_half, align_qtr, …)
      - cram*   (cram1, cram2, cram3)
      - pace*   (pace_half, pace_qtr, …)
      - rlkb*   (rlkb_sxt, rlkb_eig, …)
      - proj_*  (proj_sxt2eig, proj_qtr2half)
      - aux_*   (aux_sxt, aux_eig, aux_qtr, aux_half, aux_deep)
      - head    (final Conv2d head)
    """

    # 1) load the checkpoint
    ckpt = torch.load(seg_ckpt_path, map_location=map_location)
    state = ckpt.get("state_dict", ckpt)

    # 2) filter to only ESIFCD‐new layers
    prefixes = ("align_", "cram", "pace", "rlkb", "proj_", "aux_", "head")
    seg_sd = OrderedDict((k, v) for k, v in state.items() if k.startswith(prefixes))

    # print(f"Seg-only layers to load ({len(seg_sd)}):")
    # for k, v in seg_sd.items():
    # print(f"  {k} → {tuple(v.shape)}")

    # 3) load, non‐strict so you don’t need to match backbone/diff_*
    res = model.load_state_dict(seg_sd, strict=False)

    print(f"[Seg‐only] loaded {len(seg_sd)} params")
    # if res.missing_keys:
    # print(f"  missing keys: {res.missing_keys}")
    if res.unexpected_keys:
        print(f"  unexpected keys: {res.unexpected_keys}")

    return res.missing_keys, res.unexpected_keys


def load_seg_weights_into_cd(
    cd_model,
    seg_ckpt_path,
    *,
    map_location="cpu",
    verbose=True,
    replicate_first_conv=True,
):
    """
    Load an ESIFSeg checkpoint into an ESIFCD model.
    •  copies every tensor whose *name* exists in ESIFCD *and* whose shape matches
    •  optionally adapts the very first conv (3→6 channels) by weight replication
    •  prints a concise report of what was (or was not) transferred

    Parameters
    ----------
    cd_model : nn.Module
        The freshly-built ESIFCD model.
    seg_ckpt_path : str or Path
        Path to the .pth/.pt checkpoint produced by ESIFSeg training.
    map_location : str
        Where to load the file (default "cpu" – safe for multi-GPU jobs).
    replicate_first_conv : bool
        If True (default) and the only mismatch is 3 vs 6 input channels,
        replicate the 3-channel kernel twice and scale by ½.

    Returns
    -------
    missing : list[str]
        Keys **in the ESIFCD model** that were *not* initialised from the ckpt.
    unexpected : list[str]
        Keys **in the checkpoint** that were *not* used at all.
    """

    ckpt = torch.load(seg_ckpt_path, map_location=map_location)
    seg_state = ckpt.get("state_dict", ckpt)  # both Lightning & bare dict work
    cd_state = cd_model.state_dict()

    # Some runs save with a "module." or "model." prefix – strip it for robustness
    def strip_prefix(k):
        return k.replace("module.", "", 1).replace("model.", "", 1)

    seg_state = {strip_prefix(k): v for k, v in seg_state.items()}

    transfer, skipped_shape, skipped_missing = OrderedDict(), {}, []

    for k, w in seg_state.items():
        if k not in cd_state:
            skipped_missing.append(k)
            continue

        tgt_w = cd_state[k]
        if w.shape == tgt_w.shape:
            transfer[k] = w
            continue

        # --- special-case: 1st conv 3->6 channels ---------------------------
        if (
            replicate_first_conv
            and w.ndim == 4  # conv weight
            and w.shape[0] == tgt_w.shape[0]  # same out_channels
            and w.shape[2:] == tgt_w.shape[2:]  # same kernel size
            and w.shape[1] * 2 == tgt_w.shape[1]  # 3->6
        ):
            new_w = torch.cat([w, w], dim=1) * 0.5
            transfer[k] = new_w.to(tgt_w.dtype)
            if verbose:
                print(f"[adapt] { k }: replicated 3→6 input channels")
        else:
            skipped_shape[k] = (tuple(w.shape), tuple(tgt_w.shape))

    # --- load ----------------------------------------------------------------
    missing, unexpected = cd_model.load_state_dict(transfer, strict=False)

    # --- report --------------------------------------------------------------
    if verbose:
        print("\n==== ESIFSeg → ESIFCD weight transfer report ====")
        print(f"✔  loaded tensors:            {len(transfer):>4}")
        if skipped_shape:
            print(f"⚠  shape-mismatch transfers:  {len(skipped_shape):>4}")
            for k, (src, dst) in skipped_shape.items():
                print(f"   • {k:60} {src} → {dst}")
        if skipped_missing:
            print(f"⚠  ckpt-only keys:           {len(skipped_missing):>4}")
            for k in skipped_missing:
                print(f"   • {k}")
        if missing:
            print(f"⚠  model-only keys (uninit): {len(missing):>4}")
            for k in missing:
                print(f"   • {k}")
        if unexpected:
            print(f"⚠  ckpt-unused keys:         {len(unexpected):>4}")
            for k in unexpected:
                print(f"   • {k}")
        print("==================================================\n")

    return missing, unexpected
