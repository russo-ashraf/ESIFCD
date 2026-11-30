"""Load trusted ESIFCD checkpoints and normalize training wrapper keys."""

import re
from argparse import Namespace
from pathlib import Path

import torch


def clean_state_dict(state, remove_pattern=r"\._orig_mod"):
    """Strip DistributedDataParallel and torch.compile prefixes."""
    cleaned = {}
    for key, value in state.items():
        key = re.sub(remove_pattern, "", key)
        while key.startswith(("module.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        if key in cleaned:
            raise ValueError(f"Duplicate checkpoint key after normalization: {key}")
        cleaned[key] = value
    return cleaned


def load_weights(path, *, key="state_dict_ema"):
    """Read a plain state dict or a trusted historical training checkpoint."""
    path = Path(path)
    if path.suffix == ".tar":
        # The research checkpoints include an argparse Namespace with the recipe.
        with torch.serialization.safe_globals([Namespace]):
            values = torch.load(path, map_location="cpu", weights_only=False)
        return clean_state_dict(values[key])
    return clean_state_dict(torch.load(path, map_location="cpu", weights_only=True))


def average_ema_weights_subset(folder_path, filenames, map_location="cpu"):
    """Average a list of EMA checkpoints while holding one checkpoint at a time."""
    if not filenames:
        raise ValueError("At least one EMA checkpoint is required.")
    totals = {}
    for index, filename in enumerate(filenames):
        checkpoint = torch.load(
            Path(folder_path) / filename, map_location=map_location, weights_only=False
        )
        state = clean_state_dict(checkpoint["state_dict_ema"])
        if index == 0:
            totals = {name: tensor.float().clone() for name, tensor in state.items()}
            continue
        if totals.keys() != state.keys():
            raise ValueError(f"EMA checkpoint keys differ in {filename}")
        for name, tensor in state.items():
            totals[name].add_(tensor.float())
    return {name: tensor.div_(len(filenames)) for name, tensor in totals.items()}


def average_ema_weights(folder_path, prefix="checkpoint", map_location="cpu"):
    """Average the matching training checkpoints in a directory."""
    filenames = sorted(path.name for path in Path(folder_path).glob(f"{prefix}*.tar"))
    if not filenames:
        raise FileNotFoundError(f"No {prefix}*.tar checkpoints in {folder_path}")
    return average_ema_weights_subset(folder_path, filenames, map_location)
