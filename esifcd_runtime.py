"""Portable paths and checkpoint-compatible architecture selection."""
from importlib import import_module
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
WEIGHTS = PROJECT / "models" / "weights"
GLCM_CHECKPOINT = PROJECT / "save_results" / "mobilenetv2_glcm_imagenet.pth.tar"

DATASETS = {
    "LEVIRCD": ("LEVIR-CD/LEVIR", "test_256"),
    "LEVIRCD+": ("LEVIR-CD+", "test_256"),
    "CDD": ("CDD", "test"),
    "WHUCD": ("WHU-CD256", "test"),
    "S2Looking": ("S2Looking", "test_256"),
    "SYSUCD": ("SYSU-CD", "test"),
}
META_REVISION = {
    "LEVIRCD": "esifcd3",
    "LEVIRCD+": "esifcd3",
    "S2Looking": "esifcd3",
    "WHUCD": "esifcd4",
    "SYSUCD": "esifcd4",
    "CDD": "esifcd5_cdd",
}
ARCHITECTURES = ("esifcd3", "esifcd4", "esifcd5", "esifcd5_cdd")


def dataset_root(name, override=None):
    return Path(override) if override else PROJECT / "data" / DATASETS[name][0]


def architecture(name, dataset, historical_meta=False):
    if name == "auto":
        name = META_REVISION[dataset] if historical_meta else "esifcd5"
    if name == "esifcd5_cdd":
        from utils.buildingblocks_cdd import PACE

        model = import_module("models.esifcd5")
        model.PACE = PACE
        return model
    if name == "esifcd5":
        from utils.buildingblocks2 import PACE

        model = import_module("models.esifcd5")
        model.PACE = PACE
        return model
    return import_module(f"models.{name}")


def build_detector(args, *, aux, historical_meta=False, **encoder_options):
    """Assemble the selected detector with its RGB and texture encoders."""
    from timm.models import create_model, load_checkpoint
    from torch import nn

    selected = architecture(args.architecture, args.dataset, historical_meta)
    num_classes = encoder_options.pop("num_classes", 1)
    encoder = create_model(
        args.model,
        pretrained=False,
        num_classes=num_classes,
        in_chans=3,
        **encoder_options,
    )
    encoder.avgpool = nn.Identity()
    encoder.classifier = nn.Identity()
    encoder = selected.add_encode_branches(encoder)
    texture = create_model(
        args.glcm_model,
        pretrained=not bool(args.glcm_checkpoint),
        num_classes=3,
        in_chans=3,
    )
    if args.glcm_checkpoint:
        load_checkpoint(texture, args.glcm_checkpoint)
    return selected.ESIFCD(
        selected.ESIFGLCMWrapper(encoder, texture), fusion=args.fusion, aux=aux
    )
