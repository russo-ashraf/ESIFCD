import itertools
import random
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch.transforms import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset


# -----------------------------------------
# Transform builders
# -----------------------------------------
def get_train_transforms(crop_size):
    normalize = A.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=1.0
    )
    return A.Compose(
        [
            A.RandomCrop(crop_size, crop_size, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.3, border_mode=0
            ),
            A.ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.MotionBlur(p=0.2),
            A.GaussNoise(p=0.2),
            A.Emboss(p=0.2),
            normalize,
            ToTensorV2(),
        ],
        additional_targets={"image0": "image"},
    )


def get_val_transforms(crop_size):
    normalize = A.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=1.0
    )
    transforms = []
    transforms.append(A.RandomCrop(crop_size, crop_size, p=1.0))
    transforms.append(normalize)
    transforms.append(ToTensorV2())
    return A.Compose(transforms, additional_targets={"image0": "image"})


# -----------------------------------------
# CD Datasets
# -----------------------------------------


class CDdataset(Dataset):
    def __init__(self, root, split="train", crop_size=256, mode="train"):
        self.mode = mode
        self.crop_size = crop_size
        self.root = Path(root) / split
        # Gather all png, jpg, jpeg files
        extensions = ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]
        self.files = sorted(
            itertools.chain.from_iterable(
                (self.root / "A").glob(ext) for ext in extensions
            )
        )
        self.augs = (
            get_train_transforms(crop_size)
            if mode == "train"
            else get_val_transforms(crop_size)
        )

    def __len__(self):
        return len(self.files)

    def _open(self, path):
        return np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0

    def __getitem__(self, idx):
        f = self.files[idx]
        img_a = self._open(f)
        img_b = self._open(self.root / "B" / f.name)
        mask = np.array(Image.open(self.root / "label" / f.name).convert("L"))
        # optional channel swap for augmentation randomness
        if self.mode == "train" and random.random() < 0.5:
            img_a, img_b = img_b, img_a
        aug = self.augs(image=img_a, image0=img_b, mask=mask)
        img_a, img_b = aug["image"], aug["image0"]
        combined = torch.cat([img_a, img_b], dim=0)
        mask = aug["mask"].unsqueeze(0).float() / 255.0
        return combined, mask


# -----------------------------------------
# S2Looking CD Dataset
# -----------------------------------------


def load_semantic_label(root, idx):
    """Return a (H, W) mask: 0=unchanged,1=new,2=demolition."""
    l1 = np.array(Image.open(root / "label1" / f"{idx}.png"))
    l2 = np.array(Image.open(root / "label2" / f"{idx}.png"))
    mask = np.zeros(l1.shape[:2], dtype=np.uint8)
    mask[np.any(l1 > 0, axis=-1)] = 1  # new builds
    mask[np.any(l2 > 0, axis=-1)] = 2  # demolitions
    return mask


class S2LookingCD(Dataset):
    def __init__(self, root, split="train", crop_size=256, mode="train", task="binary"):
        self.mode = mode
        self.crop_size = crop_size
        self.task = task
        self.root = Path(root) / split
        self.ids = sorted((self.root / "Image1").glob("*.png"))
        self.augs = (
            get_train_transforms(crop_size)
            if mode == "train"
            else get_val_transforms(crop_size)
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        path = self.ids[i]
        idx = path.stem
        img1 = np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
        img2 = (
            np.array(
                Image.open(self.root / "Image2" / path.name).convert("RGB")
            ).astype(np.float32)
            / 255.0
        )
        if self.task == "binary":
            mask = np.array(Image.open(self.root / "label" / f"{idx}.png").convert("L"))
        else:
            mask = load_semantic_label(self.root, idx)
        if self.mode == "train" and self.task == "binary" and random.random() < 0.5:
            img1, img2 = img2, img1
        aug = self.augs(image=img1, image0=img2, mask=mask)
        img1, img2 = aug["image"], aug["image0"]
        combined = torch.cat([img1, img2], dim=0)
        mask = torch.as_tensor(aug["mask"]).unsqueeze(0)
        if self.task == "binary":
            mask = mask.float() / 255.0
        return combined, mask


def build_dataset(name, root, split, crop_size, mode="val"):
    """Select the dataset's file naming convention and reject empty splits."""
    from esifcd_runtime import dataset_root

    root = dataset_root(name, root)
    dataset_type = S2LookingCD if name == "S2Looking" else CDdataset
    dataset = dataset_type(root, split=split, crop_size=crop_size, mode=mode)
    if not len(dataset):
        raise FileNotFoundError(f"No image pairs in {root / split}")
    return dataset
