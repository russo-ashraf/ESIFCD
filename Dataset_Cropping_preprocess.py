"""
Split large images into non-overlapping patches.

If the image dimensions are *not* divisible by `patch_size`, the script
creates padded edge-patches: a blank canvas of size `patch_size × patch_size`
(the same mode as the source image) and pastes the remaining region into
the top-left corner.
"""

import argparse
import math
import os
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def split_image(
    image_path: Path,
    output_base: Path,
    input_base: Path,
    patch_size: int,
    pad_value=0,
    convertPNG: bool = False,
):
    """Split `image_path` into uniform patches and save them under `output_base`.

    Parameters
    ----------
    image_path : Path
        Path to the source image.
    output_base : Path
        Root folder where patches will be written, preserving sub-directory
        structure relative to `input_base`.
    input_base : Path
        The original dataset root – needed to compute the relative subfolder.
    patch_size : int
        Size (pixels) of the square patches.
    pad_value : int or tuple
        Fill value for the blank canvas (defaults to 0 = black).
    """
    img = Image.open(image_path)
    w, h = img.size

    n_cols = math.ceil(w / patch_size)
    n_rows = math.ceil(h / patch_size)

    # Preserve sub-folder layout
    rel_dir = image_path.parent.relative_to(input_base)
    out_dir = output_base / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base_name = image_path.stem
    ext = image_path.suffix
    out_ext = ".png" if convertPNG else ext
    idx = 1

    for row in range(n_rows):
        for col in range(n_cols):
            left = col * patch_size
            upper = row * patch_size
            right = min(left + patch_size, w)
            lower = min(upper + patch_size, h)

            # Crop the valid region
            crop = img.crop((left, upper, right, lower))

            # If we’re on an edge, pad to full patch_size
            if crop.size != (patch_size, patch_size):
                canvas = Image.new(img.mode, (patch_size, patch_size), color=pad_value)
                canvas.paste(crop, (0, 0))  # paste at top-left
                patch = canvas
            else:
                patch = crop

            out_name = f"{base_name}_{idx}{out_ext}"
            if convertPNG:
                patch = patch.convert("RGB")
            patch.save(out_dir / out_name)
            idx += 1


def main():
    parser = argparse.ArgumentParser(
        description="Split large images into non-overlapping patches "
        "with padding for edge tiles."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Root folder containing sub-folders of images.",
    )
    parser.add_argument(
        "--output_dir", type=Path, required=True, help="Where to write cropped patches."
    )
    parser.add_argument(
        "--subfolders",
        nargs="+",
        required=True,
        help="List of sub-folder names under input_dir to process.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=256,
        help="Edge length (pixels) of each square patch.",
    )
    parser.add_argument(
        "--pad_value",
        type=int,
        default=0,
        help="Pixel value used for padding edge patches (default: 0 = black).",
    )
    parser.add_argument(
        "--convertPNG",
        action="store_true",
        help="If set, save all output patches as 8-bit PNG (forcing RGB).",
    )
    args = parser.parse_args()

    valid_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

    for sub in args.subfolders:
        root_folder = args.input_dir / sub
        if not root_folder.exists():
            print(f"Warning: sub-folder '{sub}' does not exist under {args.input_dir}")
            continue

        for dirpath, _, filenames in os.walk(root_folder):
            for fname in filenames:
                if Path(fname).suffix.lower() in valid_exts:
                    img_path = Path(dirpath) / fname
                    try:
                        split_image(
                            img_path,
                            args.output_dir,
                            args.input_dir,
                            args.patch_size,
                            pad_value=args.pad_value,
                            convertPNG=args.convertPNG,
                        )
                    except Exception as e:
                        print(f"Failed to process {img_path}: {e}")


if __name__ == "__main__":
    main()
