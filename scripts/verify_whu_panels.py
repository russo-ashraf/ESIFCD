#!/usr/bin/env python3
"""Check WHU-CD prediction panels against their original images and labels."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

PANEL_GAP = 20


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def check_panel(panel, split_root, names):
    index = int(panel.stem.removeprefix("sample_"))
    name = names[index]
    inputs = [read_rgb(split_root / folder / name) for folder in ("A", "B", "label")]
    height, width = inputs[0].shape[:2]
    sheet = read_rgb(panel)
    if sheet.shape != (height + 24, width * 5 + PANEL_GAP * 4, 3):
        raise ValueError(f"Unexpected panel size: {panel}")
    columns = []
    for column in range(5):
        left = column * (width + PANEL_GAP)
        columns.append(sheet[24:, left : left + width])
        if column < 4:
            gutter = sheet[:, left + width : left + width + PANEL_GAP]
            if not np.all(gutter == 255):
                raise ValueError(f"Expected a white gap after column {column + 1}: {panel}")
    before, after, mask, prediction, error_map = columns
    for shown, expected in zip((before, after, mask), inputs):
        np.testing.assert_array_equal(shown, expected, err_msg=str(panel))
    if not np.isin(prediction, [0, 255]).all() or not np.all(
        prediction == prediction[..., :1]
    ):
        raise ValueError(f"Prediction mask is not binary RGB: {panel}")
    gt, pred = mask[..., 0] == 255, prediction[..., 0] == 255
    categories = {
        "tp": (gt & pred, (0, 255, 0)),
        "tn": (~gt & ~pred, (0, 0, 0)),
        "fp": (~gt & pred, (255, 255, 0)),
        "fn": (gt & ~pred, (255, 0, 0)),
    }
    counts = {"sample_index": index, "source_file": name, "panel": panel.name}
    for label, (pixels, color) in categories.items():
        np.testing.assert_array_equal(
            np.all(error_map == color, axis=-1), pixels, err_msg=f"{panel}: {label}"
        )
        counts[label] = int(pixels.sum())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="WHU-CD test split")
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extensions = {".png", ".jpg", ".jpeg"}
    names = sorted(
        file.name
        for file in (args.data / "A").iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    )
    panels = sorted(args.panels.glob("sample_*.png"))
    if not panels:
        parser.error("No sample_*.png files found")
    rows = [check_panel(panel, args.data, names) for panel in panels]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    totals = {key: sum(row[key] for row in rows) for key in ("tp", "tn", "fp", "fn")}
    print(
        f"Verified {len(rows)} panels against their source files. Pixel counts: {totals}"
    )


if __name__ == "__main__":
    main()
