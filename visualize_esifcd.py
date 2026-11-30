"""Write ESIFCD prediction panels with the historical TP/FP/FN colors."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
COLORS = {"TP": (0, 255, 0), "TN": (0, 0, 0), "FP": (255, 255, 0), "FN": (255, 0, 0)}
PANEL_GAP = 20


def write_panels(inputs, preds, masks, output_dir, offset):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for index, (pair, prediction, target) in enumerate(
        zip(inputs, preds, masks), offset
    ):
        pair = (
            pair.detach()
            .float()
            .cpu()
            .numpy()
            .reshape(2, 3, *pair.shape[-2:])
            .transpose(0, 2, 3, 1)
        )
        rgb = np.rint(255 * np.clip(pair * STD + MEAN, 0, 1)).astype(np.uint8)
        pred = prediction.squeeze().detach().cpu().numpy() >= 0.5
        gt = target.squeeze().detach().cpu().numpy() >= 0.5
        errors = np.zeros((*gt.shape, 3), dtype=np.uint8)
        errors[pred & gt] = COLORS["TP"]
        errors[pred & ~gt] = COLORS["FP"]
        errors[~pred & gt] = COLORS["FN"]
        images = (*rgb, gt.astype(np.uint8) * 255, pred.astype(np.uint8) * 255, errors)
        titles = ("Time A", "Time B", "Ground truth", "Prediction", "TP / FP / FN")
        height, width = gt.shape
        sheet_width = width * len(images) + PANEL_GAP * (len(images) - 1)
        sheet = Image.new("RGB", (sheet_width, height + 24), "white")
        draw = ImageDraw.Draw(sheet)
        for column, (title, image) in enumerate(zip(titles, images)):
            left = column * (width + PANEL_GAP)
            sheet.paste(Image.fromarray(image).convert("RGB"), (left, 24))
            draw.text((left + 5, 5), title, fill="black")
        sheet.save(output / f"sample_{index:05d}.png")
