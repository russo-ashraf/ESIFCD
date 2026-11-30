#!/usr/bin/env python3
"""Train the ESIFCD Meta head on top of a base change detector checkpoint."""

import argparse
import csv
import os
from pathlib import Path

import torch
from timm.utils import CheckpointSaver
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, MultiStepLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from checkpoint_utils import average_ema_weights, load_weights
from datasets.CD_Datasets import build_dataset
from esifcd_runtime import (
    ARCHITECTURES,
    DATASETS,
    GLCM_CHECKPOINT,
    PROJECT,
    build_detector,
)
from evaluate_esifcd import evaluate, scores_from_counts
from models.esifcd_common import MetaCNNGate as MetaCNNGate

__all__ = ["MetaCNNGate", "main"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="LEVIRCD")
    parser.add_argument("--data_dir", type=Path)
    parser.add_argument("--model", default="esifv2")
    parser.add_argument("--model_path", type=Path, help="Base ESIFCD checkpoint")
    parser.add_argument("--glcm_model", default="mobilenetv2_glcm")
    parser.add_argument("--glcm_checkpoint", default=str(GLCM_CHECKPOINT))
    parser.add_argument(
        "--architecture", choices=("auto", *ARCHITECTURES), default="auto"
    )
    parser.add_argument("--fusion", choices=("gate", "sum", "attn"), default="attn")
    parser.add_argument("--train_split", help="Override the default training split")
    parser.add_argument("--test_split", help="Override the default test split")
    parser.add_argument("--val_crop", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument(
        "--C", type=int, default=32, help="Hidden width of the Meta head"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dice_weight", type=float, default=2.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--cl", action="store_true", help="Use channels-last memory format"
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--folder", default=str(PROJECT / "runs/meta"), help="Output folder"
    )
    parser.add_argument(
        "--average",
        action="store_true",
        help="Initialize from averaged base EMA weights",
    )
    parser.add_argument(
        "--average-folder", type=Path, help="Location of base checkpoints to average"
    )
    parser.add_argument(
        "--local_rank",
        "--local-rank",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", 0)),
    )
    args = parser.parse_args()
    if not args.model_path and not args.average:
        parser.error("--model_path or --average is required")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    return args


def dice_loss(probabilities, targets, smooth=1e-6):
    """Average soft Dice loss across samples and channels."""
    overlap = 2 * (probabilities * targets).sum(dim=(2, 3)) + smooth
    area = probabilities.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + smooth
    return 1 - (overlap / area).mean()


def train_one_epoch(model, loader, optimizer, scaler, args):
    """Update Meta parameters with the original BCE plus Dice recipe."""
    device = torch.device(args.device)
    # Keep the historical train-mode behavior of normalization buffers.
    # The backbone parameters themselves are frozen by MetaCNNGate.
    model.train()
    tp = fp = fn = total_samples = 0
    total_loss = 0.0
    for inputs, masks in tqdm(loader, desc="train Meta", disable=args.local_rank != 0):
        inputs, masks = inputs.to(device), masks.float().to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=args.amp):
            logits = model(inputs)
            loss = F.binary_cross_entropy_with_logits(logits, masks)
            loss += args.dice_weight * dice_loss(logits.sigmoid(), masks)
        if args.amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        predictions = (logits.detach().sigmoid() >= args.threshold).float().reshape(-1)
        targets = masks.reshape(-1)
        tp += (predictions * targets).sum().item()
        fp += (predictions * (1 - targets)).sum().item()
        fn += ((1 - predictions) * targets).sum().item()
        total_loss += loss.item() * inputs.size(0)
        total_samples += inputs.size(0)

    return (total_loss / total_samples, *scores_from_counts(tp, fp, fn))


def make_scheduler(optimizer, epochs):
    """Warm up for one epoch and decay at quarter-budget intervals."""
    main = MultiStepLR(
        optimizer, milestones=[int(epochs * x) for x in (0.25, 0.5, 0.75)], gamma=0.1
    )
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=1)
    return SequentialLR(optimizer, schedulers=[warmup, main], milestones=[1])


def main():
    args = parse_args()
    args.meta, args.glf = True, False  # The shared evaluator expects logits from Meta.
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = device.type == "cuda"
    test_split = args.test_split or DATASETS[args.dataset][1]
    train_split = args.train_split or (
        "train_256" if DATASETS[args.dataset][1] == "test_256" else "train"
    )
    train_set = build_dataset(
        args.dataset, args.data_dir, train_split, 256, mode="train"
    )
    test_set = build_dataset(args.dataset, args.data_dir, test_split, args.val_crop)
    loader_options = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, **loader_options
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size * 4, **loader_options)

    backbone = build_detector(args, aux=True, historical_meta=True)
    state = (
        average_ema_weights(args.average_folder or args.folder)
        if args.average
        else load_weights(args.model_path)
    )
    backbone.load_state_dict(state, strict=True)
    model = MetaCNNGate(backbone, C=args.C).to(device)
    if args.cl:
        model = model.to(memory_format=torch.channels_last)
    if args.compile:
        model = torch.compile(model, backend="inductor")
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = make_scheduler(optimizer, args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    output = Path(args.folder)
    checkpoints = output / "meta"
    checkpoints.mkdir(parents=True, exist_ok=True)
    saver = CheckpointSaver(
        model=model,
        optimizer=optimizer,
        args=args,
        checkpoint_dir=str(checkpoints),
        recovery_dir=str(checkpoints),
        recovery_prefix="recovery_meta",
        decreasing=False,
        max_history=1,
    )
    with (output / "fusion_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "epoch",
                "method",
                "train_loss",
                "train_prec",
                "train_rec",
                "train_f1",
                "test_prec",
                "test_rec",
                "test_f1",
            ]
        )
        best = (-1.0, 0)
        for epoch in range(1, args.epochs + 1):
            loss, train_p, train_r, train_f1 = train_one_epoch(
                model, train_loader, optimizer, scaler, args
            )
            model.eval()
            test_p, test_r, test_f1, _ = evaluate(
                test_loader, [model], args, args.threshold
            )
            if test_f1 > best[0]:
                best = test_f1, epoch
            print(
                f"Epoch {epoch}/{args.epochs} | Loss {loss:.4f} | "
                f"Train F1 {train_f1*100:.4f}% | Test F1 {test_f1*100:.4f}% | "
                f"Best {best[0]*100:.4f}% at epoch {best[1]}"
            )
            saver.save_checkpoint(epoch=epoch, metric=test_f1)
            scores = (train_p, train_r, train_f1, test_p, test_r, test_f1)
            writer.writerow(
                [epoch, "meta", f"{loss:.4f}", *(f"{x*100:.4f}" for x in scores)]
            )
            stream.flush()
            scheduler.step()


if __name__ == "__main__":
    main()
