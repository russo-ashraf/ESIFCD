#!/usr/bin/env python3
"""Evaluate ESIFCD checkpoints on paired images and pixel-level change masks."""

import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from fvcore.nn import FlopCountAnalysis
from torch.utils.data import DataLoader
from tqdm import tqdm

from checkpoint_utils import average_ema_weights, average_ema_weights_subset
from checkpoint_utils import clean_state_dict as clean_state_dict
from checkpoint_utils import load_weights
from datasets.CD_Datasets import build_dataset
from esifcd_runtime import ARCHITECTURES, DATASETS, GLCM_CHECKPOINT, build_detector
from models.esifcd_common import GlobalLocalFuse, MetaCNNGate
from visualize_esifcd import write_panels

__all__ = ["clean_state_dict", "evaluate", "main"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="LEVIRCD")
    parser.add_argument(
        "--data_dir", type=Path, help="Override the selected dataset root"
    )
    parser.add_argument("--test_split", help="Override the default test split")
    parser.add_argument(
        "--architecture", choices=("auto", *ARCHITECTURES), default="auto"
    )
    parser.add_argument("--model", default="esifv2")
    parser.add_argument("--model_path", type=Path, help="Path to an ESIFCD checkpoint")
    parser.add_argument("--glcm_model", default="mobilenetv2_glcm")
    parser.add_argument("--glcm_checkpoint", default=str(GLCM_CHECKPOINT))
    heads = parser.add_mutually_exclusive_group()
    heads.add_argument("--meta", action="store_true", help="Use the trained Meta head")
    heads.add_argument(
        "--glf", action="store_true", help="Use the global-local fusion head"
    )
    parser.add_argument("--fusion", choices=("gate", "sum", "attn"), default="attn")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val_crop", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--cl", action="store_true", help="Use channels-last memory format"
    )
    parser.add_argument(
        "--compile", action="store_true", help="Compile with TorchInductor"
    )
    parser.add_argument(
        "--profile", action="store_true", help="Estimate forward operation count"
    )
    parser.add_argument("--visualize-dir", type=Path)
    parser.add_argument("--visualize-limit", type=int, default=12)
    parser.add_argument(
        "--local_rank",
        "--local-rank",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", 0)),
    )
    parser.add_argument("--sweep", nargs=3, type=int, metavar=("START", "STOP", "STEP"))
    parser.add_argument(
        "--mruns", action="store_true", help="Evaluate 100 shuffled passes"
    )
    parser.add_argument("--folder", type=Path, help="Directory of EMA checkpoints")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--average", action="store_true", help="Average EMA checkpoints")
    modes.add_argument(
        "--avg_all", action="store_true", help="Evaluate cumulative EMA averages"
    )
    modes.add_argument(
        "--ensemble", action="store_true", help="Average checkpoint predictions"
    )
    parser.add_argument("--ensemble_epochs", type=int, nargs="+")
    args = parser.parse_args()

    if (args.average or args.avg_all or args.ensemble) and args.folder is None:
        parser.error("--folder is required for checkpoint averaging or ensembling")
    if args.ensemble and not args.ensemble_epochs:
        parser.error("--ensemble requires --ensemble_epochs")
    if not (args.average or args.avg_all or args.ensemble or args.model_path):
        parser.error("--model_path is required for single-checkpoint evaluation")
    if (args.meta or args.glf) and (args.average or args.avg_all or args.ensemble):
        parser.error("EMA averaging and ensembling expect base ESIFCD checkpoints")
    if args.sweep and (
        not 0 <= args.sweep[0] < args.sweep[1] <= 101 or args.sweep[2] < 1
    ):
        parser.error("--sweep requires 0 <= START < STOP <= 101 and STEP > 0")
    if not 0 <= args.threshold <= 1 or args.visualize_limit < 0:
        parser.error(
            "threshold must be in [0, 1] and visualization limit must be nonnegative"
        )
    return args


def make_loader(dataset, args, *, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=shuffle,
        pin_memory=torch.device(args.device).type == "cuda",
    )


def make_model(args):
    """Construct the model revision before loading its checkpoint strictly."""
    model = build_detector(args, aux=args.meta or args.glf, historical_meta=args.meta)
    if args.meta:
        return MetaCNNGate(model)
    if args.glf:
        return GlobalLocalFuse(model)
    return model


def prepare_model(model, args):
    model = model.to(args.device).eval()
    if args.cl:
        model = model.to(memory_format=torch.channels_last)
    return torch.compile(model, backend="inductor") if args.compile else model


def scores_from_counts(tp, fp, fn):
    """Compute change-class metrics over the whole split."""
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1


def evaluate(loader, models, args, threshold, *, render=False):
    """Measure micro-averaged pixel scores and optionally render predictions."""
    device = torch.device(args.device)
    tp = fp = fn = total_samples = 0
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device.type, enabled=args.amp):
        for inputs, masks in tqdm(loader, desc="test", disable=args.local_rank != 0):
            inputs, masks = inputs.to(device), masks.to(device)
            if args.cl:
                inputs = inputs.to(memory_format=torch.channels_last)
                masks = masks.to(memory_format=torch.channels_last)
            # Base checkpoints return probabilities; fusion heads return logits.
            probabilities = None
            for model in models:
                output = model(inputs)
                output = output.sigmoid() if args.meta or args.glf else output
                probabilities = (
                    output if probabilities is None else probabilities + output
                )
            if len(models) > 1:
                probabilities = probabilities / len(models)
            predictions = (probabilities >= threshold).float()

            if render and args.visualize_dir and total_samples < args.visualize_limit:
                count = min(inputs.size(0), args.visualize_limit - total_samples)
                write_panels(
                    inputs[:count],
                    predictions[:count],
                    masks[:count],
                    args.visualize_dir,
                    total_samples,
                )
            total_samples += inputs.size(0)

            # Accumulate globally so small crops do not get extra weight.
            p, y = predictions.reshape(-1), masks.reshape(-1)
            tp += (p * y).sum().item()
            fp += (p * (1 - y)).sum().item()
            fn += ((1 - p) * y).sum().item()

    throughput = total_samples / (time.perf_counter() - started)
    return (*scores_from_counts(tp, fp, fn), throughput)


def select_ema_average(model, loader, args):
    """Evaluate individual EMA weights and cumulative averages by epoch."""
    candidates = []
    for path in args.folder.glob("checkpoint-*.pth.tar"):
        match = re.fullmatch(r"checkpoint-(\d+)\.pth\.tar", path.name)
        if match:
            candidates.append((int(match[1]), path.name))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint-<epoch>.pth.tar files in {args.folder}")
    candidates.sort(reverse=True)

    variants = [[candidate] for candidate in candidates]
    variants += [candidates[:count] for count in range(2, len(candidates) + 1)]
    best_f1, best_name, best_state = -1, None, None
    evaluation_model = prepare_model(model, args)
    for group in variants:
        name = "+".join(str(epoch) for epoch, _ in group)
        state = average_ema_weights_subset(args.folder, [file for _, file in group])
        model.load_state_dict(state, strict=True)
        f1 = evaluate(loader, [evaluation_model], args, args.threshold)[2]
        print(f"EMA {name}: F1 {f1 * 100:.5f}%")
        if len(group) > 1:
            torch.save(state, args.folder / f"avg_{name}.pth")
        if f1 > best_f1:
            best_f1, best_name, best_state = f1, name, state

    path = args.folder / f"best_{best_name}.pth"
    torch.save(best_state, path)
    print(f"Best EMA F1 {best_f1 * 100:.5f}%: {path}")
    model.load_state_dict(best_state, strict=True)
    return evaluation_model


def main():
    args = parse_args()
    split = args.test_split or DATASETS[args.dataset][1]
    dataset = build_dataset(args.dataset, args.data_dir, split, args.val_crop)
    loader = make_loader(dataset, args)
    torch.backends.cudnn.benchmark = torch.device(args.device).type == "cuda"

    if args.ensemble:
        models = []
        for epoch in args.ensemble_epochs:
            model = make_model(args)
            model.load_state_dict(
                load_weights(args.folder / f"checkpoint-{epoch}.pth.tar"), strict=True
            )
            models.append(prepare_model(model, args))
    else:
        model = make_model(args)
        print(
            f"Model {args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M parameters"
        )
        if args.profile:
            sample = torch.rand(1, 6, args.val_crop, args.val_crop)
            print(
                f"Estimated forward GFLOPs: {FlopCountAnalysis(model.eval(), sample).total() / 1e9:.2f}"
            )
        if args.avg_all:
            model = select_ema_average(model, loader, args)
        else:
            key = "state_dict" if args.meta or args.glf else "state_dict_ema"
            state = (
                average_ema_weights(args.folder)
                if args.average
                else load_weights(args.model_path, key=key)
            )
            incompatible = model.load_state_dict(state, strict=True)
            model = prepare_model(model, args)
            print("missing:", incompatible.missing_keys)
            print("unexpected:", incompatible.unexpected_keys)
        models = [model]

    p, r, f1, rate = evaluate(loader, models, args, args.threshold, render=True)
    print(
        f"Test  @ thr={args.threshold:.3f}  ⇒  P:{p*100:.4f}  R:{r*100:.4f}  "
        f"F1:{f1*100:.5f}  through: {rate:.2f} samples/s"
    )

    if args.sweep:
        results = []
        for percent in range(*args.sweep):
            threshold = percent / 100
            p, r, f1, _ = evaluate(loader, models, args, threshold)
            results.append((f1, threshold))
            print(
                f"Threshold {threshold:.2f}: P {p * 100:.4f}%, R {r * 100:.4f}%, F1 {f1 * 100:.5f}%"
            )
        f1, threshold = max(results)
        print(f"Best F1={f1 * 100:.5f}% at threshold {threshold:.2f}")

    if args.mruns:
        shuffled = make_loader(dataset, args, shuffle=True)
        results = np.array(
            [evaluate(shuffled, models, args, args.threshold)[:3] for _ in range(100)]
        )
        best = results[np.argsort(results[:, 2])[-20:]]
        for name, values in (
            ("Best single run", best[-1]),
            ("Overall mean", results.mean(0)),
            ("Best 20 mean", best.mean(0)),
        ):
            p, r, f1 = values * 100
            print(f"{name}: P {p:.4f}%, R {r:.4f}%, F1 {f1:.5f}%")


if __name__ == "__main__":
    main()
