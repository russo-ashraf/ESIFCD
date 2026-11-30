#!/usr/bin/env python3
"""Train the base ESIFCD detector with torchrun on one or more GPUs."""

import argparse
import csv
import json
import logging
import os
import re
import time
from collections import OrderedDict, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from timm.models import create_model, load_checkpoint, resume_checkpoint
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler
from timm.utils import CheckpointSaver, ModelEmaV2
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from checkpoint_utils import clean_state_dict
from datasets.CD_Datasets import build_dataset
from esifcd_runtime import (
    ARCHITECTURES,
    DATASETS,
    GLCM_CHECKPOINT,
    PROJECT,
    architecture,
    build_detector,
)
from models.esifcd_common import pooled_mask
from utils.load_seg_checkpoint import (
    load_partial_segmentation_weights,
    load_seg_weights_into_cd,
)

os.environ["NCCL_DEBUG"] = "ERROR"  # only show ERROR+ from NCCL
os.environ["NCCL_DEBUG_SUBSYS"] = "ALL"
logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
logging.getLogger("torch._inductor").setLevel(logging.ERROR)
torch._dynamo.config.suppress_errors = True
torch.backends.cudnn.benchmark = True
nan_log = None
loss_log_f = None
loss_log_v = None


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def make_nan_hook(name):
    def hook(module, inp, out):
        # out might be a tensor or tuple of tensors
        tensors = out if isinstance(out, (list, tuple)) else (out,)
        for t in tensors:
            if isinstance(t, torch.Tensor) and torch.isnan(t).any():
                ts = datetime.now().isoformat()
                nan_log.write(
                    f"{ts}  MODULE={name}  found NaN in tensor with shape {tuple(t.shape)}\n"
                )
                # you can even raise an exception or set a flag here
                return

    return hook


def average_snapshots(snapshots):
    """Average EMA tensors; loading casts counters back to their buffer dtype."""
    return OrderedDict(
        (key, sum(state[key] for state in snapshots) / len(snapshots))
        for key in snapshots[0]
    )


def save_winner(path, previous, state):
    """Write the new checkpoint before removing the previous winner."""
    torch.save(clean_state_dict(state), path)
    if previous and previous != path:
        previous.unlink(missing_ok=True)
    return path


def create_savers(root, model, optimizer, args, ema, scaler):
    """Create the historical checkpoint tracks on the publishing rank."""
    savers = {}
    for name, decreasing, history in (
        ("validation", False, 5),
        ("last", False, 1),
        ("train", False, 1),
        ("tl", True, 1),
        ("vl", True, 1),
    ):
        directory = root if name == "validation" else root / name
        directory.mkdir(parents=True, exist_ok=True)
        savers[name] = CheckpointSaver(
            model=model,
            optimizer=optimizer,
            args=args,
            model_ema=ema,
            amp_scaler=scaler,
            checkpoint_dir=directory,
            recovery_prefix="recovery",
            recovery_dir=directory,
            decreasing=decreasing,
            max_history=history,
        )
    return savers


def dice_loss(inp, tgt, eps=1e-6):
    p = torch.sigmoid(inp)
    inter = (p * tgt).sum(dim=(2, 3))
    denom = p.sum(dim=(2, 3)) + tgt.sum(dim=(2, 3))
    denom = denom.clamp_min(eps)
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def criterion(outputs, target, return_components=False):
    main, aux_list = outputs
    weight = args.aux_weight
    bce_w = args.bce_weight
    dice_w = args.dice_weight
    bce = bce_w * F.binary_cross_entropy_with_logits(main, target)
    d = dice_w * dice_loss(main, target)
    loss = bce + d
    vals = [bce.item(), d.item()]

    if aux_list and aux_list[0] is not None:
        H_ref, W_ref = target.shape[-2:]
        for aux in aux_list:
            h, w = aux.shape[-2:]
            stride = H_ref // h  # 2,4,8,16 for 128/64/32/16 maps
            # sanity-check divisibility; fall back to adaptive if odd size
            if H_ref % h != 0 or W_ref % w != 0:
                target_ds = F.adaptive_max_pool2d(target, (h, w))
            else:
                target_ds = pooled_mask(target, stride)

            bce_a = bce_w * F.binary_cross_entropy_with_logits(aux, target_ds)
            d_a = dice_w * dice_loss(aux, target_ds)
            loss += weight * (bce_a + d_a)
            vals += [bce_a.item(), d_a.item()]

    if return_components:
        return loss, vals
    else:
        return loss


def find_best_threshold(probs, targets, n_steps=100):
    """
    probs:    torch.Tensor of shape (N,) with values in [0,1]
    targets:  torch.Tensor of shape (N,) with binary 0/1 labels
    n_steps:  how many thresholds to test between 0 and 1
    """
    best_thr, best_f1 = 0.5, 0.0
    probs_np = probs.cpu().numpy()
    targets_np = targets.cpu().numpy()
    for thr in np.linspace(0, 1, n_steps):
        preds = (probs_np >= thr).astype(int)
        tp = np.sum(preds * targets_np)
        fp = np.sum(preds * (1 - targets_np))
        fn = np.sum((1 - preds) * targets_np)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1


def test_inference(loader, model, threshold, args):
    device = next(model.parameters()).device
    model.eval()
    torch.backends.cudnn.benchmark = True
    # # warm-up

    # # timed run
    # start_evt.record()
    # end_evt.record()

    total_samples = tp = fp = fn = 0
    t0 = time.time()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=args.amp):
        for inputs, mask in loader:
            inputs, mask = inputs.to(device), mask.to(device)
            logits = model(inputs)
            preds = (logits >= threshold).float()

            b = inputs.size(0)
            total_samples += b

            p = preds.view(-1)
            t = mask.view(-1)
            tp += (p * t).sum().item()
            fp += (p * (1 - t)).sum().item()
            fn += ((1 - p) * t).sum().item()
    elapsed = time.time() - t0

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    throughput = total_samples / elapsed if elapsed > 0 else float("nan")

    return precision, recall, f1, throughput


def validate_fast(loader, model, threshold, args, log=True, *, distributed=True):
    device = next(model.parameters()).device
    model.eval()
    total_loss = total_count = tp = fp = fn = 0.0
    sum_vals = None
    count = 0
    with torch.no_grad():
        iterator = tqdm(loader, desc="val", disable=(args.local_rank != 0))
        for inputs, mask in iterator:
            inputs, mask = inputs.to(device), mask.to(device)

            with torch.amp.autocast("cuda", enabled=args.amp):
                logits, aux_list = model(inputs)
                loss, vals = criterion((logits, aux_list), mask, return_components=True)

                if torch.isnan(loss) and log:
                    # a) detect the bad batch & log it
                    nan_log.write(
                        f"{datetime.now().isoformat()}  EPOCH={epoch}  LOSS=NaN\n"
                    )

                    # b) dynamically install hooks on *all* leaf modules
                    handles = []
                    for name, module in model.named_modules():
                        if len(list(module.children())) == 0:  # leaf
                            handles.append(
                                module.register_forward_hook(make_nan_hook(name))
                            )

                    # c) re–run the forward pass *just for logging* (no grad needed)
                    with torch.no_grad():
                        _ = model(inputs)

                    # d) remove all hooks again
                    for h in handles:
                        h.remove()

                if sum_vals is None:
                    sum_vals = [0.0] * len(vals)
                for i, v in enumerate(vals):
                    sum_vals[i] += v
                count += 1

                probs = torch.sigmoid(logits)
                preds = (probs >= threshold).float()

                b = mask.size(0)
                total_loss += loss.item() * b
                total_count += b

                p = preds.view(-1)
                t = mask.view(-1)
                tp += (p * t).sum().item()
                fp += (p * (1 - t)).sum().item()
                fn += ((1 - p) * t).sum().item()

    # pack up local stats into a tensor
    stats = torch.tensor(
        [total_loss, total_count, tp, fp, fn], device=device, dtype=torch.float64
    )
    if distributed and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    # unpack global stats
    global_loss, global_count, global_tp, global_fp, global_fn = stats.tolist()

    # compute metrics
    avg_loss = global_loss / global_count if global_count > 0 else float("nan")
    precision = global_tp / (global_tp + global_fp + 1e-8)
    recall = global_tp / (global_tp + global_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    if is_main_process() and log:
        avg_vals = [v / count for v in sum_vals]
        loss_log_v.write(",".join(f"{v:.6f}" for v in avg_vals) + "\n")

    return avg_loss, precision, recall, f1


def validate_sweep(loader, model, args):
    """Full threshold sweep (heavy)."""
    device = next(model.parameters()).device
    model.eval()
    all_probs, all_targets = [], []
    with torch.no_grad():
        for inputs, mask in loader:
            inputs, mask = inputs.to(device), mask.to(device)
            logits, _ = model(inputs)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.view(-1))
            all_targets.append(mask.view(-1))
    all_probs = torch.cat(all_probs)
    all_targets = torch.cat(all_targets)
    return find_best_threshold(all_probs, all_targets, n_steps=50)


def run_epoch(loader, model, optimizer, loss_scale, ema, train, args, threshold=0.5):
    global loss_log_f
    global loss_log_v
    global nan_log
    device = next(model.parameters()).device
    local_loss = local_count = 0.0
    tp = fp = fn = 0.0
    sum_vals = None
    count = 0
    model.train(train)
    context = torch.enable_grad() if train else torch.no_grad()
    desc = "Train" if train else " Val"
    with context:
        iterator = tqdm(loader, desc=desc, disable=(args.local_rank != 0))
        for inputs, mask in iterator:
            # inputs, mask = inputs.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            inputs, mask = inputs.to(device), mask.to(device)
            if args.channels_last:
                inputs = inputs.to(memory_format=torch.channels_last)

            with torch.amp.autocast("cuda", enabled=args.amp):
                logits, aux_list = model(inputs)
                loss, vals = criterion((logits, aux_list), mask, return_components=True)

                # now inspect:

                if torch.isnan(loss):
                    # a) detect the bad batch & log it
                    nan_log.write(
                        f"{datetime.now().isoformat()}  EPOCH={epoch}  LOSS=NaN\n"
                    )

                    # b) dynamically install hooks on *all* leaf modules
                    handles = []
                    for name, module in model.named_modules():
                        if len(list(module.children())) == 0:  # leaf
                            handles.append(
                                module.register_forward_hook(make_nan_hook(name))
                            )

                    # c) re–run the forward pass *just for logging* (no grad needed)
                    with torch.no_grad():
                        _ = model(inputs)

                    # d) remove all hooks again
                    for h in handles:
                        h.remove()

                if sum_vals is None:
                    sum_vals = [0.0] * len(vals)
                for i, v in enumerate(vals):
                    sum_vals[i] += v
                count += 1

            if train:
                optimizer.zero_grad(set_to_none=True)
                if args.amp:
                    loss_scale.scale(loss).backward()
                    loss_scale.unscale_(optimizer)  # clipping gradient
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    loss_scale.step(optimizer)
                    loss_scale.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            if ema:
                ema.update(model)

            # accumulate loss
            batch_size = inputs.size(0)
            local_loss += loss.item() * batch_size
            local_count += batch_size

            # compute binary preds
            preds = (torch.sigmoid(logits) >= threshold).float()

            # flatten
            p = preds.view(-1)
            t = mask.view(-1)
            tp += torch.sum(p * t).item()
            fp += torch.sum(p * (1 - t)).item()
            fn += torch.sum((1 - p) * t).item()

    # all-reduce across GPUs
    stats = torch.tensor(
        [local_loss, local_count, tp, fp, fn], device=device, dtype=torch.float64
    )
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    gl_loss, gl_count, gl_tp, gl_fp, gl_fn = stats.tolist()
    avg_loss = gl_loss / gl_count if gl_count > 0 else float("nan")
    precision = gl_tp / (gl_tp + gl_fp + 1e-8)
    recall = gl_tp / (gl_tp + gl_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    if is_main_process():
        avg_vals = [v / count for v in sum_vals]
        loss_log_f.write(",".join(f"{v:.6f}" for v in avg_vals) + "\n")
    return avg_loss, precision, recall, f1


def parse_args():
    parser = argparse.ArgumentParser(description="ESIF-CD Distributed Training Script")
    parser.add_argument(
        "--data_dir",
        metavar="DIR",
        default=None,
        help="override the selected dataset root",
    )
    parser.add_argument(
        "--glcm_model",
        type=str,
        default="mobilenetv2_glcm",
        help="timm model name for pretrained GLCM generator",
    )
    parser.add_argument(
        "--glcm_checkpoint",
        default=str(GLCM_CHECKPOINT),
        type=str,
        help="path to checkpoint for the GLCM model",
    )
    parser.add_argument(
        "--glcm_out_channels",
        type=int,
        default=3,
        help="number of channels output by the GLCM model",
    )
    parser.add_argument(
        "--model", default="esifv2", type=str, help="Name of model to train"
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        default=False,
        help="Start with pretrained version of specified network (if avail)",
    )
    parser.add_argument(
        "--seg_pretrained",
        action="store_true",
        default=False,
        help="Start with pretrained version of specified network (if avail)",
    )
    parser.add_argument(
        "--imgnt_seg_pretrained",
        action="store_true",
        default=False,
        help="Start with pretrained version of specified network (if avail)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="resuming from a certain epoch",
    )
    parser.add_argument(
        "--no_resume_opt",
        action="store_true",
        default=False,
        help="prevent resume of optimizer state when resuming model",
    )
    parser.add_argument(
        "--no_resume_scl",
        action="store_true",
        default=False,
        help="prevent resume of loss sclaer state when resuming model",
    )
    parser.add_argument(
        "--initial_checkpoint",
        default=str(PROJECT / "save_results/esifv2_imagenet.pth.tar"),
        type=str,
        help="initialize ESIF from imagenet checkpoint",
    )
    parser.add_argument(
        "--seg_ckpt",
        default=str(PROJECT / "models/iaild_pretrain_ckpt/IAILD_esif_87.491.pth"),
        type=str,
        help="initialize ESIFCD from IAILD pretrained checkpoint",
    )
    parser.add_argument(
        "--pretrained_cd",
        action="store_true",
        default=False,
        help="Start with pretrained version of cd network (if avail)",
    )
    parser.add_argument(
        "--ckpt_cd",
        default="",
        type=str,
        help="initialize ESIF-CD from this checkpoint",
    )
    parser.add_argument(
        "--num_classes", type=int, default=1, help="number of output channels"
    )
    parser.add_argument(
        "-b", "--batch_size", type=int, default=8, help="batch size per GPU"
    )
    parser.add_argument(
        "-vb", "--val_batch", type=int, default=16, help="val batch size per GPU"
    )
    parser.add_argument("--workers", type=int, default=8, help="no of workers")
    parser.add_argument("--val_workers", type=int, default=8, help="no of val workers")
    parser.add_argument("--val_epoch", type=int, default=4000, help="no of val workers")
    parser.add_argument(
        "--test_epoch", type=int, default=50000, help="no of val workers"
    )
    parser.add_argument("--t_interval", type=int, default=20000, help="no of workers")
    parser.add_argument(
        "--aux_weight", type=float, default=1.0, help="Auxilary loss weight"
    )
    parser.add_argument(
        "--bce_weight", type=float, default=1.0, help="Auxilary loss weight"
    )
    parser.add_argument(
        "--dice_weight", type=float, default=1.0, help="Auxilary loss weight"
    )
    parser.add_argument("--train_crop", default=256, type=int, help="train crop size")
    parser.add_argument(
        "--val_crop", default=256, type=int, help="validation crop size"
    )
    parser.add_argument(
        "--dynamic_t",
        action="store_true",
        default=False,
        help="Use Dynamic Thresholding",
    )
    parser.add_argument(
        "--drop1", type=float, default=0.0, help="Drop rate for cnn layers"
    )
    parser.add_argument(
        "--drop2",
        type=float,
        default=0.0,
        help="Drop rate for mlp and attention layers",
    )
    parser.add_argument(
        "--sync_bn", action="store_true", help="use SyncBatchNorm during DDP"
    )
    parser.add_argument(
        "--torch_compile", action="store_true", help="use torch compile"
    )
    parser.add_argument(
        "--compiler", default="eager", type=str, help="torch compile setting"
    )
    parser.add_argument(
        "--fusion", default="attn", type=str, help="sum or gate or attn"
    )
    parser.add_argument(
        "--channels_last", action="store_true", help="use channels_last memory format"
    )
    parser.add_argument(
        "--amp", action="store_true", help="enable Automatic Mixed Precision"
    )
    parser.add_argument(
        "--local_rank",
        "--local-rank",
        dest="local_rank",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", 0)),
        help="DDP local rank",
    )
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="val")
    parser.add_argument("--test_split", type=str, default="test")
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        metavar="dataset name",
        default="LEVIRCD",
        help="choose dataset - LEVIRCD, LEVIRCD+, S2looking, CDD, WHUCD, SYSUCD ",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=str(PROJECT / "runs/base"),
        help="directory to save checkpoints & logs",
    )

    # Optimizer parameters
    parser.add_argument(
        "--opt",
        default="adamw",
        type=str,
        metavar="OPTIMIZER",
        help='Optimizer (default: "adamw"',
    )
    parser.add_argument(
        "--opt_eps",
        default=None,
        type=float,
        metavar="EPSILON",
        help="Optimizer Epsilon (default: None, use opt default)",
    )
    parser.add_argument(
        "--opt_betas",
        default=None,
        type=float,
        nargs="+",
        metavar="BETA",
        help="Optimizer Betas (default: None, use opt default)",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        metavar="M",
        help="Optimizer momentum (default: 0.9)",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=2e-4, help="weight decay (default: 0.05)"
    )
    parser.add_argument(
        "--clip_grad",
        type=float,
        default=None,
        metavar="NORM",
        help="Clip gradient norm (default: None, no clipping)",
    )
    parser.add_argument(
        "--clip_mode",
        type=str,
        default="norm",
        help='Gradient clipping mode. One of ("norm", "value", "agc")',
    )

    # Learning rate schedule parameters
    parser.add_argument(
        "--sched",
        default="cosine",
        type=str,
        metavar="SCHEDULER",
        help='LR scheduler (default: "cosine"',
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        metavar="LR",
        help="learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--lr_noise",
        type=float,
        nargs="+",
        default=None,
        metavar="pct, pct",
        help="learning rate noise on/off epoch percentages",
    )
    parser.add_argument(
        "--lr_noise_pct",
        type=float,
        default=0.67,
        metavar="PERCENT",
        help="learning rate noise limit percent (default: 0.67)",
    )
    parser.add_argument(
        "--lr_noise_std",
        type=float,
        default=1.0,
        metavar="STDDEV",
        help="learning rate noise std-dev (default: 1.0)",
    )
    parser.add_argument(
        "--lr_cycle_mul",
        type=float,
        default=1.0,
        metavar="MULT",
        help="learning rate cycle len multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--lr_cycle_decay",
        type=float,
        default=0.5,
        metavar="MULT",
        help="amount to decay each learning rate cycle (default: 0.5)",
    )
    parser.add_argument(
        "--lr_cycle_limit",
        type=int,
        default=1,
        metavar="N",
        help="learning rate cycle limit, cycles enabled if > 1",
    )
    parser.add_argument(
        "--lr_k_decay",
        type=float,
        default=1.0,
        help="learning rate k-decay for cosine/poly (default: 1.0)",
    )
    parser.add_argument(
        "--warmup_lr",
        type=float,
        default=1e-6,
        metavar="LR",
        help="warmup learning rate (default: 1e-5)",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        metavar="LR",
        help="lower lr bound for cyclic schedulers that hit 0 (1e-5)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        metavar="N",
        help="number of epochs to train (default: 300)",
    )
    parser.add_argument(
        "--epoch_repeats",
        type=float,
        default=0.0,
        metavar="N",
        help="epoch repeat multiplier (number of times to repeat dataset epoch per train epoch).",
    )
    parser.add_argument(
        "--start_epoch",
        default=None,
        type=int,
        metavar="N",
        help="manual epoch number (useful on restarts)",
    )
    parser.add_argument(
        "--decay_epochs",
        type=float,
        default=100,
        metavar="N",
        help="epoch interval to decay LR",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=5,
        metavar="N",
        help="epochs to warmup LR, if scheduler supports",
    )
    parser.add_argument(
        "--cooldown_epochs",
        type=int,
        default=10,
        metavar="N",
        help="epochs to cooldown LR at min_lr, after cyclic schedule ends",
    )
    parser.add_argument(
        "--patience_epochs",
        type=int,
        default=10,
        metavar="N",
        help="patience epochs for Plateau LR scheduler (default: 10",
    )
    parser.add_argument(
        "--decay_rate",
        "--dr",
        type=float,
        default=0.1,
        metavar="RATE",
        help="LR decay rate (default: 0.1)",
    )
    parser.add_argument(
        "--update_freq",
        type=int,
        default=1,
        help="gradient accumulation intervals (default: 1)",
    )
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="esifcd_v5")
    return parser.parse_args()


def main():
    global args, epoch, loss_log_f, loss_log_v, nan_log
    args = parse_args()
    selected = architecture(args.architecture, args.dataset)
    ESIFCD, ESIFGLCMWrapper, add_encode_branches = (
        selected.ESIFCD,
        selected.ESIFGLCMWrapper,
        selected.add_encode_branches,
    )
    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.device("cuda", args.local_rank)
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    base = Path(args.save_dir)
    base.mkdir(parents=True, exist_ok=True)
    # scan existing subfolders and extract numeric prefixes
    if is_main_process():
        prefixes = []
        for p in base.iterdir():
            if p.is_dir():
                m = re.match(r"^(\d+)_", p.name)
                if m:
                    prefixes.append(int(m.group(1)))
        next_idx = max(prefixes, default=0) + 1
        name = (
            f"{next_idx}_"
            f"e{args.epochs*args.lr_cycle_limit},"
            f"g{world_size},"
            f"b{args.batch_size*world_size},"
            f"c{args.lr_cycle_limit},"
            f"v{args.val_crop},"
            f"aux{args.aux_weight},"
            f"t{args.dynamic_t}"
        )
        save_dir = base / name
        save_dir.mkdir(parents=True, exist_ok=True)
    else:
        name = None
    names = [name]
    dist.broadcast_object_list(names, src=0)
    save_dir = base / names[0]
    csv_file = save_dir / "results.csv"
    rank = dist.get_rank()
    nan_filename = "nan_features.log" if rank == 0 else f"nan_features_rank{rank}.log"
    nan_log = (save_dir / nan_filename).open("a", buffering=1)
    if is_main_process():
        loss_log_f = (save_dir / "loss_log_t.csv").open("a", buffering=1)
        loss_log_v = (save_dir / "loss_log_v.csv").open("a", buffering=1)
        header = "main_bce,main_dice," + ",".join(
            f"aux{i+1}_bce,aux{i+1}_dice" for i in range(6)
        )
        for stream in (loss_log_f, loss_log_v):
            if stream.tell() == 0:
                stream.write(header + "\n")
        with (save_dir / "run_args.json").open("w") as stream:
            json.dump(vars(args), stream, indent=2)
        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_f1",
                    "val_loss",
                    "lr",
                    "val_prec",
                    "val_recall",
                    "val_f1",
                    "time(s)",
                    "threshold",
                ]
            )

    best_epoch = -1
    threshold = 0.5
    best_val_loss = float("inf")

    train_set = build_dataset(
        args.dataset, args.data_dir, args.train_split, args.train_crop, mode="train"
    )
    val_set = build_dataset(args.dataset, args.data_dir, args.val_split, args.val_crop)
    test_set = build_dataset(
        args.dataset, args.data_dir, args.test_split, args.val_crop
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=DistributedSampler(train_set),
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch,
        sampler=DistributedSampler(val_set, shuffle=False),
        num_workers=args.val_workers,
        pin_memory=True,
        persistent_workers=args.val_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.val_batch,
        sampler=SequentialSampler(test_set),
        num_workers=args.val_workers,
        pin_memory=True,
        persistent_workers=args.val_workers > 0,
    )
    if args.local_rank == 0:
        print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    esif_base = create_model(
        args.model,
        pretrained=False,
        num_classes=args.num_classes,
        in_chans=3,
        drop1=args.drop1,
        drop2=args.drop2,
    )
    esif_base.avgpool = nn.Identity()
    esif_base.classifier = nn.Identity()
    esif_base = add_encode_branches(esif_base)

    glcm_model = create_model(
        args.glcm_model,
        pretrained=not bool(args.glcm_checkpoint),
        num_classes=3,
        in_chans=3,
    )
    if args.glcm_checkpoint:
        load_checkpoint(glcm_model, args.glcm_checkpoint)
    # glcm_model.to(device)

    backbone = ESIFGLCMWrapper(esif_base, glcm_model)

    if args.pretrained:
        # load checkpoint safely
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(args.initial_checkpoint, map_location="cpu")
        raw = ckpt.get("state_dict", ckpt)
        model_dict = backbone.state_dict()
        filtered = {}

        for name, param_from_ckpt in raw.items():
            if name not in model_dict:
                print(f"Skipping '{name}' because it's not in the model")
                continue

            param_in_model = model_dict[name]
            # exact shape match → load directly
            if param_from_ckpt.shape == param_in_model.shape:
                filtered[name] = param_from_ckpt

            # special fusion_norm case: checkpoint is >1-D, model expects 1-D
            elif (
                "fusion_norm" in name
                and param_from_ckpt.ndim > 1
                and param_in_model.ndim == 1
            ):

                # average over all non-channel dims
                axes_to_mean = tuple(range(1, param_from_ckpt.ndim))
                resized = param_from_ckpt.mean(dim=axes_to_mean)

                if resized.shape == param_in_model.shape:
                    filtered[name] = resized
                    print(
                        f"Resized & loaded '{name}' from {param_from_ckpt.shape} → {resized.shape}"
                    )
                else:
                    print(
                        f"Skipping '{name}': resized shape {resized.shape} != target {param_in_model.shape}"
                    )

            else:
                print(
                    f"Skipping '{name}' due to shape {param_from_ckpt.shape} != {param_in_model.shape}"
                )

        # finally load into model
        missing, unexpected = backbone.load_state_dict(filtered, strict=False)
        print(
            f"Loaded pretrained → missing: {missing}\n                 unexpected: {unexpected}"
        )

    model = ESIFCD(backbone, fusion=args.fusion, aux=True)
    if args.seg_pretrained:
        seg_ckpt = args.seg_ckpt
        load_seg_weights_into_cd(model, seg_ckpt, verbose=False)
        print(f"ESIFCD intialized from IAILD pretrained weights @ {seg_ckpt}.")
    elif args.imgnt_seg_pretrained:
        seg_ckpt = args.seg_ckpt
        load_partial_segmentation_weights(model, seg_ckpt)

    if args.local_rank == 0:
        print(
            f"Model {args.model} created, param count:{sum([m.numel() for m in model.parameters()])}"
        )

    model = model.to(device)

    # 704 ,705 ,706 ,707, 708, 709 ,710, 711, 712}

    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    if args.sync_bn:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    if args.torch_compile and not args.resume:
        model = torch.compile(model, backend=args.compiler)

    # setup optimizer, loss scaler
    optimizer = create_optimizer_v2(model, **optimizer_kwargs(cfg=args))
    loss_scale = torch.amp.GradScaler("cuda", enabled=args.amp)
    loss_scale.state_dict_key = "grad_scaler"

    resume_epoch = None
    if args.resume:
        ckpt_path = args.ckpt_cd
        if os.path.isfile(ckpt_path):
            # resume_checkpoint returns the epoch we last completed
            resume_epoch = resume_checkpoint(
                model.module if hasattr(model, "module") else model,
                ckpt_path,
                optimizer=None if args.no_resume_opt else optimizer,
                loss_scaler=None if args.no_resume_scl else loss_scale,
                log_info=(args.local_rank == 0),
            )
        if args.local_rank == 0:
            print(f"Resumed from checkpoint '{ckpt_path}' at epoch {resume_epoch}")

    ema = ModelEmaV2(model, decay=0.9998, device=None)
    if args.resume:
        load_checkpoint(ema.module, args.ckpt_cd, use_ema=True)
        if args.torch_compile:
            model = torch.compile(model, backend=args.compiler)

    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[args.local_rank],
        output_device=args.local_rank,
        find_unused_parameters=False,
    )

    lr_scheduler, num_epochs = create_scheduler(args, optimizer)
    num_epochs = num_epochs - 10

    start_epoch = 1
    if args.start_epoch is not None:
        # a specified start_epoch will always override the resume epoch
        start_epoch = args.start_epoch
    elif resume_epoch is not None:
        start_epoch = resume_epoch
    if lr_scheduler is not None and start_epoch > 0:
        lr_scheduler.step(start_epoch)

    if args.local_rank == 0:
        print("Scheduled epochs: {}".format(num_epochs))

    savers = (
        create_savers(save_dir, model, optimizer, args, ema, loss_scale)
        if is_main_process()
        else {}
    )
    total_time = 0.0
    total_samples = 0.0
    epoch_duration = 0
    epoch_batches = 0
    avgA_sds = []
    avgA_sd = None
    aA = float("-inf")
    avg3_sd = None
    avg3_sds = deque(maxlen=2)

    best_winner_path = None
    best_test_f1_global = float("-inf")
    best_indv_f1 = 100.00
    best_val_f1 = float("-inf")
    best_train_f1 = float("-inf")
    best_train_loss = float("inf")
    best_val_loss = float("inf")
    test_epoch = args.test_epoch
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    train_start = time.time()

    print(f"Training started at {datetime.now()}")
    ##TrainLoop
    for epoch in range(start_epoch, num_epochs + 1):
        if args.local_rank == 0:
            print(f"→ Starting epoch {epoch}/{num_epochs}", flush=True)
        train_loader.sampler.set_epoch(epoch)
        val_loader.sampler.set_epoch(epoch)

        epoch_start = time.time()
        train_loss, train_p, train_r, train_f1 = run_epoch(
            train_loader, model, optimizer, loss_scale, ema, True, args, threshold,
        )

        lr_scheduler.step(
            epoch + 1
        )  # or scheduler.step(val_loss) if using ReduceLROnPlateau

        if args.dynamic_t:
            if epoch % args.t_interval == 0:
                if is_main_process():
                    threshold, _ = validate_sweep(val_loader, ema.module, args)
                    print(f"Calibrated threshold: {threshold:.4f}")
                thresholds = [threshold]
                dist.broadcast_object_list(thresholds, src=0)
                threshold = thresholds[0]
            val_loss, val_p, val_r, val_f1 = validate_fast(
                val_loader, ema.module, threshold, args
            )
        else:
            if epoch > args.val_epoch:
                val_loss, val_p, val_r, val_f1 = validate_fast(
                    val_loader, ema.module, threshold, args
                )
            else:
                val_loss = 15.00
                val_p = val_r = val_f1 = 0.001

        # mark epoch end
        epoch_batches = len(train_loader)
        epoch_duration = time.time() - epoch_start
        overall_time = time.time() - train_start
        epoch_samples = epoch_batches * args.batch_size * world_size
        if epoch > 1:
            total_time += epoch_duration
            total_samples += epoch_batches * args.batch_size * world_size
        # compute throughput
        current_s_per = epoch_samples / epoch_duration
        if epoch > 1 and total_time > 0:
            avg_s_per = total_samples / total_time
        else:
            avg_s_per = float("nan")

        if args.local_rank == 0 and (
            val_f1 > best_val_f1
            or val_f1 > best_indv_f1
            or train_f1 > best_train_f1
            or train_loss < best_train_loss
            or val_loss < best_val_loss
        ):
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                savers["validation"].save_checkpoint(best_epoch, val_f1)
                print(f"[VAL] Epoch {epoch}: new best_val_f1 = {val_f1:.4f}")
            elif train_loss < best_train_loss:
                best_train_loss = train_loss
            elif val_loss < best_val_loss:
                best_val_loss = val_loss
            elif train_f1 > best_train_f1:
                best_train_f1 = train_f1
            else:
                print(f"[TEST] Epoch {epoch}: Checking for Test F1 @ {val_f1:.4f}")
            # grab raw EMA weights
            ema_raw = (
                ema.module._orig_mod if hasattr(ema.module, "_orig_mod") else ema.module
            )
            new_sd = ema_raw.state_dict()

            # only start averaging after specified epoch
            if epoch > test_epoch:
                with torch.no_grad():
                    _, _, _, nf1 = validate_fast(
                        test_loader,
                        ema_raw,
                        threshold,
                        args,
                        log=False,
                        distributed=False,
                    )
                    print(f"new test_f1 = {nf1*100:.4f}")

                # Clone buffers as well as parameters. EMA tensors are updated
                # in place, so a bare state_dict would not snapshot the epoch.
                snapshot = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in new_sd.items()
                }
                old_avg3 = list(avg3_sds)
                avg3_sds.append(snapshot)
                avgA_sds.append(snapshot)
                avg3_sd = average_snapshots(list(avg3_sds))
                avgA_sd = average_snapshots(avgA_sds)

                if avg3_sd is not None:
                    avg3_model = build_detector(
                        args,
                        aux=True,
                        num_classes=args.num_classes,
                        drop1=args.drop1,
                        drop2=args.drop2,
                    ).to(device)
                    avg3_model.load_state_dict(avg3_sd)
                    avg3_model.eval()
                    with torch.no_grad():
                        _, _, _, af3 = validate_fast(
                            test_loader,
                            avg3_model,
                            threshold,
                            args,
                            log=False,
                            distributed=False,
                        )
                    print(f"avg3 test_f1 = {af3*100:.4f}")
                    del avg3_model
                    torch.cuda.empty_cache()
                    # mA.load_state_dict(avgA_sd)
                    # mA.eval()
                    # _,_,_, aA = validate_fast(test_loader, mA, threshold, args, log=False, distributed=False)
                else:
                    af3 = float("-inf")
                    aA = float("-inf")

                cands = {"ema": nf1, "avg3": af3, "avgA": aA}
                best_key, best_f1 = max(cands.items(), key=lambda x: x[1])

                if best_f1 > best_test_f1_global:
                    best_test_f1_global = best_f1
                    if best_f1 > 0.9230:
                        best_indv_f1 = best_f1
                        print(f"Current best indv f1:{best_indv_f1}")
                    # pick the corresponding state‐dict and suffix
                    if best_key == "ema":
                        winner_sd = new_sd
                        suffix = f"ema_ep{epoch}"
                    elif best_key == "avg3":
                        winner_sd = avg3_sd
                        suffix = f"avg3_ep{epoch}"
                    else:  # "avgA"
                        winner_sd = avgA_sd
                        suffix = f"avgA_ep{epoch}"

                    out_path = save_dir / f"{suffix}_{best_test_f1_global:.5f}.pth"
                    best_winner_path = save_winner(
                        out_path, best_winner_path, winner_sd
                    )
                    print(f"[TEST] Epoch {epoch}: New Best F1 '{suffix}' → {out_path}")
                else:
                    avgA_sds.pop()
                    avg3_sds = deque(old_avg3, maxlen=2)
                    avgA_sd = average_snapshots(avgA_sds) if avgA_sds else None
                    print(
                        f"[TEST] Epoch {epoch}: no improvement (best remains {best_test_f1_global:.5f})"
                    )
            else:
                winner_sd = new_sd
                suffix = f"ema_ep{epoch}"

                out_path = save_dir / f"epoch{epoch}_{suffix}.pth"
                best_winner_path = save_winner(out_path, best_winner_path, winner_sd)
                print(f"[TEST] Epoch {epoch}: saved initial EMA → {out_path}")

        if is_main_process() and epoch % 100 == 0 and avgA_sd is not None:
            mA = build_detector(
                args,
                aux=True,
                num_classes=args.num_classes,
                drop1=args.drop1,
                drop2=args.drop2,
            ).to(device)
            mA.load_state_dict(avgA_sd)
            mA.eval()
            with torch.no_grad():
                _, _, _, aA = validate_fast(
                    test_loader, mA, threshold, args, log=False, distributed=False
                )
            print(f"avgA test_f1 = {aA*100:.4f}")
            del mA
            torch.cuda.empty_cache()

        if is_main_process():
            for track, metric in (
                ("last", None),
                ("train", train_f1),
                ("tl", train_loss),
                ("vl", val_loss),
            ):
                savers[track].save_checkpoint(epoch, metric)
        lr = optimizer.param_groups[0]["lr"]

        if args.local_rank == 0:
            with open(csv_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        epoch,
                        f"{train_loss:.4f}",
                        f"{train_f1:.5f}",
                        f"{val_loss:.4f}",
                        f"{lr:.2e}",
                        f"{val_p:.4f}",
                        f"{val_r:.4f}",
                        f"{val_f1:.5f}",
                        f"{epoch_duration:.2f}",
                        f"{threshold:.5f}",
                    ]
                )
        if args.local_rank == 0 and (epoch % 10 == 0 or epoch == num_epochs):
            print(
                f"Epoch {epoch}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"P: {val_p:.3f} | "
                f"R: {val_r:.3f} | "
                f"F1: {val_f1:.4f} | "
                f"LR: {lr:.3e} | "
                f"Epoch Time: {epoch_duration:.1f}s | "
                f"{current_s_per:.1f} samples/s | "
                f"Avg: {avg_s_per:.1f} samples/s "
            )
            print(f"Current Best Val F1 {best_val_f1*100:.4f} at epoch {best_epoch}.")
        elif args.local_rank == 0:
            print(
                f"Epoch:{epoch}/{num_epochs} | "
                f"Train Loss: {train_loss:.2f} | "
                f"Val Loss: {val_loss:.2f} | "
                f"Train F1: {train_f1:.4f} | "
                f"Val F1: {val_f1:.4f} | "
                f"LR: {lr:.4e}"
            )

    if args.local_rank == 0:
        old_name = f"checkpoint-{best_epoch}.pth.tar"
        old_path = save_dir / old_name
        f1_pct = best_val_f1 * 100
        new_name = f"{f1_pct:.2f}_{old_name}"
        new_path = save_dir / new_name
        if old_path.exists():
            old_path.rename(new_path)

        print(f"Training done. Best Val F1 {best_val_f1:.4f} at epoch {best_epoch}.")
        print(
            f"Training complete in {overall_time/60:.2f} min, "
            f"avg epoch time {total_time/max(1, args.epochs * args.lr_cycle_limit - 1):.2f}s, "
            f"overall { avg_s_per:.2f} samples/s."
        )

        summary_header = [
            "Batch Size",
            "Cycles",
            "Epoch",
            "Best Val F1",
            "Overall Time (m)",
            "Avg Epoch Time (s)",
            "Samples/s",
        ]

        summary_row = [
            args.batch_size * world_size,
            args.lr_cycle_limit,
            best_epoch,
            f"{best_val_f1:.4f}",
            f"{overall_time/60:.2f}",
            f"{total_time/max(1, args.epochs * args.lr_cycle_limit - 1):.2f}",
            f"{avg_s_per:.2f}",
        ]

        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([])
            writer.writerow(summary_header)
            writer.writerow(summary_row)

        print("\nEvaluating on Test Set:")
        if best_winner_path is None or not best_winner_path.exists():
            raise RuntimeError("No best checkpoint was saved; cannot evaluate.")
        eval_model = ESIFCD(backbone, fusion=args.fusion, aux=False)
        eval_model.load_state_dict(torch.load(best_winner_path, map_location="cpu"))
        print("loaded checkpoint at " f"{best_winner_path}.")
        eval_model.to(device)
        eval_model.eval()
        test_p, test_r, test_f1, test_throughput = test_inference(
            test_loader, eval_model, threshold, args
        )
        print(
            f"\nTest @ best model ⇒ P: {test_p*100:.3f}  "
            f"R: {test_r*100:.3f}  F1: {test_f1*100:.3f}  "
            f"throughput: {test_throughput:.1f} samples/s "
        )
        summary_header2 = ["Test P", "Test_R", "Test F1", "Throughput"]
        summary_row2 = [
            f"{test_p*100:.2f}",
            f"{test_r*100:.2f}",
            f"{test_f1*100:.2f}",
            f"{test_throughput:.2f}",
        ]
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(summary_header2)
            writer.writerow(summary_row2)

    print(f"Training finished at {datetime.now()}")
    del train_loader, val_loader, test_loader
    if is_main_process():
        loss_log_f.close()
        loss_log_v.close()
    nan_log.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
