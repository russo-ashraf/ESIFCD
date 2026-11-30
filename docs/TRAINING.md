# Training ESIFCD

Prepare paired training, validation, and test splits as described in [Dataset preparation](DATASETS.md). The evaluation asset archive provides the GLCM initializer. The optional training-initializer archive contains the IAILD and ImageNet weights. Extract both at the source root if using the corresponding options.

## Base detector

Example for WHU-CD with a single GPU:

```bash
torchrun --standalone --nproc-per-node=1 train_cd.py \
  --dataset WHUCD --data_dir /path/to/WHU-CD256 --architecture esifcd_v4 \
  --epochs 1000 --warmup_epochs 20 --val_epoch 0 \
  --amp --save_dir runs/whu_base
```

Use the same decoder when training the Meta head. Training from an IAILD checkpoint uses `--seg_pretrained`; the ImageNet initializer is selected with `--pretrained`. The base trainer writes online and EMA state in its training archives. Its `--test_epoch` option enables historical test-based candidate selection. Leave it disabled when evaluating on a held-out test set and choose checkpoints using validation.

## Meta head

```bash
python trainhead_esifcd.py \
  --dataset WHUCD --data_dir /path/to/WHU-CD256 --architecture esifcd_v4 \
  --test_split val \
  --model_path /path/to/model_best.pth.tar \
  --epochs 400 --batch_size 8 --amp --folder runs/whu_meta
```

Use the validation-selected `model_best.pth.tar` from the numbered base run folder. The best Meta checkpoint is written to `runs/whu_meta/meta/model_best.pth.tar`. The base checkpoint must share the selected decoder and auxiliary heads. The head learns per-pixel weights for the primary and auxiliary logits with a BCE + Dice objective. Backbone parameters are frozen. The refactored trainer retains the historical train-mode behavior of backbone normalization buffers. `--test_split` names the split used for epoch scoring and checkpoint selection in this trainer. The example uses validation.

## Paper configuration

Section IV-B reports AdamW with a base LR of 0.0005, cosine decay, weight decay of 0.0002, 256 × 256 training crops, and a typical batch size of 8 for base training.

| Dataset | Base epochs | Warmup epochs |
| --- | ---: | ---: |
| LEVIR-CD | 15,000 | 600 |
| LEVIR-CD+ | 9,000 | 450 |
| S2Looking | 3,000 | 150 |
| CDD | 500 | 50 |
| SYSU-CD | 450 | 10 |
| WHU-CD | 1,000 | 20 |

The paper describes 400 Meta epochs, 3 warmup epochs, AdamW at 0.001, and tenfold LR drops every 100 epochs. The archived Meta trainer uses **one** warmup epoch and quarter-budget milestones. The commands document the release workflow. They have not been verified as exact replacements for the paper's original training jobs.
