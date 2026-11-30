# ESIFCD

**Efficient Spectral Inception Former Change Detector** predicts a binary change mask from two aligned optical images of the same scene.

**Paper:** Russo Ashraf, Adri Priadana, Xuan-Thuy Vo, Ge Cao, Tien-Dat Tran, and Kang-Hyun Jo. [ESIFCD: A Dual-Temporal Cross-Domain Fusion Network for Remote Sensing Change Detection](https://doi.org/10.1109/ACCESS.2025.3612956). *IEEE Access*, 2025.

[Installation](#installation) · [Datasets](docs/DATASETS.md) · [Checkpoints](docs/MODEL_ZOO.md) · [Training](docs/TRAINING.md) · [Paper tables](docs/PAPER_RESULTS.md)

## Model

A shared ESIF encoder processes both dates using spatial, spectral, and texture features. The learned GLCM encoder supplies the texture maps. ADFU combines absolute and learned differences, and CRAM exchanges features across four resolutions. PACE adds patch context and the reparameterizable large-kernel blocks refine the change maps. ESIFCD-Meta uses a pixel-wise gate to combine the primary prediction with four auxiliary predictions.

```mermaid
flowchart LR
    A["Time A RGB"] --> E["Shared ESIF encoder"]
    B["Time B RGB"] --> E
    E --> D["ADFU differences"]
    D --> C["CRAM across four scales"]
    C --> P["PACE and large-kernel refinement"]
    P --> H["Primary and four auxiliary logits"]
    H --> M["MetaCNNGate"]
    M --> O["Binary change mask"]
```

## Results

The table shows ESIFCD-Meta results. The CDD row uses the released checkpoint evaluation. The other rows use the published paper values.

| Dataset | Precision (%) | Recall (%) | F1 (%) | Checkpoint availability |
| :-- | --: | --: | --: | :-- |
| LEVIR-CD | 93.69 | 92.70 | **93.19** | Coming soon |
| LEVIR-CD+ | 88.08 | 87.73 | **87.89** | Coming soon |
| S2Looking | 73.52 | 67.03 | **70.10** | Coming soon |
| CDD | 96.82 | 96.58 | **96.69** | Included |
| SYSU-CD | 85.91 | 81.18 | **83.48** | Included |
| WHU-CD | 96.23 | 94.38 | **95.30** | Included |

The paper reports **17.68M parameters**, **12.33 GFLOPs**, and **165.22 pairs/s** with AMP for ESIFCD-Meta in Table 8. Throughput refers to the paper's Tesla V100 setup with a `16 × 6 × 256 × 256` input batch. See the [paper tables](docs/PAPER_RESULTS.md) for model comparisons, ablations, and the timing context.

## Installation

Tested with Python 3.9.23, PyTorch 2.6.0, torchvision 0.21.0, and CUDA 12.4.

```bash
conda env create -f environment/environment.yml
conda activate esifcd
export PYTHONNOUSERSITE=1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r environment/requirements.txt
```

## Download weights and prepare data

The [model zoo](docs/MODEL_ZOO.md) lists the available checkpoints and their options. Download `ESIFCD_evaluation_assets.tar.gz` from the [GitHub Releases page](https://github.com/russo-ashraf/ESIFCD/releases) and extract it at the repository root.

```bash
tar -xzf ESIFCD_evaluation_assets.tar.gz
sha256sum -c environment/evaluation_weights.sha256
```

Download the imagery and labels from the original [dataset providers](docs/DATASETS.md). The examples below use 256 × 256 WHU-CD tiles under `data/WHU-CD256/`. For evaluation, put the `A/`, `B/` and `label/` folders under `test/`. For training, also prepare `train/` and `val/` in the same layout.

## Evaluate a checkpoint

```bash
python evaluate_esifcd.py \
  --dataset WHUCD --data_dir data/WHU-CD256 --test_split test \
  --meta --fusion attn --amp --threshold 0.50 --batch_size 8 --workers 4 \
  --model_path models/weights/esifcd_meta/esifcd_meta_whucd_95.3.pth.tar
```

The evaluator prints pixel-level precision, recall, and F1 over the full test split. Use the dataset argument, split, and weight filename in the [model zoo](docs/MODEL_ZOO.md) for CDD and SYSU-CD.

## Visualize predictions

[The visualization module](visualize_esifcd.py) runs through the evaluator. Add `--visualize-dir` to choose the output folder and `--visualize-limit` to choose how many panels to write.

```bash
python evaluate_esifcd.py \
  --dataset WHUCD --data_dir data/WHU-CD256 --test_split test \
  --meta --fusion attn --amp --threshold 0.50 --batch_size 8 --workers 4 \
  --model_path models/weights/esifcd_meta/esifcd_meta_whucd_95.3.pth.tar \
  --visualize-dir vis_out/whu --visualize-limit 12
```

The evaluator still scores the full split. It writes 12 PNG panels showing both dates, ground truth, the predicted mask, and the error map, with white spacing between panels. Green marks true positives, black true negatives, yellow false positives, and red false negatives.

## Train ESIFCD

Train the base detector on one CUDA GPU. This example uses the GLCM initializer included in the evaluation assets.

```bash
torchrun --standalone --nproc-per-node=1 train_cd.py \
  --dataset WHUCD --data_dir data/WHU-CD256 --architecture esifcd_v4 \
  --epochs 1000 --warmup_epochs 20 --val_epoch 0 --batch_size 8 \
  --amp --save_dir runs/whu_base
```

Then train the Meta head. Replace `/path/to/model_best.pth.tar` with the validation-selected base checkpoint from the numbered run folder under `runs/whu_base/`.

```bash
python trainhead_esifcd.py \
  --dataset WHUCD --data_dir data/WHU-CD256 --architecture esifcd_v4 \
  --test_split val --model_path /path/to/model_best.pth.tar \
  --epochs 400 --batch_size 8 --amp --folder runs/whu_meta
```

The Meta trainer selects checkpoints on `val` and saves the best one as `runs/whu_meta/meta/model_best.pth.tar`. To evaluate it on the held-out test split, substitute that path into the evaluation command above. See the [training guide](docs/TRAINING.md) for optional pretraining and the paper settings.

## Citation

```bibtex
@article{ashraf2025esifcd,
  author  = {Ashraf, Russo and Priadana, Adri and Vo, Xuan-Thuy and
             Cao, Ge and Tran, Tien-Dat and Jo, Kang-Hyun},
  title   = {{ESIFCD}: A Dual-Temporal Cross-Domain Fusion Network for
             Remote Sensing Change Detection},
  journal = {IEEE Access},
  year    = {2025},
  volume  = {13},
  pages   = {167227--167249},
  doi     = {10.1109/ACCESS.2025.3612956}
}
```

The source tree includes an [Apache 2.0 license](LICENSE). Follow the dataset providers' terms for imagery and labels.
