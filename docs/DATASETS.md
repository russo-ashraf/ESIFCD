# Dataset preparation

The evaluation expects aligned RGB pairs and one binary mask per pair. Files in all three directories must share a filename, including the extension. Binary labels use **0** for unchanged and **255** for changed.

| Dataset | Source | Default root under `data/` | Test split | Tiled test pairs |
| --- | --- | --- | --- | ---: |
| LEVIR-CD | [Dataset project](https://justchenhao.github.io/LEVIR/) | `LEVIR-CD/LEVIR` | `test_256` | 2,048 |
| LEVIR-CD+ | [Dataset authors](https://github.com/S2Looking/Dataset) | `LEVIR-CD+` | `test_256` | 5,568 |
| S2Looking | [Dataset authors](https://github.com/S2Looking/Dataset) | `S2Looking` | `test_256` | 16,000 |
| CDD | [Dataset paper](https://isprs-archives.copernicus.org/articles/XLII-2/565/2018/) | `CDD` | `test` | 3,000 |
| SYSU-CD | [Dataset authors](https://github.com/liumency/SYSU-CD) | `SYSU-CD` | `test` | 4,000 |
| WHU-CD | [WHU building change dataset](https://gpcv.whu.edu.cn/data/building_dataset.html) | `WHU-CD256` | `test` | 768 |

Download datasets from their providers. The GitHub release assets contain checkpoints only. Other tiled releases may use different partitions. Compare the split and count before comparing results.

```text
data/WHU-CD256/test/
├── A/       # Time A RGB
├── B/       # Time B RGB
└── label/   # Binary change mask
```

S2Looking uses `Image1/`, `Image2/`, and `label/`. The default command uses the binary mask in `label/`.

Prepare 256 × 256 tiles from the matching time images and mask in the same order. Preserve the original dataset split before tiling. The tiling script pads incomplete edge tiles, so use the same padding and split policy for your comparison.

```bash
python Dataset_Cropping_preprocess.py \
  --input_dir /path/to/source/test \
  --output_dir data/LEVIR-CD/LEVIR/test_256 \
  --subfolders A B label --patch_size 256
```

Pass `--data_dir /path/to/dataset/root` to override the default. The value is the directory containing the split, not the split directory itself.
