# ESIFCD-Meta model zoo

The initial release includes trained Meta weights for CDD, SYSU-CD, and WHU-CD. **LEVIR-CD, LEVIR-CD+, and S2Looking weights are coming soon.**

Download `ESIFCD_evaluation_assets.tar.gz` from the [GitHub Releases page](https://github.com/russo-ashraf/ESIFCD/releases), extract it at the repository root, and run `sha256sum -c environment/evaluation_weights.sha256`. The archive also includes the shared GLCM encoder checkpoint used by the evaluation and training code.

| Dataset argument | Decoder | Test split | Checkpoint under `models/weights/esifcd_meta/` |
| --- | --- | --- | --- |
| `CDD` | [esifcd_v5](../models/esifcd_v5.py) with [CDD PACE](../utils/buildingblocks_cdd.py) | `test` | `esifcd_meta_cdd_96.7.pth.tar` |
| `SYSUCD` | [esifcd_v4](../models/esifcd_v4.py) | `test` | `esifcd_meta_sysucd_83.48.pth.tar` |
| `WHUCD` | [esifcd_v4](../models/esifcd_v4.py) | `test` | `esifcd_meta_whucd_95.3.pth.tar` |

Use `--meta --fusion attn --amp --threshold 0.50` for these checkpoints. The default `--architecture auto` selects the decoder using `--dataset`. See the [README](../README.md#evaluate-a-checkpoint) for a complete evaluation command.

The [results table](../README.md#results) reports the released checkpoint score for CDD and the published paper values for the other datasets. The supplied checkpoints can be scored on your local splits with the evaluator.
