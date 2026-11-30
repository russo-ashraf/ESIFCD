# Verification

The three released Meta checkpoints were evaluated with the splits and options in the [model zoo](MODEL_ZOO.md). They also loaded strictly in the refactored evaluator and produced identical CPU logits to the original implementation on the same paired input. The [README](../README.md#results) reports CDD from the released checkpoint evaluation and the other datasets from the paper.

The base and Meta trainers each completed a one-epoch execution check on a four-pair subset. The check covered training, validation, writing checkpoints, and loading the base checkpoint into the Meta trainer.

## Check the visualization

After running the README command with `--visualize-dir vis_out/whu`, verify the output against the source WHU-CD tiles:

```bash
python scripts/verify_whu_panels.py \
  --data data/WHU-CD256/test \
  --panels vis_out/whu \
  --output vis_out/whu/panel_verification.csv
```

For each panel, the script checks the time A image, time B image, and ground truth against the input files pixel for pixel. It checks the prediction is binary and verifies all four error map colors against the rendered prediction and ground truth. This tool expects the same 256 × 256 WHU-CD tiles used for evaluation, with no further crop of larger scenes.

The WHU-CD check used 12 rendered panels. The evaluation and visualization examples in the README use the same tiled split.
