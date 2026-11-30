# Paper tables

The tables below summarize the supplied manuscript. The [published article](https://doi.org/10.1109/ACCESS.2025.3612956) has the complete comparisons and benchmark protocols. The [main results table](../README.md#results) uses the released checkpoint evaluation for CDD.

## Efficiency on LEVIR-CD

Selected rows from Table 8. The paper describes a 16 × 6 × 256 × 256 input batch and a Tesla V100 with 32 GB. Throughput is measured in paired inputs per second.

| Model | AMP | Params (M) | FLOPs (G) | Pairs/s | F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| SChanger-base | No | 2.37 | 18.28 | 73.93 | 92.87 |
| SChanger-base | Yes | 2.37 | 18.28 | 124.64 | 92.87 |
| ESIFCD-Var5 | No | 17.68 | 12.70 | 82.64 | 92.78 |
| ESIFCD-Var5 | Yes | 17.68 | 12.70 | 165.70 | 92.78 |
| ESIFCD-Meta | No | 17.68 | 12.33 | 81.57 | 93.19 |
| ESIFCD-Meta | Yes | 17.68 | 12.33 | 165.22 | 93.19 |

## Components on LEVIR-CD

Table 9 uses half of the standard training epochs for the five base ablations. The F1 values and timing here belong to this ablation setting.

| Variant | ADFU | CRAM | PACE | RLKB | Params (M) | FLOPs (G) | Pairs/s | P (%) | R (%) | F1 (%) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Var1 | — | — | — | — | 14.52 | 7.60 | 246.50 | 82.02 | 94.78 | 87.94 |
| Var2 | Yes | — | — | — | 14.86 | 7.80 | 208.56 | 89.32 | 90.06 | 89.69 |
| Var3 | Yes | Yes | — | — | 15.18 | 8.99 | 178.96 | 92.45 | 91.39 | 91.92 |
| Var4 | Yes | Yes | Yes | — | 17.61 | 12.45 | 92.71 | 92.86 | 91.65 | 92.25 |
| Var5 | Yes | Yes | Yes | Yes | 17.67 | 12.66 | 83.14 | 92.42 | 92.32 | 92.37 |
| Meta | Yes | Yes | Yes | Yes | 17.68 | 12.30 | 82.07 | 93.69 | 92.70 | 93.19 |

The repository's decoder revision names (`esifcd_v3`, `esifcd_v4`, `esifcd_v5`) identify checkpoint layouts. Table 9's variant numbers denote component ablations.

## MetaCNNGate across datasets

F1 in percent from Table 10. The paper reports 83.14 pairs/s for Var5 and 82.07 pairs/s for Meta in this comparison.

| Model | LEVIR-CD | LEVIR-CD+ | S2Looking | CDD | SYSU-CD | WHU-CD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESIFCD-Var5 | 92.78 | 86.80 | 67.89 | 95.92 | 83.25 | 94.92 |
| ESIFCD-Meta | 93.19 | 87.89 | 70.10 | 95.95 | 83.48 | 95.30 |

## Pretraining and ADFU fusion on LEVIR-CD

| Pretraining (Table 11) | P (%) | R (%) | F1 (%) |
| --- | ---: | ---: | ---: |
| ImageNet | 92.76 | 92.81 | 92.79 |
| IAILD | 92.96 | 92.70 | 92.83 |
| ImageNet + IAILD | 92.54 | 92.42 | 92.47 |

| ADFU fusion (Table 12) | Params (M) | FLOPs (G) | P (%) | R (%) | F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate | 17.67 | 12.66 | 93.05 | 92.27 | 92.66 |
| Attention | 17.67 | 12.66 | 93.29 | 92.58 | 92.94 |
| Sum | 17.51 | 12.57 | 93.09 | 92.39 | 92.74 |
