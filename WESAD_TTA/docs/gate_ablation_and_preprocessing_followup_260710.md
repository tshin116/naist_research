# Gate Ablation and Preprocessing Follow-up

## Purpose

This note records the additional checks requested before editing the paper text.
No changes were made to the paper content after the request to run experiments first.

## 1. Diversity-gate ablation on WESAD 3-class

### Compared conditions

- `online_percentile_dynamix_bn_smoothed`
  - Original dynamic Online Percentile BN Mixing.
  - `w_batch` depends on diversity gate, smoothed online percentile, and risk.
- `online_fixed_weight_bn_mixing_wb013`
  - Diagnostic ablation.
  - `w_batch = 0.13` fixed.
  - Gate dependence is also removed from source-to-EMA evidence, so EMA grows with batch count rather than `batch_size * gate`.
- `online_fixed_ratio_bn_mixing_meanmatched`
  - Diagnostic ablation.
  - Fixed ratio matched to the dynamic method's WESAD3c mean weights:
    - `w_source = 0.563995`
    - `w_ema = 0.303596`
    - `w_batch = 0.132409`

### Result logs

- Main run:
  - `logs/wesad/compare_source_tent_oftta/260710_025214_WESAD3class_GateVsFixedRatioAblation_260710/`
- Earlier fixed-current-only run:
  - `logs/wesad/compare_source_tent_oftta/260710_025051_WESAD3class_GateVsFixedWeight_wb013_260710/`

### Macro-F1 summary

| Method | Macro-F1 | Std | F1-0 | F1-1 | F1-2 |
|---|---:|---:|---:|---:|---:|
| Dynamic Online Percentile BN Mixing | 0.6169 | 0.1763 | 0.8696 | 0.6447 | 0.3363 |
| Fixed `w_batch=0.13`, gate-free EMA evidence | 0.6224 | 0.1868 | 0.7917 | 0.6449 | 0.4307 |
| Mean-matched fixed source/EMA/current ratio | 0.5753 | 0.1607 | 0.8505 | 0.5553 | 0.3199 |

### Interpretation

- The mean-matched fixed-ratio ablation is clearly worse than the dynamic method:
  - Mean difference vs dynamic: `-0.0416`
  - Wins/losses vs dynamic: `2 / 13`
- Therefore, replacing the entire dynamic mixture with a fixed average ratio does not explain the WESAD gain.
- The fixed `w_batch=0.13` condition is slightly higher on average:
  - Mean difference vs dynamic: `+0.0055`
  - Wins/losses vs dynamic: `5 / 10`
- However, this condition is not a clean mean-matched gate ablation because removing gate from EMA evidence increases mean EMA weight:
  - Dynamic mean weights: `w_source=0.5640`, `w_ema=0.3036`, `w_batch=0.1324`
  - Fixed-current condition: `w_source=0.1830`, `w_ema=0.6870`, `w_batch=0.1300`
- The safest paper claim is:
  - Dynamic diversity gating is not merely equivalent to a fixed average source/EMA/current ratio.
  - Some of the gain may also come from source/EMA anchoring and the EMA schedule.
  - A full fixed-weight grid would be needed before claiming the diversity gate itself is the sole causal mechanism.

## 2. Preprocessing normalization follow-up

### Implemented

To address future leakage in CASE/EmoWear preprocessing without changing old results, the following were added:

- CASE initial-window normalization switch:
  - `data_processing/case.py`
- EmoWear initial-window normalization switch:
  - `data_processing/emowear.py`
- New dataset configs:
  - `cfg/dataset/case_arousal_initialnorm.yaml`
  - `cfg/dataset/case_valence_initialnorm.yaml`
  - `cfg/dataset/emowear_arousal_initialnorm.yaml`
  - `cfg/dataset/emowear_valence_initialnorm.yaml`

The new configs use:

```yaml
normalization_scope: initial_windows
calibration_windows: 64
```

This keeps existing full-recording-normalized configs unchanged and writes to separate processed/cache/checkpoint paths.

### Smoke check

One subject was successfully loaded/preprocessed for each new config:

- CASE arousal: `S1`
- CASE valence: `S1`
- EmoWear arousal: `02-9TZO`
- EmoWear valence: `02-9TZO`

### Completed full re-run

The full Option A re-run was completed for CASE and EmoWear. Each dataset/task was retrained with `normalization_scope: initial_windows` and `calibration_windows: 64`, then reevaluated with the paper-method comparison set.

Training logs:

- `logs/case/train_fixed_loso/260710_113611/loso_fixed_epoch_results.csv`
- `logs/case/train_fixed_loso/260710_114443/loso_fixed_epoch_results.csv`
- `logs/emowear/train_fixed_loso/260710_120508/loso_fixed_epoch_results.csv`
- `logs/emowear/train_fixed_loso/260710_131524/loso_fixed_epoch_results.csv`

Comparison logs:

- `logs/case/compare_source_tent_oftta/260710_142531_CASEArousal_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`
- `logs/case/compare_source_tent_oftta/260710_142552_CASEValence_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`
- `logs/emowear/compare_source_tent_oftta/260710_142612_EmoWearArousal_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`
- `logs/emowear/compare_source_tent_oftta/260710_142645_EmoWearValence_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`

Average Macro-F1:

| Dataset/task | Source | Norm | Tent | OFTTA | TEMA | DUA | NOTE | DELTA | OP-BN Mixing Smoothed | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CASE arousal | 0.3898 | 0.5727 | 0.5730 | 0.5786 | 0.4246 | 0.4231 | 0.5709 | 0.5246 | 0.4668 | OFTTA |
| CASE valence | 0.3831 | 0.5672 | 0.5671 | 0.5653 | 0.3966 | 0.3954 | 0.5641 | 0.5458 | 0.4530 | Norm |
| EmoWear arousal | 0.4501 | 0.4839 | 0.4839 | 0.4823 | 0.4499 | 0.4494 | 0.4840 | 0.4700 | 0.4759 | NOTE |
| EmoWear valence | 0.4679 | 0.4765 | 0.4765 | 0.4777 | 0.4665 | 0.4668 | 0.4768 | 0.4751 | 0.4723 | OFTTA |

Interpretation:

- The preprocessing leakage concern is now addressed for CASE and EmoWear by an initial-window normalization procedure matching the WESAD online constraint.
- CASE remains a useful contrast: current-batch normalization methods recover from low Source performance to around `0.56--0.58` Macro-F1.
- EmoWear remains a boundary condition: all methods stay close to `0.45--0.48`, so it should not be over-interpreted as strong evidence about protocol-dependent TTA behavior.
- OP-BN Mixing Smoothed is not the best method on CASE/EmoWear under initial-window normalization; it should be presented as a strict online diagnostic BN-mixing variant, not as a universal SOTA method.
