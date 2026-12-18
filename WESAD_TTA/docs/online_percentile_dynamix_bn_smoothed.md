# Online Percentile DynaMixBN Smoothed

## Purpose

`online_percentile_dynamix_bn_smoothed` is a strict online label-free variant that keeps `online_percentile_dynamix_bn` intact while replacing only the empirical percentile rank with a parameter-free smoothed rank. It uses no target labels, future batches, labeled development subjects, Optuna-derived parameters, memory replay, entropy update, or BN affine update.

## Smoothed Percentile

For the current diversity gate `g_t`, prior target-subject gates define

```text
n = len(gate_history)
count_le = count(g_past <= g_t)
```

The unsmoothed method uses `count_le / n`, with `q_t=g_t` for the first batch. The smoothed variant uses

```text
q_t = 0.5                         if n = 0
q_t = (count_le + 1) / (n + 2)    otherwise
```

The current batch is appended to history only after `q_t` is computed. The BN current weight remains

```text
w_raw = g_t * q_t
risk = (1-temporal_stability)(1-confidence_stability)
w_batch = (1-risk) * w_raw
```

Source/EMA/current mixing uses standard DynaMixBN defaults: `rho_k=128` and `ema_momentum=0.8`.

## Run

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source norm tent oftta dynamix_ema_tent \
    self_calibrating_high_trust_bn online_percentile_dynamix_bn \
    online_percentile_dynamix_bn_smoothed \
  --run_name WESAD3class_OnlinePercentileSmoothedDynaMixBN
```
