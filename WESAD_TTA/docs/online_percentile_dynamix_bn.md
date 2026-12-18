# Online Percentile DynaMixBN

## Purpose

`online_percentile_dynamix_bn` is a strict online label-free variant. It does not use target labels, future batches, labeled development subjects, other subjects' results, source training samples, Optuna parameters, memory replay, entropy updates, or BN affine updates.

## Online Weight

The current batch diversity gate is

```text
g_t = H(mean_i softmax(logits_i)) / log(C)
```

Its rank is computed against prior gates from the same target subject only:

```text
q_t = count(g_past <= g_t) / count(g_past)
```

For the first batch, `q_t=g_t`. The current gate is appended only after its rank has been computed. The raw weight has no ceiling, power, or floor:

```text
w_raw = g_t * q_t
```

Temporal stability compares the current prediction distribution with the previous batch using Jensen-Shannon divergence. Confidence stability compares current sample entropy with the median prior entropy. Both references contain past batches only.

```text
risk = (1-temporal_stability) * (1-confidence_stability)
w_batch = (1-risk) * w_raw
```

The source/EMA schedule uses standard DynaMixBN constants `rho_k=128` and `ema_momentum=0.8`. Prediction precedes the EMA update, and the updated EMA is used from the next batch.

## Run

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source norm tent oftta dynamix_ema_tent \
    dynamix_high_trust_bn_optuna_dev5 self_calibrating_high_trust_bn \
    online_percentile_dynamix_bn \
  --run_name WESAD3class_OnlinePercentileDynaMixBN
```

The same method name can be used with CASE and EmoWear dataset configurations.
