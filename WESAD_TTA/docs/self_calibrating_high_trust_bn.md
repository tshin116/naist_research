# Self-Calibrating HighTrust BN

## Purpose

`self_calibrating_high_trust_bn` preserves the Optuna-derived HighTrust mapping while calibrating it online from the current target subject's unlabeled stream. It does not use target labels, future batches, other subjects' results, memory replay, entropy updates, or affine updates.

## Method

For the current batch, the diversity gate and raw HighTrust weight are

```text
g_t = H(mean_i p_i) / log(C)
w_hightrust = 0.6536459375078321 * g_t^6.970079083459943
```

There is deliberately no `0.3*g_t` term or weight floor. Prediction-distribution change is measured by Jensen-Shannon divergence from the previous batch. Temporal stability is the ratio between the median of prior JS values and the current JS value. Confidence stability similarly compares the median prior sample entropy with current sample entropy. Both use `1.0` until two historical values exist.

```text
risk = (1 - temporal_stability) * (1 - confidence_stability)
w_batch = (1 - risk) * w_hightrust
```

Thus current statistics are reduced only when an abrupt change and increased uncertainty occur together. `rho`, source weight, and EMA weight follow the Optuna HighTrust implementation. The current batch updates target EMA statistics after prediction, so the updated EMA is used from the next batch onward.

## Run

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source norm tent oftta dynamix_ema_tent \
    dynamix_high_trust_bn_optuna_dev5 self_calibrating_high_trust_bn \
  --run_name WESAD3class_SelfCalibratingHighTrustBN
```

Holdout-only comparison:

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods dynamix_high_trust_bn_optuna_dev5 self_calibrating_high_trust_bn \
  --subjects S7 S8 S9 S10 S11 S13 S14 S15 S16 S17 \
  --run_name WESAD3class_SelfCalibratingHighTrustBN_Holdout10
```
