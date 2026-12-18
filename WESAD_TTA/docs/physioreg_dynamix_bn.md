# PhysioReg-DynaMixBN

## Motivation

PhysioReg-DynaMixBN extends DynaMixBN by introducing a temporal stability gate. The gate suppresses current-batch normalization and entropy-based affine updates when the target stream appears temporally unstable, such as during affective transitions, motion artifacts, or sensor noise. This design is motivated by wearable affect recognition, where physiological responses evolve smoothly over time and do not appear as independent random samples.

## Strict-online Order

For batch `t`, a no-current-statistics probe estimates its mean prediction distribution. Only source statistics and target EMA statistics accumulated through batch `t-1` are used by this probe. The temporal gate and BN mixture are then fixed, batch `t` is evaluated, and its BN statistics update the target EMA once. Optional affine adaptation runs after the returned logits have been computed, so it affects batch `t+1` and later only. Target labels, future batches, source training samples, and memory are not used.

## Gates

```text
diversity_gate = H(p_bar_t) / log(C)
m = 0.5 * (p_bar_t + p_bar_ema)
js = 0.5 KL(p_bar_t || m) + 0.5 KL(p_bar_ema || m)
temporal_stability_gate = clip(exp(-js / stability_tau), min_stability_gate, 1)
current_gate = diversity_gate * temporal_stability_gate
```

The first batch uses temporal stability `1`. After gating, `p_bar_ema` is updated causally with `pbar_momentum`.

```text
N_eff += batch_size * temporal_stability_gate
rho = 1 - exp(-N_eff / rho_k)
w_batch = w_batch_max * current_gate
w_ema = (1 - w_batch) * rho
w_source = (1 - w_batch) * (1 - rho)
```

## Optional Safe Entropy

The default `physioreg_dynamix_bn` changes BN statistics only. `physioreg_dynamix_bn_safe_entropy` updates BN gamma/beta after prediction using:

```text
L = current_gate * mean_sample_entropy
  + affine_reg_weight * source_affine_squared_distance
```

## Run

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source norm tent oftta dynamix_ema_tent \
    physioreg_dynamix_bn physioreg_dynamix_bn_safe_entropy \
  --run_name WESAD3class_PhysioRegDynaMixBN
```

Dataset configuration supplies `num_classes` and `label_mode`, so the same method names can be used with WESAD 2-class, CASE, and EmoWear configurations.
