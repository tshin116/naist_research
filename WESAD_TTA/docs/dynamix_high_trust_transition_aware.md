# DynaMix HighTrust Transition-Aware

## Purpose

DynaMixHighTrustTransitionAware keeps the standard DynaMixBN current-batch contribution but suppresses only the additional high-trust current-batch boost when the unlabeled target stream shows an abrupt temporal change in its prediction distribution. This uses the observation that label-free temporal stability signals can detect affective transitions to some extent, while avoiding the overly conservative behavior of directly multiplying the entire current-batch BN weight by a stability gate.

The method uses no target labels, future batches, source training samples, memory, affine adaptation, or new stability hyperparameters.

## Parameter-Free Stability

The existing gate probe produces the current mean prediction distribution `p_bar_t`. Its Jensen-Shannon divergence from the previous batch is compared with the median of previously observed divergences.

```text
js_t = JS(p_bar_t, p_bar_{t-1})
js_ref = median(previous js values)

stability = 1                                      if history size < 2
stability = 1                                      if js_ref <= eps
stability = min(1, js_ref / (js_t + eps))          otherwise
```

The current JS value is appended only after stability has been calculated, so no future information is used.

## BN Weight

```text
base = w_batch_max * gate
hightrust = high_trust_batch_weight(gate)
bonus = max(0, hightrust - base)
w_batch = base + stability * bonus
```

Thus `w_batch` remains between standard DynaMixBN and HighTrust DynaMixBN. An abrupt transition can remove the bonus but cannot reduce the standard DynaMixBN contribution.

## Run

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source norm tent oftta dynamix_ema_tent \
    dynamix_high_trust_memory_affine dynamix_high_trust_transition_aware \
  --run_name WESAD3class_HighTrustTransitionAware
```

The adaptation is dataset-independent and can be selected with the same method name for CASE and EmoWear configurations.
