# DynaMix HighTrust Transition-Confidence-Aware

## Purpose

DynaMixHighTrustTransitionConfidenceAware extends Transition-Aware HighTrust DynaMixBN by suppressing the additional high-trust current-batch boost only when the unlabeled target stream shows both an abrupt temporal change and increased prediction uncertainty. This avoids treating all affective transitions as harmful, since confident transitions may indicate a true shift to a new affective state where current-batch statistics are useful.

It uses no target labels, future batches, source training samples, memory, entropy adaptation, affine adaptation, or additional hyperparameters.

## Causal Signals

Temporal stability is unchanged from `dynamix_high_trust_transition_aware`:

```text
temporal_stability = min(1, median(previous_js) / (current_js + eps))
```

The current probe's mean sample entropy is compared with only previous entropy values:

```text
confidence_stability = 1
    if history size < 2 or median(previous_entropy) <= eps
confidence_stability = min(1, median(previous_entropy) / (current_entropy + eps))
    otherwise
```

Current JS and entropy are appended after both values have been computed.

## BN Weight

```text
base = w_batch_max * gate
hightrust = high_trust_batch_weight(gate)
bonus = max(0, hightrust - base)

bonus_multiplier = 1 - (1 - temporal_stability) * (1 - confidence_stability)
w_batch = base + bonus_multiplier * bonus
```

The bonus remains unchanged when either stability equals one. It is suppressed only when temporal and confidence stability are both below one.

## Run

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source norm tent oftta dynamix_ema_tent \
    dynamix_high_trust_memory_affine \
    dynamix_high_trust_transition_aware \
    dynamix_high_trust_transition_confidence_aware \
  --run_name WESAD3class_HighTrustTransitionConfidenceAware
```

The same method name can be used with WESAD 2-class, CASE, and EmoWear dataset configurations.
