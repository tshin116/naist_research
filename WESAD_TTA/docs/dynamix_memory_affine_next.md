# DynaMix Memory Affine: Next Ablation

## Goal

This experiment keeps gamma-only memory adaptation and tests three controls for pseudo-label collapse: aligned dropout settings, soft class queues, and class-coverage-aware update strength. Both update orders remain causal and use no target labels or future batches.

## Online Update Modes

`predict_then_adapt` preserves the previous behavior:

```text
predict x_t -> store x_t -> replay update -> effect starts at x_(t+1)
```

`adapt_then_predict` uses only the currently available unlabeled batch:

```text
provisional prediction of x_t
-> temporary candidates from past memory + x_t
-> replay update
-> final prediction of x_t
-> store final prediction in formal memory
```

The provisional candidates are not committed to memory. Future batches and target labels are never accessed.

## Soft Queue

Hard mode stores each sample in its argmax queue. Soft mode stores up to `soft_queue_topk` queue assignments whose class probability is at least `soft_queue_threshold`. Every entry retains the queue class, class probability, entropy, argmax label, confidence, and raw input. The loss remains entropy/diversity based; queue labels only control replay composition.

`soft_memory_size_class_i` reports soft queue assignments for each class. This allows direct inspection of whether class-2 candidates increase.

## Coverage-aware Update

```text
coverage_ratio = replay_num_classes / num_classes
effective_lr = base_lr * max(min_coverage_ratio, coverage_ratio ** coverage_lr_power)
```

With `coverage_steps_mode: scale`:

```text
effective_steps = max(1, round(base_steps * max(min_coverage_ratio, coverage_ratio)))
```

Low-coverage replay is weakened rather than completely disabled. Diagnostics include coverage, effective LR, and effective steps for every batch.

## WESAD 3-class Command

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods \
    source norm tent \
    dynamix_ema_tent_dropout_off \
    dynamixbn_no_affine_dropout_off \
    dynamix_memory_gamma_only_div \
    dynamix_memory_gamma_only_div_adapt_then_predict \
    dynamix_memory_gamma_only_div_softqueue \
    dynamix_memory_gamma_only_div_coverage \
    dynamix_memory_gamma_only_div_softqueue_coverage \
    dynamix_memory_gamma_only_div_adapt_soft_coverage \
  --run_name WESAD3class_DynaMixMemoryAffine_NextAblation
```

Analyze the completed result:

```bash
python tools/analyze_dynamix_memory_affine_next.py \
  logs/wesad/compare_source_tent_oftta/<result-directory>
```
