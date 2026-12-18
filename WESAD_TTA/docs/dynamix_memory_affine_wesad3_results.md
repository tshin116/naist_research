# DynaMix Memory Affine: WESAD 3-class Results

## Experiment

- Dataset: WESAD baseline/stress/amusement 3-class
- Protocol: LOSO, all 15 target subjects, original stream order
- Batch size: 64
- Result directory: `logs/wesad/compare_source_tent_oftta/260619_013743_WESAD3class_DynaMixMemoryAffine_FullAblation/`
- Online order: evaluate batch, add evaluated samples to memory, then update for the next batch

## Average Results

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
|---|---:|---:|---:|---:|---:|
| Source | 0.6915 | 0.5285 | 0.8790 | 0.4747 | 0.2317 |
| Norm | 0.4554 | 0.3972 | 0.5462 | 0.4345 | 0.2110 |
| Tent | 0.4553 | 0.3970 | 0.5461 | 0.4340 | 0.2110 |
| DynaMix EMA-Tent | 0.7201 | **0.6172** | 0.8600 | 0.6322 | **0.3594** |
| DynaMixBN no affine | 0.7233 | 0.6068 | 0.8650 | 0.6323 | 0.3231 |
| DynaMixBN current Tent | 0.7236 | 0.6071 | 0.8653 | 0.6324 | 0.3237 |
| Memory entropy | 0.7325 | 0.6015 | 0.8785 | 0.6363 | 0.2896 |
| Memory entropy + diversity | 0.7336 | 0.6044 | 0.8801 | 0.6368 | 0.2965 |
| Memory entropy + topology | 0.7325 | 0.6018 | 0.8794 | 0.6363 | 0.2896 |
| Memory entropy + diversity + topology | **0.7339** | 0.6052 | **0.8802** | 0.6368 | 0.2985 |
| Memory gamma only | 0.7306 | 0.6148 | 0.8711 | **0.6368** | 0.3366 |
| Memory gamma + beta | 0.7336 | 0.6044 | 0.8801 | 0.6368 | 0.2965 |
| Memory high LR | 0.6820 | 0.4624 | 0.8674 | 0.4433 | 0.0764 |

## Findings

### 1. Current-batch Tent barely changes affine parameters

Current-batch adaptation changed final gamma/beta by only about `0.0042/0.0037` in L2. Its Macro-F1 gain over no-affine DynaMixBN was `+0.0003`; 12 of 15 subjects were exactly unchanged. This supports the original hypothesis that one current batch and a small learning rate provide too little affine adaptation.

### 2. Memory replay makes affine adaptation substantially stronger

The standard memory variants updated all 107 stream batches and reached mean final gamma/beta changes of approximately `0.38/0.29`. Mean replay size was `16.3`, with `2.09` pseudo classes. Therefore the implementation successfully increases affine movement while retaining online evaluation.

### 3. Stronger affine movement does not guarantee better Macro-F1

Entropy-only memory improved 10 subjects but reduced mean Macro-F1 by `0.0053` relative to no-affine DynaMixBN. Large failures on S7 (`-0.2267`) and S2 (`-0.0880`) outweighed modest improvements elsewhere. Accuracy increased because predictions shifted toward already dominant/easier classes, while class-2 F1 decreased.

### 4. Gamma-only is the safest memory variant

Gamma-only improved 11 of 15 subjects over no-affine DynaMixBN and increased mean Macro-F1 by `+0.0080`. It kept beta unchanged and avoided the largest gamma+beta failures. Its average Macro-F1 (`0.6148`) is close to DynaMix EMA-Tent (`0.6172`), although it does not exceed it.

Gamma+beta has a median improvement over gamma-only, but severe degradation on S7 (`-0.2052`) and S2 (`-0.1034`) makes its mean worse by `0.0103`. Beta adaptation is therefore high-risk under noisy pseudo labels.

### 5. Diversity helps slightly; topology has little effect at current weights

Adding diversity to entropy improved mean Macro-F1 from `0.6015` to `0.6044`. Adding both diversity and topology reached `0.6052`. Topology loss was nonzero in only 50 of 107 batches because many replay batches lacked enough distinct pseudo classes or already satisfied the margin. Most subject predictions were unchanged at the current weights.

### 6. Aggressive high-LR adaptation collapses

The high-LR setting reduced Macro-F1 to `0.4624` and class-2 F1 to `0.0764`. Its mean predicted maximum-class ratio was `0.955`, and only `1.27` predicted classes appeared per batch. Final gamma/beta L2 changes reached `3.86/2.90`, roughly ten times the standard memory setting. `lr=0.01` with 10 steps is too aggressive.

### 7. Balanced memory cannot recover a missing pseudo class

Of 107 replay batches, the standard memory variants contained all three pseudo classes only 48 times; 38 replay batches contained one class. Class balancing can equalize available pseudo classes but cannot create a class the model never predicts. High-LR adaptation reduced three-class replay coverage to 18 batches and increased one-class replay to 59 batches.

## Conclusion

The online memory mechanism solves the narrow optimization problem: BN affine parameters move much more than with current-batch Tent. However, unrestricted gamma+beta or high-LR updates amplify pseudo-label bias. For the next experiment, `gamma_only`, `lr=1e-3`, five replay steps, and entropy + diversity is the strongest default from this ablation. Further tuning should target confidence filtering and replay class coverage rather than increasing learning rate or steps.

The comparison with the older `DynaMixEMATent` configuration is not a perfectly isolated dropout ablation: the new variants set `disable_dropout: true`, while the older configuration does not explicitly set it. Conclusions about memory should primarily use comparisons among the new no-affine/current/memory variants, which share the same dropout behavior.
