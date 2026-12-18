# DynaMix Memory Affine Next Ablation: WESAD 3-class

## Protocol

- WESAD 3-class, all 15 LOSO target subjects
- Original online stream order, batch size 64
- No target labels or future batches used for adaptation
- Result: `logs/wesad/compare_source_tent_oftta/260619_022123_WESAD3class_DynaMixMemoryAffine_NextAblation/`

## Average Performance

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
|---|---:|---:|---:|---:|---:|
| DynaMix EMA-Tent, dropout off | 0.7236 | 0.6071 | 0.8653 | 0.6324 | 0.3237 |
| DynaMixBN no affine, dropout off | 0.7233 | 0.6068 | 0.8650 | 0.6323 | 0.3231 |
| Gamma-only + diversity | 0.7306 | 0.6148 | 0.8711 | 0.6368 | 0.3366 |
| Adapt then predict | **0.7309** | **0.6179** | 0.8702 | 0.6363 | **0.3473** |
| Soft queue | 0.7289 | 0.6115 | 0.8701 | 0.6364 | 0.3280 |
| Coverage-aware | 0.7248 | 0.6086 | 0.8657 | 0.6345 | 0.3257 |
| Soft queue + coverage | 0.7245 | 0.6077 | 0.8657 | 0.6343 | 0.3232 |
| Adapt first + soft queue + coverage | 0.7253 | 0.6100 | 0.8651 | 0.6354 | 0.3296 |

## Conclusions

### Dropout-aligned comparison

With `disable_dropout: true` for both methods, DynaMix EMA-Tent and DynaMixBN no-affine differ by only `+0.0003` Macro-F1. The older difference between `0.6172` and `0.6068` was therefore not a clean affine-update effect. Current-batch affine adaptation remains negligible under the aligned condition.

### Gamma-only baseline reproduces the previous improvement

Gamma-only + entropy/diversity improves Macro-F1 by `+0.0080` over no-affine and improves 11 of 15 subjects. Final gamma L2 change is `0.3825`; beta remains exactly fixed.

### Adapt-then-predict is the best candidate

Adapt-then-predict reaches Macro-F1 `0.6179`, improving by `+0.0111` over no-affine, `+0.0032` over predict-then-adapt gamma-only, and `+0.0108` over dropout-aligned DynaMix EMA-Tent. It also gives the highest class-2 F1 (`0.3473`).

It improves the gamma-only baseline on 5 subjects, worsens 6, and ties 4. The mean gain is positive because it specifically repairs important failures: S2 improves from `0.3936` to `0.4056`, and S7 from `0.8570` to `0.8948`.

### Soft queue improves coverage but not accuracy

Soft queue increases three-class replay batches from 55 to 63 and class-2 replay coverage from `58.9%` to `68.2%`. Nevertheless, Macro-F1 falls from `0.6148` to `0.6115`. Ambiguous samples are duplicated across queues; because replay still uses entropy minimization rather than class-conditioned supervision, increased nominal coverage does not guarantee useful class-2 gradients.

### Coverage-aware update is too conservative at current scaling

Coverage control reduces mean effective LR from `0.0010` to `0.0007`, mean steps from `5.0` to `3.71`, and final gamma L2 from `0.3825` to `0.2293`. Macro-F1 drops to `0.6086`. It reduces S7 degradation but substantially weakens the useful S2 update. The current `min_coverage_ratio=0.34` and simultaneous LR/step scaling over-attenuate adaptation.

### Combined soft/coverage candidates are not best

Soft + coverage reaches `0.6077`; adapt-first + soft + coverage reaches `0.6100`. Coverage control partially recovers the soft-queue S7 failure, but neither exceeds the simple hard-queue adapt-then-predict method.

## Recommendation

Use `dynamix_memory_gamma_only_div_adapt_then_predict.yaml` as the next primary candidate. It is causal, uses only the current unlabeled batch and past memory, keeps beta fixed, and provides the best mean Macro-F1 and class-2 F1 in this experiment.

Do not use soft queue as a default without changing how soft assignments affect the loss. If coverage control is revisited, scale either LR or steps, not both, or raise the minimum factor.
