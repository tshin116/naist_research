# DynaMix Memory Gamma: Next Experiment Summary

## Status

All requested runs completed on 2026-06-19. An earlier interrupted CASE valence
directory is retained only for traceability; the rerun reported below is the
valid result.

All memory methods use online `adapt_then_predict`: batch *t* is adapted with
unlabelled data available through batch *t*, then predicted. Future batches and
target labels are never used.

## WESAD 3-Class Sweep

The full 15-subject LOSO sweep compared 10 lightweight settings. The strongest
setting was gamma-only, `lr=0.002`, 5 steps, diversity weight 0.1, and confidence
threshold 0.45.

| Setting | Macro-F1 | F1-2 | Delta vs no affine | Improved / worse subjects |
| --- | ---: | ---: | ---: | ---: |
| DynaMixBN no affine | 0.6068 | 0.3231 | 0.0000 | - |
| DynaMix EMA-Tent, dropout off | 0.6071 | 0.3237 | +0.0003 | 2 / 1 |
| Gamma, predict-then-adapt | 0.6148 | 0.3366 | +0.0080 | 11 / 2 |
| Gamma, adapt-then-predict baseline | 0.6179 | 0.3473 | +0.0111 | 9 / 4 |
| Gamma, `lr=0.002`, 5 steps | **0.6268** | **0.3673** | **+0.0200** | **12 / 2** |
| Gamma, `lr=0.001`, 8 steps | 0.6238 | 0.3613 | +0.0170 | 10 / 4 |

The `lr=0.002` candidate improved S2 by +0.0817 Macro-F1 and +0.2133 F1-2
relative to no affine. Its final gamma L2 change was 0.7777; beta remained
exactly unchanged. This is stronger than the baseline gamma change of 0.3958,
but did not produce an average class-2 collapse.

## Ablations

- **Adapt timing:** adapt-then-predict improved Macro-F1 from 0.6148 to 0.6179
  and F1-2 from 0.3366 to 0.3473 over predict-then-adapt.
- **Diversity:** weight 0.0/0.05/0.1/0.2 produced Macro-F1
  0.6168/0.6172/0.6179/0.6184. The effect is positive but small.
- **Confidence:** thresholds 0.0 and 0.35 both reached 0.6183 versus 0.6179 at
  0.45. Threshold selection was not a major factor in this sweep.
- **LR/steps:** `lr=0.002, steps=5` outperformed `lr=0.001, steps=8`; the gain
  is not explained only by the nominal number of updates.
- **Replay coverage:** all principal hard-queue settings had the same mean
  replay class count (2.1963) and class-2 coverage (0.5888). Performance gains
  therefore came from update strength/timing, not changed replay composition.

## External Validation Completed

| Dataset | No affine | Baseline adapt | `lr=0.002,s=5` | `lr=0.001,s=8` | Best overall comparator |
| --- | ---: | ---: | ---: | ---: | ---: |
| WESAD 2-class | 0.7452 | 0.7502 | 0.7511 | **0.7541** | 0.7541 |
| CASE arousal | 0.4638 | 0.4676 | 0.4668 | **0.4683** | Norm 0.5625 |
| CASE valence | **0.5177** | 0.5135 | 0.5108 | 0.5128 | Tent 0.5719 |
| EmoWear arousal | **0.4716** | 0.4708 | 0.4703 | 0.4697 | Tent 0.4770 |
| EmoWear valence | 0.4877 | 0.4879 | **0.4884** | 0.4875 | 0.4884 |

WESAD 2-class supports a small transferable benefit over no affine. CASE
arousal does not support superiority over conventional normalization: gamma
memory improves its DynaMixBN baseline slightly, but remains far below Norm and
Tent. CASE valence is worse than no affine for all three gamma settings and is
also far below Norm/Tent. EmoWear differences are negligible: the largest
change from no affine is -0.0019 on arousal and +0.0007 on valence.

Subject-level stability also differs by dataset. The `lr=0.002` candidate
improved/worsened subjects relative to no affine as follows: WESAD 2-class
10/4, CASE arousal 15/10, CASE valence 12/13, EmoWear arousal 19/25, and
EmoWear valence 23/25. Its worst subject-level change was -0.0947 on CASE
valence, so the stronger WESAD setting is not the safest external setting.

## Current Conclusion

The evidence supports the narrower claim that stabilizing BN
statistics with DynaMixBN and adapting gamma with online memory can add
personalization on WESAD. Adapt-then-predict is beneficial in the 3-class task,
and moderate strengthening (`lr=0.002`, 5 steps) improves both Macro-F1 and
class-2 F1 without changing beta. Existing experiments still show that beta
updates, excessive LR, soft queues, and coverage-aware scaling are unstable or
ineffective.

The cross-dataset results do not support a universal improvement claim. The
method transfers weakly to WESAD 2-class, is inferior to Norm/Tent on CASE, and
is effectively neutral on EmoWear. A defensible paper conclusion is therefore
that gamma-only online memory adaptation is useful under WESAD's short,
class-biased stream conditions, while its benefit depends on the dataset and
the quality of the underlying DynaMixBN behavior.

## Result Paths

- WESAD 3-class sweep: `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep`
- WESAD 3-class analysis: `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep/dynamix_memory_gamma_sweep_analysis.md`
- WESAD 2-class: `logs/wesad/compare_source_tent_oftta/260619_030257_WESAD2class_DynaMixMemoryGamma_BestTransfer`
- CASE arousal: `logs/case/compare_source_tent_oftta/260619_030614_CASEArousal_DynaMixMemoryGamma_BestTransfer`
- CASE valence: `logs/case/compare_source_tent_oftta/260619_102322_CASEValence_DynaMixMemoryGamma_BestTransfer_Rerun`
- EmoWear arousal: `logs/emowear/compare_source_tent_oftta/260619_102405_EmoWearArousal_DynaMixMemoryGamma_BestTransfer`
- EmoWear valence: `logs/emowear/compare_source_tent_oftta/260619_102543_EmoWearValence_DynaMixMemoryGamma_BestTransfer`
- Interrupted CASE valence output (invalid): `logs/case/compare_source_tent_oftta/260619_030703_CASEValence_DynaMixMemoryGamma_BestTransfer`
