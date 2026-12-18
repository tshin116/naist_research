# Unified TTA Results for the Paper (2026-07-03)

## 1. Purpose

This report replaces cross-run copy-and-paste comparisons with one unified
evaluation generation. All methods in the main comparison were evaluated in the
same process, with the same current code, processed cache, checkpoint set,
subject order, batch size 64, chronological stream, and seed 42.

The paper-facing comparison excludes EMA-Tent and fixed-coefficient DynaMixBN.
EMA-Tent uses preliminary WESAD-derived settings, while fixed DynaMixBN contains
the difficult-to-justify maximum current-batch coefficient. The two strict
online label-free percentile variants are retained.

## 2. Unified Conditions

- Git HEAD: `ab82db277c79f6105a544354234d38b5943a9168`
- Worktree: dirty; the new percentile implementations/configs and several
  checkpoints are not represented by the Git commit alone.
- Methods: Source, Norm, Tent, OFTTA, TEMA, DUA, NOTE, DELTA, Online Percentile
  BN Mixing (Unsmoothed), and Online Percentile BN Mixing (Smoothed).
- Batch size: 64; final incomplete batch retained.
- Seed: 42.
- Stream: chronological, without target shuffling.
- Metric: subject-level macro-F1 followed by the unweighted mean across subjects.
- Aggregation rule: use the CSV row `Subject == "Average"`. Never average the
  already appended `Average` and `Std` rows again.
- No target labels are used by adaptation. The percentile methods use no future
  batch, labeled development subject, memory replay, entropy update, or BN
  affine update.

Dataset/config/checkpoint combinations:

| Task | Dataset config | Checkpoint directory | Subjects |
|---|---|---|---:|
| WESAD 3-class | `cfg/dataset/wesad_3class.yaml` | `ckpt_3class` | 15 |
| WESAD 2-class | `cfg/dataset/wesad_binary_processed.yaml` | `ckpt_fixed` | 15 |
| CASE arousal | `cfg/dataset/case_arousal.yaml` | `ckpt_case_arousal` | 30 |
| CASE valence | `cfg/dataset/case_valence.yaml` | `ckpt_case_valence` | 30 |
| EmoWear arousal | `cfg/dataset/emowear_arousal.yaml` | `ckpt_emowear_arousal` | 48 |
| EmoWear valence | `cfg/dataset/emowear_valence.yaml` | `ckpt_emowear_valence` | 48 |

Aggregate SHA-256 values over sorted checkpoint file hashes:

| Directory | Aggregate SHA-256 |
|---|---|
| `ckpt_3class` | `a9a84b849f08bbe419be3f49accec9a0eba19cf72a4f0d335fc8dd355e3497c6` |
| `ckpt_fixed` | `0ca92c9bef9b7df296758e59a70e0601a65d0f3f77ea011e43c2634e54014c42` |
| `ckpt_case_arousal` | `c90fad1f4c13c76a86d3533f10f925945db3f947ee864bb1dc3ccc2112a14bdc` |
| `ckpt_case_valence` | `08731ff2cf62de855fe2684ff2d5a672980372525c5ce21999cc364f661a26a1` |
| `ckpt_emowear_arousal` | `684932e127a47f7785bd8885a0cfe94c1c7bea10097b63b3a31fcfdae538b607` |
| `ckpt_emowear_valence` | `bdbcb7e22d762dd1dd66dde35b913c5af5f4a7fddbfb3b9f8df4e11327aeda52` |

## 3. Unified Macro-F1 Results

Values are mean across subjects. Parentheses contain subject-level population
standard deviation, not repeated-run standard deviation.

| Method | WESAD 3c | WESAD 2c | CASE Aro. | CASE Val. | EmoWear Aro. | EmoWear Val. |
|---|---:|---:|---:|---:|---:|---:|
| Source | 0.5285 (.1394) | 0.6737 (.1901) | 0.4073 (.1123) | 0.4545 (.1534) | 0.4612 (.0751) | 0.4846 (.0575) |
| Norm | 0.3964 (.0625) | 0.6063 (.0606) | 0.5618 (.0966) | **0.5671** (.1123) | 0.4759 (.0614) | 0.4914 (.0430) |
| Tent | 0.3963 (.0625) | 0.6061 (.0606) | **0.5622** (.0964) | 0.5670 (.1123) | 0.4760 (.0613) | 0.4915 (.0434) |
| OFTTA | 0.4499 (.0716) | 0.5646 (.0953) | 0.5457 (.1123) | 0.5544 (.1077) | 0.4687 (.0665) | 0.4847 (.0563) |
| TEMA | 0.5629 (.1537) | 0.7063 (.2114) | 0.4308 (.1360) | 0.4653 (.1444) | 0.4608 (.0705) | 0.4881 (.0544) |
| DUA | 0.5519 (.1499) | 0.7061 (.2142) | 0.4280 (.1343) | 0.4629 (.1457) | 0.4606 (.0707) | 0.4887 (.0540) |
| NOTE | 0.4012 (.0648) | 0.6112 (.0627) | 0.5549 (.1031) | 0.5666 (.1168) | **0.4762** (.0557) | 0.4926 (.0533) |
| DELTA | 0.4059 (.1294) | 0.6719 (.1686) | 0.5382 (.1034) | 0.4971 (.0968) | 0.4560 (.0675) | 0.4685 (.0640) |
| Online Percentile (Unsmoothed) | **0.6217** (.1750) | **0.7428** (.1864) | 0.4925 (.1251) | 0.5098 (.1116) | 0.4650 (.0731) | **0.4978** (.0641) |
| Online Percentile (Smoothed) | 0.6169 (.1763) | 0.7426 (.1873) | 0.4863 (.1300) | 0.5215 (.1231) | 0.4664 (.0717) | 0.4921 (.0554) |

The corresponding average accuracies are:

| Method | WESAD 3c | WESAD 2c | CASE Aro. | CASE Val. | EmoWear Aro. | EmoWear Val. |
|---|---:|---:|---:|---:|---:|---:|
| Source | 0.6915 | 0.8059 | 0.4961 | 0.5357 | 0.4889 | 0.5029 |
| Norm | 0.4542 | 0.7501 | 0.5660 | 0.5825 | 0.4942 | 0.5031 |
| Tent | 0.4542 | 0.7501 | 0.5664 | 0.5824 | 0.4943 | 0.5031 |
| OFTTA | 0.5231 | 0.6207 | 0.5653 | 0.5880 | 0.4891 | 0.5047 |
| TEMA | 0.7135 | 0.8246 | 0.5058 | 0.5409 | 0.4844 | 0.5024 |
| DUA | 0.7054 | 0.8223 | 0.5037 | 0.5394 | 0.4843 | 0.5031 |
| NOTE | 0.4595 | 0.7519 | 0.5597 | 0.5822 | 0.4947 | 0.5052 |
| DELTA | 0.4741 | 0.7362 | 0.5508 | 0.5138 | 0.4725 | 0.4878 |
| Online Percentile (Unsmoothed) | **0.7318** | **0.8359** | 0.5428 | 0.5558 | 0.4846 | **0.5109** |
| Online Percentile (Smoothed) | 0.7274 | 0.8349 | 0.5417 | 0.5697 | 0.4878 | 0.5052 |

## 4. Subject-Level Reliability

Two-sided paired Wilcoxon tests use per-subject macro-F1. No multiple-comparison
correction is applied, so these are descriptive supporting tests.

| Task | Comparison | Mean delta | Win/tie/loss | p |
|---|---|---:|---:|---:|
| WESAD 3c | Unsmoothed - Source | +0.0933 | 10/1/4 | 0.0186 |
| WESAD 3c | Smoothed - Source | +0.0884 | 9/1/5 | 0.0303 |
| WESAD 3c | Unsmoothed - Norm | +0.2254 | 14/0/1 | 0.00085 |
| WESAD 3c | Smoothed - Norm | +0.2205 | 14/0/1 | 0.00085 |
| WESAD 2c | Unsmoothed - Source | +0.0691 | 12/0/3 | 0.0181 |
| WESAD 2c | Smoothed - Source | +0.0689 | 12/0/3 | 0.0181 |
| CASE Aro. | Unsmoothed - Norm | -0.0693 | 8/0/22 | 0.00871 |
| CASE Aro. | Smoothed - Norm | -0.0755 | 10/0/20 | 0.00711 |
| CASE Val. | Unsmoothed - Norm | -0.0573 | 7/0/23 | 0.00123 |
| CASE Val. | Smoothed - Norm | -0.0455 | 9/0/21 | 0.0221 |
| EmoWear Aro. | Smoothed - Norm | -0.0095 | 21/0/27 | 0.226 |
| EmoWear Val. | Unsmoothed - Norm | +0.0064 | 28/0/20 | 0.401 |

Smoothed versus unsmoothed is not significant on any task (all `p >= 0.098`).
Norm and Tent are effectively identical on every task, supporting the
interpretation that the BN statistics, rather than the one small affine update,
dominate their behavior.

## 5. Interpretation for the Result Section

1. WESAD is the clearest positive case for history-aware BN mixing. The
   unsmoothed and smoothed variants improve WESAD 3-class macro-F1 over Source
   by 0.0933 and 0.0884, and over Norm by 0.2254 and 0.2205.
2. The result also holds for WESAD 2-class: both variants reach about 0.743,
   above Source (0.674), Norm/Tent (0.606), and the other tested methods.
3. CASE gives the opposite result. Current-batch Norm/Tent are strongest, while
   percentile mixing is significantly worse than Norm. This supports the paper's
   protocol-dependent argument rather than a universal-method claim.
4. EmoWear differences are small. NOTE is numerically best for arousal and the
   unsmoothed percentile variant for valence, but the percentile gains over
   Source/Norm are not statistically significant.
5. Smoothing prevents extreme early percentiles by construction, but does not
   produce a consistent performance gain. It should be presented as a stability
   variant, not as a uniformly superior method.
6. The evidence supports: collection protocol and stream composition determine
   whether current-batch normalization or historical BN-statistics mixing is
   preferable.

## 6. Why Previous Tables Disagreed

### 6.1 Different run generations

The old all-method rows and percentile rows came from separate run generations:

- Old all-method comparison: 2026-06-16.
- Online Percentile comparison: 2026-06-23.
- Minimal memory comparison: 2026-06-24.

Those runs did not store immutable manifests containing code hash, config
hashes, checkpoint hashes, and processed-cache hashes. They therefore cannot be
treated as one experimental table even when method names and dataset names look
the same.

### 6.2 Confirmed aggregation bug

Some previous values were obtained by taking a mean over all rows of a CSV that
already contained `Average` and `Std` rows. This produced values such as WESAD
Smoothed `0.5910` instead of the correct `0.616883`. The same issue affected the
five-dataset minimal-memory table. The correct value is the existing `Average`
row or a mean over subject rows after excluding `Average` and `Std`.

### 6.3 Current unified rerun

The current WESAD/CASE baseline values reproduce the 2026-06-16 all-method run
exactly. The current percentile values are close to their 2026-06-23 standalone
runs, but they are now taken from the same unified process as every baseline.
The final paper table should therefore use Section 3 of this report, not mix old
tables.

EmoWear is a stronger provenance problem: all arousal/valence checkpoint files
are modified in the current Git worktree. The current unified run is internally
consistent, but it cannot be asserted to use byte-identical checkpoints to the
old run because the old logs contain no checkpoint hashes.

### 6.4 Method order and exact reproducibility

Small differences between a standalone percentile run and the unified run can
also arise when old artifacts lack a complete execution manifest. The final
numbers are defined by the unified run directories below. Exact future
reproduction requires preserving the dirty implementation/config files and
checkpoint hashes, not only Git HEAD.

## 7. Required Changes to `main.tex`

Current file: `docs/paper_tex/main.tex`.

The current manuscript still:

- lists and explains EMA-Tent in `Compared Methods`;
- states that EMA-Tent is best on WESAD;
- includes EMA-Tent in `tab:all_methods`;
- separates the percentile methods into a table populated from an older run.

Recommended correction:

1. Remove EMA-Tent from the compared-method paragraph and result discussion.
2. Integrate Unsmoothed and Smoothed into `tab:all_methods`.
3. Use the exact unified values from Section 3.
4. Add WESAD 2-class as a robustness result, either as an extra column or a
   compact supplementary table.
5. Retain the existing method equations and the statement that no target label
   or labeled development subject controls the percentile methods.
6. Keep the memory table separate because it is an analysis probe, not a main
   comparison method.

Paper-ready summary:

> Online Percentile BN Mixing achieved the highest macro-F1 on both WESAD
> 3-class (0.622) and WESAD 2-class (0.743), whereas current-batch Norm/Tent
> were strongest on CASE (0.562 arousal and 0.567 valence). Differences on
> EmoWear were small. These results indicate that historical BN-statistics
> mixing is beneficial for WESAD's block-structured stream but is not a
> universally superior normalization strategy.

## 8. Primary Result Artifacts

- WESAD 3-class:
  `logs/wesad/compare_source_tent_oftta/260703_080724_WESAD3class_PaperUnifiedAllMethods_260703/`
- WESAD 2-class:
  `logs/wesad/compare_source_tent_oftta/260703_081008_WESAD2class_PaperUnifiedAllMethods_260703/`
- CASE arousal:
  `logs/case/compare_source_tent_oftta/260703_080750_CASEArousal_PaperUnifiedAllMethods_260703/`
- CASE valence:
  `logs/case/compare_source_tent_oftta/260703_080814_CASEValence_PaperUnifiedAllMethods_260703/`
- EmoWear arousal:
  `logs/emowear/compare_source_tent_oftta/260703_080838_EmoWearArousal_PaperUnifiedAllMethods_260703/`
- EmoWear valence:
  `logs/emowear/compare_source_tent_oftta/260703_080921_EmoWearValence_PaperUnifiedAllMethods_260703/`

Each directory contains:

- `source_tent_oftta_comparison.csv`: subject-level and aggregate metrics.
- `source_tent_oftta_comparison.md`: rendered metric table.
- `source_tent_oftta_average.png`: average metric figure.
- `source_tent_oftta_macro_f1.png`: subject-level macro-F1 figure.
- `ema_tent_batch_diagnostics.csv`: diagnostics for methods exposing them; the
  historical filename is generic and does not imply EMA-Tent was run.
- `tta_stream_summary.csv`: stream and diagnostics summary.

## 9. Documentation Inventory

The repository contains 418 Markdown files: 50 non-log documents and 368
generated log reports. Generated log Markdown files duplicate the CSV results;
the six directories in Section 8 are the authoritative generation for the
paper's final comparison.

### Main project and older baseline documents

- `README.md`, `Readme.md`: project usage and historical overview.
- `PROJECT_OVERVIEW_FOR_SUPERVISOR.md`, `SHARING_GUIDE.md`: sharing inventory.
- `paper_results_ema_tent.md`, `ema_tent_gate_diagnostics_analysis.md`,
  `wesad_2class_ema_tent_analysis.md`: older EMA-Tent evidence; not used in the
  final main comparison.
- `case_ema_tent_hparam_grid_analysis.md`,
  `case_method_heterogeneity_interpretation.md`: older CASE tuning/interpretation.
- `dynamix_no_entropy_ablation_analysis.md`: entropy-removal ablation.

### Protocol, related work, and paper audits

- `docs/paper_evidence_inventory_protocol_tta.md`: broad evidence/path inventory.
- `docs/result_numeric_consistency_audit.md`: table inconsistency and aggregation
  bug audit.
- `docs/tent_effect_cross_domain_analysis.md`: Norm/Tent and BN-statistics analysis.
- `docs/related_work_notes.md`,
  `docs/external_tta_methods_research_memo.md`: prior-method positioning.
- `docs/emowear_feasibility_report.md`,
  `docs/emowear_full_experiment_results.md`: EmoWear preprocessing and experiments.

### Final percentile-method evidence

- `docs/online_percentile_dynamix_bn.md`: unsmoothed method.
- `docs/online_percentile_dynamix_bn_cross_dataset_results_ja.md`: old standalone
  cross-dataset results.
- `docs/online_percentile_dynamix_bn_smoothed.md`: smoothed method.
- `docs/online_percentile_dynamix_bn_smoothed_cross_dataset_results_ja.md`: old
  standalone smoothed results.
- This report supersedes their numeric tables for the final all-method comparison.

### HighTrust, temporal, and Optuna diagnostic branches

- `docs/dynamix_high_trust_transition_aware.md`
- `docs/dynamix_high_trust_transition_aware_wesad3_results.md`
- `docs/dynamix_high_trust_transition_confidence_aware.md`
- `docs/dynamix_high_trust_transition_confidence_aware_wesad3_results.md`
- `docs/dynamix_transition_confidence_cross_dataset_results.md`
- `docs/self_calibrating_high_trust_bn.md`
- `docs/self_calibrating_high_trust_bn_cross_dataset_results_ja.md`
- `docs/self_calibrating_high_trust_bn_smoke_analysis_ja.md`
- `docs/dynamix_optuna_case_emowear_heldout_results.md`
- `docs/physioreg_dynamix_bn.md`
- `docs/physioreg_dynamix_bn_wesad3_results.md`

These branches are diagnostic or label-tuned comparisons and should not be
merged into the strict label-free main table.

### Memory and replay evidence

- `docs/dynamix_memory_affine.md`
- `docs/dynamix_memory_affine_next.md`
- `docs/dynamix_memory_affine_wesad3_results.md`
- `docs/dynamix_memory_affine_next_wesad3_results.md`
- `docs/dynamix_memory_gamma_next_experiment_summary.md`
- `docs/dynamix_memory_latest_summary_ja.md`
- `docs/dynamix_memory_current_vs_replay_ablation_ja.md`
- `docs/dynamix_feature_diverse_memory.md`
- `docs/minimal_balanced_memory_affine_probe_results_ja.md`
- `docs/dynamix_oftta_ablation_guide.md`

The minimal probe is the appropriate paper evidence: it controls BN statistics,
learning rate, one-step gamma-only update, loss, and online order, changing only
current versus balanced replay composition. Its result remains a separate
diagnostic: replay changes pseudo-class composition but does not materially
improve macro-F1 under the minimal update.

### Japanese method-description archive

- `新手法の説明文/dynamix_ema_oftta_method.md`
- `新手法の説明文/dynamix_ema_tent_method.md`
- `新手法の説明文/dynamix_high_trust_memory_affine_method.md`
- `新手法の説明文/dynamix_memory_affine_method.md`
- `新手法の説明文/dynamix_memory_gamma_optuna_method.md`
- `新手法の説明文/ema_tent_method.md`
- `新手法の説明文/mem_oftta_method.md`
- `新手法の説明文/mi_dynamic_ema_tent_method.md`

These explain historical variants but are not authoritative sources for the
final unified numbers.

## 10. Reproducibility Actions

Before paper submission:

1. Commit the percentile implementations, configs, comparison script, and the
   exact intended checkpoints or publish their immutable hashes.
2. Add a run manifest containing Git commit, dirty diff hash, full merged config,
   checkpoint hashes, processed-cache hashes, subject list, seed, and method order.
3. Generate LaTeX tables directly from each CSV `Average` row.
4. Add an automated check that common methods have identical subject-level
   predictions when reused in multiple tables from the same run generation.
5. Never combine rows from different timestamped directories in one paper table.

