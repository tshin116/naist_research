# Paper Evidence Inventory: Protocol-aware TTA for Wearable Affect Recognition

Repository root: `/home/shinsaku-t/work/naist_reserch/WESAD_TTA`

## 1. Executive Summary

- Main paper axis: characterize how affect-data collection protocols create target streams and batch compositions, and how those structures change TTA/TTN behavior in wearable physiological emotion recognition.
- DynaMixBN role: analysis method for separating BN-statistics effects from entropy-based BN-affine updates. It should not be framed primarily as a new state-of-the-art TTA method.
- Memory / replay role: diagnostic probe for testing how the class composition of the adaptation batch affects BN-affine adaptation. It should not be framed as a NOTE/DELTA-style new memory method.
- Strict label-free variants: `online_percentile_dynamix_bn` and `online_percentile_dynamix_bn_smoothed` avoid target labels, future batches, other-subject labels, and Optuna-derived parameters during adaptation and control.
- Tuned / upper-bound variants: `dynamix_high_trust_bn_optuna_dev5`, dataset-specific Optuna configs, and memory-gamma best settings use labeled development subjects or post-hoc model selection. They are useful as controlled upper-bound or exploratory evidence, not strict online label-free claims.
- Strongest current story: WESAD normal-order streams contain block/batch bias where naive Norm/Tent can fail, while DynaMix-style BN-statistics control recovers performance. CASE/EmoWear show different stream regimes where Norm/Tent can be stronger, supporting the protocol-dependent TTA argument.

## 2. DynaMixBN-related Evidence

### 2.1 Method variants

### DynaMix EMA-Tent / DynaMixBN

- Role in paper:
  - Main analysis method for dynamic source / EMA / current BN-statistics mixing.
  - Use together with no-entropy ablation to show BN statistics dominate over Tent-style affine updates on WESAD.
- Implementation:
  - `TTA/adapt_algorithm/mi_dynamic_ema_tent.py`
- Config:
  - `cfg/algorithm/dynamix_ema_tent.yaml`
  - `cfg/algorithm/dynamix_ema_tent_no_entropy.yaml`
  - `cfg/algorithm/dynamix_ema_tent_dropout_off.yaml`
- Method description docs:
  - `新手法の説明文/dynamix_ema_tent_method.md`
  - `docs/tent_effect_cross_domain_analysis.md`
- Main result logs:
  - WESAD:
    - `logs/wesad/compare_source_tent_oftta/260616_143909_WESAD3class_TentOFTTAEMATent_DynaMixEMATent/`
    - `logs/wesad/compare_source_tent_oftta/260617_173310_WESAD3class_DynaMix_vs_NoEntropy_full/`
  - CASE arousal:
    - `logs/case/compare_source_tent_oftta/260616_144317_CASE_arousal_SourceTentOFTTAEMATent_DynaMixEMATent/`
  - CASE valence:
    - `logs/case/compare_source_tent_oftta/260616_144411_CASE_valence_SourceTentOFTTAEMATent_DynaMixEMATent/`
  - Cross-method summary:
    - `logs/summary_all_tta/source_tent_oftta_dynamix_tema_dua_rotta_note_delta_summary.csv`
    - `logs/summary_all_tta/all_datasets_all_tta_macro_f1.png`
- Key hyperparameters:
  - `w_batch_max`, `rho_k`, `ema_momentum`, diversity gate `H(p_bar)/log(C)`.
- Uses target labels during adaptation?:
  - No.
- Uses future batches?:
  - No.
- Uses other-subject labels or Optuna-tuned parameters?:
  - No for the standard config. Hyperparameters are manually fixed.
- Notes for paper:
  - WESAD 3class DynaMix EMA-Tent reached Macro-F1 `0.617207`; removing entropy update gave `0.617172`, delta `+0.000035` (`docs/tent_effect_cross_domain_analysis.md`, source log above).
  - Claim: in WESAD normal-order streams, BN-statistics control explains almost all DynaMix benefit; entropy affine update is negligible in this setting.

### Online Percentile DynaMixBN

- Role in paper:
  - Strict online label-free variant. Removes Optuna-derived HighTrust parameters and derives current-BN usage from the target subject's own past unlabeled gate history.
- Implementation:
  - `TTA/adapt_algorithm/online_percentile_dynamix_bn.py`
- Config:
  - `cfg/algorithm/online_percentile_dynamix_bn.yaml`
- Method description docs:
  - `docs/online_percentile_dynamix_bn.md`
  - `docs/online_percentile_dynamix_bn_cross_dataset_results_ja.md`
- Main result logs:
  - WESAD:
    - `logs/wesad/compare_source_tent_oftta/260623_052208_WESAD3class_OnlinePercentileDynaMixBN_AllSubjects/`
  - CASE arousal:
    - `logs/case/compare_source_tent_oftta/260623_052258_CASEArousal_OnlinePercentileDynaMixBN_AllSubjects/`
  - CASE valence:
    - `logs/case/compare_source_tent_oftta/260623_052331_CASEValence_OnlinePercentileDynaMixBN_AllSubjects/`
  - EmoWear arousal:
    - `logs/emowear/compare_source_tent_oftta/260623_052428_EmoWearArousal_OnlinePercentileDynaMixBN_AllSubjects/`
  - EmoWear valence:
    - `logs/emowear/compare_source_tent_oftta/260623_052510_EmoWearValence_OnlinePercentileDynaMixBN_AllSubjects/`
- Key hyperparameters:
  - None beyond standard DynaMixBN `rho_k=128`, `ema_momentum=0.8`; current weight uses `w_raw = g_t * q_t`.
- Uses target labels during adaptation?:
  - No.
- Uses future batches?:
  - No.
- Uses other-subject labels or Optuna-tuned parameters?:
  - No.
- Notes for paper:
  - Useful for strict label-free comparison. Unsmoothed percentile can become unstable with few subject batches.

### Online Percentile DynaMixBN Smoothed

- Role in paper:
  - Preferred strict label-free DynaMixBN variant for discussion because it reduces 0/1 percentile spikes without additional tuned parameters.
- Implementation:
  - `TTA/adapt_algorithm/online_percentile_dynamix_bn_smoothed.py`
- Config:
  - `cfg/algorithm/online_percentile_dynamix_bn_smoothed.yaml`
- Method description docs:
  - `docs/online_percentile_dynamix_bn_smoothed.md`
  - `docs/online_percentile_dynamix_bn_smoothed_cross_dataset_results_ja.md`
- Main result logs:
  - WESAD:
    - `logs/wesad/compare_source_tent_oftta/260623_165706_WESAD3class_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - CASE arousal:
    - `logs/case/compare_source_tent_oftta/260623_165821_CASEArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - CASE valence:
    - `logs/case/compare_source_tent_oftta/260623_165844_CASEValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - EmoWear arousal:
    - `logs/emowear/compare_source_tent_oftta/260623_165903_EmoWearArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - EmoWear valence:
    - `logs/emowear/compare_source_tent_oftta/260623_165940_EmoWearValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
- Key hyperparameters:
  - `rho_k=128`, `ema_momentum=0.8`; smoothed percentile `q_t=(count_le+1)/(n+2)`.
- Uses target labels during adaptation?:
  - No.
- Uses future batches?:
  - No.
- Uses other-subject labels or Optuna-tuned parameters?:
  - No.
- Notes for paper:
  - Cross-dataset summary in `docs/online_percentile_dynamix_bn_smoothed_cross_dataset_results_ja.md` reports WESAD Macro-F1: DynaMix EMA-Tent `0.5899`, SelfCal `0.6340`, OnlinePercentile `0.5957`, Smoothed `0.5910`. CASE/EmoWear gains are small and inconsistent.
  - Claim carefully: smoothing improves diagnostic stability of the gate percentile; it is not a consistent accuracy improvement.

### Optuna HighTrust BN

- Role in paper:
  - Tuned upper-bound / sensitivity analysis for increasing current-batch BN-statistics usage.
- Implementation:
  - `TTA/adapt_algorithm/dynamix_high_trust_memory_affine.py`
- Config:
  - `cfg/algorithm/dynamix_high_trust_bn_optuna_dev5.yaml`
  - Dataset-specific tuned configs in `cfg/algorithm/dynamix_high_trust_optuna_*_dev*.yaml`
- Method description docs:
  - `新手法の説明文/dynamix_high_trust_memory_affine_method.md`
  - `docs/dynamix_optuna_case_emowear_heldout_results.md`
- Main result logs:
  - WESAD:
    - `logs/wesad/compare_source_tent_oftta/260623_045133_WESAD3class_SelfCalibratingHighTrustBN_AllSubjects/`
  - CASE / EmoWear dataset-specific Optuna heldout:
    - `logs/case/compare_source_tent_oftta/260623_033907_CASEArousal_OptunaDev5_Heldout25/`
    - `logs/case/compare_source_tent_oftta/260623_033940_CASEValence_OptunaDev5_Heldout25/`
    - `logs/emowear/compare_source_tent_oftta/260623_034016_EmoWearArousal_OptunaDev8_Heldout40/`
    - `logs/emowear/compare_source_tent_oftta/260623_034118_EmoWearValence_OptunaDev8_Heldout40/`
- Key hyperparameters:
  - WESAD dev5 example: `ceiling=0.6536459375078321`, `power=6.970079083459943`, `rho_k=47.31785278548845`, `ema_momentum=0.7258364499139344`.
- Uses target labels during adaptation?:
  - No.
- Uses future batches?:
  - No.
- Uses other-subject labels or Optuna-tuned parameters?:
  - Yes, for choosing hyperparameters.
- Notes for paper:
  - Do not present as strict online label-free. Use as an upper-bound showing that the current-batch usage curve matters.
  - `docs/dynamix_optuna_case_emowear_heldout_results.md` reports dataset-specific Optuna does not transfer robustly on heldout CASE/EmoWear and can overfit.

### Self-Calibrating HighTrust BN

- Role in paper:
  - Hybrid: online label-free risk modulation on top of Optuna-derived HighTrust mapping.
- Implementation:
  - `TTA/adapt_algorithm/self_calibrating_high_trust_bn.py`
- Config:
  - `cfg/algorithm/self_calibrating_high_trust_bn.yaml`
- Method description docs:
  - `docs/self_calibrating_high_trust_bn.md`
  - `docs/self_calibrating_high_trust_bn_cross_dataset_results_ja.md`
- Main result logs:
  - WESAD:
    - `logs/wesad/compare_source_tent_oftta/260623_045133_WESAD3class_SelfCalibratingHighTrustBN_AllSubjects/`
  - CASE arousal:
    - `logs/case/compare_source_tent_oftta/260623_045236_CASEArousal_SelfCalibratingHighTrustBN_AllSubjects/`
  - CASE valence:
    - `logs/case/compare_source_tent_oftta/260623_045256_CASEValence_SelfCalibratingHighTrustBN_AllSubjects/`
  - EmoWear arousal:
    - `logs/emowear/compare_source_tent_oftta/260623_045318_EmoWearArousal_SelfCalibratingHighTrustBN_AllSubjects/`
  - EmoWear valence:
    - `logs/emowear/compare_source_tent_oftta/260623_045351_EmoWearValence_SelfCalibratingHighTrustBN_AllSubjects/`
- Key hyperparameters:
  - Uses Optuna HighTrust mapping constants, plus parameter-free online risk `risk=(1-temporal_stability)(1-confidence_stability)`.
- Uses target labels during adaptation?:
  - No.
- Uses future batches?:
  - No.
- Uses other-subject labels or Optuna-tuned parameters?:
  - Yes, because the base HighTrust curve is Optuna-derived.
- Notes for paper:
  - Useful to show the value and limitation of online self-calibration. Do not call it strict label-free.

### Transition-Aware / Transition-Confidence-Aware HighTrust

- Role in paper:
  - Diagnostic only: shows unlabeled temporal-stability signals can detect transitions, but accuracy gains are small.
- Implementation:
  - `TTA/adapt_algorithm/dynamix_high_trust_transition_aware.py`
  - `TTA/adapt_algorithm/dynamix_high_trust_transition_confidence_aware.py`
- Config:
  - `cfg/algorithm/dynamix_high_trust_transition_aware.yaml`
  - `cfg/algorithm/dynamix_high_trust_transition_confidence_aware.yaml`
- Method description docs:
  - `docs/dynamix_high_trust_transition_aware.md`
  - `docs/dynamix_high_trust_transition_aware_wesad3_results.md`
  - `docs/dynamix_high_trust_transition_confidence_aware.md`
  - `docs/dynamix_high_trust_transition_confidence_aware_wesad3_results.md`
  - `docs/dynamix_transition_confidence_cross_dataset_results.md`
- Main result logs:
  - WESAD:
    - `logs/wesad/compare_source_tent_oftta/260623_022055_WESAD3class_HighTrustTransitionAware_WithDELTA_AllSubjects/`
    - `logs/wesad/compare_source_tent_oftta/260623_024354_WESAD3class_HighTrustTransitionConfidenceAware_WithDELTA_AllSubjects/`
  - CASE arousal:
    - `logs/case/compare_source_tent_oftta/260623_025912_CASEArousal_HighTrustTransitionConfidenceAware_AllSubjects/`
  - CASE valence:
    - `logs/case/compare_source_tent_oftta/260623_025938_CASEValence_HighTrustTransitionConfidenceAware_AllSubjects/`
  - EmoWear arousal:
    - `logs/emowear/compare_source_tent_oftta/260623_030009_EmoWearArousal_HighTrustTransitionConfidenceAware_AllSubjects/`
  - EmoWear valence:
    - `logs/emowear/compare_source_tent_oftta/260623_030101_EmoWearValence_HighTrustTransitionConfidenceAware_AllSubjects/`
- Key hyperparameters:
  - No new thresholds in transition-confidence variant; confidence and temporal stability are median-based.
- Uses target labels during adaptation?:
  - No.
- Uses future batches?:
  - No.
- Uses other-subject labels or Optuna-tuned parameters?:
  - Manual or inherited HighTrust parameters; post-hoc labels used only for analysis of true-transition correlation.
- Notes for paper:
  - `docs/dynamix_high_trust_transition_aware_wesad3_results.md` reports prediction JS vs true class-distribution JS correlation `0.428` and stability vs true JS `-0.372`. This supports the protocol/transition analysis, not a main method claim.

### 2.2 Implementation and configs

- Core dispatch:
  - `TTA/setup.py`
- DynaMix implementations:
  - `TTA/adapt_algorithm/mi_dynamic_ema_tent.py`
  - `TTA/adapt_algorithm/online_percentile_dynamix_bn.py`
  - `TTA/adapt_algorithm/online_percentile_dynamix_bn_smoothed.py`
  - `TTA/adapt_algorithm/dynamix_high_trust_memory_affine.py`
  - `TTA/adapt_algorithm/self_calibrating_high_trust_bn.py`
  - `TTA/adapt_algorithm/dynamix_high_trust_transition_aware.py`
  - `TTA/adapt_algorithm/dynamix_high_trust_transition_confidence_aware.py`
  - `TTA/adapt_algorithm/physioreg_dynamix_bn.py`
- Main configs:
  - `cfg/algorithm/dynamix_ema_tent*.yaml`
  - `cfg/algorithm/online_percentile_dynamix_bn*.yaml`
  - `cfg/algorithm/dynamix_high_trust*.yaml`
  - `cfg/algorithm/self_calibrating_high_trust_bn.yaml`
  - `cfg/algorithm/physioreg_dynamix_bn*.yaml`

### 2.3 Result logs

- All-method cross-dataset comparison:
  - `logs/summary_all_tta/source_tent_oftta_dynamix_tema_dua_rotta_note_delta_summary.csv`
  - `logs/summary_all_tta/all_datasets_all_tta_macro_f1.png`
  - `logs/summary_all_tta/all_datasets_all_tta_macro_f1.pdf`
- WESAD all methods:
  - `logs/wesad/compare_source_tent_oftta/260616_201019_WESAD3class_SourceNormTentOFTTAEMATentDynaMixTEMA_DUA_RoTTA_NOTE_DELTA/`
- CASE all methods:
  - `logs/case/compare_source_tent_oftta/260616_200625_CASE_arousal_SourceNormTentOFTTAEMATentDynaMixTEMA_DUA_RoTTA_NOTE_DELTA/`
  - `logs/case/compare_source_tent_oftta/260616_200628_CASE_valence_SourceNormTentOFTTAEMATentDynaMixTEMA_DUA_RoTTA_NOTE_DELTA/`
- EmoWear all methods:
  - `logs/emowear/compare_source_tent_oftta/260616_194526_EmoWear_arousal_SourceNormTentOFTTAEMATentDynaMixTEMA_DUA_RoTTA_NOTE_DELTA/`
  - `logs/emowear/compare_source_tent_oftta/260616_194526_EmoWear_valence_SourceNormTentOFTTAEMATentDynaMixTEMA_DUA_RoTTA_NOTE_DELTA/`
- Each compare directory typically contains:
  - `source_tent_oftta_comparison.csv`
  - `source_tent_oftta_comparison.md`
  - `ema_tent_batch_diagnostics.csv`
  - `ema_tent_gate_summary.md`
  - `tta_stream_summary.csv`

### 2.4 Key findings

- WESAD normal order:
  - Norm and Tent are nearly identical and both can be much worse than Source in sequential evaluation; shuffling recovers Norm/Tent (`docs/tent_effect_cross_domain_analysis.md`).
  - DynaMix EMA-Tent and DynaMixNoEntropy are nearly identical, showing BN-statistics mixing is the dominant factor (`docs/tent_effect_cross_domain_analysis.md`).
- CASE:
  - Norm/Tent are often stronger than DynaMix variants, suggesting the stream/batch structure is different from WESAD.
- EmoWear:
  - Differences among TTA methods are generally small; strict online variants should be interpreted cautiously.
- Optuna / HighTrust:
  - Tuned current-BN usage can improve WESAD but is not robustly transferable and is not strict label-free.

### 2.5 What can be claimed

- Physiological emotion TTA is strongly protocol- and stream-dependent.
- In WESAD normal order, the way BN statistics use current batch data can dominate over entropy-minimization updates.
- Unlabeled batch-prediction distributions provide useful diagnostics for stream/batch structure.
- Strict label-free dynamic BN variants are feasible, but do not uniformly dominate Norm/Tent across all datasets.

### 2.6 What should not be claimed

- Do not claim DynaMixBN is a universally superior TTA method across WESAD, CASE, and EmoWear.
- Do not claim Optuna HighTrust or Self-Calibrating HighTrust are strict label-free methods if using Optuna-derived constants.
- Do not claim entropy-based BN-affine update is the main source of DynaMix gains on WESAD.
- Do not overstate Transition-Aware variants as performance methods; their stronger evidence is diagnostic correlation with stream transitions.

## 3. Memory / Replay-related Evidence

### 3.1 Method variants

### DynaMix Memory Affine

- Role in paper:
  - Exploratory ablation / not main method.
- Implementation:
  - `TTA/adapt_algorithm/dynamix_memory_affine.py`
- Config:
  - `cfg/algorithm/dynamixbn_no_affine.yaml`
  - `cfg/algorithm/dynamixbn_tent_current.yaml`
  - `cfg/algorithm/dynamixbn_memory_entropy.yaml`
  - `cfg/algorithm/dynamixbn_memory_entropy_div.yaml`
  - `cfg/algorithm/dynamixbn_memory_gamma_only.yaml`
  - `cfg/algorithm/dynamixbn_memory_gamma_beta.yaml`
  - `cfg/algorithm/dynamixbn_memory_high_lr.yaml`
- Method/result docs:
  - `docs/dynamix_memory_affine.md`
  - `docs/dynamix_memory_affine_wesad3_results.md`
  - `docs/dynamix_memory_latest_summary_ja.md`
- Result logs:
  - `logs/wesad/compare_source_tent_oftta/260619_013743_WESAD3class_DynaMixMemoryAffine_FullAblation/`
- What is controlled:
  - Online order, DynaMixBN statistics, BN-affine update target, replay construction, loss terms, LR/steps depending on config.
- What differs:
  - No affine, current-batch entropy update, memory replay entropy update, gamma-only, gamma+beta, high LR.
- Main findings:
  - Online memory can move BN affine parameters more than current-batch Tent.
  - Gamma+beta and high LR amplify pseudo-label bias and can degrade class-2 F1.
  - Gamma-only is safer than beta or gamma+beta.
- Usable table/figure candidates:
  - `logs/wesad/compare_source_tent_oftta/260619_013743_WESAD3class_DynaMixMemoryAffine_FullAblation/source_tent_oftta_comparison.csv`
  - `logs/wesad/compare_source_tent_oftta/260619_013743_WESAD3class_DynaMixMemoryAffine_FullAblation/ema_tent_batch_diagnostics.csv`
- Notes for paper:
  - Use as background for why a cleaner memory probe was later created. Avoid presenting this high-hyperparameter version as the final method.

### DynaMix Memory Gamma best-setting sweep

- Role in paper:
  - Ablation showing memory replay can improve WESAD under stronger gamma-only settings; not strict primary method because settings were selected after sweeps.
- Implementation:
  - `TTA/adapt_algorithm/dynamix_memory_affine.py`
- Config:
  - `cfg/algorithm/dynamix_memory_gamma_only_div_adapt_then_predict.yaml`
  - `cfg/algorithm/dynamix_memory_gamma_adapt_lr2e3_s5_div01_conf045.yaml`
  - Other sweep configs: `cfg/algorithm/dynamix_memory_gamma_adapt_lr*.yaml`
- Method/result docs:
  - `docs/dynamix_memory_gamma_next_experiment_summary.md`
  - `docs/dynamix_memory_current_vs_replay_ablation_ja.md`
- Result logs:
  - WESAD 3class sweep:
    - `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep/`
  - WESAD 2class:
    - `logs/wesad/compare_source_tent_oftta/260619_030257_WESAD2class_DynaMixMemoryGamma_BestTransfer/`
  - CASE arousal:
    - `logs/case/compare_source_tent_oftta/260619_030614_CASEArousal_DynaMixMemoryGamma_BestTransfer/`
  - CASE valence:
    - `logs/case/compare_source_tent_oftta/260619_102322_CASEValence_DynaMixMemoryGamma_BestTransfer_Rerun/`
  - EmoWear arousal:
    - `logs/emowear/compare_source_tent_oftta/260619_102405_EmoWearArousal_DynaMixMemoryGamma_BestTransfer/`
  - EmoWear valence:
    - `logs/emowear/compare_source_tent_oftta/260619_102543_EmoWearValence_DynaMixMemoryGamma_BestTransfer/`
- What is controlled:
  - DynaMixBN base, gamma-only update, memory replay, entropy/diversity loss, confidence threshold, LR/steps, online timing.
- What differs:
  - LR, steps, diversity weight, confidence threshold, predict-then-adapt vs adapt-then-predict.
- Main findings:
  - WESAD 3class: no-affine `0.6068`, dropout-aligned DynaMix EMA-Tent `0.6071`, gamma adapt baseline `0.6179`, best `lr=0.002, steps=5` `0.6268` Macro-F1 (`docs/dynamix_memory_gamma_next_experiment_summary.md`).
  - External datasets: WESAD 2class slight improvement; CASE/EmoWear effects limited and often below Norm/Tent.
  - Best WESAD improvements depend on update strength/timing and should be treated as tuned ablation evidence.
- Usable table/figure candidates:
  - `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep/dynamix_memory_gamma_sweep_analysis.md`
  - `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep/source_tent_oftta_comparison.csv`
  - `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep/ema_tent_batch_diagnostics.csv`
- Notes for paper:
  - Can support the statement that replay can alter/update BN gamma enough to affect WESAD, but it is too tuned and complex for the main protocol paper claim.

### Current-only vs Replay matched ablation

- Role in paper:
  - Diagnostic ablation for whether replay helps beyond simply increasing current-batch LR/steps.
- Implementation:
  - `TTA/adapt_algorithm/dynamix_memory_affine.py`
- Config:
  - `cfg/algorithm/dynamix_current_gamma_adapt_lr*.yaml`
  - `cfg/algorithm/dynamix_memory_gamma_adapt_lr*.yaml`
- Method/result docs:
  - `docs/dynamix_memory_current_vs_replay_ablation_ja.md`
- Result logs:
  - `logs/wesad/compare_source_tent_oftta/260619_152231_WESAD3class_CurrentVsReplayGammaMatched/`
- What is controlled:
  - Same DynaMixBN base, gamma-only, entropy/diversity, same LR and steps.
- What differs:
  - Adaptation batch is current batch versus class-balanced replay batch.
- Main findings:
  - At `lr=0.001`, current/replay Macro-F1 was `0.6062/0.6179`.
  - At `lr=0.002`, current/replay Macro-F1 was `0.6093/0.6268`, F1-2 `0.3199/0.3673`.
  - This suggests replay benefit is not explained only by larger update magnitude; adaptation-batch composition and sample reuse matter.
- Usable table/figure candidates:
  - `logs/wesad/compare_source_tent_oftta/260619_152231_WESAD3class_CurrentVsReplayGammaMatched/source_tent_oftta_comparison.csv`
  - `logs/wesad/compare_source_tent_oftta/260619_152231_WESAD3class_CurrentVsReplayGammaMatched/ema_tent_batch_diagnostics.csv`
- Notes for paper:
  - Strongest support for the analysis-probe claim: batch composition can affect BN-affine adaptation.

### Minimal current / balanced memory affine probe

- Role in paper:
  - Best-aligned diagnostic probe for the paper. It deliberately removes most hyperparameters and compares current-batch vs balanced replay under the same settings.
- Implementation:
  - `TTA/adapt_algorithm/minimal_balanced_memory_affine_probe.py`
- Config:
  - `cfg/algorithm/minimal_current_affine_probe.yaml`
  - `cfg/algorithm/minimal_balanced_memory_affine_probe.yaml`
  - Step sweep: `cfg/algorithm/minimal_current_affine_probe_s1.yaml` ... `s10.yaml`, `cfg/algorithm/minimal_balanced_memory_affine_probe_s1.yaml` ... `s10.yaml`
- Method/result docs:
  - `docs/minimal_balanced_memory_affine_probe_results_ja.md`
- Result logs:
  - WESAD:
    - `logs/wesad/compare_source_tent_oftta/260624_013143_WESAD3class_MinimalMemoryProbe/`
  - CASE arousal:
    - `logs/case/compare_source_tent_oftta/260624_013252_CASEArousal_MinimalMemoryProbe/`
  - CASE valence:
    - `logs/case/compare_source_tent_oftta/260624_013312_CASEValence_MinimalMemoryProbe/`
  - EmoWear arousal:
    - `logs/emowear/compare_source_tent_oftta/260624_013335_EmoWearArousal_MinimalMemoryProbe/`
  - EmoWear valence:
    - `logs/emowear/compare_source_tent_oftta/260624_013409_EmoWearValence_MinimalMemoryProbe/`
  - WESAD step sweep:
    - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/`
- What is controlled:
  - Strict online label-free BN stats from smoothed online percentile DynaMixBN, predict-then-adapt, Tent LR `1e-4`, gamma-only, entropy-only, one-step by default, no confidence threshold, no diversity/topology/affine regularization.
- What differs:
  - `minimal_current_affine_probe`: update batch is current batch.
  - `minimal_balanced_memory_affine_probe`: update batch is class-balanced replay from past/current saved unlabeled samples, after prediction, affecting next batch.
- Main findings:
  - Balanced replay changes update-batch composition substantially.
  - WESAD 3class replay classes: current probe mean available classes `1.68`, memory probe `2.22`; 3-class replay ratio roughly `18.7%` vs `52.3%` (`docs/minimal_balanced_memory_affine_probe_results_ja.md`).
  - Performance did not materially improve under minimal weak updates; gamma L2 remained tiny.
  - Step sweep from 1 to 10 increased gamma movement but did not improve Macro-F1; F1-2 tended to decrease (`logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_summary.csv`).
- Usable table/figure candidates:
  - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_macro_f1.png`
  - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_f1_2.png`
  - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_gamma_l2.png`
  - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_diagnostics_summary.csv`
- Notes for paper:
  - Use this as the main memory/replay evidence because it matches the paper's analysis-probe framing.
  - Claim: replay can change adaptation-batch composition, but composition alone is insufficient under weak one-step entropy updates.

### Feature-diverse memory

- Role in paper:
  - Exploratory diagnostic only.
- Implementation:
  - `TTA/adapt_algorithm/dynamix_feature_diverse_memory_affine.py`
- Config:
  - `cfg/algorithm/dynamix_feature_memory_*.yaml`
- Method/result docs:
  - `docs/dynamix_feature_diverse_memory.md`
- Result logs:
  - `logs/wesad/compare_source_tent_oftta/260622_225027_WESAD3class_FeatureDiverseMemoryAblation_Holdout10/`
- Main findings:
  - Useful as an attempted direction for selecting diverse memory, but not central to the final story.
- Notes for paper:
  - Usually omit from main paper unless space allows a short limitation/future-work note.

### 3.2 Implementation and configs

- Implementations:
  - `TTA/adapt_algorithm/dynamix_memory_affine.py`
  - `TTA/adapt_algorithm/dynamix_high_trust_memory_affine.py`
  - `TTA/adapt_algorithm/dynamix_feature_diverse_memory_affine.py`
  - `TTA/adapt_algorithm/minimal_balanced_memory_affine_probe.py`
- Important configs:
  - `cfg/algorithm/dynamix_memory_gamma_only_div*.yaml`
  - `cfg/algorithm/dynamix_memory_gamma_adapt_lr*.yaml`
  - `cfg/algorithm/dynamix_current_gamma_adapt_lr*.yaml`
  - `cfg/algorithm/dynamix_memory_gamma_optuna_dev5.yaml`
  - `cfg/algorithm/minimal_current_affine_probe*.yaml`
  - `cfg/algorithm/minimal_balanced_memory_affine_probe*.yaml`

### 3.3 Result logs

- Full memory affine ablation:
  - `logs/wesad/compare_source_tent_oftta/260619_013743_WESAD3class_DynaMixMemoryAffine_FullAblation/`
- Memory gamma sweep:
  - `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep/`
- Current vs replay matched:
  - `logs/wesad/compare_source_tent_oftta/260619_152231_WESAD3class_CurrentVsReplayGammaMatched/`
- Minimal memory probe:
  - `logs/wesad/compare_source_tent_oftta/260624_013143_WESAD3class_MinimalMemoryProbe/`
  - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/`

### 3.4 Key findings

- Memory replay solved the narrow optimization problem that current-batch Tent barely moved BN affine parameters.
- Under tuned stronger settings, replay improved WESAD 3class Macro-F1 and class-2 F1 relative to matched current-batch updates.
- Under minimal one-step, low-LR, entropy-only settings, replay changed class composition but did not materially improve accuracy or Macro-F1.
- Therefore, the best defensible paper claim is not "memory replay is a new superior TTA method"; it is "adaptation-batch composition and update strength jointly determine whether BN-affine TTA can help in block-structured wearable streams."

### 3.5 What can be claimed

- Class-balanced replay can increase the number of pseudo classes present in the adaptation batch.
- In stronger gamma-only settings, replay can outperform current-batch updates on WESAD, even when update target and LR/steps are matched.
- In minimal settings, replay composition alone is insufficient, showing the effect is conditional on update strength and prediction quality.

### 3.6 What should not be claimed

- Do not claim Memory / Replay is the final proposed method.
- Do not claim it transfers robustly across CASE/EmoWear.
- Do not claim improvement is purely from class balance; tuned results also change update timing, LR, steps, loss, and confidence filtering.
- Do not position it as a competitor to NOTE/DELTA. Use it as a probe for stream/batch effects on BN-affine adaptation.

## 4. Dataset Protocol and Stream Structure Evidence

### 4.1 WESAD

- Dataset config:
  - `cfg/dataset/wesad_3class.yaml`
- Current config facts:
  - 3 classes: baseline / stress / amusement.
  - Window length: `5` seconds.
  - Sampling rate: `700`.
  - Window size: `3500`.
  - Channels: `8`.
  - Batch size: `64`.
  - `target_shuffle: false` for normal-order stream.
- Stream/batch evidence:
  - `logs/wesad/compare_source_tent_oftta/260617_173310_WESAD3class_DynaMix_vs_NoEntropy_full/tta_stream_summary.csv`
  - `logs/wesad/compare_source_tent_oftta/260617_173310_WESAD3class_DynaMix_vs_NoEntropy_full/ema_tent_batch_diagnostics.csv`
  - `logs/wesad/compare_source_tent_oftta/260526_003406_WESAD3class_SourceNormTent_sequential_BNstats_vs_affineUpdate/`
  - `logs/wesad/compare_source_tent_oftta/260526_003406_WESAD3class_SourceNormTent_shuffle_BNstats_vs_affineUpdate/`
- Interpretation:
  - WESAD has strong normal-order block structure. This is where Norm/Tent can be harmed by current-batch BN statistics and DynaMixBN helps most.

### 4.2 CASE

- Dataset configs:
  - `cfg/dataset/case_arousal.yaml`
  - `cfg/dataset/case_valence.yaml`
- Current config facts:
  - Binary arousal / valence.
  - Window length: `10` seconds.
  - Sampling rate: `50`.
  - Window size: `500`.
  - Stride: `250`.
  - Channels: `8`.
  - Batch size: `64`.
  - `target_shuffle: false`.
- Stream/batch evidence:
  - `logs/case/batch_label_analysis/260616_063111_CASE_batch_labels/case_arousal_subject_batch_summary.csv`
  - `logs/case/batch_label_analysis/260616_063111_CASE_batch_labels/case_valence_subject_batch_summary.csv`
  - `logs/case/batch_label_analysis/260616_063111_CASE_batch_labels/case_arousal_batch_label_summary.md`
  - `logs/case/batch_label_analysis/260616_063111_CASE_batch_labels/case_valence_batch_label_summary.md`
  - `logs/case/compare_source_tent_oftta/260623_165821_CASEArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/tta_stream_summary.csv`
  - `logs/case/compare_source_tent_oftta/260623_165844_CASEValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/tta_stream_summary.csv`
- Interpretation:
  - CASE often favors Norm/Tent more than DynaMix variants. This supports cross-dataset protocol dependence rather than a universal DynaMix claim.

### 4.3 EmoWear

- Dataset configs:
  - `cfg/dataset/emowear_arousal.yaml`
  - `cfg/dataset/emowear_valence.yaml`
- Current config facts:
  - Binary arousal / valence.
  - Window length: `10` seconds.
  - Sampling rate: `50`.
  - Window size: `500`.
  - Stride: `250`.
  - Channels: `8`.
  - Batch size: `64`.
  - Global median thresholds: arousal `5.0`, valence `5.1`.
  - `target_shuffle: false`.
- Stream/batch evidence:
  - `logs/emowear/compare_source_tent_oftta/260623_165903_EmoWearArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/tta_stream_summary.csv`
  - `logs/emowear/compare_source_tent_oftta/260623_165940_EmoWearValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/tta_stream_summary.csv`
  - `logs/emowear/compare_source_tent_oftta/260624_013335_EmoWearArousal_MinimalMemoryProbe/ema_tent_batch_diagnostics.csv`
  - `logs/emowear/compare_source_tent_oftta/260624_013409_EmoWearValence_MinimalMemoryProbe/ema_tent_batch_diagnostics.csv`
- Interpretation:
  - EmoWear differences are small; use mainly as external validation and limitation.

### 4.4 Cross-dataset comparison

- Main evidence:
  - `docs/external_tta_methods_research_memo.md`
  - `logs/summary_all_tta/source_tent_oftta_dynamix_tema_dua_rotta_note_delta_summary.csv`
  - `logs/summary_all_tta/all_datasets_all_tta_macro_f1.png`
  - `docs/online_percentile_dynamix_bn_smoothed_cross_dataset_results_ja.md`
  - `docs/dynamix_transition_confidence_cross_dataset_results.md`
  - `docs/minimal_balanced_memory_affine_probe_results_ja.md`
- Cross-dataset message:
  - WESAD normal-order stream is the strongest example where protocol/batch structure changes TTA behavior.
  - CASE/EmoWear prevent overclaiming: dynamic BN and memory probes are not universally superior.

## 5. Candidate Tables and Figures for the Paper

- Figure 1: Research story diagram.
  - Purpose: protocol -> stream/batch composition -> TTA/TTN behavior.
  - Source file path: not found.
  - Status: needs to be generated.
- Figure 2: Dataset stream structure comparison.
  - Purpose: compare WESAD / CASE / EmoWear batch counts, single-class ratio, max-class ratio.
  - Source file path: data exists in `tta_stream_summary.csv` files and CASE batch-label summaries.
  - Status: needs aggregation/plot.
- Figure 3: Batch class composition / single-class batch ratio.
  - Purpose: visualize true/predicted class composition per batch.
  - Source file path: `ema_tent_batch_diagnostics.csv` in compare logs, plus CASE batch-label analysis.
  - Status: needs plot generation.
- Figure 4: WESAD main TTA result.
  - Purpose: show Source/Norm/Tent/OFTTA/EMA/DynaMix/TEMA/DUA/RoTTA/NOTE/DELTA.
  - Source file path: `logs/summary_all_tta/all_datasets_all_tta_macro_f1.png`, WESAD-specific all-method logs.
  - Status: already exists, may need paper styling.
- Figure 5: External validation.
  - Purpose: CASE/EmoWear comparison.
  - Source file path: `logs/summary_all_tta/all_datasets_all_tta_macro_f1.png`.
  - Status: already exists, may need paper styling.
- Figure 6: Memory probe diagnostics.
  - Purpose: step sweep Macro-F1, F1-2, gamma L2.
  - Source file path:
    - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_macro_f1.png`
    - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_f1_2.png`
    - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_gamma_l2.png`
  - Status: already exists.
- Table 1: Dataset summary.
  - Source file path: `cfg/dataset/*.yaml`.
  - Status: needs manual table using configs and dataset protocol citations.
- Table 2: Method summary.
  - Source file path: this inventory plus `cfg/algorithm/*.yaml`.
  - Status: needs to be written.
- Table 3: Main results.
  - Source file path: `logs/summary_all_tta/source_tent_oftta_dynamix_tema_dua_rotta_note_delta_summary.csv`.
  - Status: exists as CSV; needs paper table formatting.
- Table 4: Strict label-free vs tuned.
  - Source file path:
    - `docs/online_percentile_dynamix_bn_smoothed_cross_dataset_results_ja.md`
    - `docs/self_calibrating_high_trust_bn_cross_dataset_results_ja.md`
    - `docs/dynamix_optuna_case_emowear_heldout_results.md`
  - Status: needs paper-specific table.
- Table 5: Memory probe / ablation.
  - Source file path:
    - `docs/minimal_balanced_memory_affine_probe_results_ja.md`
    - `docs/dynamix_memory_current_vs_replay_ablation_ja.md`
  - Status: partly exists; needs final paper table.

## 6. Missing Information Checklist

- Needed but not found as final paper-ready material:
  - Concise dataset collection-protocol descriptions with citations for WESAD, CASE, and EmoWear.
  - A unified stream-structure table with average batches per subject, single-class batch ratio, max-class ratio, and predicted-class concentration for all datasets.
  - A unified correlation analysis between stream structure metrics and TTA performance differences.
  - Paper-ready figures for protocol -> batch composition -> TTA effectiveness.
  - Final formal name for the DynaMixBN variant to use in the main text.
- Can be generated from existing logs without new experiments:
  - Batch-composition plots from `ema_tent_batch_diagnostics.csv`.
  - Dataset stream summaries from `tta_stream_summary.csv`.
  - Subject-level win/tie/loss from `source_tent_oftta_comparison.csv`.
  - Gate / entropy distributions from `ema_tent_batch_diagnostics.csv`.
  - Memory replay class coverage and gamma L2 summaries from minimal probe diagnostics.
- Additional experiments likely needed only if making stronger claims:
  - Statistical tests for every main method pair, not just selected Optuna heldout comparisons.
  - Seed sensitivity or repeated runs if stochastic components remain.
  - A final locked method list for the paper to avoid too many exploratory variants.
- Information to avoid or mark as auxiliary:
  - Best memory-gamma WESAD result as a main method claim, because it was selected through a sweep.
  - Dataset-specific Optuna HighTrust as strict online evidence.
  - NOTE/DELTA superiority or novelty comparisons beyond contextual baselines.

## 7. Recommended Paper Positioning

- Main contribution:
  - Characterize how physiological emotion-recognition collection protocols create target-stream and batch-composition structures that strongly affect TTA/TTN behavior.
- Secondary contribution:
  - Use DynaMixBN-style BN-statistics control to isolate why WESAD normal-order streams behave differently from shuffled or external datasets.
- Diagnostic contribution:
  - Use minimal current-vs-balanced-memory affine probes to show that adaptation-batch composition can be manipulated, but that composition alone is not enough under weak BN-gamma updates.
- Limitations:
  - Dynamic BN variants are not universally best across CASE/EmoWear.
  - Tuned HighTrust and memory-gamma variants are useful upper-bound/sensitivity studies but not strict label-free methods.
  - Memory/replay results are best interpreted as analysis of update-batch composition, not as a new memory TTA algorithm.

## 8. File Path Index

### Docs

- `docs/tent_effect_cross_domain_analysis.md`
- `docs/external_tta_methods_research_memo.md`
- `docs/online_percentile_dynamix_bn.md`
- `docs/online_percentile_dynamix_bn_smoothed.md`
- `docs/online_percentile_dynamix_bn_smoothed_cross_dataset_results_ja.md`
- `docs/self_calibrating_high_trust_bn.md`
- `docs/self_calibrating_high_trust_bn_cross_dataset_results_ja.md`
- `docs/dynamix_high_trust_transition_aware.md`
- `docs/dynamix_high_trust_transition_aware_wesad3_results.md`
- `docs/dynamix_high_trust_transition_confidence_aware.md`
- `docs/dynamix_high_trust_transition_confidence_aware_wesad3_results.md`
- `docs/dynamix_transition_confidence_cross_dataset_results.md`
- `docs/dynamix_optuna_case_emowear_heldout_results.md`
- `docs/dynamix_memory_affine.md`
- `docs/dynamix_memory_affine_wesad3_results.md`
- `docs/dynamix_memory_latest_summary_ja.md`
- `docs/dynamix_memory_gamma_next_experiment_summary.md`
- `docs/dynamix_memory_current_vs_replay_ablation_ja.md`
- `docs/minimal_balanced_memory_affine_probe_results_ja.md`
- `新手法の説明文/dynamix_ema_tent_method.md`
- `新手法の説明文/dynamix_high_trust_memory_affine_method.md`
- `新手法の説明文/dynamix_memory_gamma_optuna_method.md`

### Configs

- Dataset:
  - `cfg/dataset/wesad_3class.yaml`
  - `cfg/dataset/case_arousal.yaml`
  - `cfg/dataset/case_valence.yaml`
  - `cfg/dataset/emowear_arousal.yaml`
  - `cfg/dataset/emowear_valence.yaml`
- DynaMixBN:
  - `cfg/algorithm/dynamix_ema_tent.yaml`
  - `cfg/algorithm/dynamix_ema_tent_no_entropy.yaml`
  - `cfg/algorithm/dynamix_ema_tent_dropout_off.yaml`
  - `cfg/algorithm/online_percentile_dynamix_bn.yaml`
  - `cfg/algorithm/online_percentile_dynamix_bn_smoothed.yaml`
  - `cfg/algorithm/dynamix_high_trust_bn_optuna_dev5.yaml`
  - `cfg/algorithm/self_calibrating_high_trust_bn.yaml`
  - `cfg/algorithm/dynamix_high_trust_transition_aware.yaml`
  - `cfg/algorithm/dynamix_high_trust_transition_confidence_aware.yaml`
- Memory:
  - `cfg/algorithm/dynamix_memory_gamma_only_div*.yaml`
  - `cfg/algorithm/dynamix_memory_gamma_adapt_lr*.yaml`
  - `cfg/algorithm/dynamix_current_gamma_adapt_lr*.yaml`
  - `cfg/algorithm/minimal_current_affine_probe*.yaml`
  - `cfg/algorithm/minimal_balanced_memory_affine_probe*.yaml`

### Implementation files

- `TTA/setup.py`
- `TTA/adapt_algorithm/mi_dynamic_ema_tent.py`
- `TTA/adapt_algorithm/online_percentile_dynamix_bn.py`
- `TTA/adapt_algorithm/online_percentile_dynamix_bn_smoothed.py`
- `TTA/adapt_algorithm/dynamix_high_trust_memory_affine.py`
- `TTA/adapt_algorithm/self_calibrating_high_trust_bn.py`
- `TTA/adapt_algorithm/dynamix_high_trust_transition_aware.py`
- `TTA/adapt_algorithm/dynamix_high_trust_transition_confidence_aware.py`
- `TTA/adapt_algorithm/dynamix_memory_affine.py`
- `TTA/adapt_algorithm/dynamix_feature_diverse_memory_affine.py`
- `TTA/adapt_algorithm/minimal_balanced_memory_affine_probe.py`

### Logs and result tables

- All-method summary:
  - `logs/summary_all_tta/source_tent_oftta_dynamix_tema_dua_rotta_note_delta_summary.csv`
  - `logs/summary_all_tta/all_datasets_all_tta_macro_f1.png`
  - `logs/summary_all_tta/all_datasets_all_tta_macro_f1.pdf`
- DynaMix no-entropy:
  - `logs/wesad/compare_source_tent_oftta/260617_173310_WESAD3class_DynaMix_vs_NoEntropy_full/`
- Norm vs Tent sequential/shuffle:
  - `logs/wesad/compare_source_tent_oftta/260526_003406_WESAD3class_SourceNormTent_sequential_BNstats_vs_affineUpdate/`
  - `logs/wesad/compare_source_tent_oftta/260526_003406_WESAD3class_SourceNormTent_shuffle_BNstats_vs_affineUpdate/`
- Online percentile smoothed:
  - `logs/wesad/compare_source_tent_oftta/260623_165706_WESAD3class_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - `logs/case/compare_source_tent_oftta/260623_165821_CASEArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - `logs/case/compare_source_tent_oftta/260623_165844_CASEValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - `logs/emowear/compare_source_tent_oftta/260623_165903_EmoWearArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
  - `logs/emowear/compare_source_tent_oftta/260623_165940_EmoWearValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/`
- Memory gamma:
  - `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep/`
  - `logs/wesad/compare_source_tent_oftta/260619_152231_WESAD3class_CurrentVsReplayGammaMatched/`
- Minimal memory probe:
  - `logs/wesad/compare_source_tent_oftta/260624_013143_WESAD3class_MinimalMemoryProbe/`
  - `logs/case/compare_source_tent_oftta/260624_013252_CASEArousal_MinimalMemoryProbe/`
  - `logs/case/compare_source_tent_oftta/260624_013312_CASEValence_MinimalMemoryProbe/`
  - `logs/emowear/compare_source_tent_oftta/260624_013335_EmoWearArousal_MinimalMemoryProbe/`
  - `logs/emowear/compare_source_tent_oftta/260624_013409_EmoWearValence_MinimalMemoryProbe/`
  - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/`

### Diagnostics

- DynaMix and method-level diagnostics:
  - `ema_tent_batch_diagnostics.csv` in each compare log directory.
- Stream summaries:
  - `tta_stream_summary.csv` in each compare log directory.
- Gate summaries:
  - `ema_tent_gate_summary.md` in each compare log directory.
- Minimal probe step-sweep diagnostics:
  - `logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep/minimal_probe_step_sweep_diagnostics_summary.csv`

