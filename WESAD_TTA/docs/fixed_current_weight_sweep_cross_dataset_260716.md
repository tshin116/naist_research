# Fixed Current-Batch BN Weight Sweep: Cross-Dataset Result

## Design

This diagnostic fixes only the direct current-batch BN-statistics weight,
`w_b`, to `0.0, 0.2, 0.4, 0.6, 0.8, or 1.0`. It retains the same dynamic
source-to-EMA evidence schedule as Online Percentile BN Mixing:

```text
N_t = N_t-1 + M * g_t
rho_t = 1 - exp(-N_t / 128)
w_e,t = (1 - w_b) * rho_t
w_s,t = (1 - w_b) * (1 - rho_t)
```

Consequently, this is a direct-current-weight sweep, not a completely
gate-free ablation. No target labels, gradient updates, or target memory are
used. CASE and EmoWear use the current initial-window normalization checkpoints.

## Main Findings

### WESAD 3-class chronological stream

- Dynamic: `0.6169`.
- Fixed `w_b=0.0`: `0.6094`; fixed `w_b=0.2`: `0.6169`.
- Fixed weights at or above `0.6` degrade strongly (`0.5245`, `0.4424`, and
  `0.4015` for `0.6`, `0.8`, and `1.0`).
- Thus, low direct current-batch reliance is important, but the dynamic direct
  weight does not exceed fixed `w_b=0.2`.

### CASE arousal

- Dynamic: `0.4668`.
- Fixed weights increase performance as current-batch reliance increases:
  `w_b=0.4/0.6/0.8/1.0` yield `0.5028/0.5372/0.5466/0.5708`.
- The improvement at `w_b=1.0` is significant against Dynamic (`p=0.0026`,
  uncorrected paired Wilcoxon).
- This is consistent with the main Norm result: a more mixed CASE stream can
  benefit from current-batch normalization.

### CASE valence

- Dynamic: `0.4530`.
- High fixed weights are favorable: `w_b=0.8` and `1.0` yield `0.5579` and
  `0.5649` (`p=0.00005` and `0.00007`, uncorrected).
- `w_b=0` is significantly worse (`0.4133`, `p=0.0045`).

### EmoWear arousal and valence

- No fixed value differs significantly from Dynamic in either task.
- The curves are weakly varying around Macro-F1 `0.47--0.48`, consistent with
  the near-chance boundary condition. They should not be used to select an
  adaptation policy.

## Shuffled WESAD Diagnostic

For the order-randomized WESAD diagnostic control, Dynamic versus fixed
`w_b=0.2` was evaluated over five shuffle seeds. The subject-wise seed average
was `0.6204` for Dynamic and `0.6147` for fixed `0.2` (`p=0.2524`). Thus,
even when the WESAD stream order is randomized, this direct dynamic-weight path
does not show a statistically reliable gain over the fixed low weight.

## Interpretation

The sweep rejects a universal fixed `w_b` across datasets: WESAD favors low
current-batch reliance, whereas CASE favors high current-batch reliance. It
does not, however, establish that Online Percentile BN Mixing's direct
diversity-gated `w_b,t` schedule resolves this dataset dependence: Dynamic was
not significantly better than the tested fixed alternatives on WESAD, CASE, or
EmoWear.

The appropriate paper conclusion is therefore protocol-oriented rather than
method-oriented: the preferred degree of current-batch BN-statistics use is
dataset and stream dependent. The direct diversity gate should not be claimed
as a validated performance mechanism.

## Artifacts

- Cross-dataset sweep CSV: `results/diagnostics/fixed_current_weight_sweep_cross_dataset.csv`
- Cross-dataset sweep Markdown: `results/diagnostics/fixed_current_weight_sweep_cross_dataset.md`
- Cross-dataset figure: `figures/diagnostics/fixed_current_weight_sweep_cross_dataset.png`
- Aggregation script: `scripts/diagnostics/analyze_fixed_current_weight_sweep_cross_dataset.py`
- WESAD batch-size and shuffled `w_b=0.2` diagnostic: `docs/wesad_dynamic_vs_fixed_current_weight_conditions_260716.md`
