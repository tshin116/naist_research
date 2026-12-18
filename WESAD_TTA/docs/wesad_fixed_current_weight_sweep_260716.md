# WESAD 3-class Fixed Current-Weight Sweep

## Purpose

This diagnostic tests whether the direct, batch-wise current-statistics weight
of Online Percentile BN Mixing is necessary on chronological WESAD 3-class.
It is not a new TTA method or a hyperparameter search. The fixed conditions
retain the dynamic method's source-to-EMA evidence schedule and change only
the direct current-batch BN-statistics weight.

## Controlled Design

All conditions use the same 15 LOSO checkpoints, target subjects, chronological
window order, batch size 64, seed 42, source-statistics probe, `rho_k=128`,
EMA momentum 0.8, no gradient update, and no target-sample memory.

The dynamic reference uses:

```text
w_b,t = (1 - r_t) * g_t * q_t
N_t = N_t-1 + M * g_t
rho_t = 1 - exp(-N_t / 128)
w_e,t = (1 - w_b,t) * rho_t
w_s,t = (1 - w_b,t) * (1 - rho_t)
```

For each fixed condition, only the direct current-statistics path is changed:

```text
w_b,t = c,  c in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}
N_t = N_t-1 + M * g_t
rho_t = 1 - exp(-N_t / 128)
w_e,t = (1 - c) * rho_t
w_s,t = (1 - c) * (1 - rho_t)
```

Thus, `g_t` remains active only in the source-to-EMA evidence schedule. The
fixed sweep does **not** test removal of every gate-dependent operation; it
tests whether dynamically changing the direct current-batch weight is needed.

## Results

| Fixed `w_b` | Macro-F1 mean +/- SD | Delta vs Dynamic | Paired Wilcoxon p | Dynamic / fixed wins / ties |
|---:|---:|---:|---:|---:|
| Dynamic reference | 0.6169 +/- 0.1763 | 0.0000 | - | - |
| 0.0 | 0.6094 +/- 0.1948 | -0.0075 | 0.7776 | 7 / 7 / 1 |
| 0.2 | 0.6169 +/- 0.1767 | +0.0000 | 0.9341 | 8 / 7 / 0 |
| 0.4 | 0.5837 +/- 0.1351 | -0.0332 | 0.0479 | 12 / 3 / 0 |
| 0.6 | 0.5245 +/- 0.0994 | -0.0923 | 0.0054 | 13 / 2 / 0 |
| 0.8 | 0.4424 +/- 0.0712 | -0.1745 | 0.0020 | 14 / 1 / 0 |
| 1.0 | 0.4015 +/- 0.0650 | -0.2154 | 0.0009 | 14 / 1 / 0 |

The reported p-values are exploratory two-sided subject-level Wilcoxon tests.
With Holm correction across the six fixed-weight comparisons, the declines at
`w_b=0.6`, `0.8`, and `1.0` remain significant; the `w_b=0.4` comparison does
not.

## Interpretation

1. The direct diversity-gated current-statistics weight is **not established
   as necessary** by this experiment: the predeclared fixed `w_b=0.2` condition
   is indistinguishable from the dynamic reference (`p=0.934`).
2. A low direct current-batch contribution is important. Performance is similar
   at `w_b=0.0` and `0.2`, then declines as the fixed current contribution rises.
3. `w_b=1.0` uses only current-batch statistics in the mixer and performs poorly
   (`0.4015`), consistent with the poor chronological current-batch-normalization
   regime on WESAD. It is close to, but not asserted to be numerically identical
   to, the separate Norm implementation because the wrappers differ.
4. This result supports the conservative conclusion that source/EMA anchoring
   and avoiding excessive current-batch reliance are important on block-structured
   WESAD. It does not support a claim that the diversity gate itself is the
   causal source of the improvement.

## Recommended Paper Use

Use this as a **fixed-current-weight sweep** or **current-statistics-weight
diagnostic**, not as evidence that the diversity gate is effective. A concise
result statement is:

> With the gate-dependent source-to-EMA evidence schedule held fixed, a constant
> current-statistics weight of 0.2 matched the dynamic policy on WESAD 3-class,
> whereas larger fixed current-batch weights degraded performance. Thus, the
> experiment supports the importance of limiting current-batch reliance, but does
> not establish an additional benefit of the diversity-gated direct weight.

## Artifacts

- Run: `logs/wesad/compare_source_tent_oftta/260716_140220_WESAD3class_FixedCurrentWeightSweep_260716/`
- Subject-level results: `source_tent_oftta_comparison.csv`
- Batch diagnostics: `ema_tent_batch_diagnostics.csv`
- Aggregated CSV: `results/diagnostics/wesad_fixed_current_weight_sweep.csv`
- Aggregated Markdown: `results/diagnostics/wesad_fixed_current_weight_sweep.md`
- Figure: `figures/diagnostics/wesad_fixed_current_weight_sweep.png`
- Figure PDF: `figures/diagnostics/wesad_fixed_current_weight_sweep.pdf`
- Analysis script: `scripts/diagnostics/analyze_fixed_current_weight_sweep.py`
