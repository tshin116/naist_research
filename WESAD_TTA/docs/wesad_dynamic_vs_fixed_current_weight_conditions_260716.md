# Dynamic vs Fixed Current Weight Across WESAD Conditions

## Question

Does the direct diversity-gated current-batch BN-statistics weight provide an
advantage over a simple fixed `w_b=0.2` rule when the chronological WESAD
stream condition changes?

## Controlled Comparison

The Dynamic and fixed conditions share the same pretrained LOSO checkpoints,
subjects, chronological or shuffled target windows, no-gradient BN mixing,
source-statistics probe, `rho_k=128`, EMA momentum 0.8, and target-EMA update.
The fixed condition changes only:

```text
Dynamic: w_b,t = (1 - r_t) * g_t * q_t
Fixed:   w_b,t = 0.2
```

Both retain the same gate-dependent source-to-EMA evidence update:

```text
N_t = N_t-1 + M * g_t
rho_t = 1 - exp(-N_t / 128)
w_e,t = (1 - w_b,t) * rho_t
w_s,t = (1 - w_b,t) * (1 - rho_t)
```

Therefore this comparison tests the direct current-statistics scheduling path,
not removal of all gate-dependent operations.

## Results

| Stream condition | Batch size | Dynamic | Fixed `w_b=0.2` | Fixed - Dynamic | Paired Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| Chronological | 8 | 0.5239 | 0.5378 | +0.0139 | 0.5098 |
| Chronological | 16 | 0.5662 | 0.5730 | +0.0068 | 0.8904 |
| Chronological | 32 | 0.6165 | 0.6088 | -0.0076 | 0.7197 |
| Chronological | 64 | 0.6169 | 0.6169 | +0.0000 | 0.9341 |
| Chronological | 128 | 0.5776 | 0.5792 | +0.0017 | 0.7615 |
| Shuffled diagnostic control, 5-seed subject average | 64 | 0.6204 | 0.6147 | -0.0057 | 0.2524 |

The shuffled condition is an order-randomized diagnostic control, not a
realistic deployment evaluation. Its paired test uses each subject's Macro-F1
averaged across the five shuffle seeds.

## Interpretation

1. No tested condition provides statistically reliable evidence that the direct
   dynamic `w_b,t` schedule improves over fixed `w_b=0.2`.
2. The result at chronological batch size 64 is not an isolated coincidence:
   fixed `w_b=0.2` is also statistically indistinguishable from Dynamic at
   batch sizes 8, 16, 32, and 128, and under shuffled order.
3. This does not prove that all gate-dependent components are unnecessary,
   because the fixed control deliberately retains `N_t += M g_t` and thus the
   gate-dependent source-to-EMA evidence schedule.
4. The defensible conclusion is that, in these WESAD conditions, the benefit is
   compatible with a conservative fixed current-batch contribution plus
   source/EMA anchoring. The direct diversity-gated `w_b,t` schedule is not
   established as an additional effective mechanism.

## Implication for the Paper

Do not claim that the diversity gate itself improves Macro-F1. The sweep is
stronger evidence for the following characterization:

> In chronological WESAD, limiting direct reliance on current-batch BN
> statistics is important. A fixed low current-statistics contribution matched
> the dynamic direct-weight policy across tested batch sizes and an
> order-randomized diagnostic control; therefore, the added value of the direct
> diversity-gated scheduling was not established.

The prior fixed-weight sweep remains useful because it shows that large fixed
current weights (`w_b >= 0.6`) degrade performance. Together, the two analyses
support conservative source/EMA anchoring rather than a mechanistic claim about
the diversity gate.

## Artifacts

- Aggregated CSV: `results/diagnostics/wesad_dynamic_vs_fixed_wb020_conditions.csv`
- Aggregated Markdown: `results/diagnostics/wesad_dynamic_vs_fixed_wb020_conditions.md`
- Figure PNG: `figures/diagnostics/wesad_dynamic_vs_fixed_wb020_conditions.png`
- Figure PDF: `figures/diagnostics/wesad_dynamic_vs_fixed_wb020_conditions.pdf`
- Analysis script: `scripts/diagnostics/analyze_dynamic_vs_fixed_wb020_conditions.py`
- Batch-size runs: `logs/wesad/compare_source_tent_oftta/260716_*_WESAD3class_DynamicVsFixedWB020_B*_260716/`
- Shuffle runs: `logs/wesad/compare_source_tent_oftta/260716_*_WESAD3class_DynamicVsFixedWB020_ShuffleSeed*_260716/`
