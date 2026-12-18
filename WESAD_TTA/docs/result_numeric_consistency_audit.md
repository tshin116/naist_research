# Result Numeric Consistency Audit

Date: 2026-06-25  
Scope: WESAD 3-class Result tables in `Main.tex`

`Main.tex` itself was not found under `/home/shinsaku-t/work/naist_reserch`.
The table mapping below therefore uses the labels and values supplied in the
investigation request, then traces those values to primary CSV/config/log files.

## Executive conclusion

Three different causes were found.

1. `tab:online_percentile` contains a confirmed aggregation bug. Its reported
   values are the mean of every CSV row, including the already aggregated
   `Average` and `Std` rows.
2. `tab:all_methods` uses a stale historical run generated from an uncommitted
   worktree state. Its Norm, Tent, and DynaMix values do not reproduce with the
   current code. Three current reruns exactly reproduce the dedicated
   BN-statistics run instead.
3. `0.6068` and `0.6169` are genuinely different BN-statistics variants. The
   former uses linear DynaMix `w_batch=0.3g`; the latter uses smoothed online
   percentile `w_batch=(1-risk)gq`.

## 1. Norm / Tent mismatch

### Primary sources

- `0.397213 / 0.397035`:
  - `logs/wesad/compare_source_tent_oftta/260526_003406_WESAD3class_SourceNormTent_sequential_BNstats_vs_affineUpdate/`
  - Also reproduced in
    `logs/wesad/compare_source_tent_oftta/260616_133411_WESAD3class_SourceNormTentOFTTAEMATent_MIDynamicEMATent/source_tent_oftta_comparison.csv`
- `0.396376 / 0.396325`:
  - `logs/wesad/compare_source_tent_oftta/260616_201019_WESAD3class_SourceNormTentOFTTAEMATentDynaMixTEMA_DUA_RoTTA_NOTE_DELTA/source_tent_oftta_comparison.csv`

Both saved run configs say WESAD 3-class, original stream, batch size 64,
15 subjects, and `./ckpt_3class`. The old config does not store the git SHA,
algorithm-config contents, or dirty-worktree diff.

The all-method run was generated at `2026-06-16 20:10`, before commit
`55b9086` at `2026-06-16 20:51`. It was therefore produced by a pre-commit
working tree that cannot be reconstructed from the saved run directory.

### Reproduction check

Current code was run three times with seed 42:

- `logs/wesad/compare_source_tent_oftta/260625_045117_WESAD3class_ResultConsistencyCheck_R1/`
- `logs/wesad/compare_source_tent_oftta/260625_045201_WESAD3class_ResultConsistencyCheck_R2/`
- `logs/wesad/compare_source_tent_oftta/260625_045245_WESAD3class_ResultConsistencyCheck_R3/`

| Method | Mean Macro-F1 | Run SD |
|---|---:|---:|
| Norm | 0.397213134826 | 0.000000000000 |
| Tent | 0.397035340590 | 0.000000000000 |

The three CSV files have the same SHA-256:
`9a856eb71ce3d4eca39d7bb6b133974a50bc55702a96c5353ce964486916a3a2`.

### Decision

Use Norm `0.3972` and Tent `0.3970`. The `0.3964/0.3963` pair is a stale,
non-reproducible historical run, not the canonical result.

## 2. DynaMixBN mismatch

### 0.617207 / 0.617172

Primary source:

`logs/wesad/compare_source_tent_oftta/260617_173310_WESAD3class_DynaMix_vs_NoEntropy_full/source_tent_oftta_comparison.csv`

| Exact variant | Macro-F1 |
|---|---:|
| DynaMix EMA-Tent, entropy BN-affine update enabled | 0.617206970811 |
| DynaMixBN statistics only, entropy update disabled | 0.617172119580 |

These two values isolate entropy updating within the same DynaMix EMA-Tent
implementation. Their difference is only `0.000034851231`.

### 0.6133

Primary source:

`logs/wesad/compare_source_tent_oftta/260616_201019_WESAD3class_SourceNormTentOFTTAEMATentDynaMixTEMA_DUA_RoTTA_NOTE_DELTA/source_tent_oftta_comparison.csv`

Exact value: `0.613273903974`.

This is the same method label and nominal config as DynaMix EMA-Tent, but comes
from the unreconstructable pre-commit all-method run described above. Current
three-run reproduction gives:

| Method | Mean Macro-F1 | Run SD |
|---|---:|---:|
| DynaMix EMA-Tent | 0.617206970811 | 0.000000000000 |

Use `0.617207`, not `0.6133`.

### 0.5899

This is not another DynaMix variant. It is a report aggregation error.

Primary CSV:

`logs/wesad/compare_source_tent_oftta/260623_165706_WESAD3class_OnlinePercentileSmoothedDynaMixBN_AllSubjects/source_tent_oftta_comparison.csv`

- Correct CSV `Average`: `0.617206970811`
- Incorrect mean over all rows: `0.589853042305`

The latter rounds to the published `0.5899`.

### Required names

- `0.617207`: **DynaMix EMA-Tent (entropy update enabled; dropout active)**
- `0.617172`: **DynaMixBN statistics only (entropy update disabled; dropout active)**
- `0.607137`: **DynaMix EMA-Tent, dropout disabled**
- `0.606810`: **Linear DynaMixBN statistics only, dropout disabled**
- `0.616883`: **Online Percentile DynaMixBN Smoothed, statistics only, dropout disabled**

Do not use the generic label `DynaMixBN` for all five.

## 3. Online Percentile Smoothed mismatch

### Confirmed aggregation bug

For every dataset, the erroneous value exactly equals:

```python
pd.read_csv(result_csv)[metric_column].mean()
```

This includes subject rows plus the CSV's `Average` and `Std` rows. The correct
operation is either to read the existing `Average` row or to exclude
`Subject in {"Average", "Std"}` before averaging.

| Dataset | Incorrect all-row mean | Correct subject mean / CSV Average |
|---|---:|---:|
| WESAD 3-class | 0.590965 | 0.616883 |
| CASE Arousal | 0.474497 | 0.485566 |
| CASE Valence | 0.509706 | 0.522205 |
| EmoWear Arousal | 0.458486 | 0.466378 |
| EmoWear Valence | 0.483403 | 0.492136 |

The erroneous table is in
`docs/online_percentile_dynamix_bn_smoothed_cross_dataset_results_ja.md`.
The primary experiment CSVs are:

- `logs/wesad/compare_source_tent_oftta/260623_165706_WESAD3class_OnlinePercentileSmoothedDynaMixBN_AllSubjects/source_tent_oftta_comparison.csv`
- `logs/case/compare_source_tent_oftta/260623_165821_CASEArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/source_tent_oftta_comparison.csv`
- `logs/case/compare_source_tent_oftta/260623_165844_CASEValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/source_tent_oftta_comparison.csv`
- `logs/emowear/compare_source_tent_oftta/260623_165903_EmoWearArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects/source_tent_oftta_comparison.csv`
- `logs/emowear/compare_source_tent_oftta/260623_165940_EmoWearValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects/source_tent_oftta_comparison.csv`

### Minimal-memory table

The `tab:minimal_memory` baseline values are correct. They read the CSV
`Average` row or explicitly exclude `Average` and `Std`.

| Dataset | Correct OnlinePercentile Smoothed |
|---|---:|
| WESAD 3-class | 0.616883 |
| CASE Arousal | 0.485566 |
| CASE Valence | 0.522205 |
| EmoWear Arousal | 0.466378 |
| EmoWear Valence | 0.492136 |

The WESAD rounded value `0.6169` matching the old EMA-Tent value is only a
rounding coincidence. It is not copied from EMA-Tent.

## 4. No-affine 0.6068

Primary source:

`logs/wesad/compare_source_tent_oftta/260619_013743_WESAD3class_DynaMixMemoryAffine_FullAblation/source_tent_oftta_comparison.csv`

Exact value: `0.606810494876`.

This is not the same BN-statistics rule as Online Percentile Smoothed:

```text
Linear DynaMixBN:
    w_batch = 0.3 * g

Online Percentile Smoothed:
    q = 0.5                              if no history
        (count_le + 1) / (n + 2)         otherwise
    w_batch = (1 - risk) * g * q
```

Both use `rho_k=128`, `ema_momentum=0.8`, no affine update, and dropout
disabled, but their current-batch weight mappings differ. Therefore:

- `0.6068` is correct for **Linear DynaMixBN No-Affine, Dropout-Off**.
- `0.6169` is correct for **Online Percentile DynaMixBN Smoothed No-Affine,
  Dropout-Off**.

They must not share the same row label.

## Recommended Result-table corrections

### `tab:bn_stats_dominance`

| Row label | Macro-F1 |
|---|---:|
| Norm | 0.3972 |
| Tent | 0.3970 |
| DynaMix EMA-Tent (entropy update) | 0.617207 |
| DynaMixBN statistics only (no entropy update) | 0.617172 |

### `tab:all_methods`

Replace the common rows with:

| Row label | Macro-F1 |
|---|---:|
| Norm | 0.3972 |
| Tent | 0.3970 |
| DynaMix EMA-Tent | 0.6172 |

The complete all-method table should be regenerated from one frozen code state
before submission. Mixing corrected common rows with the remaining 2026-06-16
historical rows is acceptable only as a temporary manuscript repair.

### `tab:online_percentile`

Correct WESAD values:

| Row label | Macro-F1 |
|---|---:|
| DynaMix EMA-Tent | 0.617207 |
| Self-Calibrating HighTrust BN | 0.661721 |
| Online Percentile DynaMixBN | 0.621927 |
| Online Percentile DynaMixBN Smoothed | 0.616883 |

All dataset values must be taken from each CSV's `Average` row, not recomputed
over the entire CSV.

### `tab:minimal_memory`

Keep the current values. For WESAD:

| Row label | Macro-F1 |
|---|---:|
| Online Percentile DynaMixBN Smoothed | 0.616883 |
| Minimal Current Affine Probe | 0.616883 |
| Minimal Balanced Memory Affine Probe | 0.616883 |

### `tab:strong_memory`

Keep `0.606810` only after renaming the row:

**Linear DynaMixBN No-Affine, Dropout-Off**

Do not call it Online Percentile Smoothed.

## Dropout warning

The standard `dynamix_ema_tent.yaml` does not set `disable_dropout`, while the
memory and strict online percentile configs set `disable_dropout: true`.
Consequently, some cross-table comparisons also differ in dropout conditions.

The aligned WESAD run:

`logs/wesad/compare_source_tent_oftta/260619_022123_WESAD3class_DynaMixMemoryAffine_NextAblation/source_tent_oftta_comparison.csv`

reports:

| Variant | Macro-F1 |
|---|---:|
| DynaMix EMA-Tent, dropout off | 0.607136577506 |
| Linear DynaMixBN no affine, dropout off | 0.606810494876 |

The paper should state dropout status in method names or make all main-table
methods use one common dropout condition.

## Git/run traceability

- Current repository HEAD: `ab82db277c79f6105a544354234d38b5943a9168`
- Current reproduction was performed on a dirty worktree because many later
  methods/configs/logs are uncommitted.
- The 2026-06-16 all-method log was generated before commit `55b9086` and lacks
  a recorded git SHA/diff.
- The no-entropy run was later included around commit `ab82db2`.
- Online-percentile, smoothed, and minimal-probe implementations/logs are
  currently untracked, so they have no commit-level provenance.

This is a reproducibility risk independent of the numerical corrections.

## Prevention

1. Save in every run directory:
   - `git_commit.txt`
   - `git_diff.patch`
   - complete merged config for every method
   - checkpoint SHA-256
   - source CSV SHA-256
2. Never recompute an average from a CSV containing `Average` and `Std`.
   Provide one shared loader that rejects aggregate rows before aggregation.
3. Generate LaTeX tables directly from a manifest:

```text
table label -> run directory -> CSV column -> row selector -> rounding
```

4. Add a CI check that fails when the same dataset/method/config hash maps to
   different table values.
5. Include variant-defining fields in table labels or footnotes:
   BN-weight rule, entropy update, affine target, dropout, online order, seed.
6. Freeze and commit the code/configs before final runs. Do not use results
   generated from an uncommitted working tree as primary paper evidence.

