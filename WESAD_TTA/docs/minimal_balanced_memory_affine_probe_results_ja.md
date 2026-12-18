# Minimal Balanced Memory Affine Probe Results

## 目的

`minimal_current_affine_probe` と `minimal_balanced_memory_affine_probe` は、新規高性能手法ではなく、更新batchのクラス構成がBN affine adaptationへ与える影響を見るための分析プローブである。

両者は以下を揃えた。

- BN統計: `online_percentile_dynamix_bn_smoothed` と同じstrict online label-free DynaMixBN
- online順序: predict-then-adapt
- 更新対象: BN gammaのみ
- loss: sample entropyのみ
- update: 1 step
- lr: Tentと同じ `tent_lr=0.0001`
- target label、未来batch、他被験者ラベル、Optuna由来パラメータは不使用

違いは更新batchだけである。

- `minimal_current_affine_probe`: 現在batchでentropy update
- `minimal_balanced_memory_affine_probe`: class-wise FIFO memoryからbalanced replay batchを作ってentropy update

## 実行ログ

| Dataset | Result directory |
|---|---|
| WESAD 3class | `logs/wesad/compare_source_tent_oftta/260624_013143_WESAD3class_MinimalMemoryProbe` |
| CASE arousal | `logs/case/compare_source_tent_oftta/260624_013252_CASEArousal_MinimalMemoryProbe` |
| CASE valence | `logs/case/compare_source_tent_oftta/260624_013312_CASEValence_MinimalMemoryProbe` |
| EmoWear arousal | `logs/emowear/compare_source_tent_oftta/260624_013335_EmoWearArousal_MinimalMemoryProbe` |
| EmoWear valence | `logs/emowear/compare_source_tent_oftta/260624_013409_EmoWearValence_MinimalMemoryProbe` |

## 平均性能

`Average` / `Std` 行は除外し、被験者行のみで平均した。

| Dataset | N | Method | Acc | Macro-F1 | F1-0 | F1-1 | F1-2 |
|---|---:|---|---:|---:|---:|---:|---:|
| WESAD 3class | 15 | OnlinePercentileDynaMixBNSmoothed | 0.7274 | 0.6169 | 0.8696 | 0.6447 | 0.3363 |
| WESAD 3class | 15 | MinimalCurrentAffineProbe | 0.7274 | 0.6169 | 0.8696 | 0.6447 | 0.3363 |
| WESAD 3class | 15 | MinimalBalancedMemoryAffineProbe | 0.7274 | 0.6169 | 0.8696 | 0.6447 | 0.3363 |
| CASE arousal | 30 | OnlinePercentileDynaMixBNSmoothed | 0.5411 | 0.4856 | 0.5293 | 0.4418 | - |
| CASE arousal | 30 | MinimalCurrentAffineProbe | 0.5415 | 0.4859 | 0.5299 | 0.4419 | - |
| CASE arousal | 30 | MinimalBalancedMemoryAffineProbe | 0.5415 | 0.4859 | 0.5299 | 0.4419 | - |
| CASE valence | 30 | OnlinePercentileDynaMixBNSmoothed | 0.5702 | 0.5222 | 0.5737 | 0.4707 | - |
| CASE valence | 30 | MinimalCurrentAffineProbe | 0.5702 | 0.5222 | 0.5737 | 0.4707 | - |
| CASE valence | 30 | MinimalBalancedMemoryAffineProbe | 0.5702 | 0.5222 | 0.5737 | 0.4707 | - |
| EmoWear arousal | 48 | OnlinePercentileDynaMixBNSmoothed | 0.4877 | 0.4664 | 0.4560 | 0.4767 | - |
| EmoWear arousal | 48 | MinimalCurrentAffineProbe | 0.4879 | 0.4665 | 0.4561 | 0.4769 | - |
| EmoWear arousal | 48 | MinimalBalancedMemoryAffineProbe | 0.4879 | 0.4665 | 0.4561 | 0.4769 | - |
| EmoWear valence | 48 | OnlinePercentileDynaMixBNSmoothed | 0.5053 | 0.4921 | 0.4810 | 0.5032 | - |
| EmoWear valence | 48 | MinimalCurrentAffineProbe | 0.5052 | 0.4921 | 0.4811 | 0.5031 | - |
| EmoWear valence | 48 | MinimalBalancedMemoryAffineProbe | 0.5052 | 0.4921 | 0.4810 | 0.5031 | - |

## Memory Replay の効果

| Dataset | Current Macro-F1 | Memory Macro-F1 | Memory - Current | Win/Tie/Loss |
|---|---:|---:|---:|---:|
| WESAD 3class | 0.6169 | 0.6169 | 0.0000 | 0 / 15 / 0 |
| CASE arousal | 0.4859 | 0.4859 | 0.0000 | 0 / 30 / 0 |
| CASE valence | 0.5222 | 0.5222 | 0.0000 | 0 / 30 / 0 |
| EmoWear arousal | 0.4665 | 0.4665 | 0.0000 | 0 / 48 / 0 |
| EmoWear valence | 0.4921 | 0.4921 | -0.0000 | 1 / 46 / 1 |

性能差は実質ゼロだった。これは「balanced replayに意味がない」というより、この最小設定ではBN gamma更新が小さすぎて、更新batch構成の差が予測へほぼ反映されなかったと解釈するのが妥当である。

## Diagnostics

| Dataset | Method | Batches | Mean memory size | Mean replay size | Mean replay classes | 1-class replay | 2-class replay | 3-class replay | Mean gamma L2 | Mean entropy loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WESAD 3class | Current | 107 | 0.0 | 62.0 | 1.68 | 0.505 | 0.308 | 0.187 | 0.0044 | 0.3985 |
| WESAD 3class | Memory | 107 | 114.4 | 62.0 | 2.22 | 0.299 | 0.178 | 0.523 | 0.0045 | 0.3102 |
| CASE arousal | Current | 137 | 0.0 | 57.5 | 1.63 | 0.372 | 0.628 | - | 0.0032 | 0.4634 |
| CASE arousal | Memory | 137 | 82.8 | 57.5 | 1.73 | 0.270 | 0.730 | - | 0.0032 | 0.4571 |
| CASE valence | Current | 137 | 0.0 | 57.5 | 1.77 | 0.234 | 0.766 | - | 0.0032 | 0.5306 |
| CASE valence | Memory | 137 | 88.6 | 57.5 | 1.89 | 0.109 | 0.891 | - | 0.0033 | 0.5225 |
| EmoWear arousal | Current | 328 | 0.0 | 58.9 | 1.99 | 0.009 | 0.991 | - | 0.0039 | 0.5352 |
| EmoWear arousal | Memory | 328 | 105.5 | 58.9 | 2.00 | 0.000 | 1.000 | - | 0.0039 | 0.5280 |
| EmoWear valence | Current | 328 | 0.0 | 58.9 | 1.98 | 0.015 | 0.985 | - | 0.0040 | 0.5537 |
| EmoWear valence | Memory | 328 | 105.6 | 58.9 | 2.00 | 0.003 | 0.997 | - | 0.0040 | 0.5482 |

Memory replayは狙い通り、更新batchのクラス構成を改善した。

- WESAD 3classでは3-class replayが `18.7% -> 52.3%` に増えた。
- CASEでは1-class replayが減り、2-class replayが増えた。
- EmoWearではほぼ全replayが2-classになった。
- replay entropy lossはcurrent-onlyより低く、memory側はより確信的なsample構成になった。

一方で、gamma L2変化は全データセットで `0.003-0.005` 程度に留まった。これは以前のmemory gamma実験で有効だった設定よりかなり小さい。

## 解釈

このプローブから分かることは次の通り。

1. class-balanced memory replayは、実際に更新batchのクラス構成を改善できている。
2. しかし、Tentと同じ `lr=1e-4`、1 step、gamma-only、entropy onlyではBN affine更新量が小さく、性能差としてはほぼ出ない。
3. したがって、以前のDynaMix Memory Gammaで性能差が出た理由は、単にbalanced replayだけではなく、`lr=1e-3〜2e-3`、5 steps、entropy + diversityなどでgammaを十分動かしたことも重要だった。
4. 論文では、このプローブを「replay batchがクラス構成を改善することの確認」として使うのが安全であり、「この最小設定だけで性能が上がる」とは主張しない方がよい。

## 論文向けの短い結論

```text
The minimal probe confirms that class-balanced memory replay changes the
composition of the adaptation batch as intended, substantially reducing
single-class adaptation batches in WESAD. However, when the update is restricted
to a single Tent-LR gamma-only entropy step, the affine parameter movement is too
small to affect predictions. This suggests that balanced replay is a useful
ingredient for controlling adaptation batch composition, but observable
performance gains require a sufficiently strong yet stable affine update.
```

## 1〜10 Update Steps Sweep

追加で、WESAD 3classに対してBN gamma更新の反復回数を `probe_update_steps=1..10` に変えた。ここでの `steps` は比較スクリプトの `tent_steps` ではなく、batch `t` の推論後に行うentropy updateの内部反復回数である。online順序は引き続きpredict-then-adaptで、更新結果は次batch以降にのみ反映する。

実行ログ:

`logs/wesad/compare_source_tent_oftta/260624_020112_WESAD3class_MinimalMemoryProbe_StepSweep`

出力:

- `minimal_probe_step_sweep_summary.csv`
- `minimal_probe_step_sweep_diagnostics_summary.csv`
- `minimal_probe_step_sweep_macro_f1.png`
- `minimal_probe_step_sweep_f1_2.png`
- `minimal_probe_step_sweep_gamma_l2.png`

### 平均性能

| Update steps | Current Macro-F1 | Memory Macro-F1 | Current F1-2 | Memory F1-2 |
|---:|---:|---:|---:|---:|
| 1 | 0.6169 | 0.6169 | 0.3363 | 0.3363 |
| 2 | 0.6168 | 0.6168 | 0.3360 | 0.3360 |
| 3 | 0.6167 | 0.6167 | 0.3357 | 0.3357 |
| 4 | 0.6165 | 0.6165 | 0.3351 | 0.3351 |
| 5 | 0.6162 | 0.6165 | 0.3350 | 0.3351 |
| 6 | 0.6156 | 0.6154 | 0.3332 | 0.3329 |
| 7 | 0.6155 | 0.6152 | 0.3326 | 0.3323 |
| 8 | 0.6147 | 0.6146 | 0.3306 | 0.3303 |
| 9 | 0.6141 | 0.6141 | 0.3289 | 0.3289 |
| 10 | 0.6138 | 0.6141 | 0.3288 | 0.3289 |

### 更新量とReplay構成

| Update steps | Current gamma L2 | Memory gamma L2 | Current replay classes | Memory replay classes | Current 1-class replay | Memory 3-class replay |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0044 | 0.0045 | 1.68 | 2.22 | 0.505 | 0.523 |
| 2 | 0.0089 | 0.0092 | 1.68 | 2.22 | 0.505 | 0.523 |
| 3 | 0.0135 | 0.0139 | 1.68 | 2.22 | 0.505 | 0.523 |
| 4 | 0.0181 | 0.0186 | 1.68 | 2.22 | 0.505 | 0.523 |
| 5 | 0.0228 | 0.0235 | 1.68 | 2.22 | 0.505 | 0.523 |
| 6 | 0.0275 | 0.0283 | 1.68 | 2.22 | 0.505 | 0.523 |
| 7 | 0.0323 | 0.0333 | 1.68 | 2.22 | 0.505 | 0.523 |
| 8 | 0.0371 | 0.0382 | 1.68 | 2.22 | 0.505 | 0.523 |
| 9 | 0.0420 | 0.0433 | 1.68 | 2.22 | 0.505 | 0.523 |
| 10 | 0.0469 | 0.0483 | 1.68 | 2.22 | 0.505 | 0.523 |

### 解釈

step数を増やすとgamma L2はほぼ線形に増えた。したがって、実装上は複数step更新によりBN gammaを動かせている。

一方、Macro-F1とF1-2はstep数を増やすほどわずかに低下した。1 stepが最良で、10 stepsではCurrentが `0.6169 -> 0.6138`、Memoryが `0.6169 -> 0.6141` に下がった。class-2 F1も `0.3363 -> 0.3288/0.3289` へ低下した。

重要なのは、Memory replayは全stepで更新batchのclass coverageを改善している点である。Currentでは平均replay class数が `1.68`、1-class replayが `50.5%` だったのに対し、Memoryでは平均 `2.22`、3-class replayが `52.3%` だった。それでも性能改善が出ないため、この最小設定では「balanced batchを作れること」と「性能が上がること」は分離して考える必要がある。

この結果は、以前のDynaMix Memory Gammaで効果が出た条件が単なるstep数増加ではなかったことを示す。性能改善には、より高いlr、diversity loss、adapt-then-predictなどを含む更新設計が効いていた可能性が高い。最小probeの範囲では、更新stepを増やすだけではclass-2 collapse寄りの方向に進みやすい。
