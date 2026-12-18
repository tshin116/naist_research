# Batch Size 32: All Methods and Gamma+Beta Replay Analysis

## 実験条件

論文の全比較手法を、batch sizeのみ`64`から`32`へ変更して再評価した。

- methods: Source, Norm, Tent, OFTTA, TEMA, DUA, NOTE, DELTA,
  Online Percentile Unsmoothed, Online Percentile Smoothed
- datasets: WESAD 3-class/2-class, CASE arousal/valence,
  EmoWear arousal/valence
- seed: 42
- chronological LOSO
- 最終不完全batchを保持
- checkpoint、processed cache、手法configはbatch 64統一比較と同じ

## バッチ数

| Task | Batch 64平均 | Batch 32平均 | Batch 32合計 |
|---|---:|---:|---:|
| WESAD 3-class | 7.13 | 14.13 | 212 |
| WESAD 2-class | - | 19.07 | 286 |
| CASE arousal | 4.57 | 8.60 | 258 |
| CASE valence | 4.57 | 8.60 | 258 |
| EmoWear arousal | 6.83 | 12.69 | 609 |
| EmoWear valence | 6.83 | 12.69 | 609 |

batch sizeを半分にしたため、各被験者のオンライン更新機会は概ね2倍になった。

## Batch 32 Macro-F1

| Method | WESAD 3c | WESAD 2c | CASE Aro. | CASE Val. | EmoWear Aro. | EmoWear Val. |
|---|---:|---:|---:|---:|---:|---:|
| Source | 0.5285 | 0.6738 | 0.4069 | 0.4540 | 0.4613 | 0.4847 |
| Norm | 0.3656 | 0.5858 | 0.5372 | 0.5467 | 0.4773 | 0.4947 |
| Tent | 0.3654 | 0.5843 | 0.5376 | 0.5468 | 0.4772 | 0.4948 |
| OFTTA | 0.4434 | 0.5775 | 0.5046 | 0.5295 | 0.4741 | 0.4872 |
| TEMA | 0.5999 | 0.7251 | 0.4508 | 0.4944 | 0.4597 | 0.4870 |
| DUA | 0.5882 | 0.7271 | 0.4408 | 0.4812 | 0.4586 | 0.4873 |
| NOTE | 0.3696 | 0.5811 | 0.5416 | 0.5474 | 0.4749 | 0.4933 |
| DELTA | 0.4211 | 0.6729 | 0.5444 | 0.5117 | 0.4710 | 0.4889 |
| Online Percentile Unsmoothed | 0.6163 | 0.7347 | 0.4842 | 0.5393 | 0.4700 | 0.4912 |
| Online Percentile Smoothed | **0.6165** | **0.7355** | 0.4801 | 0.5331 | 0.4706 | 0.4877 |

CASE arousalではDELTA、CASE valenceではNOTE、EmoWear arousalではNorm、
EmoWear valenceではTentが表中の最高値となった。WESADではOnline Percentileが
引き続き最高だった。

## Batch 32 - Batch 64

| Method | WESAD 3c | WESAD 2c | CASE Aro. | CASE Val. | EmoWear Aro. | EmoWear Val. |
|---|---:|---:|---:|---:|---:|---:|
| Norm | -0.0308 | -0.0206 | -0.0246 | -0.0203 | +0.0015 | +0.0033 |
| Tent | -0.0310 | -0.0219 | -0.0246 | -0.0202 | +0.0012 | +0.0033 |
| OFTTA | -0.0065 | +0.0130 | -0.0411 | -0.0249 | +0.0053 | +0.0025 |
| TEMA | +0.0370 | +0.0188 | +0.0200 | +0.0292 | -0.0012 | -0.0011 |
| DUA | +0.0363 | +0.0210 | +0.0129 | +0.0183 | -0.0020 | -0.0014 |
| NOTE | -0.0316 | -0.0301 | -0.0133 | -0.0192 | -0.0013 | +0.0007 |
| DELTA | +0.0152 | +0.0011 | +0.0062 | +0.0146 | +0.0150 | +0.0203 |
| Online Percentile Unsmoothed | -0.0054 | -0.0081 | -0.0084 | +0.0296 | +0.0050 | -0.0067 |
| Online Percentile Smoothed | -0.0004 | -0.0070 | -0.0062 | +0.0116 | +0.0042 | -0.0044 |

バッチを小さくする効果は手法依存だった。WESAD 3-classではNorm/Tent/NOTEが
約`0.031`低下した一方、TEMA/DUAは約`0.036-0.037`改善した。Smoothedは
`-0.0004`でほぼ不変だった。したがって、batch sizeは単なる計算設定ではなく、
BN統計の安定性と履歴更新回数のトレードオフを変える実験条件である。

## Gamma+Beta Replay LR Sweep (WESAD 3-class, Batch 32)

OP-BN Smoothed（affine更新なし）はMacro-F1 `0.616469`、class-2 F1
`0.338448`だった。

| LR | Current Macro-F1 | Replay Macro-F1 | Replay - Current | Current F1-2 | Replay F1-2 |
|---:|---:|---:|---:|---:|---:|
| 0.0001 | 0.613428 | 0.613428 | +0.000000 | 0.328538 | 0.328538 |
| 0.0005 | 0.606380 | 0.606110 | -0.000270 | 0.306490 | 0.305457 |
| 0.001 | 0.602117 | 0.601885 | -0.000233 | 0.291390 | 0.291272 |
| 0.002 | 0.590140 | 0.592045 | +0.001905 | 0.261572 | 0.265651 |

| LR | Current gamma L2 | Replay gamma L2 | Current beta L2 | Replay beta L2 | Wilcoxon p |
|---:|---:|---:|---:|---:|---:|
| 0.0001 | 0.012651 | 0.013294 | 0.012468 | 0.014360 | 1.000 |
| 0.0005 | 0.063106 | 0.066152 | 0.062897 | 0.072094 | 0.285 |
| 0.001 | 0.125783 | 0.131580 | 0.126357 | 0.144216 | 0.686 |
| 0.002 | 0.249693 | 0.260184 | 0.253240 | 0.287457 | 0.600 |

batch 32では、batch 64より到着batch数が増えたため、同じLRでも最終的な
gamma/beta変化が大きくなった。しかし、ReplayとCurrentの差はいずれも有意で
なく、LR増加に伴って両者のMacro-F1とclass-2 F1が低下した。疑似クラス均衡化
だけでは、強いaffine更新による悪化を防げなかった。

## グラフ

- 論文用Macro-F1:
  `docs/paper_tex/figures/minimal_probe_gamma_beta_lr_sweep_macro_f1_b32.png`
- gamma L2:
  `docs/paper_tex/figures/minimal_probe_gamma_beta_lr_sweep_gamma_l2_b32.png`
- beta L2:
  `docs/paper_tex/figures/minimal_probe_gamma_beta_lr_sweep_beta_l2_b32.png`

## 一次ログ

- WESAD 3c:
  `logs/wesad/compare_source_tent_oftta/260704_161926_WESAD3class_PaperAllMethods_B32_260704/`
- WESAD 2c:
  `logs/wesad/compare_source_tent_oftta/260704_161957_WESAD2class_PaperAllMethods_B32_260704/`
- CASE arousal:
  `logs/case/compare_source_tent_oftta/260704_162031_CASEArousal_PaperAllMethods_B32_260704/`
- CASE valence:
  `logs/case/compare_source_tent_oftta/260704_162059_CASEValence_PaperAllMethods_B32_260704/`
- EmoWear arousal:
  `logs/emowear/compare_source_tent_oftta/260704_162130_EmoWearArousal_PaperAllMethods_B32_260704/`
- EmoWear valence:
  `logs/emowear/compare_source_tent_oftta/260704_162219_EmoWearValence_PaperAllMethods_B32_260704/`
- Gamma+Beta replay:
  `logs/wesad/compare_source_tent_oftta/260704_162314_WESAD3class_MinimalProbe_GammaBeta_LRSensitivity_B32_260704/`
