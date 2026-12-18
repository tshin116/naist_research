# Self-Calibrating HighTrust BN: 全被験者・外部データ分析

## 実験設定

WESAD 3-class全15名、CASE arousal/valence各30名、EmoWear arousal/valence各48名を通常順序で評価した。比較手法はSource、Norm、Tent、DynaMix EMA-Tent、Optuna HighTrust BN、Self-Calibrating HighTrust BNである。

Self-Calibrating版は、各対象被験者の現在batchと過去batchから得られるラベルなし予測統計だけでriskを計算する。target labelは性能計算と実験後の分析にのみ使用し、適応には使用していない。未来batch、memory、entropy更新、BN affine更新も使用していない。

## 平均性能

値はAccuracy / Macro-F1である。

| Dataset | Source | Norm | Tent | DynaMix EMA-Tent | Optuna HighTrust | Self-Calibrating |
|---|---:|---:|---:|---:|---:|---:|
| WESAD 3-class | .6915/.5285 | .4554/.3972 | .4553/.3970 | .7201/.6172 | .7219/.6570 | **.7227/.6617** |
| CASE arousal | .4959/.4069 | **.5674/.5625** | .5673/.5624 | .5250/.4738 | .5209/.4788 | .5213/.4788 |
| CASE valence | .5348/.4540 | .5868/.5718 | **.5868/.5719** | .5650/.5178 | .5775/.5380 | .5780/.5384 |
| EmoWear arousal | .4890/.4613 | .4953/.4769 | **.4953/.4770** | .4924/.4710 | .4871/.4657 | .4876/.4660 |
| EmoWear valence | .5030/.4847 | .4986/.4866 | .4988/.4867 | .5036/.4918 | .5070/.4951 | **.5069/.4952** |

WESADではSelf-Calibratingが比較内で最高Macro-F1となった。一方、CASEではNorm/Tent、EmoWear arousalではTentがSelf-Calibratingを上回った。EmoWear valenceの最高値はSelf-Calibratingだが、Optuna版との差は`+0.0001`にすぎない。

## Optuna HighTrustとの対応比較

| Dataset | Macro-F1差 | 改善/同値/悪化 | Wilcoxon p |
|---|---:|---:|---:|
| WESAD全15名 | +0.0048 | 6/4/5 | .4236 |
| WESAD held-out 10名 | +0.0061 | 5/3/2 | .1563 |
| CASE arousal | +0.0001 | 7/19/4 | .5937 |
| CASE valence | +0.0004 | 4/23/3 | .3980 |
| EmoWear arousal | +0.0003 | 16/16/16 | .8079 |
| EmoWear valence | +0.0001 | 14/24/10 | .7533 |

いずれも統計的有意差はなかった。WESAD held-out 10名では、Accuracyが`0.7065→0.7078`、Macro-F1が`0.6619→0.6679`、F1-2が`0.4956→0.5152`となった。WESADでの改善は主にS3 `+0.0606`、S17 `+0.0424`による一方、S5では`-0.0438`低下した。

## RiskとBN weight

| Dataset | Batches | Mean gate | Mean risk | Risk>0 | Raw weight | Self weight | Mean retained |
|---|---:|---:|---:|---:|---:|---:|---:|
| WESAD | 107 | .3705 | .2777 | 43.9% | .0554 | .0324 | 72.2% |
| CASE arousal | 137 | .5473 | .0621 | 16.8% | .1685 | .1555 | 93.8% |
| CASE valence | 137 | .6612 | .0312 | 14.6% | .2368 | .2304 | 96.9% |
| EmoWear arousal | 328 | .8935 | .0290 | 24.7% | .4085 | .3946 | 97.1% |
| EmoWear valence | 328 | .9123 | .0255 | 23.5% | .4348 | .4218 | 97.5% |

WESADでは予測急変と不確実性上昇が同時に起こるbatchが比較的多く、current weightを平均27.8%抑制した。CASE/EmoWearではconfidence stabilityが高い場合が多く、raw weightの94～98%を保持したため、予測と性能はOptuna版に近かった。この挙動は「急変だけでは抑制せず、急変と不確実性が同時にある場合だけ抑制する」という設計と一致する。

被験者単位のMacro-F1差と平均risk、raw weight、抑制量、diversity gateのSpearman相関は、5タスクすべてで有意ではなかった。したがって、riskが大きい被験者ほど必ず改善するという証拠は得られていない。

## 解釈

Self-Calibrating機構はparameter-freeに動作し、WESAD held-outではクラス2性能を改善する傾向を示した。しかし改善は少数被験者に依存し、有意差はない。外部4タスクではOptuna版をほぼ変化させず、壊しにくい一方で、CASE/EmoWearの主要baselineを上回る一般的効果も確認できなかった。

重要な制約として、オンラインrisk計算自体は対象被験者だけで完結するが、`ceiling=0.6536`、`power=6.9701`、`rho_k=47.3179`、`ema_momentum=0.7258`はWESAD開発被験者の正解ラベルを用いたOptuna結果である。したがって、現在の手法全体を「他被験者の正解ラベルを一切使わない」とは表現できない。CASE/EmoWearでは追加最適化を行わずWESAD定数を固定しているため、CASE/EmoWearのtarget label漏洩はない。

## 結論

現時点の妥当な結論は、Self-Calibrating riskがOptuna HighTrustの挙動をWESADで小幅に改善し、外部データではほぼ維持した、という範囲である。Optuna由来定数を含まない完全な対象被験者内・ラベルなし手法を主張するには、HighTrust mapping自体もsource側だけで決定するか、ラベルなしオンライン統計から導出する必要がある。

## 結果パス

- WESAD: `logs/wesad/compare_source_tent_oftta/260623_045133_WESAD3class_SelfCalibratingHighTrustBN_AllSubjects/`
- CASE arousal: `logs/case/compare_source_tent_oftta/260623_045236_CASEArousal_SelfCalibratingHighTrustBN_AllSubjects/`
- CASE valence: `logs/case/compare_source_tent_oftta/260623_045256_CASEValence_SelfCalibratingHighTrustBN_AllSubjects/`
- EmoWear arousal: `logs/emowear/compare_source_tent_oftta/260623_045318_EmoWearArousal_SelfCalibratingHighTrustBN_AllSubjects/`
- EmoWear valence: `logs/emowear/compare_source_tent_oftta/260623_045351_EmoWearValence_SelfCalibratingHighTrustBN_AllSubjects/`
