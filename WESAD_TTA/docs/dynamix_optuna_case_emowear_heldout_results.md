# CASE / EmoWear Dataset-Specific Optuna Results

## 目的と評価設計

WESAD用パラメータの流用を避け、CASEとEmoWearの各タスクでHighTrust DynaMixBNをOptuna最適化した。探索にはtarget labelを用いるため、開発被験者と最終評価被験者を固定して分離した。TTA本体は引き続きラベル、未来batch、source学習データを使用しない。

- CASE: 開発 `S1-S5`、held-out評価 `S6-S30`（25名）
- EmoWear: 開発 `01-9TZK`～`08-9UB2`（8名）、held-out評価は残り40名
- 各タスク30 trials、目的関数は開発被験者の平均Macro-F1
- 探索対象: gate種別、HighTrust ceiling/power、`rho_k`、`ema_momentum`

被験者はID順に固定しており、性能を見て選んでいない。ただし単一splitなので、開発被験者への過適合リスクは残る。

## Optuna最良値

| Task | Gate | Ceiling | Power | rho_k | EMA momentum | Dev Macro-F1 | Default比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASE arousal | diversity | 0.9390 | 3.2343 | 187.90 | 0.7138 | 0.3741 | +0.0051 |
| CASE valence | diversity | 0.7790 | 4.0811 | 44.88 | 0.7426 | 0.6456 | +0.0638 |
| EmoWear arousal | mutual information | 0.3619 | 2.3719 | 36.28 | 0.6594 | 0.4721 | +0.0115 |
| EmoWear valence | mutual information | 0.6080 | 6.6933 | 173.65 | 0.8607 | 0.5240 | +0.0309 |

## Held-out結果

値は被験者ごとのAccuracy / Macro-F1の平均である。

| Task | Norm | Default HT | Default TA | Default CA | Optuna HT | Optuna TA | Optuna CA |
|---|---:|---:|---:|---:|---:|---:|---:|
| CASE arousal | .5706/.5667 | .5569/.5211 | .5535/.5114 | .5591/.5220 | .5510/.5090 | .5505/.5077 | .5556/.5169 |
| CASE valence | .5850/.5687 | .5751/.5255 | .5737/.5226 | .5751/.5253 | .5695/.5247 | .5719/.5286 | .5708/.5280 |
| EmoWear arousal | .4983/.4798 | .4933/.4733 | .4942/.4741 | .4939/.4739 | .4971/.4730 | .4966/.4726 | .4966/.4726 |
| EmoWear valence | .5009/.4882 | .5165/.5017 | .5129/.4986 | .5168/.5020 | .4972/.4793 | .4976/.4799 | .4976/.4799 |

`HT`はHighTrust、`TA`はTransition-Aware、`CA`はTransition-Confidence-Awareを表す。

## 対応比較

Optuna版と同じ手法のdefault版を被験者単位で比較した。

| Task / Method | Macro-F1差 | 改善/同値/悪化 | Wilcoxon p |
|---|---:|---:|---:|
| CASE arousal HT | -0.0121 | 6/4/15 | .0853 |
| CASE arousal TA | -0.0036 | 13/2/10 | .5841 |
| CASE arousal CA | -0.0051 | 10/3/12 | .1677 |
| CASE valence HT | -0.0008 | 13/2/10 | .7380 |
| CASE valence TA | +0.0060 | 13/2/10 | .5430 |
| CASE valence CA | +0.0027 | 11/2/12 | .8078 |
| EmoWear arousal HT | -0.0003 | 21/0/19 | .9629 |
| EmoWear arousal TA | -0.0015 | 20/0/20 | .8472 |
| EmoWear arousal CA | -0.0013 | 19/0/21 | .9947 |
| EmoWear valence HT | -0.0224 | 13/0/27 | .0086 |
| EmoWear valence TA | -0.0187 | 13/0/27 | .0136 |
| EmoWear valence CA | -0.0221 | 13/0/27 | .0047 |

## 判断

データセット別最適化は実施できたが、held-outで安定した改善は再現しなかった。CASE valenceのTA/CAは小幅に改善したものの有意ではなく、CASE arousalとEmoWear arousalは同等または悪化した。EmoWear valenceは開発で大きく改善した一方、held-outでは3手法とも有意に悪化しており、固定した先頭8名への過適合が明確である。さらに全タスクでNorm/TentがHighTrust系を上回った。

したがって、今回のOptuna値を各データセットの最終設定として採用すべきではない。次の妥当な評価は、被験者単位のnested cross-validationまたは複数の固定dev splitで最適化を反復し、外側testの平均と分散を報告することである。

注意として、OptunaはHighTrust版だけを最適化した。TA/CA版は同じ最良BNパラメータを移植した比較であり、TA/CAを個別に最適化したものではない。

## 出力先

- CASE Optuna: `logs/case/optuna_high_trust_bn/`
- EmoWear Optuna: `logs/emowear/optuna_high_trust_bn/`
- CASE held-out: `logs/case/compare_source_tent_oftta/260623_033907_CASEArousal_OptunaDev5_Heldout25/`、`260623_033940_CASEValence_OptunaDev5_Heldout25/`
- EmoWear held-out: `logs/emowear/compare_source_tent_oftta/260623_034016_EmoWearArousal_OptunaDev8_Heldout40/`、`260623_034118_EmoWearValence_OptunaDev8_Heldout40/`
