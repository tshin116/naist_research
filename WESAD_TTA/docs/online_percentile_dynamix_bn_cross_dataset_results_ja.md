# Online Percentile DynaMixBN: 全被験者・外部データ分析

## 実験設定

WESAD 3-class全15名、CASE arousal/valence各30名、EmoWear arousal/valence各48名を通常順序で評価した。比較手法はSource、Norm、Tent、OFTTA、DynaMix EMA-Tent、Optuna HighTrust、Self-Calibrating HighTrust、Online Percentile DynaMixBNである。

Online Percentileは`rho_k=128`、`ema_momentum=0.8`以外に調整係数を持たず、現在gateの対象被験者内percentileを過去batchだけから計算した。target label、未来batch、他被験者の結果・ラベル、Optunaパラメータは適応に使用していない。target labelは実験終了後の性能計算にのみ使用した。

## 平均性能

値はAccuracy / Macro-F1である。

| Dataset | Source | Norm | Tent | OFTTA | DynaMix | Optuna HT | Self-Cal HT | Online Percentile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WESAD 3-class | .6915/.5285 | .4554/.3972 | .4553/.3970 | .5231/.4499 | .7201/.6172 | .7219/.6570 | .7227/.6617 | **.7318**/.6219 |
| CASE arousal | .4959/.4069 | **.5674/.5625** | .5673/.5624 | .5663/.5464 | .5250/.4738 | .5209/.4788 | .5213/.4788 | .5421/.4915 |
| CASE valence | .5348/.4540 | .5868/.5718 | **.5868/.5719** | .5868/.5531 | .5650/.5178 | .5775/.5380 | .5780/.5384 | .5564/.5105 |
| EmoWear arousal | .4890/.4613 | .4953/.4769 | **.4953/.4770** | .4890/.4687 | .4924/.4710 | .4871/.4657 | .4876/.4660 | .4845/.4650 |
| EmoWear valence | .5030/.4847 | .4986/.4866 | .4988/.4867 | .5048/.4848 | .5036/.4918 | .5070/.4951 | .5069/.4952 | **.5106/.4976** |

WESADではOnline PercentileのAccuracyが比較内で最高だったが、Macro-F1はSelf-Calibratingより`-0.0398`低かった。F1-2もDynaMix/Self-Calibratingの`0.3594/0.4902`に対して`0.3404`であり、Accuracy上昇と少数クラス性能が一致していない。

WESAD held-out 10名では、Online PercentileのAccuracy/Macro-F1/F1-2は`0.7383/0.6415/0.3647`だった。DynaMixのMacro-F1 `0.6255`は上回るが、Optuna HighTrust `0.6619`、Self-Calibrating `0.6679`には届かなかった。

## 対応比較

| Dataset | vs DynaMix | vs Optuna HT | vs Self-Cal HT | Online改善/同値/悪化 vs Self | p vs Self |
|---|---:|---:|---:|---:|---:|
| WESAD | +.0047 | -.0350 | -.0398 | 5/0/10 | .3894 |
| CASE arousal | +.0176 | +.0127 | +.0126 | 14/4/12 | .4537 |
| CASE valence | -.0072 | -.0275 | -.0279 | 8/2/20 | **.0362** |
| EmoWear arousal | -.0061 | -.0007 | -.0010 | 27/1/20 | .9747 |
| EmoWear valence | +.0058 | +.0025 | +.0024 | 24/0/24 | .9878 |

CASE valenceのみ、Online PercentileはSelf-Calibratingに対して有意に低かった。その他の差は有意ではない。

被験者単位の変動も大きい。Self-Calibrating比でMacro-F1が`+0.05`を超えた人数／`-0.05`を下回った人数は、WESAD `4/5`、CASE arousal `10/4`、CASE valence `4/10`、EmoWear arousal `1/2`、EmoWear valence `4/4`だった。WESADでは最大改善がS5 `+0.1684`、最大低下がS16 `-0.3621`である。

## PercentileとWeightの挙動

| Dataset | Batches | Mean gate | Mean percentile | q=0 | q=1 | Mean raw | Mean risk | Final weight | w>0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WESAD | 107 | .3705 | .6268 | 6.5% | 41.1% | .3064 | .2777 | .1543 | 16.8% |
| CASE arousal | 137 | .5473 | .4951 | 29.2% | 28.5% | .3499 | .0621 | .3135 | 41.6% |
| CASE valence | 137 | .6612 | .4864 | 33.6% | 21.2% | .3886 | .0312 | .3757 | 44.5% |
| EmoWear arousal | 328 | .8935 | .5856 | 21.6% | 25.3% | .5504 | .0290 | .5304 | 70.4% |
| EmoWear valence | 328 | .9123 | .5825 | 22.3% | 26.2% | .5568 | .0255 | .5403 | 69.5% |

CASEは1被験者あたり約4.6 batch、EmoWearは約6.8 batchしかないため、経験percentileが粗い。履歴初期には`q=0`または`q=1`になりやすく、全外部タスクで約47～58%のbatchが両端のどちらかになった。

特にEmoWearではgate自体が約0.9と高く、riskは約0.03と小さい。そのため最終current weightは平均0.53～0.54となり、約70%のbatchで0.3を超えた。これはOptuna HighTrustのような高powerによる抑制がないためであり、Online Percentileが外部データで強いcurrent normalizationとして動作したことを示す。

## 相関分析

WESADではSelf-CalibratingからのMacro-F1差と平均raw weightに正のSpearman相関があった（`r=0.557`, `p=.031`）。ただし最終weightとの相関は有意ではなかった（`r=0.482`, `p=.069`）。CASE arousalでは`q=1`の割合が高い被験者ほど改善量が低い相関を示した（`r=-0.491`, `p=.0059`）。それ以外のタスクでは、平均percentile、risk、weightと性能差に有意な相関はなかった。

これらは単純にcurrent weightを増減すれば改善するわけではなく、被験者・状態ごとにcurrent統計の有害性が異なることを示す。

## 結論

Online Percentile DynaMixBNは、Optunaや他被験者ラベルを使わないstrict online label-free条件を満たしている。WESADではDynaMixと同程度のMacro-F1を保ちながらAccuracyを改善し、CASE arousalとEmoWear valenceでもDynaMixを上回った。

一方、最良性能手法としては採用できない。WESADではF1-2とMacro-F1がOptuna/Self-Calibratingより低く、CASE valenceでは有意に悪化した。主な問題は、少数batch streamに対する経験percentileが0/1へ離散化し、current weightが急激に変化することである。ただし、この問題を固定warm-up数や平滑化係数で解決すると新たなハイパーパラメータを導入するため、strict parameter-freeという設計とのトレードオフになる。

研究上は「ラベル調整なしでもDynaMix相当の性能を得られる可能性」は示せるが、「Optuna版を代替して性能を改善する」という結論は支持されない。

## 結果パス

- WESAD: `logs/wesad/compare_source_tent_oftta/260623_052222_WESAD3class_OnlinePercentileDynaMixBN_AllSubjects/`
- CASE arousal: `logs/case/compare_source_tent_oftta/260623_052342_CASEArousal_OnlinePercentileDynaMixBN_AllSubjects/`
- CASE valence: `logs/case/compare_source_tent_oftta/260623_052403_CASEValence_OnlinePercentileDynaMixBN_AllSubjects/`
- EmoWear arousal: `logs/emowear/compare_source_tent_oftta/260623_052428_EmoWearArousal_OnlinePercentileDynaMixBN_AllSubjects/`
- EmoWear valence: `logs/emowear/compare_source_tent_oftta/260623_052510_EmoWearValence_OnlinePercentileDynaMixBN_AllSubjects/`
