# PhysioReg-DynaMixBN: WESAD 3-class Results

## Experimental Setting

WESAD 3-classの全15被験者を通常順序で評価した。PhysioRegの設定は事前に指定した`pbar_momentum=0.90`、`stability_tau=0.05`、`min_stability_gate=0.05`を使用し、target labelによる調整は行っていない。

Result directory:
`logs/wesad/compare_source_tent_oftta/260623_013442_WESAD3class_PhysioRegDynaMixBN_AllSubjects`

## Average Performance

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
|---|---:|---:|---:|---:|---:|
| Source | 0.6915 | 0.5285 | 0.8790 | 0.4747 | 0.2317 |
| Norm | 0.4554 | 0.3972 | 0.5462 | 0.4345 | 0.2110 |
| Tent | 0.4553 | 0.3970 | 0.5461 | 0.4340 | 0.2110 |
| OFTTA | 0.5231 | 0.4499 | 0.6421 | 0.4629 | 0.2447 |
| DynaMix EMA-Tent | **0.7201** | **0.6172** | **0.8600** | **0.6322** | 0.3594 |
| PhysioReg-DynaMixBN | 0.6958 | 0.6143 | 0.8232 | 0.6131 | **0.4065** |
| PhysioReg Safe Entropy | 0.6961 | 0.6143 | 0.8238 | 0.6133 | 0.4058 |

PhysioReg統計のみ版はDynaMix EMA-Tentに対してMacro-F1 `-0.0029`、F1-2 `+0.0470`だった。15被験者中5人でMacro-F1が改善し、10人で低下した。改善幅が大きいのはS16 `+0.2205`、S7 `+0.0958`、S2 `+0.0671`で、低下幅が大きいのはS11 `-0.0973`、S5 `-0.0796`、S14 `-0.0630`だった。

## Gate Behavior

| Diagnostic | PhysioReg |
|---|---:|
| Mean temporal stability | 0.3241 |
| Median temporal stability | 0.0500 |
| Batches clipped to minimum | 64.5% |
| Mean diversity gate | 0.4161 |
| Mean current gate | 0.0478 |
| Mean current BN weight | 0.0143 |
| DynaMix mean current BN weight | 0.1217 |

指定した`stability_tau=0.05`ではstabilityが下限へ張り付きやすく、current batch統計が平均1.4%まで抑制された。DynaMix EMA-Tentの平均12.2%より大幅に小さく、現在設定は保守的すぎる。

## Post-hoc Transition Check

Target labelは適応には使用していないが、実験後にgateが実際のクラス遷移と対応するか確認した。前batchから真のクラス分布のJS divergenceが`0.05`を超えた52 batchでは平均stabilityが`0.0525`、それ以外の40 batchでは`0.4237`だった。stabilityと真の分布変化の相関は`-0.448`である。

したがってtemporal gateは遷移を検出する方向には機能している。一方、遷移抑制が強すぎるため、DynaMixのcurrent統計利用まで過度に失っている。

## Safe Entropy

Safe Entropy版の最終affine変化は全被験者平均でgamma L2 `0.0061`、beta L2 `0.0061`だった。統計のみ版とのMacro-F1差は`+0.00005`で、現設定では実質的な効果はない。current gateが小さいためentropy勾配も強く抑制されている。

## Conclusion

最小構成のPhysioReg-DynaMixBNは平均Macro-F1で既存DynaMixを超えなかった。ただし、真の遷移区間でstabilityを下げる挙動と、少数クラスF1を改善する傾向は確認できた。次の検証では構造を増やす前に、`stability_tau`と`min_stability_gate`をsource-side validationまたは固定開発被験者で調整し、current BN weightがほぼゼロになる問題を解消する必要がある。
