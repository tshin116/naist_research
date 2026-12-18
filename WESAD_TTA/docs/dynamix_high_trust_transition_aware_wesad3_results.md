# HighTrust Transition-Aware: WESAD 3-class Results

## Setting

WESAD 3-classの全15被験者を通常順序で評価した。HighTrustとTransition-Awareはともにデフォルトの`base=0.3`、`ceiling=0.95`、`power=4.0`とbatch-diversity gateを使用した。Memory、entropy更新、affine更新は無効である。

Result directory:
`logs/wesad/compare_source_tent_oftta/260623_022055_WESAD3class_HighTrustTransitionAware_WithDELTA_AllSubjects`

## Average Performance

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
|---|---:|---:|---:|---:|---:|
| Source | 0.6915 | 0.5285 | 0.8790 | 0.4747 | 0.2317 |
| Norm | 0.4554 | 0.3972 | 0.5462 | 0.4345 | 0.2110 |
| Tent | 0.4553 | 0.3970 | 0.5461 | 0.4340 | 0.2110 |
| OFTTA | 0.5231 | 0.4499 | 0.6421 | 0.4629 | 0.2447 |
| DELTA | 0.4712 | 0.4027 | 0.3626 | 0.6159 | 0.2298 |
| DynaMix EMA-Tent | 0.7201 | **0.6172** | 0.8600 | 0.6322 | **0.3594** |
| HighTrust | **0.7334** | 0.6120 | **0.8812** | **0.6502** | 0.3047 |
| Transition-Aware | 0.7262 | 0.6094 | 0.8695 | 0.6403 | 0.3184 |

Transition-AwareはHighTrustに対してAccuracy `-0.0072`、Macro-F1 `-0.0026`、F1-2 `+0.0137`だった。15被験者中4人でMacro-F1が改善、2人で同一、9人で低下した。DynaMix EMA-Tentに対しては6人で改善、9人で低下し、平均差は`-0.0078`だった。

DELTAはF1-1が`0.6159`と比較的高い一方、F1-0が`0.3626`まで低下し、Macro-F1は`0.4027`だった。Sourceとの差は`-0.1257`、OFTTAとの差は`-0.0472`、DynaMix EMA-Tentとの差は`-0.2145`である。Transition-Awareより良かった被験者はS2のみで、残り14被験者では下回った。S2ではDELTA `0.5729`、Transition-Aware `0.3251`だったため、特定被験者では有効だが全体としてクラス偏りが大きい。

## Subject-level Effects

HighTrustに対する主な改善:

| Subject | Delta Macro-F1 |
|---|---:|
| S5 | +0.0855 |
| S7 | +0.0758 |
| S17 | +0.0281 |
| S3 | +0.0103 |

主な低下:

| Subject | Delta Macro-F1 |
|---|---:|
| S11 | -0.0913 |
| S15 | -0.0552 |
| S10 | -0.0412 |
| S4 | -0.0262 |

過剰なHighTrust boostが有害だったS5/S7では大きく回復した一方、boostが有益だったS10/S11/S15でも抑制したため平均改善にはならなかった。

## Gate Behavior

| Diagnostic | Value |
|---|---:|
| Mean temporal stability | 0.5925 |
| Median temporal stability | 0.8933 |
| Bonus-suppressed batches | 50.5% |
| Mean standard DynaMix weight | 0.1111 |
| Mean HighTrust weight | 0.2047 |
| Mean Transition-Aware weight | 0.1481 |
| Retained HighTrust bonus | 39.5% |

全batchでTransition-Aware weightはstandard DynaMix以上、HighTrust以下となり、意図したweight境界を満たした。

## Post-hoc Transition Analysis

Target labelは適応に使用せず、実験後の分析にのみ使用した。前batchからの真のクラス分布JS divergenceが`0.05`を超えるbatchをtransitionとした。

| True state | Batches | Stability | Predicted JS | Removed bonus |
|---|---:|---:|---:|---:|
| Non-transition | 40 | 0.7978 | 0.0258 | 0.0197 |
| Transition | 52 | 0.3171 | 0.0954 | 0.1013 |

予測JSと真の分布JSの相関は`0.428`、stabilityと真の分布JSの相関は`-0.372`だった。したがってparameter-free stabilityは、ラベルなしでtransitionらしいbatchを識別する方向には機能している。

しかしtransition batch上の集約Macro-F1はHighTrust `0.5585`、Transition-Aware `0.5469`だった。F1-2は`0.3887`から`0.4057`へ改善したが、F1-0低下が大きかった。Non-transition batchでもMacro-F1は`0.5745`から`0.5667`へ低下した。

## Conclusion

HighTrust bonusだけを抑制する実装は、PhysioRegのようにcurrent BN統計全体を消さず、設計どおり動作した。Parameter-free temporal signalも実際の状態遷移と一定の対応を示した。一方、transitionでHighTrust bonusを弱めること自体は平均性能を改善せず、現設定を最終手法として採用する根拠はない。

現時点では平均Macro-F1はDynaMix EMA-Tentが最良、AccuracyはHighTrustが最良である。Transition-Awareの価値は、S5/S7のようなHighTrustの大きな悪化を回復し、F1-2を改善した点にあるが、どのtransitionでboostを残すべきかをラベルなしで区別する追加条件が必要である。
