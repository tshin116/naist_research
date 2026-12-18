# Transition-Confidence-Aware: WESAD 3-class Results

## Setting

WESAD 3-classの全15被験者を通常順序で評価した。DELTAを含む既存手法、HighTrust、Transition-Aware、Transition-Confidence-Awareを同一実行で比較した。全HighTrust派生は`base=0.3`、`ceiling=0.95`、`power=4.0`、batch-diversity gateを使用し、memory、entropy更新、affine更新は無効である。

Result directory:
`logs/wesad/compare_source_tent_oftta/260623_024354_WESAD3class_HighTrustTransitionConfidenceAware_WithDELTA_AllSubjects`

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
| Transition-Confidence-Aware | 0.7327 | 0.6151 | 0.8773 | 0.6496 | 0.3183 |

Confidence-AwareはTransition-Awareに対してAccuracy `+0.0065`、Macro-F1 `+0.0057`だった。15被験者中9人で改善、4人で同一、2人で低下した。HighTrustに対してはAccuracy `-0.0007`でほぼ同等、Macro-F1 `+0.0030`、F1-2 `+0.0136`となった。

DynaMix EMA-Tentに対してはAccuracy `+0.0126`だが、Macro-F1 `-0.0021`、F1-2 `-0.0412`である。15人中6人でMacro-F1が改善し、9人で低下した。平均Macro-F1の最良は依然としてDynaMix EMA-Tentである。

## Subject-level Effects

Transition-Awareからの主な改善:

| Subject | Delta Macro-F1 |
|---|---:|
| S10 | +0.0401 |
| S11 | +0.0303 |
| S17 | +0.0083 |
| S8 | +0.0068 |
| S15 | +0.0042 |

低下はS6 `-0.0050`とS7 `-0.0042`だけだった。S5では両手法が同じ`0.8490`となり、Transition-AwareがHighTrustの悪化を抑えた効果を維持した。S10ではHighTrust `0.7507`、Transition-Aware `0.7096`、Confidence-Aware `0.7497`となり、有益なboostをほぼ完全に回復した。S11では`0.6164 → 0.5251 → 0.5554`で部分回復だった。

## Gate Behavior

| Diagnostic | Transition-Aware | Confidence-Aware |
|---|---:|---:|
| Mean temporal stability | 0.5925 | 0.5925 |
| Mean confidence stability | - | 0.6443 |
| Mean bonus multiplier | 0.5925 | 0.7223 |
| Mean standard DynaMix weight | 0.1111 | 0.1111 |
| Mean HighTrust weight | 0.2047 | 0.2047 |
| Mean actual weight | 0.1481 | 0.1619 |
| Retained HighTrust bonus | 39.5% | 54.3% |
| Bonus-suppressed batches | 50.5% | 43.9% |

Confidence-Awareは、時間変化だけが大きくconfidenceが維持されたbatchでbonusを残した。全batchの7.5%が`temporal_stability < 1`かつ`confidence_stability = 1`であり、これらは新手法では抑制されない。

## Post-hoc Transition Analysis

Target labelは適応には使わず、前batchからの真のクラス分布JS divergenceが`0.05`を超えるかを実験後に確認した。

| True state | Batches | Temporal stability | Confidence stability | Bonus multiplier | Removed bonus |
|---|---:|---:|---:|---:|---:|
| Non-transition | 40 | 0.7978 | 0.7520 | 0.8577 | 0.0154 |
| Transition | 52 | 0.3171 | 0.4588 | 0.5381 | 0.0761 |

Transition batchでは依然としてbonusを強く抑えつつ、Transition-Awareの一律抑制より多く残した。

| Method | Non-transition Macro-F1 | Transition Macro-F1 | Transition F1-2 |
|---|---:|---:|---:|
| HighTrust | 0.5745 | 0.5585 | 0.3887 |
| Transition-Aware | 0.5667 | 0.5469 | 0.4057 |
| Transition-Confidence-Aware | 0.5693 | **0.5587** | **0.4067** |

Confidence-Awareはtransition Macro-F1をHighTrustと同等まで戻しながら、transition F1-2は3手法中で最も高かった。これは「急変だけでは抑制せず、急変と不確実性が同時にある場合を重視する」という設計を支持する。

## Conclusion

Confidence-Aware条件は、Transition-Awareの過剰抑制を明確に軽減した。HighTrustとほぼ同じAccuracyを保ちながら、HighTrustよりMacro-F1とF1-2を改善しており、HighTrust派生3手法の中では最もバランスがよい。

ただしDynaMix EMA-Tentの平均Macro-F1とF1-2には届いていない。S2/S16のようにHighTrust系全体が失敗する被験者も残るため、現時点では「最終的な最高性能手法」ではなく、「parameter-freeな遷移制御としてTransition-Awareを改善した」という結論が妥当である。
