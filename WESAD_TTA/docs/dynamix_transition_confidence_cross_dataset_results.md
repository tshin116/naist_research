# Transition-Confidence-Aware: Cross-Dataset Results

## Setting

同一の9手法を通常順序で比較した。WESAD 3-classは15人、CASE arousal/valenceは各30人、EmoWear arousal/valenceは各48人である。HighTrust派生の設定は全データセットで固定し、target labelによる調整は行っていない。

比較手法はSource、Norm、Tent、OFTTA、DELTA、DynaMix EMA-Tent、HighTrust、Transition-Aware、Transition-Confidence-Awareである。

## Average Macro-F1

| Dataset | Source | Norm | Tent | OFTTA | DELTA | DynaMix | HighTrust | Transition | Confidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WESAD 3-class | 0.5285 | 0.3972 | 0.3970 | 0.4499 | 0.4027 | **0.6172** | 0.6120 | 0.6094 | 0.6151 |
| CASE arousal | 0.4069 | **0.5625** | 0.5624 | 0.5464 | 0.5290 | 0.4738 | 0.4958 | 0.4875 | 0.4964 |
| CASE valence | 0.4540 | 0.5718 | **0.5719** | 0.5531 | 0.5057 | 0.5178 | 0.5349 | 0.5387 | 0.5352 |
| EmoWear arousal | 0.4613 | 0.4769 | **0.4770** | 0.4687 | 0.4616 | 0.4710 | 0.4712 | 0.4720 | 0.4719 |
| EmoWear valence | 0.4847 | 0.4866 | 0.4867 | 0.4848 | 0.4700 | 0.4918 | 0.5003 | 0.4981 | **0.5011** |

Confidence-AwareはHighTrustより5タスクすべてで平均Macro-F1が高かった。ただし差はWESAD `+0.0030`、CASE arousal `+0.0006`、CASE valence `+0.0003`、EmoWear arousal `+0.0007`、EmoWear valence `+0.0009`であり、外部タスクの効果は小さい。

## Confidence-Aware Deltas

| Dataset | vs Transition | Improved/Same/Worse | vs HighTrust | vs DynaMix |
|---|---:|---:|---:|---:|
| WESAD 3-class | +0.0057 | 9/4/2 | +0.0030 | -0.0021 |
| CASE arousal | +0.0089 | 13/11/6 | +0.0006 | +0.0226 |
| CASE valence | -0.0035 | 10/12/8 | +0.0003 | +0.0175 |
| EmoWear arousal | -0.0001 | 23/2/23 | +0.0007 | +0.0008 |
| EmoWear valence | +0.0031 | 28/0/20 | +0.0009 | +0.0094 |

Confidence条件はWESADとCASE arousalではTransition-Awareの過剰抑制を明確に軽減した。CASE valenceではTransition-Awareの方が良く、EmoWear arousalでは実質同等だった。

対応のあるWilcoxon検定では、Confidence-Aware対Transition-AwareはWESADのみ未補正`p=0.046`だった。CASE arousal `p=0.074`、CASE valence `p=0.686`、EmoWear arousal `p=0.980`、EmoWear valence `p=0.325`であり、外部データで有意な改善は確認できない。

## Gate Behavior

| Dataset | Confidence stability | Transition bonus retained | Confidence bonus retained |
|---|---:|---:|---:|
| WESAD 3-class | 0.644 | 39.5% | 54.3% |
| CASE arousal | 0.924 | 68.0% | 92.6% |
| CASE valence | 0.940 | 79.1% | 97.4% |
| EmoWear arousal | 0.932 | 68.8% | 96.7% |
| EmoWear valence | 0.939 | 71.1% | 97.1% |

外部2クラスデータではconfidence stabilityがほぼ1で、Confidence-AwareはHighTrust bonusの大部分を残した。そのため外部データでの挙動はTransition-AwareよりHighTrustに近い。

## Does the Signal Detect True Transitions?

Target labelは適応に使わず、実験後に前batchからの真のクラス分布JS divergenceとの相関を確認した。

| Dataset | Predicted JS vs true JS | Temporal stability vs true JS |
|---|---:|---:|
| WESAD 3-class | 0.428 | -0.372 |
| CASE arousal | 0.034 | -0.156 |
| CASE valence | 0.013 | 0.138 |
| EmoWear arousal | 0.105 | -0.036 |
| EmoWear valence | 0.130 | -0.034 |

WESADでは予測分布変化が真の状態遷移と対応したが、CASE/EmoWearでは相関が弱い。したがって、このtemporal signalをウェアラブル感情推定全般の遷移検出器とはまだ主張できない。WESADの明確なプロトコル順序と長い状態区間に適合している可能性がある。

## Interpretation

- WESADではConfidence-AwareがTransition-Awareの過剰抑制を改善し、DynaMixに近いMacro-F1とHighTrustに近いAccuracyを得た。
- CASEではNorm/Tentが最良で、HighTrust派生はそれらを超えなかった。
- EmoWear arousalでは全手法差が小さく、Tentが最良だった。
- EmoWear valenceではConfidence-Awareが最高Macro-F1だったが、HighTrustとの差は`+0.0009`で小さい。
- 5タスクの平均順位はConfidence-Awareが最良だったが、異なるデータセットの単純順位平均であり、性能優位の証明ではない。

## Conclusion

Confidence-Awareは、Transition-Awareより安全にHighTrust bonusを扱い、HighTrustに対して5タスクすべてで平均値を僅かに改善した。この意味で派生3手法の中では最も一貫している。

一方、外部データではtemporal signalと真の状態遷移の対応が再現されず、改善量も統計的に有意ではない。現時点で支持できる結論は「confidence条件が過剰抑制を防ぐfallbackとして機能する」であり、「生理的感情遷移を汎用的に検出して性能を改善する」という主張には追加検証が必要である。

## Result Directories

- WESAD: `logs/wesad/compare_source_tent_oftta/260623_024354_WESAD3class_HighTrustTransitionConfidenceAware_WithDELTA_AllSubjects`
- CASE arousal: `logs/case/compare_source_tent_oftta/260623_025912_CASEArousal_HighTrustTransitionConfidenceAware_AllSubjects`
- CASE valence: `logs/case/compare_source_tent_oftta/260623_025938_CASEValence_HighTrustTransitionConfidenceAware_AllSubjects`
- EmoWear arousal: `logs/emowear/compare_source_tent_oftta/260623_030009_EmoWearArousal_HighTrustTransitionConfidenceAware_AllSubjects`
- EmoWear valence: `logs/emowear/compare_source_tent_oftta/260623_030101_EmoWearValence_HighTrustTransitionConfidenceAware_AllSubjects`
