# Online Percentile DynaMixBN Smoothed Cross-Dataset Results

## 目的

`online_percentile_dynamix_bn_smoothed` は、Optuna由来パラメータや他被験者ラベルを使わない strict online label-free 条件を保ったまま、経験percentileが少数batchで `0` / `1` に張り付きやすい問題を緩和する派生手法である。

変更点はpercentile rankのみで、通常版の

```text
q_t = count(past_gate <= g_t) / n
```

を、parameter-freeな平滑化つき

```text
q_t = 0.5                         if n = 0
q_t = (count_le + 1.0) / (n + 2.0) otherwise
```

へ置き換える。BN統計混合は

```text
w_raw = g_t * q_t
risk = (1 - temporal_stability) * (1 - confidence_stability)
w_batch = (1 - risk) * w_raw
```

で、`rho_k=128`, `ema_momentum=0.8` を使う。memory、entropy update、BN affine updateは使わない。

## 実行ログ

| Dataset | Result directory |
|---|---|
| WESAD 3class | `logs/wesad/compare_source_tent_oftta/260623_165706_WESAD3class_OnlinePercentileSmoothedDynaMixBN_AllSubjects` |
| CASE arousal | `logs/case/compare_source_tent_oftta/260623_165821_CASEArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects` |
| CASE valence | `logs/case/compare_source_tent_oftta/260623_165844_CASEValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects` |
| EmoWear arousal | `logs/emowear/compare_source_tent_oftta/260623_165903_EmoWearArousal_OnlinePercentileSmoothedDynaMixBN_AllSubjects` |
| EmoWear valence | `logs/emowear/compare_source_tent_oftta/260623_165940_EmoWearValence_OnlinePercentileSmoothedDynaMixBN_AllSubjects` |

## 平均性能

| Dataset | Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
|---|---|---:|---:|---:|---:|---:|
| WESAD 3class | Source | 0.6575 | 0.5056 | 0.8348 | 0.4663 | 0.2349 |
| WESAD 3class | DynaMixEMATent | 0.6854 | 0.5899 | 0.8171 | 0.6102 | 0.3554 |
| WESAD 3class | SelfCalibratingHighTrustBN | 0.6897 | 0.6340 | 0.7753 | 0.6538 | 0.4822 |
| WESAD 3class | OnlinePercentileDynaMixBN | 0.6964 | 0.5957 | 0.8278 | 0.6279 | 0.3403 |
| WESAD 3class | OnlinePercentileDynaMixBNSmoothed | 0.6924 | 0.5910 | 0.8250 | 0.6212 | 0.3364 |
| CASE arousal | Norm | 0.5528 | 0.5480 | 0.5426 | 0.5541 | - |
| CASE arousal | DynaMixEMATent | 0.5118 | 0.4627 | 0.4996 | 0.4314 | - |
| CASE arousal | OnlinePercentileDynaMixBN | 0.5281 | 0.4800 | 0.5278 | 0.4374 | - |
| CASE arousal | OnlinePercentileDynaMixBNSmoothed | 0.5274 | 0.4745 | 0.5186 | 0.4360 | - |
| CASE valence | Norm | 0.5718 | 0.5574 | 0.6181 | 0.4974 | - |
| CASE valence | DynaMixEMATent | 0.5506 | 0.5053 | 0.5523 | 0.4631 | - |
| CASE valence | OnlinePercentileDynaMixBN | 0.5422 | 0.4980 | 0.5456 | 0.4553 | - |
| CASE valence | OnlinePercentileDynaMixBNSmoothed | 0.5558 | 0.5097 | 0.5622 | 0.4619 | - |
| EmoWear arousal | Norm | 0.4863 | 0.4686 | 0.4629 | 0.4765 | - |
| EmoWear arousal | DynaMixEMATent | 0.4839 | 0.4629 | 0.4503 | 0.4780 | - |
| EmoWear arousal | OnlinePercentileDynaMixBN | 0.4763 | 0.4571 | 0.4529 | 0.4635 | - |
| EmoWear arousal | OnlinePercentileDynaMixBNSmoothed | 0.4794 | 0.4585 | 0.4493 | 0.4700 | - |
| EmoWear valence | Norm | 0.4896 | 0.4778 | 0.4604 | 0.4969 | - |
| EmoWear valence | DynaMixEMATent | 0.4944 | 0.4829 | 0.4796 | 0.4880 | - |
| EmoWear valence | OnlinePercentileDynaMixBN | 0.5016 | 0.4889 | 0.4772 | 0.5022 | - |
| EmoWear valence | OnlinePercentileDynaMixBNSmoothed | 0.4962 | 0.4834 | 0.4732 | 0.4954 | - |

## Smoothed vs Unsmoothed

| Dataset | ΔMacro-F1 | Median Δ | Win/Tie/Loss | Wilcoxon p |
|---|---:|---:|---:|---:|
| WESAD 3class | -0.0047 | 0.0000 | 8 / 2 / 7 | 0.3343 |
| CASE arousal | -0.0055 | -0.0029 | 11 / 5 / 16 | 0.2796 |
| CASE valence | +0.0117 | +0.0117 | 20 / 3 / 9 | 0.1329 |
| EmoWear arousal | +0.0013 | +0.0009 | 26 / 0 / 24 | 0.8408 |
| EmoWear valence | -0.0055 | -0.0067 | 20 / 0 / 30 | 0.1053 |

平滑化はCASE valenceでは平均改善したが、WESAD 3classとEmoWear valenceでは平均低下した。p値はいずれも有意水準0.05を下回らず、平均性能の優位性は強くない。

## Diagnostics

| Dataset | Method | q extreme 0/1 | Mean w_raw | Mean w_batch | w_batch > 0.5 |
|---|---|---:|---:|---:|---:|
| WESAD 3class | Smoothed | 0.000 | 0.2587 | 0.1324 | 0.065 |
| CASE arousal | Smoothed | 0.000 | 0.2953 | 0.2656 | 0.168 |
| CASE valence | Smoothed | 0.000 | 0.3323 | 0.3215 | 0.204 |
| EmoWear arousal | Smoothed | 0.000 | 0.4790 | 0.4614 | 0.384 |
| EmoWear valence | Smoothed | 0.000 | 0.4756 | 0.4609 | 0.402 |

smoothed版では `gate_percentile_smoothed` の0/1張り付きは全データセットで0になった。目的だったpercentileの安定化は達成している。一方で、unsmoothedと比べると `w_raw` と `w_batch` は全体に弱くなり、WESADでは `w_batch > 0.5` が少なくなったため、HighTrust的にcurrent統計を強く使う効果も弱まった。

## 被験者別の主な変化

WESAD 3classでは、S15、S6、S7でわずかに改善した一方、S11とS10でMacro-F1が約0.034低下した。平均では `0.5957 -> 0.5910` で、unsmoothedの方がやや良い。

CASE arousalでは、S16 `+0.2350`、S6 `+0.1062`、S20 `+0.0832` の大きな改善があったが、S21 `-0.1295`、S19 `-0.1062`、S18 `-0.0978` の悪化もあり、平均は `0.4800 -> 0.4745` と低下した。

CASE valenceでは、S4 `+0.1280`、S25 `+0.1017`、S2 `+0.0750` などで改善し、平均も `0.4980 -> 0.5097` に上がった。ただしNorm/Tentの `0.5574` には届かない。

EmoWear arousalでは、平均差は `+0.0013` とほぼ同等。25-9VNK、09-9UDP、47-9WCUなどで改善し、49-9WEW、33-9VZRなどで悪化した。

EmoWear valenceでは、40-9W74、38-9W6A、29-9VXRで改善したが、34-9W1R、49-9WEW、12-9UN3で低下し、平均は `0.4889 -> 0.4834` に下がった。

## 結論

`online_percentile_dynamix_bn_smoothed` は、strict online label-free条件を守りながら、経験percentileの0/1張り付きを確実に解消した。したがって、制御信号としての安定性改善は確認できた。

ただし、性能面では一貫した改善ではない。平滑化によってcurrent batch BN統計の重みが弱まり、CASE valenceのように過剰なcurrent統計利用が悪さをしていた設定では改善するが、WESADやEmoWear valenceでは必要なcurrent適応まで抑えてしまうケースがある。

現時点の研究上の整理は以下が妥当である。

- strict online label-freeで最も単純な候補: `online_percentile_dynamix_bn`
- percentile制御の安定性を優先する候補: `online_percentile_dynamix_bn_smoothed`
- WESAD 3classの性能最良候補: `self_calibrating_high_trust_bn`
- ただし `self_calibrating_high_trust_bn` はOptuna由来HighTrustパラメータを使うため、完全なstrict online label-free主張には向かない

論文上は、smoothed版は「平均性能を上げる主手法」ではなく、「少数batchでpercentile推定が不安定になる問題に対するparameter-free安定化アブレーション」として位置付けるのが安全である。
