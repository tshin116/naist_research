# DynaMix / OFTTA Ablation Guide

## 目的

本アブレーションは、性能変化が次のどの要素によるものかを分離する。

1. target streamに応じたBatchNorm統計
2. BN affine parameterのentropy minimization
3. T3Aによるclassifier再構成
4. OFTTA/EDTNの層別source prior

## 表示名と実装

| 結果上の表示名 | 実験内容 | 主な実装・設定 |
|---|---|---|
| `Source` | source modelをそのまま評価 | `source.yaml` |
| `Norm` | current batch統計だけで正規化 | `norm.yaml` |
| `Tent` | current batch統計 + BN affine entropy更新 | `tent.yaml` |
| `T3A` | source BNのまま、低entropy supportからclassifierを再構成 | `t3a.py` |
| `OFTTA` | EDTN weighted BN + T3A | `oftta.py` |
| `EMATent` | source / target EMA / current batch統計を固定比率で混合 + entropy更新 | `ema_tent.py` |
| `DynaMixNoEntropy` | DynaMixBNのみ。entropy更新なし | `dynamix_ema_tent_no_entropy.yaml` |
| `DynaMixEMATent` | DynaMixBN + BN affine entropy更新 | `mi_dynamic_ema_tent.py` |
| `DynaMixEMAOFTTAShared` | 全BN層で共通のDynaMix重み + T3A + entropy更新 | `dynamix_ema_oftta.py` |
| `DynaMixEMAOFTTA` | EDTN層別prior付きDynaMixBN + T3A + entropy更新 | `dynamix_ema_oftta_layerwise.py` |

## 構成要素の比較

| Method | Current batch BN | Target EMA | Dynamic mixture | Entropy update | T3A | EDTN layer prior |
|---|---:|---:|---:|---:|---:|---:|
| Source | - | - | - | - | - | - |
| Norm | Yes | No | No | No | No | No |
| Tent | Yes | No | No | Yes | No | No |
| T3A | No | No | No | No | Yes | No |
| OFTTA | Yes | No | No | No | Yes | Yes |
| EMA-Tent | Yes | Yes | No | Yes | No | No |
| DynaMixNoEntropy | Yes | Yes | Yes | No | No | No |
| DynaMixEMATent | Yes | Yes | Yes | Yes | No | No |
| DynaMixEMAOFTTAShared | Yes | Yes | Yes | Yes | Yes | No |
| DynaMixEMAOFTTA | Yes | Yes | Yes | Yes | Yes | Yes |

## 各アブレーションの意味

### DynaMixNoEntropy vs DynaMixEMATent

両者のBN統計混合は同じである。差はBNのscale/biasをentropy minimizationで更新するかだけである。

- 改善した場合: entropy更新が有効
- 同等の場合: 主な効果はDynaMixBN統計混合
- 悪化した場合: entropy更新が誤予測を強化している可能性

### T3A vs OFTTA

classifier-side adaptationは共通で、OFTTAだけがEDTN weighted BNを追加する。

- OFTTAが改善: 層別source/current-batch統計混合が有効
- T3Aが改善: target batch統計が不安定で、source BN維持が有効

### DynaMixEMATent vs DynaMixEMAOFTTAShared

DynaMixBNとentropy更新は共通で、Shared版だけがT3A classifier adjustmentを追加する。

- Shared版が改善: target supportによるclassifier再構成が有効
- Shared版が悪化: pseudo label誤りがsupport memoryに蓄積している可能性

### DynaMixEMAOFTTAShared vs DynaMixEMAOFTTA

両者ともDynaMixBN、entropy更新、T3Aを使う。違いはBN層ごとのsource anchorである。

- `Shared`: 全BN層で同じsource / EMA / batch重み
- `Layer-wise`: 浅層はtarget統計を多く使い、深層はsource統計を強く保持

Layer-wise版のpriorは3層CNNでは概ね`[0.1, 0.315, 0.99]`となる。

## DynaMixBNの重み

Shared版ではbatch diversity gate `g` とtarget観測量`rho`から次を計算する。

```text
w_batch  = w_batch_max * g
w_ema    = (1 - w_batch) * rho
w_source = (1 - w_batch) * (1 - rho)
```

Layer-wise版では、EDTN source priorを`p_l`、target allowanceを`a_l = 1 - p_l`として次を使う。

```text
w_batch_l  = a_l * w_batch_max * g
w_ema_l    = a_l * (1 - w_batch_max * g) * rho
w_source_l = 1 - w_batch_l - w_ema_l
```

`rho`が十分大きくなると、各層のsource重みはEDTN prior `p_l`に近づく。

## OFTTAとの実装上の違い

OFTTA原実装はsourceとcurrent batchの標準偏差を混合する。本DynaMix系はsource、target EMA、current batchの分散を混合してから平方根を取る。そのためLayer-wise版はEDTNそのものではなく、EDTNの層別priorをDynaMixBNへ導入した一般化方式である。

## 結果を読む順序

1. `Source`, `Norm`, `Tent`で通常のBN適応効果を確認する。
2. `DynaMixNoEntropy`と`DynaMixEMATent`でentropy更新の寄与を確認する。
3. `T3A`と`OFTTA`でEDTN weighted BNの寄与を確認する。
4. `DynaMixEMATent`と`DynaMixEMAOFTTAShared`でT3Aの寄与を確認する。
5. Shared版とLayer-wise版で層別EDTN priorの寄与を確認する。

最終評価ではAccuracyだけでなくMacro-F1と各クラスF1を優先する。特にWESAD 3-classでは、少数クラスのF1が0になる被験者があるため、Accuracyだけでは適応効果を判断できない。
