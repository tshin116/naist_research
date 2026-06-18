# DynaMix EMA-OFTTA

## 概要

DynaMix EMA-OFTTAは、DynaMix EMA-TentのBatchNorm統計混合と、OFTTA/T3Aのclassifier-side support adjustmentを組み合わせた手法である。

目的は、WESADのような通常順序のblock streamに対して、BatchNorm統計をcurrent batchのみに依存させずに安定化しつつ、分類器側ではtarget streamから得られる低entropy sampleをsupportとして利用することである。

## 構成要素

### 1. DynaMix EMA BatchNorm

各BatchNorm1d層で、以下の3種類の統計を混合する。

```text
source BN statistics
target EMA BN statistics
current batch BN statistics
```

混合重みはbatchごとに動的に決める。

```text
w_batch = w_batch_max * g
w_ema = (1 - w_batch) * rho
w_source = (1 - w_batch) * (1 - rho)
```

ここで、`g` は現在batchの予測分布の多様性から得られるgate、`rho` は信頼できるtarget batchをどれだけ見てきたかを表すtarget EMA信頼度である。

これにより、初期はsource統計を強めに使い、target streamを観測するにつれてtarget EMA統計を強める。current batch統計は、batchが多様で信頼できる場合にのみ強く使う。

### 2. OFTTA/T3A classifier adjustment

モデルの最終特徴量に対して、元classifierでpseudo labelを付ける。

```text
pseudo label = argmax(classifier(feature))
entropy = prediction entropy
```

各batchの特徴量、pseudo label、entropyをsupport memoryに追加する。
その後、クラスごとにentropyが低いsampleを最大`filter_K`個だけ残す。

残したsupport featureから、一時的な分類器重みを作る。

```text
supports = normalize(supports)
weights = supports.T @ pseudo_labels
logits = feature @ normalize(weights)
```

つまり、元classifierを勾配で更新するのではなく、target streamで得られた低entropy supportから分類器を再構成する。

## DynaMix EMA-Tentとの違い

DynaMix EMA-Tentは、BN統計を動的混合し、必要に応じてentropy minimizationでBN affineパラメータを更新する。

DynaMix EMA-OFTTAは、それに加えてclassifier側をOFTTA/T3A型に置き換える。

| 観点 | DynaMix EMA-Tent | DynaMix EMA-OFTTA |
|---|---|---|
| BN統計 | source / target EMA / current batch の動的混合 | 同じ |
| classifier | 元classifier | support featureから再構成 |
| pseudo label | 主にgate診断・entropy update用 | support memory更新に使用 |
| 低entropy sample選別 | なし | あり |
| BN affine更新 | entropy minimization | 設定で有効、初期設定では有効 |

## OFTTAとの違い

OFTTAは、source BN統計とcurrent batch統計を固定比率で混合する。
target EMA統計は持たない。

DynaMix EMA-OFTTAは、OFTTAのclassifier adjustmentを残しつつ、BN側をDynaMix EMA型に変更する。

| 観点 | OFTTA | DynaMix EMA-OFTTA |
|---|---|---|
| BN統計 | source + current batch | source + target EMA + current batch |
| BN混合重み | 層ごとの固定prior | batchごとの動的重み |
| target履歴 | classifier supportのみ | BN EMA統計 + classifier support |
| block stream対策 | current batch偏りの影響を受けやすい | source/EMAを残して統計崩壊を抑える |

## 実装

追加ファイル:

```text
TTA/adapt_algorithm/dynamix_ema_oftta.py
cfg/algorithm/dynamix_ema_oftta.yaml
```

既存の比較スクリプトでは、以下のように指定する。

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source oftta dynamix_ema_tent dynamix_ema_oftta
```

## 注意

DynaMix EMA-OFTTAは、test-time adaptation中にラベルを使わない。
ラベルは評価後の診断ログにのみ使う。

classifier側ではpseudo labelを使うため、source modelの予測が極端に誤っている被験者では、誤ったsupportが蓄積する可能性がある。
そのため、DynaMix EMA-Tentより常に良いとは限らない。
