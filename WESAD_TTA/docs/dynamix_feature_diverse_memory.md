# DynaMix Feature-Diverse Online Memory

## 目的

Source学習データへアクセスせず、現在batchと過去memoryだけから特徴空間を広く覆うreplay batchを作る。既存のDynaMix Memory Affineは残し、別adaptation `dynamix_feature_diverse_memory_affine`として実装する。

## Online処理

predict-then-adaptを使用する。batch `t`を更新前モデルで推論し、特徴量、raw window、pseudo-label、confidence、entropyをmemoryへ保存する。その後にreplayでgammaを更新し、結果はbatch `t+1`以降にだけ反映する。未来batch、target label、source学習データは使用しない。

## Feature Memory

到着時の特徴量をL2正規化し、cosine distanceを使用する。k-centerは最初に高品質sampleを選び、その後は選択済みsampleから最も遠いsampleを順番に追加する。

```text
novelty(i) = min_{j in selected} (1 - cosine(z_i, z_j))
quality(i) = confidence(i) * exp(-entropy(i) / temperature)
score(i)   = novelty(i) * quality(i)^quality_weight
```

`feature_memory_scope: global`はpseudo-labelに関係なく最大24件を選ぶ。`classwise`はpseudo-classごとに最大8件を選ぶ。memory容量超過時にも同じ基準で代表sampleを残す。

## Ablation

| Config | 選択方式 |
|---|---|
| `dynamix_memory_gamma_hightrust_default5` | 従来class-balanced low-entropy |
| `dynamix_feature_memory_global_kcenter` | global、純粋k-center |
| `dynamix_feature_memory_classwise_kcenter` | class-wise、純粋k-center |
| `dynamix_feature_memory_global_weighted` | global、confidence/entropy重み付き |
| `dynamix_feature_memory_classwise_weighted` | class-wise、confidence/entropy重み付き |

全条件でgamma-only、LR `0.001`、5 steps、entropy + diversity、memory最大192件を使用する。

## Diagnostics

`feature_memory_scope`、`feature_quality_weight`、候補数、replay特徴間の平均cosine distanceと最小distanceをbatchごとに保存する。

## 注意点

特徴空間で遠いsampleは、未知状態だけでなく外れ値や誤った高confidence pseudo-labelの場合もある。特徴多様性はクラス正解性を保証しないため、k-centerだけでpseudo-label biasが解決するとは限らない。
