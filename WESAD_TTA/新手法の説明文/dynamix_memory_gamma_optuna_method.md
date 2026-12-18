# OptunaによるBN Gamma Replay更新の最適化

## 目的

従来設定はreplay batchに対してforward/backwardを5回行い、BN gammaを更新していた。
この5 steps、学習率、replay件数、diversity重み、confidence thresholdを手動固定せず、
Optunaでdevelopment被験者上の性能と安定性を最適化する。

BN統計混合は前段でOptuna最適化したHigh-Trust BNに固定する。更新順序は
`predict_then_adapt`、更新対象はgamma-only、memoryはhard class-wise queue、samplingは
low-entropy balanced replayとする。未来batchとtarget labelは適応に使わない。

## 固定したBN統計混合

```text
g_t = H(mean_i p_i^t) / log(C)

w_batch^t = 0.6536459375 * g_t^6.9700790835

rho_t = 1 - exp(-N_eff^t / 47.3178527855)

w_ema^t = (1 - w_batch^t) * rho_t
w_source^t = (1 - w_batch^t) * (1 - rho_t)
```

EMA momentumは`0.7258364499`である。

## Optuna探索parameter

```text
theta = (K, eta, S, lambda_div, tau)
```

- `K`: 各pseudo classからreplayへ選ぶwindow数
- `eta`: gamma更新のAdam learning rate
- `S`: replay forward/backward回数
- `lambda_div`: memory diversity loss重み
- `tau`: memory保存confidence threshold

探索範囲:

```text
K ~ Categorical(4, 8, 12, 16, 21)
eta ~ LogUniform(1e-4, 5e-3)
S ~ Integer(1, 10)
lambda_div ~ Uniform(0.0, 0.3)
tau ~ Uniform(0.0, 0.8)
```

3-classの最大replay batch sizeは`3K`であり、`K=21`なら入力batch 64に近い最大63
windowsとなる。

## Lossと更新

Replay step `s`では次を計算する。

```text
L_ent = (1 / B_r) * sum_i H(p_i)

p_bar = (1 / B_r) * sum_i p_i
L_div = -H(p_bar)

L = L_ent + lambda_div * L_div
```

Gammaを`gamma^(s)`とすると、Adamにより次の形で更新する。

```text
gamma^(s+1) = AdamUpdate(gamma^s, grad_gamma L, eta)
```

これを`s=1,...,S`まで繰り返す。Beta、Conv、Linearは固定し、replay中にEMA統計は
更新しない。`predict_then_adapt`なので更新結果は次batchから反映する。

## Optuna目的関数

Development集合を`V={S2,S3,S4,S5,S6}`、被験者ごとのMacro-F1を`F_v(theta)`とする。

```text
mean(theta) = (1 / |V|) * sum_{v in V} F_v(theta)

std(theta) = sqrt((1 / |V|) * sum_{v in V}
                  (F_v(theta) - mean(theta))^2)

J(theta) = mean(theta) - 0.1 * std(theta)

theta_best = argmax_theta J(theta)
```

標準偏差penaltyを加えることで、一部被験者だけの改善によるparameter選択を抑える。
Samplerはseed 42のTPE、prunerはMedianPruner、trial数は25である。Development labelは
目的関数計算だけに使い、online適応には渡さない。Holdout 10人はparameter選択に使わない。

## Optuna最良設定

```yaml
memory_samples_per_class: 8
memory_batch_size: 24
memory_tent_lr: 0.00018408992080552527
memory_adapt_steps: 1
diversity_weight: 0.2598528437324805
confidence_threshold: 0.48089200939456705
```

従来の5 stepsではなく1 stepが選択された。Development 5人では、

```text
平均Macro-F1 = 0.647165
被験者間標準偏差 = 0.138990
目的関数 = 0.647165 - 0.1 * 0.138990
         = 0.633266
```

だった。ただし平均Macro-F1は更新なしのOptuna-BNと同じであり、development上でも
gamma更新による明確な追加改善はなかった。

## 未使用10人でのHoldout結果

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 | Final gamma L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Optuna-BN、gamma更新なし | 0.7065 | 0.6619 | 0.7966 | 0.6934 | 0.4956 | 0.0000 |
| 従来5-step gamma | **0.7084** | 0.6598 | **0.8052** | 0.6895 | 0.4846 | 0.3682 |
| Optuna 1-step gamma | 0.7069 | **0.6622** | 0.7971 | **0.6940** | 0.4956 | 0.0127 |

Optuna gammaは更新なしよりMacro-F1`+0.0004`で、10人中2人改善、8人同一、悪化0人
だった。従来5-stepは`-0.0021`で、4人改善、3人同一、3人悪化した。

## 結論

High-Trust BN統計を先に最適化すると、強いgamma adaptationの必要性は小さくなった。
Optunaは5 stepsではなく、低LRの1 stepを選択し、gamma L2変化を`0.3682`から
`0.0127`へ抑えた。Holdout平均では僅かに改善したが差は実質的に小さい。

したがって現時点では、計算量と単純性を考えるとOptuna-BNのみが主要候補であり、
gamma replayは「安全な微調整」としても追加価値が限定的である。Memoryを提案手法へ
残すには、別datasetでの再現または統計的有意差を確認する必要がある。

## 過去の5-step改善結果との関係

過去の5-step改善は再確認できる。評価被験者を今回と同じholdout 10人へ揃えると、
旧DynaMixBN上では次だった。

| 旧DynaMixBN条件 | Macro-F1 | No-affine差 |
| --- | ---: | ---: |
| Gamma更新なし | 0.6158 | 0.0000 |
| 5-step、LR 0.001、predict-then-adapt | 0.6196 | +0.0038 |
| 5-step、LR 0.001、adapt-then-predict | 0.6232 | +0.0074 |
| 5-step、LR 0.002、adapt-then-predict | 0.6287 | +0.0128 |

一方、新しいOptuna-BN上では次である。

| Optuna-BN条件 | Macro-F1 | BN-only差 |
| --- | ---: | ---: |
| Gamma更新なし | 0.6619 | 0.0000 |
| 従来5-step、LR 0.001、predict-then-adapt | 0.6598 | -0.0021 |
| Optuna 1-step、LR 1.84e-4、predict-then-adapt | 0.6622 | +0.0004 |

矛盾ではなく、BN統計混合の基盤が変わったためである。Optuna-BN単体が旧BN単体より
`+0.0460`高く、gamma更新が補正すべき残差が小さい。またBN出力が変わればpseudo label、
memory queue、replay sample、gamma勾配の方向も変わる。旧predict 5-stepと新5-stepの
final gamma L2は約`0.386/0.368`で近いため、更新量より更新方向・replay内容の違いが重要で
ある。

さらに過去最高の`0.6287`は`adapt_then_predict`であり、更新後gammaを現在batchの評価へ
即時反映している。今回の`predict_then_adapt`は更新効果を次batchから反映するため、同じ
5 stepsでも評価タイミングが異なる。

現在の探索は「BNを先に最適化し、そのBNを固定してgamma更新を最適化する」二段階方式で
あり、BNとgammaを同時に最適化したglobal optimumではない。5-stepを含む強い更新の可能性を
再検証するなら、BNの`ceiling/power/rho_k/momentum`とgammaの`LR/steps`をjoint Optunaで
探索する必要がある。

## Configと実装

```text
最適化スクリプト:
tools/optimize_dynamix_memory_gamma.py

Optuna最良config:
cfg/algorithm/dynamix_memory_gamma_optuna_dev5.yaml

5-step比較config:
cfg/algorithm/dynamix_memory_gamma_hightrust_default5.yaml
```

実行例:

```bash
PYTHONPATH=. ../.venv/bin/python tools/optimize_dynamix_memory_gamma.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --validation_subjects S2 S3 S4 S5 S6 \
  --n_trials 25 \
  --std_penalty 0.1 \
  --study_name WESAD3class_MemoryGamma_Dev5
```

## 結果パス

```text
Optuna探索:
logs/wesad/optuna_memory_gamma/260620_172925_WESAD3class_MemoryGamma_Dev5

Holdout評価:
logs/wesad/compare_source_tent_oftta/260620_173334_WESAD3class_MemoryGamma_OptunaHoldout10
```
