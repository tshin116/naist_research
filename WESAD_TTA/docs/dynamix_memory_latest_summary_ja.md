# DynaMix Memory Affine 手法・最新実験結果まとめ

## 最新結果の所在

`docs/`内で最新かつ最も包括的な結果は
`dynamix_memory_gamma_next_experiment_summary.md`（2026-06-19更新）である。
WESAD 3-classのハイパーパラメータ探索に加え、WESAD 2-class、CASE、
EmoWearまで評価している。本書は関連文書の内容を日本語で統合したものである。

## 手法の目的

WESADの通常順序では、1被験者のtest batch数が少なく、単一クラス寄りの
batchも多い。現在batchだけでentropy minimizationを行うTentでは、BN affine
parameterのgamma/betaがほとんど変化しない。この問題に対し、以下を組み合わせる。

1. DynaMixBNでBN統計を安定化する。
2. 到着済みsampleをclass-wise online memoryへ保存する。
3. memory replayによりBN affineだけを複数step更新する。

Conv/Linearは固定し、最新の主設定ではbetaも固定してgammaだけを更新する。

## DynaMixBNとMemory Replay

各BN層ではsource統計、target EMA統計、current batch統計を動的に混合する。

```text
w_batch  = w_batch_max * gate
w_ema    = (1 - w_batch) * rho
w_source = (1 - w_batch) * (1 - rho)
```

EMA統計は実際に到着したbatchに対して1回だけ更新し、memory replayでは更新しない。
memoryにはraw input、queue classとしてのpseudo label、argmax label、queue class
probability、confidence、entropy、到着順を保存する。全クラスの予測確率ベクトルは
保存していない。主設定はhard pseudo classごとのqueue、低entropy優先、各class最大64
sample、各class queueから最大8 entryのbalanced replayである。

## Online更新順序

どちらも未来batchとtarget labelを使用しない。

- `predict_then_adapt`: batch `t`を予測後にmemoryへ追加し、そのmemoryからreplay更新する。
  replayにはbatch `t`の保存済みsampleも入り得るが、batch `t`の返却logitsには反映せず、
  効果はbatch `t+1`から反映する。
- `adapt_then_predict`: batch `t`の暫定予測からtemporary replayを作り、現在までの
  ラベルなしデータで更新後にbatch `t`を最終予測する。その後、最終予測に基づいて
  正式memoryへ保存する。

WESAD 3-classでは`adapt_then_predict`が有効だった。

## 最適化Loss

```text
L = entropy_weight * L_ent
  + diversity_weight * L_div
  + topology_weight * L_topo
  + affine_reg_weight * L_aff
```

- `L_ent`: sample entropyを下げる。
- `L_div = -H(mean(p))`: replay全体が1クラスへ潰れることを抑える。
- `L_topo`: pseudo class centroid間の過度な近接を罰する。
- `L_aff`: gamma/betaがsource初期値から離れすぎることを抑える。

最新の最良設定はentropyとdiversityのみを使用し、topologyとaffine regularizationは
使用しない。

## 実験の進展

初期実験では、current-batch Tentのgamma/beta L2変化は約`0.0042/0.0037`で、
no-affine比のMacro-F1改善は`+0.0003`に留まった。memory replayはparameterを
十分動かせたが、gamma+betaや`lr=0.01, 10 steps`ではpseudo-label biasが増幅した。
高LR設定はMacro-F1 `0.4624`、F1-2 `0.0764`まで崩れた。

次の実験ではgamma-onlyがMacro-F1 `0.6148`を記録した。soft queueはclass-2 replay
coverageを`58.9%`から`68.2%`へ増やしたが、Macro-F1は`0.6115`へ低下した。
coverage-aware更新も更新を弱めすぎ、`0.6086`に留まった。

## WESAD 3-Class 最新結果

15被験者LOSOの最良設定は次の通りである。

```yaml
online_update_mode: adapt_then_predict
affine_update_mode: gamma_only
memory_tent_lr: 0.002
memory_adapt_steps: 5
use_entropy_loss: true
use_memory_diversity_loss: true
diversity_weight: 0.1
confidence_threshold: 0.45
memory_queue_mode: hard
coverage_aware_update: false
disable_dropout: true
```

対応configは
`cfg/algorithm/dynamix_memory_gamma_adapt_lr2e3_s5_div01_conf045.yaml`である。

| 手法 | Macro-F1 | F1-2 | no-affineとの差 | 改善/悪化被験者数 |
| --- | ---: | ---: | ---: | ---: |
| DynaMixBN no affine | 0.6068 | 0.3231 | 0.0000 | - |
| DynaMix EMA-Tent（dropout統一） | 0.6071 | 0.3237 | +0.0003 | 2/1 |
| Gamma, predict-then-adapt | 0.6148 | 0.3366 | +0.0080 | 11/2 |
| Gamma, adapt-then-predict baseline | 0.6179 | 0.3473 | +0.0111 | 9/4 |
| Gamma, lr=0.002, 5 steps | **0.6268** | **0.3673** | **+0.0200** | **12/2** |
| Gamma, lr=0.001, 8 steps | 0.6238 | 0.3613 | +0.0170 | 10/4 |

最良設定の最終gamma L2変化は`0.7777`で、beta変化は`0`だった。S2では
no-affine比でMacro-F1 `+0.0817`、F1-2 `+0.2133`を得た。

## Ablation結果

- **更新順序:** adapt-then-predictはpredict-then-adaptよりMacro-F1 `+0.0032`、
  F1-2 `+0.0107`。
- **Diversity:** weight 0/0.05/0.1/0.2のMacro-F1は
  `0.6168/0.6172/0.6179/0.6184`。効果は小さいが正方向。
- **Confidence threshold:** 0、0.35、0.45の差は小さく、主要因ではない。
- **LR/steps:** `lr=0.002, 5 steps`が最良。単純にstep数を増やすだけでは同等にならない。
- **Soft queue:** class coverageは改善したが性能改善には結び付かなかった。
- **Coverage-aware:** LRとstepsを同時に縮小し、有効な適応まで弱めた。
- **Beta更新・過大LR:** pseudo-label biasとclass collapseを増幅した。

### Current batchとReplayの更新量一致比較

追加実験ではgamma-only、adapt-then-predict、entropy+diversity、5 stepsを統一した。
LR 0.001ではcurrent/replayのMacro-F1が`0.6062/0.6179`、LR 0.002では
`0.6093/0.6268`だった。LRを上げたcurrent-onlyではF1-2が`0.3199`に留まった一方、
replayでは`0.3673`へ改善した。したがって、replayの効果は単なる更新量増加だけでは
説明できず、過去データ再利用とclass-balanced samplingが寄与している。

詳細は`docs/dynamix_memory_current_vs_replay_ablation_ja.md`を参照する。

## 外部データセット

値は平均Macro-F1である。

| Dataset | No affine | Baseline adapt | lr=0.002, s=5 | lr=0.001, s=8 | 最良比較手法 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WESAD 2-class | 0.7452 | 0.7502 | 0.7511 | **0.7541** | 0.7541 |
| CASE arousal | 0.4638 | 0.4676 | 0.4668 | **0.4683** | Norm 0.5625 |
| CASE valence | **0.5177** | 0.5135 | 0.5108 | 0.5128 | Tent 0.5719 |
| EmoWear arousal | **0.4716** | 0.4708 | 0.4703 | 0.4697 | Tent 0.4770 |
| EmoWear valence | 0.4877 | 0.4879 | **0.4884** | 0.4875 | 0.4884 |

WESAD 2-classでは小幅な再現性がある。CASEではDynaMixBN内の改善が一部見られるが、
Norm/Tentに明確に及ばない。EmoWearでは差がほぼなく、汎用的な改善とは言えない。

## 結論

DynaMixBNで統計を安定化し、online memory replayでgammaだけを更新する方法は、
少数batchかつクラス偏りの強いWESAD 3-classで有効である。特に
adapt-then-predictと適度に強い`lr=0.002, 5 steps`がclass-2 F1を改善した。

一方、結果はデータセット依存である。論文では「一般的なTTA改善」ではなく、
「WESAD型の短く偏ったonline streamに対する追加personalization」と位置付けるのが
妥当である。また、beta更新や過度な高LRはpseudo-label biasを増幅するため、
gamma-onlyを主設定とすべきである。

## 結果ディレクトリ

- WESAD 3-class: `logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep`
- WESAD 2-class: `logs/wesad/compare_source_tent_oftta/260619_030257_WESAD2class_DynaMixMemoryGamma_BestTransfer`
- CASE arousal: `logs/case/compare_source_tent_oftta/260619_030614_CASEArousal_DynaMixMemoryGamma_BestTransfer`
- CASE valence: `logs/case/compare_source_tent_oftta/260619_102322_CASEValence_DynaMixMemoryGamma_BestTransfer_Rerun`
- EmoWear arousal: `logs/emowear/compare_source_tent_oftta/260619_102405_EmoWearArousal_DynaMixMemoryGamma_BestTransfer`
- EmoWear valence: `logs/emowear/compare_source_tent_oftta/260619_102543_EmoWearValence_DynaMixMemoryGamma_BestTransfer`
