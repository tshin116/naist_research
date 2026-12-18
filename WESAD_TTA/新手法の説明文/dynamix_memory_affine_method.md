# DynaMixBN + Online Memory-based Gamma Adaptation

## 1. 手法名と概要

本手法の実装名は`DynaMix Memory Affine`である。DynaMixBNによる
BatchNorm統計の動的混合と、online class-wise memory replayによるBN affine
parameter更新を組み合わせる。

最新の推奨構成は次の通りである。

```text
DynaMixBN
+ online class-wise raw-input memory
+ class-balanced replay
+ adapt-then-predict
+ gamma-only adaptation
+ entropy minimization
+ prediction diversity regularization
```

実装:

```text
TTA/adapt_algorithm/dynamix_memory_affine.py
TTA/setup.py
```

最新の最良config:

```text
cfg/algorithm/dynamix_memory_gamma_adapt_lr2e3_s5_div01_conf045.yaml
```

## 2. 解決したい問題

WESADの通常時系列順序には次の特徴がある。

- 1 windowは5秒である。
- 1 batchは64 windows、すなわち5分20秒である。
- 64 windowsは推論時に64個の個別予測を返し、batch多数決は行わない。
- 実験プロトコルに由来する長い感情blockのため、単一クラス寄りbatchが多い。
- 1被験者当たりのtest batch数が少ない。

通常のcurrent-batch Tentを低LR・1 stepで適用すると、更新回数が少なく、BNの
gamma/betaがほとんど動かない。一方、偏ったcurrent batchに対してLRやstepだけを
過度に増やすと、そのbatchのpseudo-label biasを強く増幅する危険がある。

本手法は、過去に到着したraw inputをmemoryへ保存して再利用し、利用可能なpseudo
classからbalanced replay batchを作る。これにより、少数batchでも十分な更新回数を
確保しつつ、現在batchだけに支配されたentropy勾配を緩和する。

## 3. DynaMixBN

各BatchNorm1d層では、次の3種類の統計を混合する。

```text
source training時の平均・分散
target streamから蓄積したEMA平均・分散
現在batchの平均・分散
```

現在batchの予測分布からdiversity gate `g_t`を計算する。各sampleの予測確率を
`p_i`、batch平均を`p_bar`、クラス数を`C`とする。

```text
p_bar = (1 / B) sum_i p_i
g_t = H(p_bar) / log(C)
```

予測が複数クラスに分散していれば`g_t`は大きく、単一クラスに偏れば小さくなる。
混合重みは次式で決める。

```text
N_eff^t = N_eff^(t-1) + B * g_t
rho_t = 1 - exp(-N_eff^t / rho_k)

w_batch  = w_batch_max * g_t
w_ema    = (1 - w_batch) * rho_t
w_source = (1 - w_batch) * (1 - rho_t)
```

主設定は`w_batch_max=0.3`、`rho_k=128`、`ema_momentum=0.8`である。初期は
source統計を強く使い、信頼できるtarget batchの蓄積に伴ってEMA統計へ移行する。
単一クラス寄りbatchではcurrent batch統計の寄与を抑える。

Target EMA統計は、実際に到着したbatchに対して1回だけ更新する。Replay forwardを
繰り返してもEMA統計は重複更新しない。

## 4. Online Memory

Memoryはpseudo classごとのbounded queueであり、各entryに次を保存する。

```text
raw input x
pseudo label / argmax label
各classの予測確率
confidence
entropy
到着順sequence
```

BN affine更新にはモデルを再forwardする必要があるため、featureだけでなくraw inputを
保存する。主設定では各class最大64 sampleを保持する。confidenceが
`confidence_threshold=0.45`未満のsampleは保存しない。保存sampleが
`memory_min_samples=8`未満なら更新を行わない。

## 5. Replay Batch

主設定はhard queueとclass-balanced samplingを使用する。

```text
各sampleをargmax pseudo classのqueueへ1回保存
各class queueから低entropy順に最大8 sampleを選択
3-classでは最大24 sampleのreplay batchを構成
存在しないclassは無理に生成せず、利用可能なclassだけを使う
```

Sampling modeは次から選択できる。

- `recent`: 新しいsampleを優先する。
- `random`: ランダムに選ぶ。
- `low_entropy`: entropyが低くclass確率が高いsampleを優先する。

`memory_balanced: false`では全queueから`memory_batch_size`件を選択する。

## 6. Online更新順序

### Predict then adapt

```text
batch tを現在モデルで予測
-> 予測結果とraw inputを正式memoryへ保存
-> memory replayでgammaを更新
-> 更新効果はbatch t+1から反映
```

これは最も厳密なbatch-level causal順序である。

### Adapt then predict

```text
batch tを暫定予測
-> 過去memory + batch tのtemporary candidateでreplayを構成
-> gammaを更新
-> 更新後モデルでbatch tを最終予測
-> 最終予測を正式memoryへ保存
```

Temporary candidateは更新前に正式memoryへ保存しない。未来batchとtarget labelは
使用しない。WESAD 3-classではこちらが高性能だった。

ただし、64 windowsを1 batchとしてまとめて受け取るため、5秒window単位ではbatch内の
後続windowを利用する。したがって現在の`adapt_then_predict`は「5分20秒chunk単位の
online TTA」であり、5秒ごとの即時causal推論ではない。5秒単位の実運用では
`batch_size=1`または過去windowだけから作るcausal micro-batchが必要である。

## 7. 更新対象

更新modeは次から選べる。

- `none`: BN統計混合のみで、affineを更新しない。
- `gamma_only`: BN scale gammaのみ更新する。
- `beta_only`: BN shift betaのみ更新する。
- `gamma_beta`: gammaとbetaを更新する。

ConvとLinearは常に固定する。実験ではbeta更新がS2/S7などで大きな悪化を起こしたため、
最新の主設定は`gamma_only`である。

## 8. Loss

Replay batchのlogitsを用いて次を最小化する。

```text
L = entropy_weight * L_ent
  + diversity_weight * L_div
  + topology_weight * L_topo
  + affine_reg_weight * L_aff
```

### Sample entropy

```text
L_ent = mean_i H(p_i)
```

各sampleの予測を確信方向へ更新する。Pseudo labelによるcross entropyではない。

### Memory diversity

```text
p_bar = mean_i p_i
L_div = -H(p_bar) = sum_c p_bar_c log(p_bar_c)
```

Replay全体が1クラスへcollapseすることを抑える。最新設定は
`entropy_weight=1.0`、`diversity_weight=0.1`である。

### Topology

Pseudo classごとに正規化feature centroidを作り、centroid間cosine similarityが
marginを超えた場合に罰する。

```text
L_topo = mean_{i<j} relu(cos(c_i, c_j) - margin)^2
```

1クラスしかない場合は0である。実験では効果がほぼなかったため主設定ではOFFにする。

### Affine regularization

```text
L_aff = ||gamma - gamma_source||^2 + ||beta - beta_source||^2
```

Source初期値からの過度な移動を抑える。主設定ではOFFである。

## 9. Soft QueueとCoverage-aware更新

Soft queueでは、確率が`soft_queue_threshold`以上の上位`soft_queue_topk` classへ
同一sampleを複数登録できる。Class-2がargmaxにならない場合にも候補を増やす目的で
導入した。Lossはpseudo-label CEへ変更せず、queue構成だけに使う。

Coverage-aware更新では、replayに存在するclass数で更新強度を調整する。

```text
coverage_ratio = replay_num_classes / num_classes
effective_lr = base_lr * max(min_coverage_ratio,
                             coverage_ratio ^ coverage_lr_power)
effective_steps = max(1, round(base_steps
                               * max(min_coverage_ratio, coverage_ratio)))
```

低coverage時の暴走を抑える仕組みだが、今回の設定では有効な更新まで弱めた。

## 10. 最新の推奨設定

```yaml
adaption: dynamix_memory_affine
tent_steps: 1
episodic: false
disable_dropout: true

dynamic_mixture_weights: true
w_batch_max: 0.3
rho_k: 128
ema_momentum: 0.8
gate_threshold: 0.2

memory_enabled: true
memory_size_per_class: 64
memory_samples_per_class: 8
memory_batch_size: 24
memory_min_samples: 8
memory_balanced: true
memory_sample_mode: low_entropy
confidence_threshold: 0.45

memory_adapt_steps: 5
memory_tent_lr: 0.002
affine_update_mode: gamma_only
online_update_mode: adapt_then_predict
memory_queue_mode: hard
coverage_aware_update: false

use_entropy_loss: true
entropy_weight: 1.0
use_memory_diversity_loss: true
diversity_weight: 0.1
use_topology_loss: false
topology_weight: 0.0
use_affine_reg: false
affine_reg_weight: 0.0
```

## 11. WESAD 3-Class 初期アブレーション

全15被験者LOSO、通常時系列順序、batch size 64で評価した。

| Method | Accuracy | Macro-F1 | F1-2 |
| --- | ---: | ---: | ---: |
| Source | 0.6915 | 0.5285 | 0.2317 |
| Norm | 0.4554 | 0.3972 | 0.2110 |
| Tent | 0.4553 | 0.3970 | 0.2110 |
| DynaMixBN no affine | 0.7233 | 0.6068 | 0.3231 |
| DynaMixBN current Tent | 0.7236 | 0.6071 | 0.3237 |
| Memory entropy | 0.7325 | 0.6015 | 0.2896 |
| Memory entropy + diversity | 0.7336 | 0.6044 | 0.2965 |
| Memory entropy + topology | 0.7325 | 0.6018 | 0.2896 |
| Memory entropy + diversity + topology | 0.7339 | 0.6052 | 0.2985 |
| Memory gamma-only | 0.7306 | **0.6148** | **0.3366** |
| Memory gamma+beta | 0.7336 | 0.6044 | 0.2965 |
| Memory high LR | 0.6820 | 0.4624 | 0.0764 |

Current Tentの最終gamma/beta L2変化は約`0.0042/0.0037`であり、no-affine比の
Macro-F1改善は`+0.0003`だった。通常memoryでは約`0.38/0.29`まで動いたが、
gamma+betaはpseudo-label biasを増幅した。`lr=0.01, 10 steps`はgamma/betaを
`3.86/2.90`動かし、最大予測class比率`0.955`、Macro-F1`0.4624`までcollapseした。

## 12. Online順序・Queue・Coverageアブレーション

Dropout条件を統一した比較結果である。

| Method | Accuracy | Macro-F1 | F1-2 |
| --- | ---: | ---: | ---: |
| DynaMix EMA-Tent dropout off | 0.7236 | 0.6071 | 0.3237 |
| DynaMixBN no affine dropout off | 0.7233 | 0.6068 | 0.3231 |
| Gamma-only predict-then-adapt | 0.7306 | 0.6148 | 0.3366 |
| Gamma-only adapt-then-predict | **0.7309** | **0.6179** | **0.3473** |
| Soft queue | 0.7289 | 0.6115 | 0.3280 |
| Coverage-aware | 0.7248 | 0.6086 | 0.3257 |
| Soft queue + coverage | 0.7245 | 0.6077 | 0.3232 |
| Adapt-first + soft + coverage | 0.7253 | 0.6100 | 0.3296 |

Soft queueは3-class replay batchを55から63へ、class-2 replay coverageを
`58.9%`から`68.2%`へ増やしたが、Macro-F1は低下した。Coverage-awareは平均LRを
`0.0010`から`0.0007`、stepsを`5.0`から`3.71`へ下げ、更新を弱めすぎた。

## 13. Gamma-onlyハイパーパラメータ探索

最良は`adapt_then_predict`、hard queue、gamma-only、LR`0.002`、5 steps、
diversity weight`0.1`、confidence threshold`0.45`だった。

| Setting | Macro-F1 | F1-2 | No-affine差 | 改善/悪化被験者 |
| --- | ---: | ---: | ---: | ---: |
| No affine | 0.6068 | 0.3231 | 0.0000 | - |
| Predict-then-adapt, lr=0.001 | 0.6148 | 0.3366 | +0.0080 | 11/2 |
| Adapt-then-predict, lr=0.001 | 0.6179 | 0.3473 | +0.0111 | 9/4 |
| Adapt-then-predict, lr=0.002 | **0.6268** | **0.3673** | **+0.0200** | **12/2** |
| Adapt-then-predict, lr=0.001, 8 steps | 0.6238 | 0.3613 | +0.0170 | 10/4 |

LR`0.002`設定の最終gamma L2変化は`0.7777`、beta変化は`0`だった。S2では
no-affine比でMacro-F1`+0.0817`、F1-2`+0.2133`を得た。

Diversity weight 0/0.05/0.1/0.2のMacro-F1は
`0.6168/0.6172/0.6179/0.6184`であり、効果は小さいが正方向だった。
Confidence threshold 0/0.35/0.45の差は小さく、主要因ではなかった。

## 14. Current BatchとReplayの直接比較

Replayの改善が単なる更新量増加かを確認するため、gamma-only、
adapt-then-predict、entropy+diversity、5 steps、LRを一致させた。

| LR | 更新データ | Accuracy | Macro-F1 | F1-2 | Final gamma L2 |
| ---: | --- | ---: | ---: | ---: | ---: |
| - | No affine | 0.7233 | 0.6068 | 0.3231 | 0.0000 |
| 0.001 | Current 64 windows | 0.7257 | 0.6062 | 0.3152 | 0.2031 |
| 0.001 | Balanced replay | 0.7309 | **0.6179** | **0.3473** | 0.3958 |
| 0.002 | Current 64 windows | 0.7290 | 0.6093 | 0.3199 | 0.4053 |
| 0.002 | Balanced replay | 0.7375 | **0.6268** | **0.3673** | 0.7777 |

LR`0.001`ではreplayがMacro-F1`+0.0117`、F1-2`+0.0320`、LR`0.002`では
Macro-F1`+0.0175`、F1-2`+0.0474`だった。LR`0.002`のreplayはcurrent-onlyに
対して15人中10人で改善、1人同等、4人悪化した。最大改善はS2の`+0.2349`、
最大悪化はS14の`-0.0203`だった。

Current-onlyでLRを2倍にするとgamma更新量も約2倍になったが、F1-2はno-affineを
下回った。したがってreplayの効果は単なるparameter移動量では説明できず、過去データ
再利用とclass-balanced samplingによる更新分布の改善が寄与している。

## 15. 外部データセット結果

表は平均Macro-F1である。

| Dataset | No affine | Baseline adapt | lr=0.002, s=5 | lr=0.001, s=8 | 最良比較手法 |
| --- | ---: | ---: | ---: | ---: | ---: |
| WESAD 2-class | 0.7452 | 0.7502 | 0.7511 | **0.7541** | 0.7541 |
| CASE arousal | 0.4638 | 0.4676 | 0.4668 | **0.4683** | Norm 0.5625 |
| CASE valence | **0.5177** | 0.5135 | 0.5108 | 0.5128 | Tent 0.5719 |
| EmoWear arousal | **0.4716** | 0.4708 | 0.4703 | 0.4697 | Tent 0.4770 |
| EmoWear valence | 0.4877 | 0.4879 | **0.4884** | 0.4875 | 0.4884 |

WESAD 2-classでは小幅に改善した。CASEではDynaMixBN内の改善が一部あっても
Norm/Tentに明確に及ばない。EmoWearでは差がほぼなく、汎用的改善とは言えない。

## 16. Diagnostics

各batchについて次をCSVへ保存する。

```text
batch index / batch size
gate / w_source / w_ema / w_batch / rho / n_eff
memory総数とclass別size
replay batch size / class数 / class別count
entropy / diversity / topology / affine regularization / total loss
base LR・steps / effective LR・steps
online mode / queue mode / coverage設定 / skip理由
gamma・betaのL2変化とrelative L2変化
予測class比率 / 最大class比率 / 予測class数
```

Target labelは適応には使用せず、評価後の性能計算と診断用true class比率にだけ使う。

## 17. 実行例

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods \
    dynamixbn_no_affine_dropout_off \
    dynamix_current_gamma_adapt_lr1e3_s5_div01 \
    dynamix_memory_gamma_adapt_lr1e3_s5_div01_conf045 \
    dynamix_current_gamma_adapt_lr2e3_s5_div01 \
    dynamix_memory_gamma_adapt_lr2e3_s5_div01_conf045 \
  --run_name WESAD3class_CurrentVsReplayGammaMatched
```

## 18. 結論と主張可能な範囲

WESAD 3-classでは、DynaMixBNで統計を安定化した上で、online memory replayにより
BN affineのgammaだけを更新すると追加personalization効果が得られた。最新設定は
no-affineに対してMacro-F1`+0.0200`、F1-2`+0.0442`であり、同一LR・stepsの
current-only更新も上回った。

有効だった要素は次である。

```text
gamma-only
hard class-wise memory
low-entropy class-balanced replay
adapt-then-predict
entropy + 弱いdiversity
LR 0.002、5 steps
```

有効でなかった、または危険だった要素は次である。

```text
beta更新
lr=0.01、10 stepsの過大更新
soft queue
LRとstepsを同時に弱めるcoverage-aware更新
topology lossの現在設定
```

ただし効果はデータセット依存である。本手法は一般的なTTA改善ではなく、WESADのような
少数batch・通常順序・クラス偏りの強いstreamに対する手法として位置付けるべきである。
また、pseudo labelが誤るとmemory汚染とconfirmation biasが起こる。Hyperparameterを
target labelで被験者ごとに選んではならない。

## 19. 結果保存先

```text
初期full ablation:
logs/wesad/compare_source_tent_oftta/260619_013743_WESAD3class_DynaMixMemoryAffine_FullAblation

online順序・soft queue・coverage ablation:
logs/wesad/compare_source_tent_oftta/260619_022123_WESAD3class_DynaMixMemoryAffine_NextAblation

gamma-only hyperparameter sweep:
logs/wesad/compare_source_tent_oftta/260619_025532_WESAD3class_DynaMixMemoryGamma_HparamSweep

current-only vs replay matched ablation:
logs/wesad/compare_source_tent_oftta/260619_152231_WESAD3class_CurrentVsReplayGammaMatched

WESAD 2-class:
logs/wesad/compare_source_tent_oftta/260619_030257_WESAD2class_DynaMixMemoryGamma_BestTransfer

CASE arousal:
logs/case/compare_source_tent_oftta/260619_030614_CASEArousal_DynaMixMemoryGamma_BestTransfer

CASE valence:
logs/case/compare_source_tent_oftta/260619_102322_CASEValence_DynaMixMemoryGamma_BestTransfer_Rerun

EmoWear arousal:
logs/emowear/compare_source_tent_oftta/260619_102405_EmoWearArousal_DynaMixMemoryGamma_BestTransfer

EmoWear valence:
logs/emowear/compare_source_tent_oftta/260619_102543_EmoWearValence_DynaMixMemoryGamma_BestTransfer
```

