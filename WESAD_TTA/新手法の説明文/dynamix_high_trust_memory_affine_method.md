# DynaMix High-Trust Current BN

## 目的

従来DynaMixBNはcurrent batch統計の実効重みを`0.3 * g`とし、予測分布が
非常に信頼できる場合でも最大30%に制限していた。新手法は低信頼batchでは
従来どおりsource/EMAを重視し、高信頼batchではcurrent batch統計を最大95%まで
利用する。

旧手法は変更せず、別実装・別dispatchとして追加した。

```text
TTA/adapt_algorithm/dynamix_high_trust_memory_affine.py
adaption: dynamix_high_trust_memory_affine
```

今回の実験はBN統計混合だけを対象とする。`memory_enabled: false`、
`affine_update_mode: none`、`memory_adapt_steps: 0`であり、memory、entropy loss、
gamma/beta更新は使用しない。

## Gate Probe

現在batchをsource BN統計だけで1回forwardする。Target labelは使わず、各sampleの
softmax予測確率`p_i`からgateを計算する。

```text
p_bar = mean_i p_i

diversity_norm = H(p_bar) / log(C)
sample_entropy_norm = mean_i H(p_i) / log(C)
MI gate = diversity_norm - sample_entropy_norm
```

### Diversity Gate

`diversity_norm`はbatch平均予測が複数classへ広がっているかを表す。予測が均等なら1、
1クラスに集中すれば0に近づく。ただし、全sampleが一様で曖昧な予測でも高くなる。

### Mutual Information Gate

MI gateはdiversityから各sampleの不確実性を引く。

```text
batch全体では複数classが存在する
各sampleは低entropyで確信的である
```

この両方を満たす場合だけ高くなる。

### Confidence Thresholdとの違い

BN-only手法にはconfidence thresholdによるsample除外はない。Configにある
`confidence_threshold: 0.45`はmemory保存専用であり、今回の実験では使われない。
個別sampleのconfidence `max_c p_i,c`を閾値処理する代わりに、MI gateでは
`sample_entropy_norm`として連続的に不確実性を差し引く。

したがって、MI gateが低い原因はconfidence thresholdが高すぎることではない。

## Current Batch重み

```text
w_batch = b * g + (c - b) * g^p
```

主設定:

```yaml
high_trust_batch_base: 0.3
high_trust_batch_ceiling: 0.95
high_trust_batch_power: 4.0
```

低gate時は旧DynaMixBNの`0.3g`にほぼ一致し、高gate時だけcurrent batch寄与を
非線形に増やす。

| g | 旧DynaMixBN | High-Trust BN |
| ---: | ---: | ---: |
| 0.0 | 0.0000 | 0.0000 |
| 0.1 | 0.0300 | 0.0301 |
| 0.5 | 0.1500 | 0.1906 |
| 0.8 | 0.2400 | 0.5062 |
| 0.9 | 0.2700 | 0.6965 |
| 1.0 | 0.3000 | 0.9500 |

## Source統計

Source平均・分散はsource training終了時にcheckpointの各BatchNorm層が保持していた
`running_mean`と`running_var`である。Test開始時に固定bufferとしてコピーし、target
stream中は変更しない。

## Target EMA統計

Target EMA平均・分散はsource統計で初期化する。現在batchを混合BN統計で推論した後、
そのforwardで観測したbatch平均・分散を使って1回だけ更新する。

```text
ema_mean <- 0.8 * ema_mean + 0.2 * batch_mean
ema_var  <- 0.8 * ema_var  + 0.2 * batch_var
```

EMA momentumは`0.8`で固定している。未来batchとtarget labelは使用しない。

## SourceからEMAへの移行

信頼できるtarget sampleの累積量を`N_eff`として保持する。

```text
N_eff <- N_eff + B * g
rho = 1 - exp(-N_eff / rho_k)
rho_k = 128
```

残りの重みを`rho`でsourceとEMAへ配分する。

```text
w_ema = (1 - w_batch) * rho
w_source = (1 - w_batch) * (1 - rho)
```

初期はsource中心、信頼できるtarget batchの蓄積後はEMA中心、高信頼な現在batchでは
current統計中心となる。Currentが95%の場合も残り5%はsource/EMA anchorとして残す。

## 混合Batch Normalization

```text
mixed_mean = w_source * source_mean
           + w_ema * ema_mean
           + w_batch * batch_mean

mixed_var  = w_source * source_var
           + w_ema * ema_var
           + w_batch * batch_var

x_hat = (x - mixed_mean) / sqrt(mixed_var + eps)
```

この`x_hat`へsource学習済みのgamma/betaを適用する。今回gamma/betaは固定である。

## S2でMI Gateが約0.03だった理由

S2のBN-only実行では平均値が次だった。

```text
diversity_norm      = 0.111103
sample_entropy_norm = 0.081955
MI gate             = 0.029148
```

Batch平均予測の多様性自体が低く、そこからsample単位の不確実性を引くと`0.0291`しか
残らなかった。特に先頭batchは64 windowsすべてclass 0予測だった。平均confidenceは
約`0.998`と高かったが、class diversityが存在しないためMI gateは`0.000887`だった。

つまり「confidenceが低い」のではなく、「確信的だが全sampleが同じclass」のため
gateが低い。この挙動はMIの定義どおりだが、WESADでは厳しすぎる可能性がある。

## WESAD 3-Class BN-only Gate Ablation

Memoryとaffine更新を無効にし、全15被験者LOSO、通常時系列順序で比較した。

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧DynaMixBN、diversity gate、上限30% | 0.7233 | 0.6068 | 0.8650 | 0.6323 | **0.3231** |
| High-Trust、diversity gate、上限95% | **0.7334** | **0.6120** | 0.8812 | **0.6502** | 0.3047 |
| High-Trust、MI gate、上限95% | 0.7038 | 0.5528 | **0.8851** | 0.5258 | 0.2474 |

### Diversity Gate版

旧DynaMixBNとgate定義を揃え、current上限だけを95%へ広げた。平均current重みは
`0.2047`、最大`0.9208`となり、高信頼batchで30%を超えてcurrent統計を使う動作を
確認した。Macro-F1は`+0.0052`で、15人中8人改善、2人同等、5人悪化した。

一方、F1-2は`-0.0184`、S5ではMacro-F1`-0.0997`だった。平均性能は改善したが、
class-2と被験者別安定性には課題が残る。

### MI Gate版

全被験者平均のMI gateは`0.0857`、current重みは`0.0285`、source重みは`0.8434`だった。
Target統計をほとんど使えず、Macro-F1は`-0.0540`低下した。WESADではMI gateが
厳しすぎると判断できる。

## 現時点の判断

「信頼できるbatchではcurrent統計を30%以上使う」という考え方には平均Macro-F1上の
有効性がある。ただし、MI gateへの変更は有効ではなかった。現時点の有力候補は
**従来diversity gate + High-Trust重み式**である。

次に調整すべきなのはconfidence thresholdではなく、`high_trust_batch_power`と
`high_trust_batch_ceiling`である。特に上限95%によるS5とF1-2の悪化を抑えるため、
ceiling 0.6/0.8/0.95、power 2/4/8などをsource validationで比較する必要がある。

## `w_batch = g`直接割当の検証

ハイパーパラメータを減らすため、diversity gateをそのままcurrent重みにする
`w_batch = g`もBN-onlyで全15被験者評価した。

| Weight mapping | Accuracy | Macro-F1 | F1-2 | 平均w_batch | 最大w_batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0.3g` | 0.7233 | 0.6068 | **0.3231** | 0.1111 | 0.2969 |
| `0.3g + 0.65g^4` | **0.7334** | **0.6120** | 0.3047 | 0.2047 | 0.9208 |
| `g` | 0.7087 | 0.5880 | 0.3026 | 0.3705 | 0.9898 |

`w_batch=g`は15人中7人で改善、8人で悪化し、旧DynaMixBN比の平均差は
`-0.0188`だった。S5では`-0.2488`と大きく崩れた。Gate平均が`0.3705`なので、
current統計を平均37%使い、従来の11%や非線形式の20%より大幅に強くしたことになる。

問題は最大100%を許すこと自体より、低・中gateでも`w_batch`が大きくなることである。
例えば`g=0.3`では直接式は30%だが、非線形式は約9.5%に留まる。非線形式は高gate時だけ
大きなcurrent重みを許すため、`w_batch=g`より安定した。

結果:

```text
logs/wesad/compare_source_tent_oftta/260619_205104_WESAD3class_DirectGateBNOnly
```

## Config

```text
MI gate:
cfg/algorithm/dynamix_high_trust_bn_no_affine.yaml

Diversity gate:
cfg/algorithm/dynamix_high_trust_bn_diversity_gate.yaml

Direct w_batch = g:
cfg/algorithm/dynamix_direct_gate_bn_no_affine.yaml

Optuna tuned on development subjects S2-S6:
cfg/algorithm/dynamix_high_trust_bn_optuna_dev5.yaml
```

## Optunaによる手動係数の廃止

手動式`0.3g + 0.65g^4`を最終設定として固定せず、次の単純な式へ変更した。

```text
w_batch = ceiling * g^power
```

`ceiling`と`power`を含め、次をOptunaで探索する。

```text
gate_type: diversity | mutual_information
batch_weight_ceiling: 0.3 - 1.0
batch_weight_power: 1.0 - 8.0
rho_k: 32 - 512（log scale）
ema_momentum: 0.5 - 0.99
```

### Optunaの最適化問題

探索parameterを次のベクトルとして表す。

```text
theta = (gate_type, ceiling, power, rho_k, ema_momentum)
```

Development被験者集合を`V={S2,S3,S4,S5,S6}`、被験者`s`に対するMacro-F1を
`F_s(theta)`とすると、Optunaの目的関数は次である。

```text
J(theta) = (1 / |V|) * sum_{s in V} F_s(theta)

theta_best = argmax_theta J(theta)
```

各trialでは被験者ごとにLOSO checkpointを初期状態から読み直し、対象被験者の
時系列を先頭からonline評価する。5人の平均Macro-F1を最大化する。Samplerはseed 42の
TPE、prunerはMedianPrunerである。

探索分布は次の通りである。

```text
gate_type ~ Categorical(diversity, mutual_information)
ceiling ~ Uniform(0.3, 1.0)
power ~ Uniform(1.0, 8.0)
rho_k ~ LogUniform(32, 512)
ema_momentum ~ Uniform(0.5, 0.99)
```

Optunaが利用するlabelはdevelopment 5人の目的関数計算だけであり、online推論中の
BN統計計算には渡さない。Holdout 10人のlabelはparameter選択に使用しない。

Target leakageを避けるため、全15被験者を同時に探索・評価していない。

```text
Optuna development subjects:
S2, S3, S4, S5, S6

最終holdout subjects:
S7, S8, S9, S10, S11, S13, S14, S15, S16, S17
```

30 trialの最良設定:

```yaml
gate_type: diversity
high_trust_batch_base: 0.0
high_trust_batch_ceiling: 0.6536459375078321
high_trust_batch_power: 6.970079083459943
rho_k: 47.31785278548845
ema_momentum: 0.7258364499139344
```

### 最良設定を代入した計算式

Optunaはdiversity gateを選択した。Batch `t`における予測確率を`p_i^t`、クラス数を
`C`とすると、gateは次である。

```text
p_bar^t = (1 / B) * sum_i p_i^t

g_t = H(p_bar^t) / log(C)
```

Current batch統計の重み:

```text
w_batch^t = 0.6536459375 * (g_t ^ 6.9700790835)
```

信頼できるtarget sampleの累積量とEMA信頼度:

```text
N_eff^t = N_eff^(t-1) + B * g_t

rho_t = 1 - exp(-N_eff^t / 47.3178527855)
```

Source統計とtarget EMA統計の重み:

```text
w_ema^t = (1 - w_batch^t) * rho_t

w_source^t = (1 - w_batch^t) * (1 - rho_t)

w_source^t + w_ema^t + w_batch^t = 1
```

Target EMA統計はmomentum`m=0.7258364499`で更新する。

```text
mu_ema^t = 0.7258364499 * mu_ema^(t-1)
         + 0.2741635501 * mu_batch^t

var_ema^t = 0.7258364499 * var_ema^(t-1)
          + 0.2741635501 * var_batch^t
```

最終的なBN混合統計:

```text
mu_mix^t = w_source^t * mu_source
         + w_ema^t * mu_ema^(t-1)
         + w_batch^t * mu_batch^t

var_mix^t = w_source^t * var_source
          + w_ema^t * var_ema^(t-1)
          + w_batch^t * var_batch^t

x_hat = (x - mu_mix^t) / sqrt(var_mix^t + eps)

y = gamma_source * x_hat + beta_source
```

現在はBN-only実験なのでgamma/betaはsource値に固定する。推論後にEMAを更新し、更新後
EMAは次batchから使う。

Development 5人での最良Macro-F1は`0.6472`だった。同じ5人における旧DynaMixBNは
`0.5888`、手動High-Trustは`0.5688`だった。

### 未使用10人での最終評価

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧DynaMixBN | **0.7190** | 0.6158 | 0.8608 | 0.6480 | 0.3387 |
| 手動`0.3g+0.65g^4` | 0.7392 | 0.6336 | **0.8842** | 0.6795 | 0.3371 |
| Optuna `ceiling*g^power` | 0.7065 | **0.6619** | 0.7966 | **0.6934** | **0.4956** |

Optuna設定は旧DynaMixBNよりMacro-F1`+0.0460`で、10人中6人改善、4人悪化した。
Class-2 F1は`+0.1569`と大きく改善した一方、AccuracyとF1-0は低下した。S17では
Macro-F1`-0.1322`の悪化があり、平均性能は高いが全被験者で安定とは言えない。

Optuna設定のholdout平均current重みは`0.0638`、最大`0.6085`だった。Powerが約7と
大きいため、通常batchではcurrent統計を強く抑え、非常に高いdiversity gateのbatchだけ
最大約65%まで利用する。手動式より選択的なcurrent利用になっている。

探索結果:

```text
logs/wesad/optuna_high_trust_bn/260619_210326_WESAD3class_HighTrustBN_Dev5
```

Holdout結果:

```text
logs/wesad/compare_source_tent_oftta/260619_210552_WESAD3class_HighTrustBN_OptunaHoldout10
```

最適化スクリプト:

```text
tools/optimize_high_trust_bn.py
```

実行コマンド:

```bash
PYTHONPATH=. ../.venv/bin/python tools/optimize_high_trust_bn.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --validation_subjects S2 S3 S4 S5 S6 \
  --n_trials 30 \
  --study_name WESAD3class_HighTrustBN_Dev5
```

## 実行例

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods \
    dynamixbn_no_affine_dropout_off \
    dynamix_high_trust_bn_diversity_gate \
    dynamix_high_trust_bn_no_affine \
  --run_name WESAD3class_HighTrustBNOnly_GateAblation
```

## 結果パス

```text
logs/wesad/compare_source_tent_oftta/260619_203326_WESAD3class_HighTrustBNOnly_GateAblation
```

## Gamma更新の後段Optuna

このOptuna-BNを固定し、gamma replayのLR、forward/backward回数、replay件数、
diversity重み、confidence thresholdも別途Optunaで最適化した。最良は従来の5 stepsでは
なく、1 step・LR`1.84e-4`だった。Holdout Macro-F1は更新なし`0.6619`、Optuna gamma
`0.6622`であり、追加効果は小さい。詳細は次を参照する。

```text
新手法の説明文/dynamix_memory_gamma_optuna_method.md
```
