# DynaMixBN + Online Memory-based Aggressive BN Affine Adaptation

## 目的

WESADの通常順序では単一クラス寄りのtest batchが多く、現在batchだけを使うTent更新ではBN affine parameter（gamma/beta）の勾配が弱い、または偏ることがある。本手法はDynaMixBNで統計を安定化し、到着済みsampleのclass-wise memoryからreplay batchを作ってBN affineだけを複数step更新する。

## Online評価順序

既定の`predict_then_adapt`ではbatch `t`を次の順序で処理する。

1. batch `1..t-1`までの更新済みモデルでbatch `t`を評価する。
2. 評価時に得たpseudo label、confidence、entropy、raw inputをmemoryへ追加する。
3. memory replayでBN affineを更新する。このreplayには評価後に保存したbatch `t`のsampleも入り得るが、返却logitsには反映しない。
4. 更新結果はbatch `t+1`以降にだけ反映する。

返却logitsは手順1の値である。未来batchやtarget全体を先読みするcalibration/transductive処理は行わない。`tent_steps`はonline順序を一意にするため1のみ対応する。

`adapt_then_predict`では、batch `t`のラベルなし暫定予測からtemporary entriesを作り、過去memoryと現在batch候補で先にreplay更新してから最終logitsを返す。その後、最終予測に基づいてbatch `t`を正式memoryへ保存する。未来batchとtarget labelは使わない。

## DynaMixBN

各BN層でsource、target EMA、current batchの平均・分散を混合する。

```text
w_batch  = w_batch_max * gate
w_ema    = (1 - w_batch) * rho
w_source = (1 - w_batch) * (1 - rho)
```

EMAは実際に到着したbatchごとに1回だけ更新する。memory replay forwardはEMAを更新しない。

## MemoryとReplay

memoryはpseudo classごとのbounded queueで、raw input、queue classとしてのpseudo label、argmax label、queue class probability、confidence、entropy、到着順を保存する。全クラスの予測確率ベクトルは保存していない。`confidence_threshold`未満は保存しない。`memory_balanced: true`では各class queueから最大`memory_samples_per_class`件、falseでは全memoryから`memory_batch_size`件を選ぶ。

`memory_queue_mode: hard`では各sampleをargmax classのqueueへ1回だけ保存する。`soft`では上位`soft_queue_topk`かつ`soft_queue_threshold`以上のclass queueへ同一sampleが複数回入ることがある。その場合、replay batchのentry数とunique sample数は一致しない場合がある。

`memory_sample_mode`:

- `recent`: 新しいsampleを優先
- `random`: ランダム抽出
- `low_entropy`: 低entropy sampleを優先

全classが揃わなくても利用可能なclassでreplayする。総保存数が`memory_min_samples`未満なら更新をスキップする。

`memory_warmup_batches: N`を指定すると、最初の`N` batchでは推論、EMA更新、memory保存だけを行い、replayによるaffine更新を停止する。既定値は`0`で従来動作を維持する。warm-up中に保存したsampleは、warm-up終了後のreplayで利用できる。

## Loss

```text
L = entropy_weight * L_ent
  + diversity_weight * L_div
  + topology_weight * L_topo
  + affine_reg_weight * L_aff
```

- `L_ent`: sample entropyの平均
- `L_div`: 平均予測分布のentropyを高くする`-H(p_bar)`
- `L_topo`: pseudo class centroid間cosine similarityがmarginを超えた場合の二乗罰則
- `L_aff`: source初期gamma/betaからの二乗距離

Conv/Linearは常に固定する。`affine_update_mode`は`none`, `gamma_only`, `beta_only`, `gamma_beta`から選ぶ。

## Ablation設定

| Config | 内容 |
|---|---|
| `dynamixbn_no_affine` | DynaMixBN統計のみ |
| `dynamixbn_tent_current` | memoryなし、評価後にcurrent batch entropyを1 step更新 |
| `dynamixbn_memory_entropy` | memory entropyのみ |
| `dynamixbn_memory_entropy_div` | entropy + diversity |
| `dynamixbn_memory_entropy_topo` | entropy + topology |
| `dynamixbn_memory_entropy_div_topo` | entropy + diversity + topology |
| `dynamixbn_memory_gamma_only` | gammaのみ、entropy + diversity |
| `dynamixbn_memory_gamma_beta` | gamma/beta、entropy + diversity |
| `dynamixbn_memory_high_lr` | lr=0.01、10 steps、全lossを使う強更新 |

## 実行例

```bash
python compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods source norm tent dynamix_ema_tent \
    dynamixbn_no_affine dynamixbn_memory_entropy \
    dynamixbn_memory_gamma_only dynamixbn_memory_gamma_beta \
  --run_name WESAD3class_DynaMixMemoryAffine_Ablation
```

同じ実装は`num_classes`と`label_mode`を設定から読むため、WESAD 2-class、CASE、EmoWearにも利用できる。

## Diagnostics

各batchについてmemory/replayのclass数、各loss、更新step/lr、skip理由、gamma/betaのsource初期値からのL2変化とrelative L2変化を保存する。比較スクリプトでは`ema_tent_batch_diagnostics.csv`へ出力される。

## 注意点

pseudo labelが誤っているとclass-wise memory自体が汚れ、複数step更新によって誤りを強化する可能性がある。confidence threshold、diversity loss、affine regularization、および更新lr/stepsを被験者単位のtest labelで選択してはならない。hyperparameterはsource validationまたは事前に固定した設定で決める。
