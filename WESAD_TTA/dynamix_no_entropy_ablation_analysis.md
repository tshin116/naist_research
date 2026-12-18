# DynaMix EMA-Tent から entropy minimization を除いた ablation

## 目的

DynaMix EMA-Tent は、以下の2つの要素を持つ。

1. Source / target EMA / current batch のBatchNorm統計を動的に混合する。
2. Tentと同様に、予測エントロピー最小化でBN affineパラメータ `gamma, beta` を更新する。

今回の目的は、DynaMix EMA-Tentの性能改善が、Tent由来のエントロピー最小化によるものか、それとも動的BN統計混合によるものかを切り分けることである。

## 追加した手法

追加手法名:

```text
dynamix_ema_tent_no_entropy
```

表示名:

```text
DynaMixNoEntropy
```

実装:

- `TTA/adapt_algorithm/mi_dynamic_ema_tent.py`
- `cfg/algorithm/dynamix_ema_tent_no_entropy.yaml`

この手法では、DynaMix EMA-Tentから以下だけを無効化した。

- entropy minimization
- BN affineパラメータ `gamma, beta` のoptimizer step

一方で、以下はDynaMix EMA-Tentと同じである。

- source BN統計を保持する
- target EMA BN統計を保持する
- current batch BN統計を使う
- batch予測分布に基づき `w_source`, `w_ema`, `w_batch` を動的に決める
- target EMA統計を更新する

したがって、この比較は「Tentの最適化成分の寄与」を見るためのablationである。

## 実行条件

Dataset:

```text
WESAD 3class
baseline / stress / amusement
```

Command:

```bash
PYTHON=/home/shinsaku-t/work/naist_reserch/.venv/bin/python
"$PYTHON" compare_source_tent_oftta.py \
  --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
  --resume ./ckpt_3class \
  --methods dynamix_ema_tent dynamix_ema_tent_no_entropy \
  --run_name WESAD3class_DynaMix_vs_NoEntropy_full
```

Result directory:

```text
logs/wesad/compare_source_tent_oftta/260617_173310_WESAD3class_DynaMix_vs_NoEntropy_full/
```

## 結果

Average Macro-F1:

| Method | Accuracy | Macro-F1 | F1 baseline | F1 stress | F1 amusement |
|---|---:|---:|---:|---:|---:|
| DynaMix EMA-Tent | 0.720100 | 0.617207 | 0.859988 | 0.632185 | 0.359448 |
| DynaMixNoEntropy | 0.720100 | 0.617172 | 0.859988 | 0.632043 | 0.359485 |

差分:

```text
DynaMix EMA-Tent - DynaMixNoEntropy
Macro-F1 = +0.000035
Accuracy = 0.000000
```

被験者別Macro-F1差分:

| Subject | DynaMix EMA-Tent | DynaMixNoEntropy | Delta |
|---|---:|---:|---:|
| S10 | 0.675777 | 0.675777 | 0.000000 |
| S11 | 0.491644 | 0.491644 | 0.000000 |
| S13 | 0.447506 | 0.447506 | 0.000000 |
| S14 | 0.449544 | 0.449544 | 0.000000 |
| S15 | 0.744911 | 0.744911 | 0.000000 |
| S16 | 0.746664 | 0.746664 | 0.000000 |
| S17 | 0.742785 | 0.742785 | 0.000000 |
| S2 | 0.421988 | 0.421988 | 0.000000 |
| S3 | 0.583363 | 0.583363 | 0.000000 |
| S4 | 0.478893 | 0.478893 | 0.000000 |
| S5 | 0.855987 | 0.855987 | 0.000000 |
| S6 | 0.663127 | 0.663127 | 0.000000 |
| S7 | 0.904239 | 0.904239 | 0.000000 |
| S8 | 0.471573 | 0.471050 | 0.000523 |
| S9 | 0.580106 | 0.580106 | 0.000000 |

## 診断ログ

Batch単位診断では、DynaMix EMA-Tentではentropy updateが実際に実行されていた。

| Method | entropy update enabled | entropy updated batches | total batches | mean effective gate | mean w_batch |
|---|---:|---:|---:|---:|---:|
| DynaMix EMA-Tent | 1 | 63 | 107 | 0.405743 | 0.121723 |
| DynaMixNoEntropy | 0 | 0 | 107 | 0.405832 | 0.121750 |

つまり、DynaMix EMA-Tent側ではBN affine更新は発生している。しかし、最終的なMacro-F1にはほとんど差が出なかった。

## 解釈

この結果から、WESAD 3class通常順序におけるDynaMix EMA-Tentの改善は、Tent由来のエントロピー最小化よりも、BN統計の扱いによって説明される可能性が高い。

具体的には、以下が主要因と考えられる。

- WESAD通常順序では、batch内ラベル構成が偏る。
- current batch BN統計だけに依存すると、単一クラス寄りbatchに正規化統計が引きずられる。
- DynaMix EMA-Tentは、source統計とtarget EMA統計を保持しつつ、current batch統計の寄与を動的に調整する。
- そのため、BN affineパラメータをエントロピー最小化で更新しなくても、ほぼ同じ性能になる。

したがって、論文上は以下のように主張できる。

> DynaMix EMA-Tentの主な効果は、Tent型のエントロピー最小化によるパラメータ更新ではなく、source / EMA / current batch のBN統計を動的に混合する点にある。WESAD 3class通常順序において、entropy minimizationを除去しても平均Macro-F1はほぼ変化せず、差は +0.000035 にとどまった。

## 注意

この結果は「エントロピー最小化が常に不要」という意味ではない。

今回言えるのは、少なくとも現在のWESAD 3class通常順序・現在のDynaMix設定では、DynaMix EMA-Tentの性能差の大部分はBN統計混合で説明でき、BN affine更新の寄与は非常に小さい、ということである。
