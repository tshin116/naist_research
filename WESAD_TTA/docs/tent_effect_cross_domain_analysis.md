# Tent効果の分野横断分析

## 目的

WESAD / CASE などの感情推定では、Tentのエントロピー最小化によるBN affineパラメータ更新がほとんど性能に寄与していないように見える。
一方、画像分類のTent論文・公式実装ではTentが有効と報告されている。

本メモでは、以下を切り分ける。

1. 感情推定だからTentが効かないのか。
2. ウェアラブル生体信号・センサ時系列だからTentが効きにくいのか。
3. テストストリームのバッチ数、クラス偏り、時間相関が原因なのか。
4. 実際にはTentではなく、推論時BatchNorm統計の利用が効いているだけなのか。

## 調査対象

| 対象 | パス | 分野 | 確認内容 |
|---|---|---|---|
| WESAD_TTA | `/home/shinsaku-t/work/naist_reserch/WESAD_TTA` | ウェアラブル生体信号・感情推定 | Norm vs Tent、DynaMixからentropy update除去 |
| OFTTA HAR | `/home/shinsaku-t/work/naist_reserch/OFTTA` | ウェアラブル/慣性センサ・行動認識 | Norm vs Tent、BN affine更新量 |
| Tent公式 | `/home/shinsaku-t/work/naist_reserch/tent` | 画像分類・CIFAR-10-C | Source / Norm / Tent公式結果、実装確認 |
| DELTA | `/home/shinsaku-t/work/naist_reserch/DELTA` | 画像分類・ImageNet-C | Tent系更新と非i.i.d.問題の扱い |
| DUA | `/home/shinsaku-t/work/naist_reserch/DUA` | 画像分類・CIFAR-10C/ImageNet-C、KITTI | BN統計更新のみで適応する手法 |
| NOTE | `/home/shinsaku-t/work/naist_reserch/NOTE` | 画像分類・CIFAR-C/ImageNet-C | temporal correlation下でのTent/BN Statsの挙動 |

## 1. WESADで分かっていること

### 1.1 Norm vs Tent

WESAD 3classで、Source / Norm / Tentを比較したログ:

```text
logs/wesad/compare_source_tent_oftta/260526_003406_WESAD3class_SourceNormTent_sequential_BNstats_vs_affineUpdate/
logs/wesad/compare_source_tent_oftta/260526_003406_WESAD3class_SourceNormTent_shuffle_BNstats_vs_affineUpdate/
```

通常順序:

| Method | Accuracy | Macro-F1 |
|---|---:|---:|
| Source | 0.6915 | 0.5285 |
| Norm | 0.4554 | 0.3972 |
| Tent | 0.4553 | 0.3970 |

Shuffle順序:

| Method | Accuracy | Macro-F1 |
|---|---:|---:|
| Source | 0.6915 | 0.5285 |
| Norm | 0.7298 | 0.6284 |
| Tent | 0.7300 | 0.6285 |

解釈:

- 通常順序ではNormとTentがほぼ同じで、どちらもSourceより大きく低下する。
- ShuffleするとNormとTentがどちらも大きく回復する。
- Tent固有のBN affine更新ではなく、current batch BN統計の使い方が性能を支配している。
- Tentが効いていないというより、Tentの中の「BN統計をcurrent batchで使う成分」が強く効きすぎており、通常順序ではそれが悪化要因になっている。

### 1.2 DynaMix EMA-Tentからentropy updateを除いた結果

比較ログ:

```text
logs/wesad/compare_source_tent_oftta/260617_173310_WESAD3class_DynaMix_vs_NoEntropy_full/
```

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

診断:

| Method | entropy updated batches | total batches | mean effective gate | mean w_batch |
|---|---:|---:|---:|---:|
| DynaMix EMA-Tent | 63 | 107 | 0.405743 | 0.121723 |
| DynaMixNoEntropy | 0 | 107 | 0.405832 | 0.121750 |

WESADのストリーム特性:

| 指標 | 値 |
|---|---:|
| 被験者あたり平均バッチ数 | 7.13 |
| 全バッチ数 | 107 |
| 単一クラスバッチ率 | 0.7196 |

解釈:

- DynaMix EMA-Tentではentropy update自体は実行されている。
- それでもentropy updateを消した版と性能がほぼ同じである。
- WESAD通常順序では、Tent型の最適化よりもBN統計の安定化が支配的である。

## 2. HAR / OFTTAでの確認

追加した診断スクリプト:

```text
/home/shinsaku-t/work/naist_reserch/OFTTA/tools/analyze_har_tent_update_effect.py
```

出力:

```text
/home/shinsaku-t/work/naist_reserch/OFTTA/logs/har_tent_update_effect/260617_HAR_TentNorm_UpdateEffect/
```

このスクリプトは、Source / Norm / Tent / TentNextBatchを評価し、BN affineパラメータの評価前後の変化量を保存する。
TentNextBatchはWESAD_TTAと同じく、現在batchのlogitsを返した後に更新し、更新結果は次batch以降へ反映する設定である。

### 2.1 平均結果

| Dataset | Method | Macro-F1 | Accuracy | 平均batch数 | BN affine相対L2変化 |
|---|---|---:|---:|---:|---:|
| UCI | Source | 0.854619 | 0.862458 | 2.00 | 0 |
| UCI | Norm | 0.882306 | 0.889338 | 2.00 | 0 |
| UCI | Tent | 0.884556 | 0.891901 | 2.00 | 0.002819 |
| UCI | TentNextBatch | 0.882796 | 0.889915 | 2.00 | 0.002819 |
| OPPO | Source | 0.697458 | 0.768212 | 4.75 | 0 |
| OPPO | Norm | 0.708975 | 0.773844 | 4.75 | 0 |
| OPPO | Tent | 0.709234 | 0.774286 | 4.75 | 0.008261 |
| OPPO | TentNextBatch | 0.709324 | 0.774395 | 4.75 | 0.008261 |
| UNIMIB | Source | 0.475272 | 0.610165 | 2.25 | 0 |
| UNIMIB | Norm | 0.478513 | 0.629549 | 2.25 | 0 |
| UNIMIB | Tent | 0.478674 | 0.629978 | 2.25 | 0.004164 |
| UNIMIB | TentNextBatch | 0.478607 | 0.629549 | 2.25 | 0.004164 |

### 2.2 Normからの上積み

| Dataset | Tent - Norm Macro-F1 | TentNextBatch - Norm Macro-F1 |
|---|---:|---:|
| UCI | +0.002250 | +0.000490 |
| OPPO | +0.000258 | +0.000349 |
| UNIMIB | +0.000161 | +0.000094 |

解釈:

- HARではNormがSourceより改善する傾向はある。
- しかし、TentがNormを上回る量は非常に小さい。
- BN affineパラメータは確かに更新されているが、平均Macro-F1への寄与は限定的である。
- WESADと違ってNorm/Tentが大崩れしていないのは、HAR側のバッチ構成やタスク構造がWESAD通常順序ほど極端に崩れていないためと考えられる。
- ただし、HARでも「Tent固有のエントロピー最小化が強く効いている」とは言いにくく、主効果は推論時BN統計の利用に近い。

## 3. 画像分野の公式Tent

参照:

```text
/home/shinsaku-t/work/naist_reserch/tent/README.md
/home/shinsaku-t/work/naist_reserch/tent/tent.py
/home/shinsaku-t/work/naist_reserch/tent/norm.py
```

実装:

- 対象はBatchNorm2d。
- Conv / Linearは更新しない。
- BN affineパラメータ `weight`, `bias` だけを更新する。
- `track_running_stats=False` とし、running mean/varを使わず、current batch統計を使う。
- lossはsoftmax entropy。

公式READMEのCIFAR-10-C結果では、error rateが以下のように下がる。

WRN-28-10:

| Method | Mean error |
|---|---:|
| Source | 43.5 |
| Norm | 20.4 |
| Tent | 18.6 |

WRN-40-2:

| Method | Mean error |
|---|---:|
| Source | 18.3 |
| Norm | 14.5 |
| Tent | 12.1 |

解釈:

- 画像CIFAR-10-Cでは、Normが大きく効き、さらにTentがNormから追加改善している。
- ただし改善の大部分はSourceからNormへの改善であり、Tent固有の改善はNormからの追加分である。
- 設定はCIFAR-10-C 10,000 samples、batch size 200なので、1 corruptionあたり約50バッチの更新機会がある。
- WESADの平均7.13バッチ/被験者より更新機会が多く、かつ画像corruptionはラベル分布が比較的混ざった評価セットになりやすい。

注意:

```text
現環境では robustbench が未導入で、CIFAR-10-C本体も見つからなかったため、
公式Tentリポジトリは実行再現ではなく、README記載結果とコード確認に基づく整理である。
```

## 4. DELTA / DUA / NOTEの確認

### 4.1 DELTA

参照:

```text
/home/shinsaku-t/work/naist_reserch/DELTA/README.md
/home/shinsaku-t/work/naist_reserch/DELTA/algorithms/delta.py
/home/shinsaku-t/work/naist_reserch/DELTA/configs/imagenet/imagenetc_tent.yaml
```

分野:

- 画像分類。
- ImageNet-Cを主対象とする。
- i.i.d. / non-i.i.d. / class-imbalanced test streamを扱う。

実装・主張:

- DELTAは、test-time BNとself-learning系手法が、現在test sampleへの統計依存やdominant classへの更新バイアスで悪化することを問題視している。
- `norm_type: bn_training` ではcurrent batch統計を用いる。
- entropy lossでBN affineパラメータを更新する。
- DOTにより予測クラス分布の偏りを補正する。
- TBRによりBN統計推定を安定化する。

WESADとの関係:

- DELTA自体が、non-i.i.d. / class-imbalanced streamでは通常のBN/Tent系が崩れ得るという問題意識を持つ。
- WESAD通常順序の単一クラスバッチ問題と近い。

### 4.2 DUA

参照:

```text
/home/shinsaku-t/work/naist_reserch/DUA/README.md
/home/shinsaku-t/work/naist_reserch/DUA/methods/dua.py
```

分野:

- 画像分類・物体検出。
- CIFAR-10C、ImageNet-C、KITTI。

実装・主張:

- DUAはBNの1次・2次統計だけをオンラインに更新する。
- 逆伝搬を使わない。
- READMEでは、CIFAR-10CでSource mean error 18.3、Tent 12.3、DUA 12.1と報告されている。
- DUAは「パラメータ更新なしでもBN統計更新だけで強い」ことを示す手法である。

WESADとの関係:

- WESADでTentのentropy update寄与が小さく、BN統計設計が支配的に見える結果と整合する。
- ただしDUAは画像augmentationを前提にした適応入力生成を含むため、生体信号へそのまま持ち込むにはaugmentation設計が必要である。

### 4.3 NOTE

参照:

```text
/home/shinsaku-t/work/naist_reserch/NOTE/README.md
/home/shinsaku-t/work/naist_reserch/NOTE/learner/tent.py
/home/shinsaku-t/work/naist_reserch/NOTE/learner/bn_stats.py
```

分野:

- 画像分類。
- CIFAR10-C、CIFAR100-C、ImageNet-C。
- 特にtemporal correlationを持つcontinual TTAを対象にする。

実装:

- `BN_Stats` はBN1d/BN2dの統計をtest streamで使うが、パラメータ更新はしない。
- `TENT` はBN1d/BN2dのweight/biasのみを更新する。
- memoryにsampleをため、一定間隔でエントロピー最小化を行う。

README結果:

Temporal correlated test streamでは、error rateが以下のように悪化している。

| Method | CIFAR10-C error | CIFAR100-C error | Avg error |
|---|---:|---:|---:|
| Source | 42.3 | 66.6 | 54.4 |
| BN Stats | 73.4 | 65.0 | 69.2 |
| TENT | 76.4 | 66.9 | 71.7 |
| NOTE | 21.1 | 47.0 | 34.0 |

i.i.d. test streamでは、Tentは有効である。

| Method | CIFAR10-C error | CIFAR100-C error | Avg error |
|---|---:|---:|---:|
| Source | 42.3 | 66.6 | 54.4 |
| BN Stats | 21.6 | 46.6 | 34.1 |
| TENT | 18.8 | 40.3 | 29.6 |
| NOTE | 20.1 | 46.4 | 33.2 |

解釈:

- 画像分野でも、temporal correlationが強いとBN StatsとTentは破綻し得る。
- これはWESAD通常順序でNorm/Tentが悪化する現象と非常に近い。
- したがって「感情推定だからTentが効かない」より、「非i.i.d.でクラス偏りのある時系列streamに、current batch BN統計とentropy updateをそのまま使うと危険」という説明が強い。

## 5. 分野横断の結論

### 結論1: WESADでTentが効かない主因は、感情推定そのものではなくstream構造の可能性が高い

WESAD通常順序では、被験者あたり平均7.13バッチしかなく、全バッチの約72%が単一クラスバッチである。
この条件では、Tentが使うcurrent batch BN統計がtarget全体を代表しない。

そのため、entropy minimizationでBN affineを少し更新しても、正規化統計そのものが偏っているため効果が出にくい。

### 結論2: センサ時系列でもNorm/Tentが全く効かないわけではない

HARでは、NormがSourceより改善する。
ただしTentのNormからの上積みは非常に小さい。

これは、センサ時系列では画像ほどTentのaffine更新が効きにくい可能性を示す。
しかし、HARではWESADのような大崩壊は起きていないため、センサ情報一般がTentと相性悪いと断定するのは強すぎる。

### 結論3: 画像分野でもnon-i.i.d. / temporal correlated streamではTentは崩れる

NOTEのREADMEでは、temporal correlated CIFAR-CでBN StatsとTENTがSourceより悪化している。
これはWESAD通常順序の結果と整合する。

画像でTentが効くのは、CIFAR-10-Cのように十分なバッチ数があり、クラス分布が比較的混ざったi.i.d.寄りの評価streamである場合が多い。

### 結論4: WESADでは「Tentのエントロピー最小化」より「BN統計設計」が支配的

根拠:

- WESADでNormとTentがほぼ同じ。
- DynaMix EMA-Tentからentropy updateを除いてもMacro-F1差は+0.000035のみ。
- HARでもTentのNormからの上積みは+0.0001〜+0.0023程度。
- DUAのように、画像分野でもBN統計更新のみで強い手法がある。

したがって、論文では以下の主張が妥当である。

> 本研究の対象であるウェアラブル感情推定の通常順序streamでは、Tent型のエントロピー最小化によるBN affine更新よりも、BatchNorm統計をどのように推定・保持・混合するかが性能を支配する。特にWESADでは、単一クラスバッチが連続するため、current batch統計のみを用いるNorm/Tentは不安定化し、source統計およびtarget EMA統計を保持する設計が重要である。

## 6. 仮説別の評価

### 仮説A: WESADはテストバッチ数が少ないためTent更新が効かない

支持される。

- WESAD: 平均7.13バッチ/被験者。
- UCI/UNIMIB HARも2〜3バッチ程度で、TentのNormからの上積みは小さい。
- CIFAR-10-C公式例: 10,000 samples / batch 200 = 約50バッチ/shift。

ただし、OPPOは平均4.75バッチでもNorm/Tentが少し改善しているため、バッチ数だけで全ては説明できない。

### 仮説B: センサ情報そのものがTentと相性悪い

一部支持されるが、断定はできない。

- HARではTentのBN affine更新量は出ているが、Normからの上積みは小さい。
- WESAD/CASEでもTentとNormが近い傾向がある。
- センサ時系列の1D-CNNでは、画像CNNよりBN affine更新が表現へ与える影響が小さい可能性がある。

ただし、HARではNorm/TentがSourceより改善する場合があり、センサ一般でTTAが無効とは言えない。

### 仮説C: ブロック構造・単一クラスバッチが主因

強く支持される。

- WESAD通常順序ではNorm/Tentが悪化し、shuffleでは大きく回復する。
- WESADの単一クラスバッチ率は約72%。
- NOTEでもtemporal correlated streamでBN Stats/TENTが悪化し、i.i.d. streamではTentが効く。
- DELTAも、non-i.i.d. / class-imbalanced streamでBN/Tent系が劣化する問題を明示的に扱っている。

### 仮説D: BN affineパラメータが更新されていないからTentが効かない

支持されない。

- OFTTA/HAR診断では、BN affine相対L2変化がUCI 0.002819、OPPO 0.008261、UNIMIB 0.004164出ている。
- WESAD DynaMixでもentropy updateは63/107バッチで実行されている。
- 更新は起きているが、性能寄与が小さい。

問題は「更新されていない」ではなく、「その更新が性能改善につながる条件が満たされていない」ことである。

## 7. 論文に書くなら

以下の流れが自然である。

1. 画像分類ではTentは有効であり、公式CIFAR-10-CでもNormを上回る。
2. しかし、Tentの効果はi.i.d.に近く、十分なバッチ数とクラス混合があるstreamで成立しやすい。
3. NOTEやDELTAが指摘するように、temporal correlated / class-imbalanced streamではBN統計やentropy updateが悪化要因になる。
4. WESAD通常順序は、まさに単一クラスバッチが連続するblock streamであり、通常のNorm/TentはSourceより悪化する。
5. HARではNormが効くが、Tent固有のaffine更新の上積みは小さい。したがってセンサ時系列では、画像よりBN affine最適化の寄与が限定的な可能性がある。
6. 本研究の提案手法は、Tentの最適化能力を強めるのではなく、source / target EMA / current batchのBN統計混合によって、block streamで壊れにくい正規化を行う点に主眼がある。

## 8. 追加検証候補

優先度が高い順:

1. WESADでbatch数を増やす条件を作る。
   - batch sizeを小さくする。
   - ただし単一クラスbatch率がさらに上がる可能性があるため、batch数と偏りを同時に見る。
2. WESADでclass-balanced batchを人工的に作り、TentがNormを上回るか見る。
   - これでTent固有のentropy updateが効く条件を作れる。
3. HARでclass_block / synthetic_block streamを作り、通常HARでもTentが崩れるか見る。
   - 崩れるなら、感情推定特有ではなくstream構造が主因。
4. 画像Tent公式をこの環境で再現する。
   - RobustBenchとCIFAR-10-Cを用意し、公式Source/Norm/Tentを実行する。
   - BN affine更新量も同じ形式で計測する。
5. WESAD/CASE/EmoWearでBN affine更新量と性能差の相関を測る。
   - 更新量が大きいほど良いのか、むしろ悪いのかを確認する。

