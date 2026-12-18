# Self-Calibrating HighTrust BN: WESAD S2動作分析

## 実験目的

`self_calibrating_high_trust_bn`が、対象被験者の正解ラベル、未来batch、他被験者の結果を使わず、過去のラベルなし予測統計からOptuna HighTrust weightを抑制できるか確認した。本実験はWESAD 3-classのS2のみを使ったsmoke testであり、平均性能の優劣を判断する実験ではない。

結果ディレクトリ:

`logs/wesad/compare_source_tent_oftta/260623_044302_WESAD3class_SelfCalibratingHighTrustBN_SmokeS2/`

## 性能

| Method | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
|---|---:|---:|---:|---:|---:|
| Optuna HighTrust BN | 0.6792 | 0.5130 | 0.8260 | 0.0000 | 0.7129 |
| Self-Calibrating HighTrust BN | 0.6792 | 0.5130 | 0.8260 | 0.0000 | 0.7129 |

両手法の予測結果は同一だった。

## 診断結果

S2には7 batchが存在した。最初の2 batchでは履歴が不足するためriskは0であり、3 batch目以降は過去中央値だけからriskを計算した。

| Diagnostic | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| Diversity gate | 0.1111 | 0.0528 | 0.0115 | 0.3644 |
| Temporal stability | 0.4178 | 0.2238 | 0.0050 | 1.0000 |
| Confidence stability | 0.5202 | 0.4756 | 0.1068 | 1.0000 |
| Risk | 0.4110 | 0.4709 | 0.0000 | 0.8887 |
| Raw HighTrust weight | 0.0000836 | 0.0000000008 | 0.00000000000002 | 0.0005753 |
| Self-calibrated weight | 0.0000094 | 0.0000000004 | 0.00000000000002 | 0.0000640 |

- riskが0より大きいbatch: 5/7
- riskが0.5より大きいbatch: 3/7
- raw weightの平均保持率: 58.9%
- BN gamma/beta変化量: ともに0
- `w_source + w_ema + w_batch`の最大誤差: `1.11e-16`

最大diversityだったbatch 5では、`g=0.3644`、`risk=0.8887`となり、current weightは`0.0005753`から`0.0000640`へ抑制された。したがって、急変と不確実性が同時に生じたときだけweightを弱める処理は設計どおり動作している。

## 解釈

S2で性能差が出なかった主因は、自己調整が動かなかったことではない。Optuna HighTrustの基本式

```text
w_hightrust = 0.6536 * g^6.9701
```

に対してS2のgateが低く、自己調整前からcurrent batch weightがほぼ0だったためである。最大gateでもcurrent統計の寄与は約0.058%にすぎない。riskによってさらに抑制しても、BN出力と最終予測を変えるほどの差にならなかった。

この結果から確認できるのは次の2点である。

1. ラベルなしrisk、履歴更新、weight抑制、EMA更新、diagnosticsは正常に動作している。
2. 効果の有無は、raw HighTrust weightが十分大きくなる高diversity batchが各被験者に存在するかに依存する。

## 結論と次の評価

実装のオンライン性と計算式は確認できたが、S2だけでは性能改善を主張できない。全15被験者で、Optuna HighTrustとの差だけでなく、被験者ごとのraw weight、risk、抑制量、予測変化数を集計する必要がある。特に「riskは高いがraw weightが既に小さいbatch」と「raw weightとriskが両方大きいbatch」を分けて分析することが重要である。
