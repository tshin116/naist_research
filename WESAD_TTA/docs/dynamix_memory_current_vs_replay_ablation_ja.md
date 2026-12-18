# Current Batch更新とMemory Replayの直接比較

## 目的

これまでのcurrent-batch Tentは低LR・1 stepであり、memory replayの改善が
単なる更新量増加で説明できる可能性があった。本実験では、更新順序、LR、steps、
更新parameter、loss、dropoutを統一し、replayの有無だけを比較した。

## 実験条件

- Dataset: WESAD 3-class、全15被験者LOSO、通常時系列順序
- Online mode: `adapt_then_predict`
- 更新対象: BN gammaのみ（beta、Conv、Linearは固定）
- Loss: entropy + diversity（weight 0.1）
- Steps: 5
- LR: 0.001、0.002
- Dropout: 無効
- Current条件: 到着した64 windows全体で更新
- Replay条件: 過去memoryと現在batchのtemporary candidateからclass-balancedに最大24件を抽出

どちらも未来batchとtarget labelを使用しない。Current条件のconfigは
`dynamix_current_gamma_adapt_lr1e3_s5_div01.yaml`および
`dynamix_current_gamma_adapt_lr2e3_s5_div01.yaml`である。

## 結果

| LR | 更新データ | Accuracy | Macro-F1 | F1-0 | F1-1 | F1-2 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| - | No affine | 0.7233 | 0.6068 | 0.8650 | 0.6323 | 0.3231 |
| 0.001 | Current batch | 0.7257 | 0.6062 | 0.8675 | 0.6359 | 0.3152 |
| 0.001 | Memory replay | 0.7309 | **0.6179** | 0.8702 | 0.6363 | **0.3473** |
| 0.002 | Current batch | 0.7290 | 0.6093 | 0.8708 | 0.6371 | 0.3199 |
| 0.002 | Memory replay | 0.7375 | **0.6268** | 0.8744 | 0.6386 | **0.3673** |

同一LRでのreplay効果は次の通りだった。

- LR 0.001: Macro-F1 `+0.0117`、F1-2 `+0.0320`。15人中8人で改善、
  2人同等、5人悪化。
- LR 0.002: Macro-F1 `+0.0175`、F1-2 `+0.0474`。15人中10人で改善、
  1人同等、4人悪化。
- 最大改善はS2で、LR 0.002においてMacro-F1 `+0.2349`。
- 最大悪化はS14で、LR 0.002においてMacro-F1 `-0.0203`。

## Parameter更新量

| LR | 更新データ | Final gamma L2 | Final beta L2 | 最終batchの最大予測class比率 |
| ---: | --- | ---: | ---: | ---: |
| 0.001 | Current batch | 0.2031 | 0.0000 | 0.9388 |
| 0.001 | Memory replay | 0.3958 | 0.0000 | 0.9046 |
| 0.002 | Current batch | 0.4053 | 0.0000 | 0.9388 |
| 0.002 | Memory replay | 0.7777 | 0.0000 | 0.9235 |

LRを2倍にするとcurrent-onlyでもgamma更新量は約2倍になったが、Macro-F1改善は
`+0.0031`に留まり、F1-2はno-affineを下回った。したがって、単にgammaを大きく
動かすだけではclass-2改善を説明できない。

## 解釈

Replayは、少数のtest batchを再利用して更新量を増やすだけでなく、過去の異なる
pseudo classをclass-balancedに再構成する。WESAD通常順序ではcurrent batchの
約71%が真の単一クラスbatchであり、current-only更新はその時点の多数クラスに
強く影響される。ReplayによるF1-2改善と最大予測class比率の低下は、更新データ分布を
広げる効果と整合する。

一方、replayは全被験者で有効ではなく、pseudo labelが誤ればmemoryも汚染される。
今回の結果は「replayが常に安全」ではなく、「同じLR・stepsのcurrent-only更新より、
WESAD 3-class平均では有効」という証拠である。

## 結論

今回の直接比較により、memory replayの改善は単純なLR・steps増加だけでは説明できない。
Current-onlyでLRを0.002へ上げてもMacro-F1は`0.6093`だったが、同条件のreplayは
`0.6268`に到達した。特にF1-2が`0.3199`から`0.3673`へ改善しており、過去memoryの
再利用とclass-balanced samplingが、偏ったcurrent-batch勾配を緩和したと判断できる。

## 結果パス

`logs/wesad/compare_source_tent_oftta/260619_152231_WESAD3class_CurrentVsReplayGammaMatched`

