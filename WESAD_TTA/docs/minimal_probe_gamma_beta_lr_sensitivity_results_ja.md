# Minimal Memory Probe: Gamma+Beta LR Sensitivity

## 条件

WESAD 3-class全15被験者に対し、OP-BN Mixing SmoothedをBN統計基盤として、
Current batch更新とBalanced replay更新を比較した。

- 更新対象: BN gammaおよびbeta
- loss: sample entropy
- update: predict-then-adapt、1 step
- learning rate: `1e-4`, `5e-4`, `1e-3`, `2e-3`
- Current/Replay間で異なるのは更新バッチ構成のみ

## 結果

| LR | Current Macro-F1 | Replay Macro-F1 | Replay - Current | Current F1-2 | Replay F1-2 |
|---:|---:|---:|---:|---:|---:|
| 0.0001 | 0.616514 | 0.616504 | -0.000009 | 0.335456 | 0.335565 |
| 0.0005 | 0.611017 | 0.611113 | +0.000096 | 0.319886 | 0.319996 |
| 0.001 | 0.606233 | 0.606706 | +0.000473 | 0.306224 | 0.306670 |
| 0.002 | 0.602352 | 0.603403 | +0.001051 | 0.290302 | 0.291312 |

OP-BN Smoothed（affine更新なし）はMacro-F1 `0.616883`、F1-2 `0.336339`
だった。ReplayとCurrentの対応ありWilcoxon検定は全LRで有意ではなかった
（最小`p=0.108809`）。

学習率`0.002`における最終平均L2変化は、Currentでgamma/beta
`0.137848/0.137403`、Replayで`0.144520/0.153292`だった。したがって、
gammaとbetaは実際に大きく更新されているが、性能は改善せず、特にclass-2 F1が
低下した。

## 結論

Balanced replayは疑似クラス構成を変えるものの、one-step gamma+beta entropy
adaptationではCurrentに対する有意な改善を示さなかった。学習率を上げるほど
両者が悪化しており、betaを含む強いaffine更新がpseudo-label biasを増幅する
可能性と整合する。ただし、これはWESAD 3-classの本条件に限定した結果である。

## 出力

`logs/wesad/compare_source_tent_oftta/260704_151057_WESAD3class_MinimalProbe_GammaBeta_LRSensitivity_260704/`

- `minimal_probe_gamma_beta_lr_sweep_macro_f1.png`
- `minimal_probe_gamma_beta_lr_sweep_f1_2.png`
- `minimal_probe_gamma_beta_lr_sweep_gamma_l2.png`
- `minimal_probe_gamma_beta_lr_sweep_beta_l2.png`
- `minimal_probe_gamma_beta_lr_sweep_analysis.md`
- `minimal_probe_gamma_beta_lr_sweep_summary.csv`
- `minimal_probe_gamma_beta_lr_sweep_paired.csv`
