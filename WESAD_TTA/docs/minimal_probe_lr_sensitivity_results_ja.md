# Minimal Memory Probe: Learning-Rate Sensitivity

## 目的

WESAD 3-classで、BN affine更新に使うバッチ構成の効果が更新強度によって
変化するかを確認した。性能差が生じる設定を事後選択せず、次の学習率を事前に
固定して全て報告する。

```text
tent_lr = 1e-4, 5e-4, 1e-3, 2e-3
probe_update_steps = 1
```

全条件で、BN統計はOP-BN Mixing Smoothed、更新対象はBN gammaのみ、lossは
sample entropy、online順序はpredict-then-adaptである。CurrentとReplayの唯一の
意図した違いは、entropy updateに使うバッチの構成である。

## 結果

| LR | OP-BN | Current Macro-F1 | Replay Macro-F1 | Replay - Current | Current F1-2 | Replay F1-2 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (更新なし) | 0.616883 | - | - | - | 0.336339 | - |
| 0.0001 | - | 0.617030 | 0.617030 | +0.000000 | 0.336624 | 0.336624 |
| 0.0005 | - | 0.616504 | 0.616372 | -0.000132 | 0.335149 | 0.335149 |
| 0.001 | - | 0.615231 | 0.614807 | -0.000423 | 0.331981 | 0.331690 |
| 0.002 | - | 0.611416 | 0.611749 | +0.000334 | 0.324666 | 0.324688 |

| LR | Current gamma L2 | Replay gamma L2 | Win/Tie/Loss | Wilcoxon p |
|---:|---:|---:|---:|---:|
| 0.0001 | 0.006928 | 0.007278 | 0/15/0 | 1.000 |
| 0.0005 | 0.034627 | 0.036365 | 0/14/1 | 0.317 |
| 0.001 | 0.069216 | 0.072680 | 0/12/3 | 0.109 |
| 0.002 | 0.138234 | 0.145157 | 2/11/2 | 1.000 |

## 解釈

1. 学習率を20倍にすると、最終gamma L2は約20倍になった。したがって、
   「更新が小さすぎて何も確認できなかった」だけではない。
2. それでもCurrentとBalanced ReplayのMacro-F1差は最大でも`0.000423`で、
   いずれの学習率でも有意差はなかった。
3. 学習率を上げるほど両プローブのMacro-F1とclass-2 F1は低下した。
4. 疑似クラス均衡化は更新バッチ構成を変えるが、このOP-BN Smoothed、
   one-step、gamma-only、entropy-only条件では性能改善に結び付かない。
5. 以前の強いMemory Gamma実験の改善は、replay単独ではなく、複数step、
   diversity loss、異なる更新タイミングなどとの組合せによる可能性がある。

本結果は、balanced replayの一般的な無効性を示すものではない。主張可能なのは、
統制した最小プローブでは、学習率を上げても更新バッチ構成だけの効果を確認できず、
過度な更新はむしろ性能を低下させた、という範囲である。

## 一次ファイル

Result directory:

`logs/wesad/compare_source_tent_oftta/260704_150350_WESAD3class_MinimalProbe_LRSensitivity_260704/`

- `minimal_probe_lr_sweep_analysis.md`
- `minimal_probe_lr_sweep_summary.csv`
- `minimal_probe_lr_sweep_paired.csv`
- `minimal_probe_lr_sweep_macro_f1.png`
- `minimal_probe_lr_sweep_f1_2.png`
- `minimal_probe_lr_sweep_gamma_l2.png`
- `source_tent_oftta_comparison.csv`
- `ema_tent_batch_diagnostics.csv`
