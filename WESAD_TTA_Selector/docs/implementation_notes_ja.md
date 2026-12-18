# Window Selector 実装メモ

## 分割

外側評価対象を C、selector 学習用の疑似新規被験者を B、残りを A とする。
`run_selector_experiment.py` は source checkpoint に A/B/C、source epoch、window 制限を保存し、完全一致しない checkpoint を再利用しない。

## 更新規則

各 C バッチでは予測を先に確定する。更新のための損失は同じ forward の窓別
entropy に選択マスクを掛けて作る。Conv/Linear と BN running buffer は更新せず、
BN gamma/beta だけを一回更新する。`BatchNorm1d.momentum=0` により train-mode の
current-batch statistics は使うが running statistics は書き換えない。

## Smoke 実行

`cfg/selector_wesad_3class_smoke.yaml` は各被験者12窓、source 1 epoch の機能検証用である。
その値は主実験に使わない。`C=S2, B=S3` の完走出力は
`logs/selector_CS2_BS3_261126_092424/` にあり、A は13名である。
source/Norm/更新法の Macro-F1 はそれぞれ 0.3531/0.4974/0.4974 であった。
2バッチのため、最後のバッチ後の更新は評価に反映されず、選択法間の性能差を
検証する条件にはならない。

## 実データ 1 fold 実行

各被験者の全窓を用い、`C=S2, B=S3` を完走した。出力は
`logs/selector_CS2_BS3_261126_093130/` にある。A は
`S4`--`S17` のうち `S2`, `S3`, `S12` を除く13名である。Source の Macro-F1 は
0.3471、current-batch BN を用いる Norm は 0.4160 であった。初期値
`online_inner_lr=1e-4` の全窓更新、各選択法、および連続重み評価はいずれも
0.4160 であり、この1 foldでは選択による追加改善は観測されなかった。

ただし、この実行の保存設定は source/P/G の学習 epoch が順に `1/2/2` の短縮設定で
あり、正式configの `20/20/30` ではない。この数値は全窓の実データ経路が完走することの
動作確認であり、提案仮説の結論には用いない。正式設定での全15 foldの被験者等重み集約と
比較法間の差分評価が必要である。
