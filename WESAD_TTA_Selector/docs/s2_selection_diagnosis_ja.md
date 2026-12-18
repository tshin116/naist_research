# S2 Window Selector 診断

## 目的と条件

過去の短縮出力で Norm、全窓更新、中心選択、提案 selector が同じ Macro-F1 となった理由を、
同一の A/B/C、初期checkpoint、64窓の時系列順stream、`online_inner_lr=1e-4`、選択率50%で
分解した。C=`S2`、B=`S3`、A=残り13名である。診断用短縮runは
`logs/selector_CS2_BS3_261126_120203/`、選択・更新・予測比較は同ディレクトリの
`selection_diagnosis/` に保存した。

旧 `0.4160` のrunはsource checkpoint名がepochを含まなかったため、後続runで同名の
checkpointが上書きされ、当時の重みを厳密には復元できない。現在はcheckpoint名に
`_e<source_epochs>` を含め、各runにも `source_model.pt` を保存する。従って本診断では
再構築可能な短縮runの値（Norm等は0.2827）を用いた。旧runと同じF1値そのものではなく、
「更新が次バッチの判定を変えなかった」という機構を検証したものである。

## 実測

| 観点 | 実測値 |
|---|---:|
| S2 online batch数 | 7 (64,64,64,64,64,64,40 windows) |
| Norm / full / z-center / selector-personal Macro-F1 | 0.2827 / 0.2827 / 0.2827 / 0.2827 |
| z-center と proposal の選択集合一致率（kに対する平均） | 0.8214 |
| proposal scoreのbatch内標準偏差平均 | 0.0330 |
| proposal scoreの一意値数 | 63--64 / batch |
| z-center と proposal の全424窓での予測不一致 | 0 |

提案Gのscoreは定数ではなく、stable tie breakだけで選ばれたわけではない。中心選択との
一致は平均26.3/32窓であり、異なる窓を更新に使っているbatchが存在する。

更新は全手法で7回発生した。平均1-step L2変化量は、fullが gamma=`1.15e-5`,
beta=`8.34e-6`、z-centerが gamma=`1.52e-5`, beta=`1.02e-5`、proposalが
gamma=`1.50e-5`, beta=`1.13e-5` であった。すなわち更新がゼロ、あるいは選択集合が
同一であることは同値の原因ではない。

Normとの比較では、更新直後の次batchにおけるproposalの平均絶対logit差は `1.66e-6`、
最大差は `5.23e-6` であり、全batchの最大差も `9.75e-5` に留まった。fullおよびz-centerも
同程度で、Normとの予測クラス不一致は全424窓で0だった。したがって、この設定で同じ
Macro-F1になる直接の理由は、BN affine更新によるlogit変化が分類境界を越えなかったためである。

## 設計確認

- 全窓BN: `selector/core.py:evaluate_online` は各batchに対して1回だけ
  `model(x, return_feature=True)` を呼び、その全窓のentropyから選択maskを作る。選択窓だけの
  forwardは存在しない。`test_predicts_all_windows_updates_bn_affine_only_and_is_future_label_causal`
  は全batchの adapted forward回数が1であることを確認する。
- Support/Queryとmeta勾配: `selector_episode_starts` は Support/Queryのspanを連結して作り、
  WESAD処理は `data_processing/wesad.py:64--67` の非重複5秒窓を使う。
  `test_support_query_episodes_are_chronological_and_disjoint` がepisode内・episode間のindex非重複を
  確認する。`test_meta_gradient_is_finite_and_nonzero` は `selector_balance_weight=0` で有限かつ
  非ゼロのGへのmeta勾配を確認する。
- オンライン性: `evaluate_online` は距離を `history_z.append(z)` より前に算出し、更新前logitを
  先に保存する。上記future-causality testでは未来batchのラベルと入力波形を置換しても最初の
  batchのscore選択、logit、予測が不変であることを確認する。

## 正式1 fold

正式config（A source/P/G epoch=`20/20/30`）のC=`S2`, B=`S3`出力は
`logs/selector_CS2_BS3_261126_124143/summary.csv` にある。Source=`0.2379`、Norm=`0.4117`、
full/random/low-entropy/h-IQR/z-center/entropy-only selector/proposal/continuous selectorはすべて
`0.4117` だった。この1 foldは、selectorの性能仮説を支持も否定もしない。全15foldでの
被験者等重み集約と、更新率・選択率を事前固定した比較が必要である。

## 再現コマンド

```bash
cd /home/shinsaku-t/work/naist_reserch/WESAD_TTA_Selector
../.venv/bin/python -m unittest tests.test_selector_synthetic
../.venv/bin/python run_selector_experiment.py \
  --config cfg/selector_wesad_3class_s2_diagnostic.yaml \
  --target-subject S2 --selector-subject S3
../.venv/bin/python scripts/diagnose_s2_selection.py \
  --fold-dir logs/selector_CS2_BS3_261126_120203
../.venv/bin/python run_selector_experiment.py --target-subject S2 --selector-subject S3
```
