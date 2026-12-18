# 新環境のCodex向け復元プロンプト

以下を新しいCodexセッションへそのまま渡してください。

---

`naist_research` の研究環境を復元してください。まず `/workspace/naist_research`（適宜読み替え）へ以下を配置します。

1. GitHub clone: `https://github.com/tshin116/naist_research.git`
2. Google Driveから取得した `naist_research_non_dataset_migration_20261218.zip` をclone先へ展開する。
3. データセットはアーカイブに含まれない。以下を既存設定の相対パスに配置する。
   - WESAD: `self_learning_wesad/WESAD/`
   - CASE: `Personalized_Affective_Computing/archives/Case/`
   - 必要ならEmoWearの既存dataset configが指すパス

移行スナップショット `caed54b` がGitHub clone内に存在しない場合は、ZIPに同梱した
`migration_snapshot_caed54b.patch` を、移行元ブランチの基点へ次で適用する。

```bash
git am migration_snapshot_caed54b.patch
```

復元後、次を実行して状態を確認してください。

```bash
cd /workspace/naist_research
git status --short
git branch --show-current
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

主プロジェクトは `WESAD_TTA/`、Window SelectorのWESAD実験は `WESAD_TTA_Selector/`、CASE Selector実験は `WellComp_CASE_TTA_Selector/` です。既存の結果やcheckpointを上書きしないこと。各プロジェクト内の `AGENTS.md` があれば最初に読むこと。

外部参照実装が必要になった場合は、元remoteから別途cloneする。特に `OFTTA/`、`tent/`、`RoTTA/`、`NOTE/`、`DELTA/`、`DUA/`、`RealisticTTA/`、`pytorch-classification/`、`wesad/` は参照実装であり、主コードを変更する前に既存の説明・commit状態を確認する。

現時点の重要事項:

- 親Git remoteは `origin = https://github.com/tshin116/naist_research.git`、作業branchは移行時のcommitを確認すること。
- GitHubにはコード、config、docs、分析スクリプトを保存する。大容量checkpoint・ログ・生成図はDrive ZIPに保存される。
- CASE Selectorの実験は `WellComp_CASE_TTA_Selector/` にあり、`logs/` 以下の既存評価結果は再実行前に確認する。
- データセットをGitへ追加しない。`.venv*`、raw data、cache、ZIPもGitへ追加しない。

最初に次を報告してください: 現在branch/commit、Drive ZIP展開の有無、必要データセットの有無、各主実験ディレクトリの存在、`git status --short` の要約。以後は既存成果物を保持したまま作業すること。

---

## Driveアーカイブの内容

このアーカイブはデータセット、仮想環境、Git内部情報を含みません。主に以下を含みます。

- `WESAD_TTA/` のコード、docs、configs、checkpoints、logs、figures（`data/` を除く）
- `WESAD_TTA_Selector/` と `WellComp_CASE_TTA_Selector/` のコード、checkpoint、logs、docs
- `ml_training/` のコード、config、artifacts、outputs（`data/` とLabel Studio媒体を除く）
- `M1GP/` と `model_artifacts/` の非データ成果物

