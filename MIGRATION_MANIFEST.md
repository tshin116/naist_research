# Migration Manifest (2026-12-18)

## Git repository

- Remote: `https://github.com/tshin116/naist_research.git`
- Working branch: `ema-tent-gate-diagnostics`
- Local migration snapshot: `c5e9c95 Preserve TTA research code and migration instructions`
- The snapshot patch `migration_commit_c5e9c95.patch` is inside the Drive
  archive. Apply it after cloning if this commit is not yet present remotely.
- This repository stores source code, configuration, documentation, and small
  reproducibility metadata. Large generated artifacts are excluded from Git.

## Google Drive archive

- File: `naist_research_non_dataset_migration_20261218.zip`
- SHA-256: see the sidecar file
  `naist_research_non_dataset_migration_20261218.zip.sha256` distributed with
  the archive.
- Archive size: approximately 605 MB; verify the downloaded size and SHA-256
  sidecar before extraction.
- Integrity check: `unzip -tq naist_research_non_dataset_migration_20261218.zip`

The archive contains non-dataset workspace artifacts, including experiment logs,
checkpoints, generated figures, and code not suitable for Git because of size.
It is intentionally ignored by Git.

## Deliberately excluded

- Raw WESAD, CASE, EmoWear, and reference-implementation datasets.
- Dataset bundles and raw-data directories, including `self_learning_wesad/`,
  `case_dataset/`, `WESAD_TTA/data/`, and dataset directories below reference
  implementations.
- Python virtual environments, Git metadata, Python caches, and prior data
  tarballs.

## Restore order

1. Clone the Git repository and check out the documented branch/commit.
2. Place this ZIP in the clone root and run `unzip -q <archive>`.
3. Restore raw datasets separately in the locations specified by each dataset
   YAML file.
4. Follow `MIGRATION_RESTORE_PROMPT.md` for environment validation and the
   next Codex session.

## Nested reference repositories

The workspace contains nested Git repositories/reference implementations such
as `OFTTA`, `tent`, `DELTA`, `DUA`, `NOTE`, `RoTTA`, and `wesad`. Their own
Git histories are not folded into the root repository. The migration archive
contains their working files (except raw data); clone their upstream/remotes
separately if their history or submodule semantics are needed.
