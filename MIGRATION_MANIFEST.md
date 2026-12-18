# Migration Manifest (2026-12-18)

## Git repository

- Remote: `https://github.com/tshin116/naist_research.git`
- Working branch: `ema-tent-gate-diagnostics`
- This repository stores source code, configuration, documentation, and small
  reproducibility metadata. Large generated artifacts are excluded from Git.

## Google Drive archive

- File: `naist_research_non_dataset_migration_20261218.zip`
- SHA-256: `ebe8dcefb6a370dcc31d032643803954766fcfca0838344d2911946a4b5aae8c`
- Archive size: 594 MB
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
