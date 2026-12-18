# Repository Guidelines

## Project Structure & Module Organization

The active research project is `WESAD_TTA/`. Core model code lives in `WESAD_TTA/models/`, dataset loaders and preprocessing in `data_processing/`, and test-time adaptation methods in `TTA/adapt_algorithm/`. Experiment settings are split between `cfg/dataset/*.yaml` and `cfg/algorithm/*.yaml`; reproducible entry points are under `scripts/{wesad,case,emowear}/`. Generated comparisons belong in `logs/`, while checkpoints use the `ckpt*` directories. Top-level directories such as `OFTTA/`, `tent/`, and `RoTTA/` are reference implementations, not the primary codebase.

## Build, Test, and Development Commands

Work from the main project directory:

```bash
cd WESAD_TTA
python train_fixed_loso.py --help
python compare_source_tent_oftta.py --help
bash scripts/wesad/train_fixed_loso_wesad_3class.sh
python -m py_compile TTA/adapt_algorithm/oftta.py
```

Use the repository virtual environment when available: `../.venv/bin/python`. Training scripts build fixed LOSO source checkpoints; `compare_source_tent_oftta.py` evaluates Source and TTA methods from YAML-driven settings. There is no central automated test suite, so run a subject-level smoke comparison before a full experiment.

## Coding Style & Naming Conventions

Use Python with four-space indentation and PEP 8 naming: `snake_case` for functions, files, and configuration keys; `PascalCase` for classes. Keep adaptation-specific logic in one module and shared binary/multiclass conversions in `TTA/adapt_algorithm/common.py`. Preserve established argument names such as `label_mode`, `num_classes`, and `tta_steps`. Add concise docstrings where state updates or TTA behavior are not obvious. No formatter is enforced; avoid unrelated formatting churn.

## Testing Guidelines

For changed Python files, run `python -m py_compile <file>` and a minimal forward pass where practical. For algorithm changes, compare at least one target subject and inspect the generated CSV plus diagnostics under `logs/<dataset>/compare_source_tent_oftta/`. Cover both binary and 3-class paths when changing logit conversion or classifier adaptation.

## Commit & Pull Request Guidelines

Recent commits use short imperative subjects, for example `Add EMA-Tent gate diagnostics` or `Update workspace README`. Keep each commit focused and do not commit raw datasets, virtual environments, caches, or incidental large logs. Pull requests should state the dataset/task, configuration files, subjects tested, and metric impact. Link relevant issues and include plots or result-table excerpts when behavior or reported performance changes.

## Data & Configuration

Dataset locations are controlled by `cfg/dataset/`. Never embed machine-specific absolute paths or commit raw WESAD, CASE, or EmoWear data. Treat checkpoints and experiment outputs as large artifacts and include only intentional, reproducible results.
