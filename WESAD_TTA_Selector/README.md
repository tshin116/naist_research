# WESAD TTA Window Selector

This independent project evaluates whether a learned, person-difference-aware
window selector improves strict chronological online TTA. It reuses only the
WESAD preprocessing format and 1D-CNN definition from `../WESAD_TTA`; it does
not write to that project.

Run the synthetic validation first:

```bash
../.venv/bin/python -m unittest tests.test_selector_synthetic
```

Run the short functional smoke test before reporting any metric:

```bash
../.venv/bin/python run_selector_experiment.py \
  --config cfg/selector_wesad_3class_smoke.yaml \
  --target-subject S2 --selector-subject S3
```

Run one real fold, training an A-only source model, projector P, B-only
selector G, and C evaluation:

```bash
../.venv/bin/python run_selector_experiment.py --target-subject S2 --selector-subject S3
```

Run all outer folds using the configured B-selection rule:

```bash
../.venv/bin/python run_selector_experiment.py --all-folds
```

Artifacts are written below `logs/` and `checkpoints/`; each fold saves the
exact A/B/C split and source-checkpoint metadata.
