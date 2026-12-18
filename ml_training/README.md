# Fishing gesture PyTorch training

This package trains a 6-channel PyTorch 1D-CNN for `still`, `cast`, `reel`, `pull`, and `ignore`. `rest` maps to `still`; `too_wild` is excluded. Heart rate is never used.

The CSV files remain in `../M1GP/dataset`; this location is configured in `configs/default.yaml`. Use the environment already provisioned on the server; do not reinstall PyTorch without checking its CUDA build.

Run these commands from `ml_training`:

```bash
../.venv/bin/python scripts/inspect_dataset.py
../.venv/bin/python scripts/preprocess_dataset.py
../.venv/bin/python scripts/train.py --sanity-check
../.venv/bin/python scripts/train.py
../.venv/bin/python scripts/evaluate.py
../.venv/bin/python scripts/predict.py ../M1GP/dataset/collection_hida_session_20260709_200552.csv
../.venv/bin/python scripts/package_artifacts.py
```

Inputs are normalized float32 tensors `[batch, 6, 60]`, ordered `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`; mean/std come only from the train split and are saved in `artifacts/normalization.json`. Checkpoints contain model configuration, label map, normalization, split manifest, class weights, seed, and PyTorch version. Copy `artifacts/final_package/` or `artifacts/fishing_gesture_model_package.zip` to another machine.

Known limitations: the current seven users each have one session, so the participant-exclusive validation/test metrics have only one person each. CUDA availability depends on the host's WSL/NVIDIA runtime.
