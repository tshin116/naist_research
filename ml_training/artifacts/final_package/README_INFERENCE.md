# Inference bundle
Load `best_model.pth` with `GestureCNN(**checkpoint["model_config"])`. Input is float32 `[1, 6, 60]`, channel order and normalization are in `inference_config.json` and `normalization.json`. Apply 60 Hz resampling and a causal 60-sample window before inference.
