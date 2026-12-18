# Source checkpoint preprocessing specification

This specification applies to `ml_training/checkpoints/best_model.pth` (epoch 8), not to later quality-filtered or strict-LOSO runs.

## CSV and timestamps

- Timestamp column: `sensorTimestampNanos`; unit: nanoseconds.
- Conversion: `timestamp_seconds = sensorTimestampNanos / 1e9`.
- Required source columns: `accX`, `accY`, `accZ`, `gyroX`, `gyroY`, `gyroZ`, `label`, `participantName`, `sessionId`.
- Rows are sorted by timestamp and duplicate timestamps are dropped, retaining the first row. Non-finite rows are dropped before resampling.
- No extrapolation is performed: the grid starts at the first retained timestamp and ends at the last retained timestamp.

The Android CSV is an acceleration-timestamped record paired with the newest gyro reading held by the phone at that point. Compatibility takes priority: Android should retain this effective event-pairing convention. Independently timestamping and interpolating acceleration and gyro can be a later experiment, but must not silently replace this source-compatible path.

## Labels

`rest` and `idle` map to `still`. `none`, `other`, and `unknown` map to `ignore`. `ignore` and `too_wild` are not model classes; any window whose majority label is not one of `still/cast/reel/pull` is excluded.

## 60 Hz resampling

For each participant/session independently, the target grid is:

`np.arange(first_timestamp, last_timestamp + (1 / 60) / 2, 1 / 60)`.

Each of the six sensor channels is linearly interpolated with `np.interp`. Labels are not interpolated: each grid point receives the preceding source row (`searchsorted(..., side="right") - 1`). A source timestamp gap of at least 0.5 seconds marks all grid points strictly inside that gap invalid. Any window containing an invalid grid point is discarded.

## Causal windows

- Input order: `accX, accY, accZ, gyroX, gyroY, gyroZ`.
- Input tensor: float32 `[channels, samples] = [6, 60]`.
- Window end index advances as `range(60, len(resampled) + 1, 6)`.
- A window is the 60 samples ending at that index; it is causal (no future samples), includes both first and final selected grid samples, and spans 59/60 seconds between endpoint timestamps.
- Majority label purity must be at least 0.8. Windows containing invalid gaps, excluded labels, NaN, or infinity are discarded.

## Normalization

Use only `normalization.json` in this directory. For each channel:

`normalized = (raw - mean) / std`.

Use float32 and epsilon `1e-8` only as a defensive denominator floor. Do not recompute mean/std on the Android user or use the later external normalization file.
