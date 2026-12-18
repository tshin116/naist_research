"""Strict-online CASE stream construction, independent from WESAD_TTA caches."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter
from sklearn.preprocessing import MinMaxScaler


CHANNELS = ["ecg", "bvp", "gsr", "rsp", "temp", "emg_zygo", "emg_coru", "emg_trap"]
LABEL = {"arousal": "axis1", "valence": "axis2"}


def subjects(dataset_dir: str) -> list[str]:
    return sorted([f"S{int(p.name.split('_')[0][3:])}" for p in (Path(dataset_dir) / "annotations").glob("sub*_joystick.txt")], key=lambda x: int(x[1:]))


def _active_ranges(annotation):
    active = ~((annotation.axis1 == 0) & (annotation.axis2 == 0))
    groups = (active != active.shift(fill_value=False)).cumsum()
    return [(int(group.index[0]), int(group.index[-1])) for _, group in annotation[active].groupby(groups[active])]


def _clip_filter_downsample(raw: np.ndarray, initial_raw: np.ndarray) -> np.ndarray:
    """Use first calibration interval only for clipping thresholds; no future target statistics."""
    low, high = np.quantile(initial_raw, [0.03, 0.97])
    clipped = np.clip(raw, low, high)
    b, a = butter(3, 10 / 500.0, btype="low")
    return lfilter(b, a, clipped)[::20].astype(np.float32)  # 1000 -> 50 Hz


def load_subject(dataset_dir: str, subject: str, task: str, calibration_windows: int = 64, window_size: int = 500, stride: int = 250):
    """Return chronological active-only CASE windows and post-hoc stream metadata.

    Input clipping and MinMax normalization are fitted once from the first
    calibration_windows windows. Annotation values define benchmark labels only.
    """
    number = int(subject[1:]); root = Path(dataset_dir)
    ann = pd.read_csv(root / "annotations" / f"sub{number}_joystick.txt", sep="\t", header=None, names=["time", "axis1", "axis2"])
    phy = pd.read_csv(root / "physiological" / f"sub{number}_DAQ.txt", sep="\t", header=None, names=["time", *CHANNELS])
    ranges = _active_ranges(ann)
    active_ann, active_phy, boundary_times = [], [], []
    for video_index, (begin, end) in enumerate(ranges):
        part = ann.iloc[begin:end + 1]
        left = (phy.time - part.iloc[0].time).abs().idxmin(); right = (phy.time - part.iloc[-1].time).abs().idxmin()
        active_ann.append(part); active_phy.append((video_index, phy.iloc[left:right + 1]))
        boundary_times.append(float(part.iloc[0].time))
    labels = pd.concat(active_ann, ignore_index=True)[LABEL[task]].to_numpy(np.float32)
    threshold = float(labels.mean())
    # Each signal is concatenated in active chronological order. The calibration raw
    # segment is strictly the beginning of that chronological stream.
    raw_signals = [np.concatenate([segment[column].to_numpy(np.float32) for _, segment in active_phy]) for column in CHANNELS]
    # Last sample of the first N overlapping windows: (N-1)*stride + window.
    calibration_raw = max(1, int(((calibration_windows - 1) * stride + window_size) * 20))
    signals = [_clip_filter_downsample(signal, signal[:calibration_raw]) for signal in raw_signals]
    length = min(map(len, signals)); signals = [signal[:length] for signal in signals]
    x, y, video_ids, starts = [], [], [], []
    # Map resampled signal times to labels at 20 Hz as in the existing CASE pipeline.
    active_seconds = np.concatenate([part.time.to_numpy(np.float64) for part in active_ann])
    video_sample_starts = np.cumsum([0] + [len(segment) // 20 for _, segment in active_phy[:-1]])
    for start in range(0, length - window_size + 1, stride):
        label_start = int(start * 20 // 50); label_end = label_start + 10 * 20
        if label_end > len(labels): break
        x.append(np.stack([signal[start:start + window_size] for signal in signals], axis=-1))
        y.append(int(labels[label_start:label_end].mean() > threshold))
        mid = start + window_size // 2
        video_ids.append(int(np.searchsorted(video_sample_starts[1:], mid, side="right")))
        starts.append(start)
    x = np.asarray(x, dtype=np.float32); y = np.asarray(y, dtype=np.int64)
    calibration = x[:max(1, min(calibration_windows, len(x)))].reshape(-1, len(CHANNELS))
    scaler = MinMaxScaler().fit(calibration)
    x = scaler.transform(x.reshape(-1, len(CHANNELS))).reshape(x.shape).astype(np.float32)
    return {"X": x, "y": y, "video_id": np.asarray(video_ids), "start": np.asarray(starts), "label_threshold_posthoc": threshold,
            "video_count": len(ranges), "active_duration_s": float(length / 50), "annotation_time_first_last": (float(active_seconds[0]), float(active_seconds[-1]))}


def load_all(cfg: SimpleNamespace):
    return {subject: load_subject(cfg.dataset_dir, subject, cfg.task, cfg.calibration_windows, cfg.window_size, cfg.stride_size) for subject in subjects(cfg.dataset_dir)}
