"""AirPods utterances aligned by absolute timestamps to flashcard SQLite visits.

The CSV clock is Unix nanoseconds; card_views uses Unix milliseconds. Card
view intervals are prompt windows, not forced-aligned speech boundaries.
Splits hold out whole Sensor Logger recordings (70/15/15, rounded to groups).
The current collection has one patient, so these are session-held-out splits.
"""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import torch
from src.datasets.base import IMUDataset


class DataCollectionDataset(IMUDataset):
    def __init__(self, data_dir=None, split="train", hz=50, split_seed=42,
                 max_gap_seconds=0.1):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        if hz <= 0 or max_gap_seconds <= 0:
            raise ValueError("hz and max_gap_seconds must be positive")
        self.hz = hz
        self.split_seed = split_seed
        self.max_gap_seconds = max_gap_seconds
        self.data_dir = (Path(data_dir) if data_dir is not None else
                         Path(__file__).resolve().parents[2] / "data" / "data_collection")
        self.acc_columns = [f"acceleration{axis}" for axis in "XYZ"]
        self.gyro_columns = [f"rotationRate{axis}" for axis in "XYZ"]
        sensors = pd.read_csv(
            self.data_dir / "Headphone.csv",
            usecols=["time", "source_recording", *self.acc_columns, *self.gyro_columns],
        )
        self.recordings = {}
        for recording_id, frame in sensors.groupby("source_recording", sort=True):
            frame = frame.sort_values("time")
            if frame["time"].duplicated().any():
                raise ValueError(f"Duplicate sensor timestamps in {recording_id}")
            values = frame[self.acc_columns + self.gyro_columns].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite sensor values in {recording_id}")
            self.recordings[recording_id] = (frame["time"].to_numpy(dtype=np.int64), values)

        database = (self.data_dir / "patients.sqlite3").resolve()
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
            visits = pd.read_sql_query("SELECT * FROM card_views ORDER BY id", connection)

        rows, excluded = [], []
        for visit in visits.to_dict("records"):
            start = int(visit["started_unix_ms"]) * 1_000_000
            end = int(visit["ended_unix_ms"]) * 1_000_000
            text = str(visit["utterance"] or "").strip()
            reason = "no sensor recording fully covers the interval"
            if end <= start or not text:
                excluded.append({**visit, "reason": "empty text or nonpositive duration"})
                continue
            matches = []
            for recording_id, (times, values) in self.recordings.items():
                if len(times) < 2 or start < times[0] or end > times[-1]:
                    continue
                left = max(0, int(np.searchsorted(times, start, side="right")) - 1)
                right = int(np.searchsorted(times, end, side="left")) + 1
                if np.any(np.diff(times[left:right]) > max_gap_seconds * 1e9):
                    reason = "sensor gap exceeds max_gap_seconds"
                    continue
                length = int(np.ceil((end - start) / 1e9 * hz))
                words = text.lower().split()
                minimum_ctc_length = len(words) + sum(a == b for a, b in zip(words, words[1:]))
                if length < minimum_ctc_length:
                    reason = "too few resampled timesteps for CTC target"
                    continue
                matches.append({
                    **visit, "text": text, "source_recording": recording_id,
                    "imu_length": length, "start_ns": start, "end_ns": end,
                    "sensor_start": left, "sensor_end": right,
                })
            if len(matches) > 1:
                raise ValueError(f"Multiple sensor recordings match card view {visit['id']}")
            if matches:
                rows.append(matches[0])
            else:
                excluded.append({**visit, "reason": reason})

        if not rows:
            raise ValueError("No flashcard visits align with complete sensor intervals")
        all_utterances = pd.DataFrame(rows)
        groups = sorted(all_utterances["source_recording"].unique())
        if len(groups) < 3:
            raise ValueError("At least three sensor recordings are needed for session-held-out splits")
        groups = np.random.default_rng(split_seed).permutation(groups).tolist()
        holdout_count = max(1, int(round(len(groups) * 0.15)))
        group_splits = {group: ("test" if i < holdout_count else
                               "val" if i < 2 * holdout_count else "train")
                        for i, group in enumerate(groups)}
        all_utterances["split"] = all_utterances["source_recording"].map(group_splits)
        self.data_config = {
            "data_dir": str(self.data_dir.resolve()), "hz": hz,
            "split_by": "source_recording", "split_seed": split_seed,
            "max_gap_seconds": max_gap_seconds,
        }
        self.initialize_manifest(all_utterances, split, pd.DataFrame(excluded, columns=[*visits.columns, "reason"]))

    def __getitem__(self, index):
        metadata = self.utterances.iloc[index].to_dict()
        times, values = self.recordings[metadata["source_recording"]]
        start, end = metadata["sensor_start"], metadata["sensor_end"]
        # Subtract before converting to float to preserve subsecond precision.
        sample_times = (times[start:end] - metadata["start_ns"]) / 1e9
        target_times = np.arange(metadata["imu_length"]) / self.hz
        segment = np.column_stack([
            np.interp(target_times, sample_times, channel)
            for channel in values[start:end].T
        ]).astype(np.float32)
        return {
            "accelerometer": torch.from_numpy(segment[:, :3].copy()),
            "gyroscope": torch.from_numpy(segment[:, 3:].copy()),
            "metadata": metadata,
        }

