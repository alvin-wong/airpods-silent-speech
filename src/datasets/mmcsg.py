"""Utterance-level MMCSG inertial sensor dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from src.datasets.base import IMUDataset


class UtterancesDataset(IMUDataset):
    def __init__(
        self, 
        utterances_path=None, 
        data_dir=None,
        split="train",
        hz=50,
        split_seed=42,
    ):
        if hz <= 0:
            raise ValueError("hz must be positive")
        self.hz = hz
        dataset_dir = Path(__file__).resolve().parents[2] / "data" / "MMCSG-dataset"
        if utterances_path is None:
            utterances_path = dataset_dir / "utterances.csv"
        if data_dir is None:
            data_dir = dataset_dir / "MMCSG"

        self.data_dir = Path(data_dir)
        manifest = pd.read_csv(utterances_path)
        manifest["split"] = manifest["new_split"]
        self.data_config = {
            "data_dir": str(self.data_dir.resolve()),
            "utterances_path": str(Path(utterances_path).resolve()),
            "hz": hz, "split_by": "new_split",
        }
        # MMCSG uses its existing split assignments; split_seed does not alter them.
        self.initialize_manifest(manifest, split)

    def __getitem__(self, index):
        metadata = self.utterances.iloc[index].to_dict()
        start = int(metadata["start_sample"])
        end = int(metadata["end_sample"])
        split = metadata["original_split"]
        recording_id = metadata["recording_id"]

        sensors = {}
        for sensor in ("accelerometer", "gyroscope"):
            path = self.data_dir / sensor / split / f"{recording_id}.npy"
            recording = np.load(path, mmap_mode="r", allow_pickle=False)
            segment = np.array(recording[start:end], dtype=np.float32, copy=True)
            segment = resample_poly(segment, up=self.hz, down=1000, axis=0)
            sensors[sensor] = torch.from_numpy(segment)

        metadata["imu_length"] = sensors["accelerometer"].shape[0]

        return {**sensors, "metadata": metadata}

