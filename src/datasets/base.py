"""Common split views, vocabulary, and batches for utterance-level IMU data."""

from copy import copy

import pandas as pd
import torch
from torch.utils.data import Dataset


class IMUDataset(Dataset):
    """Subclasses load sensors and pass a manifest with text/split columns.

    Subclasses implement __getitem__ and expose JSON-serializable data_config.
    All split views share sensor storage and a vocabulary built on training text.
    """

    def initialize_manifest(self, manifest, split, excluded=None):
        self.manifest = manifest.reset_index(drop=True).copy()
        self.manifest["sample_id"] = self.manifest.index
        self.excluded = (pd.DataFrame(columns=["reason"]) if excluded is None else excluded)
        training_texts = self.manifest.loc[self.manifest["split"] == "train", "text"]
        self.id_to_word = ["<blank>", "<unk>"] + sorted({
            word for text in training_texts for word in text.lower().split()
        })
        self.word_to_id = {word: i for i, word in enumerate(self.id_to_word)}
        self.vocab_size = len(self.id_to_word)
        self.utterances = self.for_split(split).utterances

    def for_split(self, split, max_samples=None):
        """Create an independent row selection without reloading sensor data."""
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_samples must be positive")
        dataset = copy(self)
        rows = self.manifest.loc[self.manifest["split"] == split]
        dataset.utterances = rows.iloc[:max_samples].reset_index(drop=True).copy()
        return dataset

    def encode_text(self, text):
        return torch.tensor([self.word_to_id.get(word, 1) for word in text.lower().split()],
                            dtype=torch.long)

    def __len__(self):
        return len(self.utterances)

    @staticmethod
    def collate_fn(batch):
        return {
            sensor: torch.nn.utils.rnn.pad_sequence(
                [item[sensor] for item in batch], batch_first=True,
            ) for sensor in ("accelerometer", "gyroscope")
        } | {"metadata": [item["metadata"] for item in batch]}
