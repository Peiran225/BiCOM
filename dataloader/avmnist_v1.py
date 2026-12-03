"""Canonical AV-MNIST data adapter for ``avmnist_simplified_mask_v1``.

Unlike the legacy loader, validation is a stratified subset of official train
and the official test arrays are never opened while constructing train or
validation datasets.  Target-only datasets mmap exactly one raw modality.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from tasks.simplified_mask_bilevel import FusedBatch, TargetBatch


PROTOCOL_ID = "avmnist_simplified_mask_v1"
SPLIT_ID = "avmnist_official_train_stratified_seed999_v1"
NORMALISATION_POLICY = "paper_repo_div255_no_clip_v1"
LABELS = tuple(range(10))
EXPECTED_SIZES = {"train": 54_000, "validation": 6_000, "test": 10_000}
_VALID_SPLITS = frozenset(EXPECTED_SIZES)
_VALID_MODALITIES = frozenset(("audio", "visual"))


def stratified_membership(labels: np.ndarray, seed: int = 999) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    if labels.shape != (60_000,):
        raise ValueError("official train labels must have shape (60000,)")
    counts = np.bincount(labels.astype(np.int64), minlength=len(LABELS))
    exact = counts.astype(np.float64) * (6_000 / float(labels.size))
    allocation = np.floor(exact).astype(np.int64)
    remaining = 6_000 - int(allocation.sum())
    order = sorted(LABELS, key=lambda label: (-(exact[label] - allocation[label]), label))
    for label in order[:remaining]:
        allocation[label] += 1
    random_state = np.random.RandomState(int(seed))
    train_parts = []
    validation_parts = []
    for label in LABELS:
        indices = np.flatnonzero(labels == label).astype(np.int64, copy=False)
        shuffled = random_state.permutation(indices)
        count = int(allocation[label])
        validation_parts.append(shuffled[:count])
        train_parts.append(shuffled[count:])
    return (
        np.sort(np.concatenate(train_parts)).astype(np.int64, copy=False),
        np.sort(np.concatenate(validation_parts)).astype(np.int64, copy=False),
    )

def _read_sample_ids(path: Path) -> Tuple[str, ...]:
    with path.open("r", encoding="utf-8") as handle:
        return tuple(line.rstrip("\n") for line in handle)


class AVMNISTDataGate:
    """Validated view of the local data-gate manifest and split artifacts."""

    def __init__(self, data_root: str) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.artifact_dir = self.data_root / "protocol_v1"
        self.manifest_path = self.artifact_dir / "data_gate_manifest.json"
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)

    @property
    def split_id(self) -> str:
        return SPLIT_ID

    def indices(self, split: str) -> np.ndarray:
        split = self._normalise_split(split)
        path = self.artifact_dir / (split + "_indices.npy")
        values = np.load(str(path), allow_pickle=False)
        return values

    def sample_ids(self, split: str) -> Tuple[str, ...]:
        split = self._normalise_split(split)
        values = _read_sample_ids(self.artifact_dir / (split + "_sample_ids.txt"))
        return values

    def source_paths(self, split: str) -> Mapping[str, Path]:
        split = self._normalise_split(split)
        suffix = "train" if split in ("train", "validation") else "test"
        return {
            "audio": self.data_root / "audio" / (suffix + "_data.npy"),
            "visual": self.data_root / "image" / (suffix + "_data.npy"),
            "labels": self.data_root / (suffix + "_labels.npy"),
        }

    @staticmethod
    def _normalise_split(split: str) -> str:
        value = str(split).lower()
        aliases = {"val": "validation", "valid": "validation", "dep": "validation"}
        value = aliases.get(value, value)
        if value not in _VALID_SPLITS:
            raise ValueError("split must be train, validation, or test")
        return value

class _AVMNISTSplitBase(Dataset):
    def __init__(self, gate: AVMNISTDataGate, split: str) -> None:
        self.gate = gate
        self.split = gate._normalise_split(split)
        self.indices = gate.indices(self.split)
        self.sample_ids = gate.sample_ids(self.split)
        paths = gate.source_paths(self.split)
        self.labels = np.load(str(paths["labels"]), mmap_mode="r", allow_pickle=False)

    def __len__(self) -> int:
        return int(self.indices.size)

    def _label_and_id(self, item: int) -> Tuple[torch.Tensor, str, int]:
        official_index = int(self.indices[item])
        label = torch.tensor(int(self.labels[official_index]), dtype=torch.long)
        return label, self.sample_ids[item], official_index

    @staticmethod
    def _normalise(values: np.ndarray) -> torch.Tensor:
        # np.array(copy=True) avoids a non-writable memmap tensor and makes the
        # float64 visual -> float32 cast explicit before the frozen /255 policy.
        output = np.array(values, dtype=np.float32, copy=True)
        output /= np.float32(255.0)
        return torch.from_numpy(output)


class AVMNISTFusedDataset(_AVMNISTSplitBase):
    """Outer/evaluation dataset that reads both paired raw modalities."""

    def __init__(self, gate: AVMNISTDataGate, split: str) -> None:
        super().__init__(gate, split)
        paths = gate.source_paths(self.split)
        self.audio = np.load(str(paths["audio"]), mmap_mode="r", allow_pickle=False)
        self.visual = np.load(str(paths["visual"]), mmap_mode="r", allow_pickle=False)

    def __getitem__(self, item: int) -> Mapping[str, Any]:
        label, sample_id, official_index = self._label_and_id(item)
        audio = self._normalise(self.audio[official_index]).unsqueeze(0)
        visual = self._normalise(self.visual[official_index].reshape(28, 28)).unsqueeze(0)
        return {
            "inputs": {"audio": audio, "visual": visual},
            "label": label,
            "sample_id": sample_id,
            "official_index": official_index,
        }


class AVMNISTTargetDataset(_AVMNISTSplitBase):
    """Inner dataset that opens and returns exactly one target raw modality."""

    def __init__(self, gate: AVMNISTDataGate, split: str, modality: str) -> None:
        super().__init__(gate, split)
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be audio or visual")
        self.modality = modality
        path = gate.source_paths(self.split)[modality]
        # Deliberately a single neutral field: this object has no attribute for
        # the non-target raw modality and cannot pass one through collate.
        self.target_values = np.load(str(path), mmap_mode="r", allow_pickle=False)

    def __getitem__(self, item: int) -> TargetBatch:
        label, sample_id, official_index = self._label_and_id(item)
        raw = self.target_values[official_index]
        if self.modality == "visual":
            raw = raw.reshape(28, 28)
        inputs = self._normalise(raw).unsqueeze(0)
        return TargetBatch(
            modality=self.modality,
            inputs=inputs,
            labels=label,
            sample_ids=sample_id,
            lengths=None,
        )


def collate_fused(items: Sequence[Mapping[str, Any]]) -> FusedBatch:
    inputs = {
        modality: torch.stack([item["inputs"][modality] for item in items])
        for modality in ("audio", "visual")
    }
    return FusedBatch(
        inputs=inputs,
        labels=torch.stack([item["label"] for item in items]),
        sample_ids=tuple(item["sample_id"] for item in items),
    )


def collate_target(items: Sequence[TargetBatch]) -> TargetBatch:
    return TargetBatch(
        modality=items[0].modality,
        inputs=torch.stack([item.inputs for item in items]),
        labels=torch.stack([item.labels for item in items]),
        sample_ids=tuple(item.sample_ids for item in items),
        lengths=None,
    )


__all__ = [
    "AVMNISTDataGate",
    "AVMNISTFusedDataset",
    "AVMNISTTargetDataset",
    "EXPECTED_SIZES",
    "LABELS",
    "NORMALISATION_POLICY",
    "PROTOCOL_ID",
    "SPLIT_ID",
    "collate_fused",
    "collate_target",
    "stratified_membership",
]
