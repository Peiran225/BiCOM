"""Audited target-only CMU-MOSI adapter for the unified v1 protocol.

The material audit converts MultiBench's right-aligned 300-d GloVe and 74-d
COVAREP sequences into per-split, per-modality float32 NPY files.  Valid rows
are compacted to the prefix and all rows after ``length`` are literal zero.
Target-only datasets open exactly one modality file, so an inner text batch
cannot read COVAREP and an inner audio batch cannot read GloVe.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from tasks.simplified_mask_bilevel import FusedBatch, TargetBatch


PROTOCOL_ID = "cmu_mosi_simplified_mask_v1"
SPLIT_ID = "cmu_mosi_sdk_official_ids_v1"
PREPROCESSING_POLICY = "cmu_mosi_multibench_glove_covarep_left_compact_v1"
MODALITY_ORDER = ("text", "audio")
SOURCE_FEATURE_DIMS = {"text": 300, "audio": 74}
LABELS = (0, 1)
CLASS_MAP = {"negative": 0, "nonnegative": 1}
EXPECTED_SIZES = {"train": 1283, "validation": 214, "test": 686}
MAX_LENGTH = 50
_VALID_MODALITIES = frozenset(MODALITY_ORDER)


def _normalise_split(split: str) -> str:
    value = {"val": "validation", "valid": "validation", "dep": "validation"}.get(
        str(split).lower(), str(split).lower()
    )
    if value not in EXPECTED_SIZES:
        raise ValueError("split must be train, validation, or test")
    return value


def _read_tsv(path: Path) -> Tuple[Mapping[str, str], ...]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle, delimiter="\t"))


class CMUMOSIDataGate:
    """Paths for the prepared official CMU-MOSI folds."""

    def __init__(self, data_root: str) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.artifact_dir = self.data_root / "prepared_v1"

    @property
    def split_id(self) -> str:
        return SPLIT_ID

    def manifest_path_for(self, split: str) -> Path:
        return self.artifact_dir / (_normalise_split(split) + ".tsv")

    def feature_path_for(self, split: str, modality: str) -> Path:
        split = _normalise_split(split)
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("CMU-MOSI modality must be text or audio")
        return self.artifact_dir / "{}_{}.npy".format(split, modality)

    def records(self, split: str) -> Tuple[Mapping[str, str], ...]:
        split = _normalise_split(split)
        return _read_tsv(self.manifest_path_for(split))

    def sample_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(row["sample_id"] for row in self.records(split))

class CMUMOSIFusedDataset(Dataset):
    """Outer/evaluation view opening both paired modality arrays."""

    def __init__(self, gate: CMUMOSIDataGate, split: str) -> None:
        self.split = _normalise_split(split)
        self.records = gate.records(self.split)
        self.text = np.load(
            gate.feature_path_for(self.split, "text"), mmap_mode="r", allow_pickle=False
        )
        self.audio = np.load(
            gate.feature_path_for(self.split, "audio"), mmap_mode="r", allow_pickle=False
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, item: int) -> Mapping[str, Any]:
        row = self.records[item]
        index = int(row["source_row"])
        length = int(row["length"])
        text = torch.from_numpy(np.array(self.text[index], dtype=np.float32, copy=True))
        audio = torch.from_numpy(np.array(self.audio[index], dtype=np.float32, copy=True))
        return {
            "inputs": {"text": text, "audio": audio},
            "length": length,
            "label": torch.tensor(int(row["class_id"]), dtype=torch.long),
            "sample_id": row["sample_id"],
        }


class CMUMOSITargetDataset(Dataset):
    """Inner view opening exactly one target-modality materialized file."""

    def __init__(self, gate: CMUMOSIDataGate, split: str, modality: str) -> None:
        self.modality = str(modality).lower()
        if self.modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be text or audio")
        self.records = gate.records(_normalise_split(split))
        self.feature_path = gate.feature_path_for(split, self.modality)
        self.values = np.load(self.feature_path, mmap_mode="r", allow_pickle=False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, item: int) -> TargetBatch:
        row = self.records[item]
        index = int(row["source_row"])
        length = int(row["length"])
        values = torch.from_numpy(np.array(self.values[index], dtype=np.float32, copy=True))
        return TargetBatch(
            modality=self.modality,
            inputs=values,
            labels=torch.tensor(int(row["class_id"]), dtype=torch.long),
            sample_ids=row["sample_id"],
            lengths=torch.tensor(length, dtype=torch.long),
        )


def collate_fused(items: Sequence[Mapping[str, Any]]) -> FusedBatch:
    lengths = torch.tensor([int(item["length"]) for item in items], dtype=torch.long)
    return FusedBatch(
        inputs={
            modality: torch.stack([item["inputs"][modality] for item in items])
            for modality in MODALITY_ORDER
        },
        labels=torch.stack([item["label"] for item in items]),
        sample_ids=tuple(str(item["sample_id"]) for item in items),
        lengths={modality: lengths.clone() for modality in MODALITY_ORDER},
    )


def collate_target(items: Sequence[TargetBatch]) -> TargetBatch:
    return TargetBatch(
        modality=items[0].modality,
        inputs=torch.stack([item.inputs for item in items]),
        labels=torch.stack([torch.as_tensor(item.labels).reshape(()) for item in items]),
        sample_ids=tuple(str(item.sample_ids) for item in items),
        lengths=torch.tensor(
            [int(torch.as_tensor(item.lengths).reshape(-1)[0]) for item in items],
            dtype=torch.long,
        ),
    )


__all__ = [
    "CLASS_MAP", "CMUMOSIDataGate", "CMUMOSIFusedDataset",
    "CMUMOSITargetDataset", "EXPECTED_SIZES",
    "LABELS", "MAX_LENGTH", "MODALITY_ORDER", "PREPROCESSING_POLICY",
    "PROTOCOL_ID", "SOURCE_FEATURE_DIMS", "SPLIT_ID",
    "collate_fused", "collate_target",
]
