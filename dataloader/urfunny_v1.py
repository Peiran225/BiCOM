"""Audited UR-Funny adapters for ``urfunny_simplified_mask_v1``.

This module is intentionally separate from ``dataloader.URFunny_loader``.  The
legacy loader routes through ``Later_Fusion_Model_Sum`` and reads token 0
without a padding mask; none of those paths satisfy the v1 reference.

The frozen ``protocol_v1`` artifacts (per-split sample manifests, aligned
lengths, padding masks and the paired real/partial batch gates) were produced by
an independent audit.  These adapters reconstruct each aligned sample from the
raw ``humor.pkl`` exactly as the audit did: every modality is cropped at the
first row containing a nonzero text feature (the precomputed ``aligned_start``)
and kept for ``feature_length`` rows.  A batch right-pads each modality with
zeros to that batch's maximum ``feature_length`` and carries an explicit boolean
padding mask, so padded positions are never pooled by the encoder.

Target-only datasets deliberately retain only one raw modality.  Their public
item type is :class:`TargetBatch`, which has no field for a missing modality.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from tasks.simplified_mask_bilevel import FusedBatch, TargetBatch


PROTOCOL_ID = "urfunny_simplified_mask_v1"
SPLIT_ID = "urfunny_official_ids_v1"
PREPROCESSING_POLICY = "urfunny_repository_aligned_dynamic_padding_v1"
LABELS = (0, 1)
CLASS_MAP = {"not_humorous": 0, "humorous": 1}
MODALITY_ORDER = ("audio", "visual", "text")
SOURCE_FEATURE_DIMS = {"audio": 81, "visual": 371, "text": 300}
EXPECTED_SIZES = {"train": 8074, "validation": 1034, "test": 1058}
MAX_FEATURE_WIDTH = 20

# The v1 protocol modality name "visual" reads the raw pickle's "vision" key.
_RAW_MODALITY_KEY = {"audio": "audio", "visual": "vision", "text": "text"}
_RAW_SPLIT_NAME = {"train": "train", "validation": "valid", "test": "test"}
_VALID_MODALITIES = frozenset(MODALITY_ORDER)


def _normalise_split(split: str) -> str:
    value = str(split).lower()
    value = {"val": "validation", "valid": "validation", "dep": "validation"}.get(
        value, value
    )
    if value not in ("train", "validation", "test"):
        raise ValueError("split must be train, validation, or test")
    return value


def _read_jsonl(path: Path) -> Tuple[Mapping[str, Any], ...]:
    with path.open("r", encoding="utf-8") as handle:
        return tuple(json.loads(line) for line in handle if line.strip())


class URFunnyDataGate:
    """Validated view of the frozen UR-Funny official split family.

    The raw ``humor.pkl`` feature arrays are loaded once and shared by the fused
    and target datasets so that the three inner target streams and the outer
    fused stream do not each re-read 1.2 GB from disk.
    """

    def __init__(self, data_root: str) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.artifact_dir = self.data_root / "protocol_v1"
        self.manifest_path = self.artifact_dir / "data_gate_manifest.json"
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        self.features_path = self.data_root / "humor.pkl"
        self._raw: Optional[Dict[str, Any]] = None

    @property
    def split_id(self) -> str:
        return SPLIT_ID

    @property
    def expected_sizes(self) -> Mapping[str, int]:
        return EXPECTED_SIZES

    def manifest_path_for(self, split: str) -> Path:
        split = _normalise_split(split)
        return self.artifact_dir / (split + "_samples.jsonl")

    def records(self, split: str) -> Tuple[Mapping[str, Any], ...]:
        split = _normalise_split(split)
        return _read_jsonl(self.manifest_path_for(split))

    def sample_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(str(record["sample_id"]) for record in self.records(split))

    def _raw_split(self, split: str) -> Mapping[str, np.ndarray]:
        if self._raw is None:
            with self.features_path.open("rb") as handle:
                self._raw = pickle.load(handle)
        raw_name = _RAW_SPLIT_NAME[_normalise_split(split)]
        return self._raw[raw_name]

    def aligned_feature(
        self, split: str, modality: str, record: Mapping[str, Any]
    ) -> torch.Tensor:
        """Return one modality's aligned ``[feature_length, dim]`` tensor."""

        if modality not in _VALID_MODALITIES:
            raise ValueError("modality must be one of {}".format(MODALITY_ORDER))
        array = self._raw_split(split)[_RAW_MODALITY_KEY[modality]]
        index = int(record["source_index"])
        start = int(record["aligned_start"])
        length = int(record["feature_length"])
        values = np.asarray(array[index], dtype=np.float32).copy()
        if modality == "audio":
            # Match the repository loader: -inf audio entries become zeros.
            values[values == -np.inf] = 0.0
        aligned = values[start:start + length]
        return torch.from_numpy(np.ascontiguousarray(aligned))

class _URFunnySplitBase(Dataset):
    def __init__(self, gate: URFunnyDataGate, split: str) -> None:
        self.gate = gate
        self.split = _normalise_split(split)
        self.records = gate.records(self.split)

    def __len__(self) -> int:
        return len(self.records)


class URFunnyFusedDataset(_URFunnySplitBase):
    """Outer/evaluation view containing all three paired raw modalities.

    Every modality shares the same aligned ``feature_length`` because alignment
    crops all modalities at the text-derived ``aligned_start``.
    """

    def __getitem__(self, item: int) -> Mapping[str, Any]:
        record = self.records[item]
        length = int(record["feature_length"])
        return {
            "inputs": {
                modality: self.gate.aligned_feature(self.split, modality, record)
                for modality in MODALITY_ORDER
            },
            "length": length,
            "label": torch.tensor(int(record["class_id"]), dtype=torch.long),
            "sample_id": str(record["sample_id"]),
        }


class URFunnyTargetDataset(Dataset):
    """Inner view retaining and decoding exactly one target raw modality."""

    def __init__(self, gate: URFunnyDataGate, split: str, modality: str) -> None:
        self.gate = gate
        self.split = _normalise_split(split)
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be audio, visual, or text")
        self.modality = modality
        self.records = gate.records(self.split)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, item: int) -> TargetBatch:
        record = self.records[item]
        values = self.gate.aligned_feature(self.split, self.modality, record)
        return TargetBatch(
            modality=self.modality,
            inputs=values,
            labels=torch.tensor(int(record["class_id"]), dtype=torch.long),
            sample_ids=str(record["sample_id"]),
            lengths=torch.tensor(int(record["feature_length"]), dtype=torch.long),
        )


def _pad_stack(sequences: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Right-pad ``[L_i, dim]`` sequences to the batch maximum length."""

    lengths = torch.tensor([int(sequence.size(0)) for sequence in sequences], dtype=torch.long)
    max_length = int(lengths.max().item())
    feature_dim = sequences[0].size(1)
    padded = sequences[0].new_zeros((len(sequences), max_length, feature_dim))
    for index, sequence in enumerate(sequences):
        padded[index, : sequence.size(0)] = sequence
    return padded, lengths


def collate_fused(items: Sequence[Mapping[str, Any]]) -> FusedBatch:
    inputs: Dict[str, torch.Tensor] = {}
    lengths: Dict[str, torch.Tensor] = {}
    for modality in MODALITY_ORDER:
        padded, modality_lengths = _pad_stack([item["inputs"][modality] for item in items])
        inputs[modality] = padded
        lengths[modality] = modality_lengths
    return FusedBatch(
        inputs=inputs,
        labels=torch.stack([item["label"] for item in items]),
        sample_ids=tuple(str(item["sample_id"]) for item in items),
        lengths=lengths,
    )


def collate_target(items: Sequence[TargetBatch]) -> TargetBatch:
    padded, lengths = _pad_stack([item.inputs for item in items])
    return TargetBatch(
        modality=items[0].modality,
        inputs=padded,
        labels=torch.stack([torch.as_tensor(item.labels).reshape(()) for item in items]),
        sample_ids=tuple(str(item.sample_ids) for item in items),
        lengths=lengths,
    )


__all__ = [
    "CLASS_MAP",
    "EXPECTED_SIZES",
    "LABELS",
    "MAX_FEATURE_WIDTH",
    "MODALITY_ORDER",
    "PREPROCESSING_POLICY",
    "PROTOCOL_ID",
    "SOURCE_FEATURE_DIMS",
    "SPLIT_ID",
    "URFunnyDataGate",
    "URFunnyFusedDataset",
    "URFunnyTargetDataset",
    "collate_fused",
    "collate_target",
]
