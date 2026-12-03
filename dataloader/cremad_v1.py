"""Audited CREMA-D adapters for ``cremad_simplified_mask_v1``.

The primary protocol consumes the materialized 6028/670/744 manifests under
``data/CREMAD/protocol_v1``.  Validation is therefore a train-source-only
partition and the untouched test manifest is opened only by the explicit final
test loader.  The optional actor-disjoint manifests are supported as a separate
robustness protocol, but are never selected implicitly.

Target-only datasets deliberately retain only one raw path.  Their public item
type is :class:`TargetBatch`, which has no field for a missing raw modality.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from tasks.simplified_mask_bilevel import FusedBatch, PairedTargetBatch, TargetBatch
from dataloader.preprocessed_cache import load_training_cache


PROTOCOL_ID = "cremad_simplified_mask_v1"
PRIMARY_SPLIT_ID = "cremad_train_only_validation_seed999_v1"
ACTOR_DISJOINT_SPLIT_ID = "cremad_actor_disjoint_seed999_v1"
PREPROCESSING_POLICY = "cremad_audiovisual_audited_deterministic_v1"
LABELS = tuple(range(6))
CLASS_MAP = {"NEU": 0, "HAP": 1, "SAD": 2, "FEA": 3, "DIS": 4, "ANG": 5}
EXPECTED_SIZES = {
    "primary": {"train": 6028, "validation": 670, "test": 744},
    "actor_disjoint": {"train": 5972, "validation": 738, "test": 732},
}
_SPLIT_KEYS = {
    "primary": "primary_split",
    "actor_disjoint": "actor_disjoint_robustness_split",
}
_PREFIXES = {"primary": "primary", "actor_disjoint": "actor_robustness"}
_VALID_MODALITIES = frozenset(("audio", "visual"))
_IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _normalise_split(split: str) -> str:
    value = str(split).lower()
    value = {"val": "validation", "valid": "validation", "dep": "validation"}.get(
        value, value
    )
    if value not in ("train", "validation", "test"):
        raise ValueError("split must be train, validation, or test")
    return value


def _normalise_variant(split_variant: str) -> str:
    value = str(split_variant).lower().replace("-", "_")
    value = {
        "actor": "actor_disjoint",
        "robustness": "actor_disjoint",
        "actor_robustness": "actor_disjoint",
    }.get(value, value)
    if value not in _SPLIT_KEYS:
        raise ValueError("split_variant must be primary or actor_disjoint")
    return value


def _read_jsonl(path: Path) -> Tuple[Mapping[str, Any], ...]:
    with path.open("r", encoding="utf-8") as handle:
        return tuple(json.loads(line) for line in handle if line.strip())


class CREMADDataGate:
    """Validated view of one frozen CREMA-D split family."""

    def __init__(
        self,
        data_root: str,
        split_variant: str = "primary",
        preprocessed_cache_dir: Optional[str] = None,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.artifact_dir = self.data_root / "protocol_v1"
        self.manifest_path = self.artifact_dir / "data_gate_manifest.json"
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        self.split_variant = _normalise_variant(split_variant)
        self.split_record = self.manifest[_SPLIT_KEYS[self.split_variant]]
        self.training_cache = None if preprocessed_cache_dir is None else load_training_cache(
            preprocessed_cache_dir, self.records("train"), PREPROCESSING_POLICY
        )

    @property
    def split_id(self) -> str:
        return str(self.split_record["split_id"])

    @property
    def expected_sizes(self) -> Mapping[str, int]:
        return EXPECTED_SIZES[self.split_variant]

    def manifest_path_for(self, split: str) -> Path:
        split = _normalise_split(split)
        return self.artifact_dir / (
            _PREFIXES[self.split_variant] + "_" + split + "_samples.jsonl"
        )

    def records(self, split: str) -> Tuple[Mapping[str, Any], ...]:
        split = _normalise_split(split)
        return _read_jsonl(self.manifest_path_for(split))

    def sample_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(str(record["sample_id"]) for record in self.records(split))

    def actor_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(sorted({str(record["actor_id"]) for record in self.records(split)}))

def preprocess_audio(path: str) -> torch.Tensor:
    samples, sample_rate = librosa.load(path, sr=22050)
    # This intentionally matches the audited v1 evidence and legacy paper code.
    repeated = np.tile(samples, 3)[: 22050 * 3]
    repeated = np.clip(repeated, -1.0, 1.0)
    values = np.log(
        np.abs(librosa.stft(repeated, n_fft=512, hop_length=353)) + 1e-7
    ).astype(np.float32)
    return torch.from_numpy(values).unsqueeze(0)


def _selected_frame_path(directory: str) -> Path:
    paths = sorted(path for path in Path(directory).iterdir() if path.is_file())
    index = int(np.random.RandomState(999).choice(len(paths), 1, replace=False)[0])
    return paths[index]


def preprocess_visual(directory: str) -> torch.Tensor:
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    with Image.open(_selected_frame_path(directory)) as image:
        image = image.convert("RGB").resize((224, 224), resampling)
        values = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    values = (values - _IMAGE_MEAN) / _IMAGE_STD
    # Canonical visual ResNet input is [C,T,H,W]; CREMA-D samples one frame.
    return torch.from_numpy(np.asarray(values, dtype=np.float32)).unsqueeze(1)


class _CREMADSplitBase(Dataset):
    def __init__(self, gate: CREMADDataGate, split: str) -> None:
        self.gate = gate
        self.split = _normalise_split(split)
        self.records = gate.records(self.split)
        self.training_cache = gate.training_cache if self.split == "train" else None

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _common(record: Mapping[str, Any]) -> Tuple[torch.Tensor, str, str]:
        return (
            torch.tensor(int(record["class_id"]), dtype=torch.long),
            str(record["sample_id"]),
            str(record["actor_id"]),
        )


class CREMADFusedDataset(_CREMADSplitBase):
    """Outer/evaluation view containing both paired raw modalities."""

    def __getitem__(self, item: int) -> Mapping[str, Any]:
        record = self.records[item]
        label, sample_id, actor_id = self._common(record)
        inputs = (
            {name: values[item] for name, values in self.training_cache.items()}
            if self.training_cache is not None
            else {"audio": preprocess_audio(str(record["audio_path"])),
                  "visual": preprocess_visual(str(record["visual_path"]))}
        )
        return {
            "inputs": inputs,
            "label": label,
            "sample_id": sample_id,
            "actor_id": actor_id,
        }


class CREMADTargetDataset(Dataset):
    """Inner view retaining and decoding exactly one target raw modality."""

    def __init__(self, gate: CREMADDataGate, split: str, modality: str) -> None:
        self.gate = gate
        self.split = _normalise_split(split)
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be audio or visual")
        self.modality = modality
        self.cached_inputs = (
            gate.training_cache[modality]
            if self.split == "train" and gate.training_cache is not None else None
        )
        path_key = modality + "_path"
        # Store minimal immutable tuples; the non-target path is discarded here.
        self.target_records = tuple(
            (
                str(record[path_key]),
                int(record["class_id"]),
                str(record["sample_id"]),
                str(record["actor_id"]),
            )
            for record in gate.records(self.split)
        )

    def __len__(self) -> int:
        return len(self.target_records)

    def __getitem__(self, item: int) -> TargetBatch:
        path, class_id, sample_id, _actor_id = self.target_records[item]
        if self.cached_inputs is None:
            values = preprocess_audio(path) if self.modality == "audio" else preprocess_visual(path)
        else:
            values = self.cached_inputs[item]
        return TargetBatch(
            modality=self.modality,
            inputs=values,
            labels=torch.tensor(class_id, dtype=torch.long),
            sample_ids=sample_id,
            lengths=None,
        )


class CREMADPairedTargetDataset(_CREMADSplitBase):
    """Historical raw-pad-zero inner view carrying the paired raw modalities.

    This class is intentionally unavailable to the reference simplified-mask
    path.  It exists solely for ``protocol_ablation/pad_zero``, whose defining
    historical behavior reads both raw inputs and executes both encoders.
    """

    def __init__(self, gate: CREMADDataGate, split: str, modality: str) -> None:
        super().__init__(gate, split)
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be audio or visual")
        self.modality = modality

    def __getitem__(self, item: int) -> PairedTargetBatch:
        record = self.records[item]
        label, sample_id, _actor_id = self._common(record)
        inputs = {
            "audio": preprocess_audio(str(record["audio_path"])),
            "visual": preprocess_visual(str(record["visual_path"])),
        }
        return PairedTargetBatch(
            modality=self.modality,
            inputs=inputs[self.modality],
            labels=label,
            sample_ids=sample_id,
            lengths=None,
            paired_inputs=inputs,
            paired_lengths={},
        )


def collate_fused(items: Sequence[Mapping[str, Any]]) -> FusedBatch:
    return FusedBatch(
        inputs={
            modality: torch.stack([item["inputs"][modality] for item in items])
            for modality in ("audio", "visual")
        },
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


def collate_paired_target(items: Sequence[PairedTargetBatch]) -> PairedTargetBatch:
    return PairedTargetBatch(
        modality=items[0].modality,
        inputs=torch.stack([item.inputs for item in items]),
        labels=torch.stack([item.labels for item in items]),
        sample_ids=tuple(item.sample_ids for item in items),
        lengths=None,
        paired_inputs={
            name: torch.stack([item.paired_inputs[name] for item in items])
            for name in ("audio", "visual")
        },
        paired_lengths={},
    )


__all__ = [
    "ACTOR_DISJOINT_SPLIT_ID",
    "CLASS_MAP",
    "CREMADDataGate",
    "CREMADFusedDataset",
    "CREMADPairedTargetDataset",
    "CREMADTargetDataset",
    "EXPECTED_SIZES",
    "LABELS",
    "PREPROCESSING_POLICY",
    "PRIMARY_SPLIT_ID",
    "PROTOCOL_ID",
    "collate_fused",
    "collate_paired_target",
    "collate_target",
    "preprocess_audio",
    "preprocess_visual",
]
