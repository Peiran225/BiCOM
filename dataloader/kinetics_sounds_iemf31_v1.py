"""Audited IEMF 31-class Kinetics-Sounds adapter.

IEMF's embedded train/test membership is authoritative.  The project derives a
source-disjoint validation subset only from IEMF train and never constructs the
IEMF test Dataset during search or ordinary training.
"""

from __future__ import annotations

import csv
import json
import wave
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import librosa
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from tasks.simplified_mask_bilevel import FusedBatch, TargetBatch
from dataloader.preprocessed_cache import load_training_cache


PROTOCOL_ID = "kinetics_sounds_iemf31_simplified_mask_v1"
SPLIT_ID = "kinetics_sounds_iemf31_seed999_source_group_train90_val10_v1"
PREPROCESSING_POLICY = (
    "iemf31_pcm16_16k_repeat3_crop3s_logmel128_all10frames_imagenet_v1"
)
LABELS = tuple(range(31))
EXPECTED_SIZES = {"train": 13_295, "validation": 1_477, "test": 2_594}
EXPECTED_IEMF_SOURCE_SIZES = {"train": 14_772, "test": 2_594}
_IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None, None]
_IMAGE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None, None]
_VALID_MODALITIES = frozenset(("audio", "visual"))


def _normalise_split(split: str) -> str:
    value = {"val": "validation", "valid": "validation"}.get(
        str(split).lower(), str(split).lower()
    )
    if value not in EXPECTED_SIZES:
        raise ValueError("split must be train, validation, or test")
    return value


def _read_tsv(path: Path) -> Tuple[Mapping[str, str], ...]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle, delimiter="\t"))


class KineticsSoundsIEMF31DataGate:
    """Paths and split records for the IEMF31 Kinetics-Sounds variant."""

    def __init__(self, data_root: str, preprocessed_cache_dir=None) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.artifact_dir = self.data_root / "prepared_iemf31_v1"
        self.media_root = self.data_root / "media_iemf31_v1"
        self.class_map = {
            int(key): value
            for key, value in json.loads(
                (self.artifact_dir / "class_map.json").read_text(encoding="utf-8")
            ).items()
        }
        self.training_cache = None if preprocessed_cache_dir is None else load_training_cache(
            preprocessed_cache_dir, self.records("train"), PREPROCESSING_POLICY
        )

    @property
    def split_id(self) -> str:
        return SPLIT_ID

    @property
    def expected_sizes(self) -> Mapping[str, int]:
        return EXPECTED_SIZES

    def manifest_path_for(self, split: str) -> Path:
        return self.artifact_dir / (_normalise_split(split) + ".tsv")

    def records(self, split: str) -> Tuple[Mapping[str, str], ...]:
        return _read_tsv(self.manifest_path_for(split))

    def sample_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(row["sample_id"] for row in self.records(split))

    def audio_path(self, row: Mapping[str, str]) -> Path:
        return self.media_root / row["audio_relpath"]

    def visual_path(self, row: Mapping[str, str]) -> Path:
        return self.media_root / row["video_relpath"]

def _read_pcm16(path: str) -> np.ndarray:
    with wave.open(path, "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    repeated = np.tile(samples, 3)
    return np.asarray(repeated[:48_000], dtype=np.float32)


def preprocess_audio(path: str) -> torch.Tensor:
    samples = _read_pcm16(path)
    mel = librosa.feature.melspectrogram(
        y=samples,
        sr=16_000,
        n_fft=400,
        win_length=400,
        hop_length=160,
        n_mels=128,
        power=2.0,
        center=True,
    )
    values = np.log(mel + 1e-7).astype(np.float32)
    return torch.from_numpy(values).unsqueeze(0)


def preprocess_visual(path: str) -> torch.Tensor:
    root = Path(path)
    images = []
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    for index in range(10):
        frame = root / "frame_{}.jpg".format(index)
        with Image.open(str(frame)) as image:
            values = np.asarray(
                image.convert("RGB").resize((224, 224), resampling),
                dtype=np.float32,
            )
        images.append(values)
    frames = np.stack(images, axis=0).transpose(3, 0, 1, 2) / 255.0
    values = (frames - _IMAGE_MEAN) / _IMAGE_STD
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


class _IEMF31Base(Dataset):
    def __init__(self, gate: KineticsSoundsIEMF31DataGate, split: str) -> None:
        self.gate = gate
        self.split = _normalise_split(split)
        self.records = gate.records(self.split)
        self.training_cache = gate.training_cache if self.split == "train" else None

    def __len__(self) -> int:
        return len(self.records)


class KineticsSoundsIEMF31FusedDataset(_IEMF31Base):
    def __getitem__(self, item: int) -> Mapping[str, Any]:
        row = self.records[item]
        audio = self.gate.audio_path(row)
        visual = self.gate.visual_path(row)
        return {
            "inputs": {
                "audio": preprocess_audio(str(audio)) if self.training_cache is None else self.training_cache["audio"][item],
                "visual": preprocess_visual(str(visual)) if self.training_cache is None else self.training_cache["visual"][item],
            },
            "label": torch.tensor(int(row["class_id"]), dtype=torch.long),
            "sample_id": row["sample_id"],
        }


class KineticsSoundsIEMF31TargetDataset(Dataset):
    """Inner dataset stores only one target raw path, label and sample ID."""

    def __init__(
        self, gate: KineticsSoundsIEMF31DataGate, split: str, modality: str
    ) -> None:
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be audio or visual")
        self.modality = modality
        self.cached_inputs = (
            gate.training_cache[modality]
            if _normalise_split(split) == "train" and gate.training_cache is not None else None
        )
        self.target_records = tuple(
            (
                str(
                    gate.audio_path(row)
                    if modality == "audio"
                    else gate.visual_path(row)
                ),
                int(row["class_id"]),
                row["sample_id"],
            )
            for row in gate.records(_normalise_split(split))
        )

    def __len__(self) -> int:
        return len(self.target_records)

    def __getitem__(self, item: int) -> TargetBatch:
        path, class_id, sample_id = self.target_records[item]
        media = Path(path)
        values = self.cached_inputs[item] if self.cached_inputs is not None else (
            preprocess_audio(path) if self.modality == "audio" else preprocess_visual(path)
        )
        return TargetBatch(
            modality=self.modality,
            inputs=values,
            labels=torch.tensor(class_id, dtype=torch.long),
            sample_ids=sample_id,
            lengths=None,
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


__all__ = [
    "EXPECTED_IEMF_SOURCE_SIZES",
    "EXPECTED_SIZES",
    "KineticsSoundsIEMF31DataGate",
    "KineticsSoundsIEMF31FusedDataset",
    "KineticsSoundsIEMF31TargetDataset",
    "LABELS",
    "PREPROCESSING_POLICY",
    "PROTOCOL_ID",
    "SPLIT_ID",
    "collate_fused",
    "collate_target",
    "preprocess_audio",
    "preprocess_visual",
]
