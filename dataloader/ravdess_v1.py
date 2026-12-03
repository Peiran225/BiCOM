"""Audited target-only RAVDESS adapter for ``ravdess_simplified_mask_v1``.

Canonical samples pair the byte-verified official video-speech MP4 with the
official 48 kHz audio-speech WAV.  Train/validation/test membership is fixed by
the material audit and actor-disjoint.  The test TSV is opened only when the
explicit final-test loader asks for it.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from tasks.simplified_mask_bilevel import FusedBatch, TargetBatch
from dataloader.preprocessed_cache import load_training_cache


# OpenCV's default build selects a thread pool sized to the host CPU (53
# threads on this node) for each video decoder.  Search runs one cell per GPU;
# leave the process-level parallelism to the search scheduler and keep each
# decoder single-threaded so two dataset searches cannot oversubscribe the
# host.
cv2.setNumThreads(1)


PROTOCOL_ID = "ravdess_simplified_mask_v1"
SPLIT_ID = "ravdess_actor_disjoint_24actors_v1"
SPLIT_VARIANTS = {
    "primary": ("prepared_official_v1", SPLIT_ID),
    **{
        "actor_random_{}".format(seed): (
            "prepared_actor_random_{}".format(seed),
            "ravdess_actor_disjoint_19_3_2_seed{}_v1".format(seed),
        ) for seed in range(1000, 1004)
    },
    **{
        "actor_unique_test_{}".format(seed): (
            "prepared_actor_unique_test_{}".format(seed),
            "ravdess_actor_disjoint_19_3_2_unique_test_seed{}_v1".format(seed),
        ) for seed in (1002, 1003)
    },
}
PREPROCESSING_POLICY = "ravdess_official_av_center3s_uniform10_imagenet_v1"
LABELS = tuple(range(8))
CLASS_MAP = {
    "neutral": 0,
    "calm": 1,
    "happy": 2,
    "sad": 3,
    "angry": 4,
    "fearful": 5,
    "disgust": 6,
    "surprised": 7,
}
EXPECTED_SIZES = {"train": 1140, "validation": 180, "test": 120}
_IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None, None]
_IMAGE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None, None]
_VALID_MODALITIES = frozenset(("audio", "visual"))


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


class RAVDESSDataGate:
    """Paths for the prepared actor-disjoint RAVDESS folds."""

    def __init__(
        self,
        data_root: str,
        split_variant: str = "primary",
        preprocessed_cache_dir: Optional[str] = None,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        if split_variant not in SPLIT_VARIANTS:
            raise ValueError("unknown RAVDESS split variant: " + str(split_variant))
        self.artifact_dir = self.data_root / SPLIT_VARIANTS[split_variant][0]
        self.split_variant = split_variant
        self.training_cache = None if preprocessed_cache_dir is None else load_training_cache(
            preprocessed_cache_dir, self.records("train"), PREPROCESSING_POLICY
        )

    @property
    def split_id(self) -> str:
        return SPLIT_VARIANTS[self.split_variant][1]

    def manifest_path_for(self, split: str) -> Path:
        return self.artifact_dir / (_normalise_split(split) + ".tsv")

    def records(self, split: str) -> Tuple[Mapping[str, str], ...]:
        split = _normalise_split(split)
        return _read_tsv(self.manifest_path_for(split))

    def sample_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(row["sample_id"] for row in self.records(split))

    def actor_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(sorted({row["actor_id"] for row in self.records(split)}))

def preprocess_audio(path: str) -> torch.Tensor:
    samples, _ = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    mono = librosa.resample(mono, orig_sr=48000, target_sr=22050)
    target = 3 * 22050
    if mono.size < target:
        mono = np.pad(mono, (0, target - mono.size))
    else:
        offset = (mono.size - target) // 2
        mono = mono[offset:offset + target]
    values = np.log(
        np.abs(librosa.stft(np.clip(mono, -1.0, 1.0), n_fft=512, hop_length=353))
        + 1e-7
    ).astype(np.float32)
    return torch.from_numpy(values).unsqueeze(0)


def preprocess_visual(path: str, frame_count: int = 10) -> torch.Tensor:
    capture = cv2.VideoCapture(path)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    # OpenCV/FFmpeg reports one phantom terminal frame for a substantial
    # subset of the official RAVDESS MP4s (for example, 109 reported frames
    # but only indices 0..107 are decodable).  Sampling ``total - 1`` directly
    # therefore made otherwise valid official clips fail in the real smoke.
    # Resolve the last *decodable* index deterministically, then keep the
    # preregistered uniform-10 policy over that actual range.
    last_decodable = total - 1
    while last_decodable >= 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(last_decodable))
        ok, bgr = capture.read()
        if ok and bgr is not None:
            break
        last_decodable -= 1
    frames = []
    for index in np.linspace(0, last_decodable, num=frame_count, dtype=np.int64):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        _, bgr = capture.read()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        frames.append(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0)
    capture.release()
    values = np.stack(frames, axis=1)
    values = (values - _IMAGE_MEAN) / _IMAGE_STD
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


class _RAVDESSBase(Dataset):
    def __init__(self, gate: RAVDESSDataGate, split: str) -> None:
        self.gate = gate
        self.split = _normalise_split(split)
        self.records = gate.records(self.split)
        self.training_cache = gate.training_cache if self.split == "train" else None

    def __len__(self) -> int:
        return len(self.records)


class RAVDESSFusedDataset(_RAVDESSBase):
    def __getitem__(self, item: int) -> Mapping[str, Any]:
        row = self.records[item]
        inputs = (
            {name: values[item] for name, values in self.training_cache.items()}
            if self.training_cache is not None
            else {"audio": preprocess_audio(row["audio_path"]),
                  "visual": preprocess_visual(row["video_path"])}
        )
        return {
            "inputs": inputs,
            "label": torch.tensor(int(row["class_id"]), dtype=torch.long),
            "sample_id": row["sample_id"],
            "actor_id": row["actor_id"],
        }


class RAVDESSTargetDataset(Dataset):
    """Inner dataset stores only the requested raw path, never its counterpart."""

    def __init__(self, gate: RAVDESSDataGate, split: str, modality: str) -> None:
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be audio or visual")
        self.modality = modality
        self.cached_inputs = (
            gate.training_cache[modality]
            if _normalise_split(split) == "train" and gate.training_cache is not None else None
        )
        path_key = "audio_path" if modality == "audio" else "video_path"
        self.target_records = tuple(
            (row[path_key], int(row["class_id"]), row["sample_id"])
            for row in gate.records(_normalise_split(split))
        )

    def __len__(self) -> int:
        return len(self.target_records)

    def __getitem__(self, item: int) -> TargetBatch:
        path, class_id, sample_id = self.target_records[item]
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
    "CLASS_MAP", "EXPECTED_SIZES", "LABELS", "PREPROCESSING_POLICY",
    "PROTOCOL_ID", "RAVDESSDataGate", "RAVDESSFusedDataset",
    "RAVDESSTargetDataset", "SPLIT_ID", "collate_fused",
    "collate_target", "preprocess_audio", "preprocess_visual",
]
