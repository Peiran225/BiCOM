"""VGGSound datasets and preprocessing for the simplified-mask runner."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from tasks.simplified_mask_bilevel import FusedBatch, TargetBatch


PROTOCOL_ID = "vggsound_author_simplified_mask_v1"
SPLIT_ID = "vggsound_official_test_seed999_stratified_train90_val10_v1"
PREPROCESSING_POLICY = "vggsound_ffmpeg_16k_logmel128_fps1_10frame_imagenet_v1"
LABELS = tuple(range(309))
EXPECTED_SIZES = {"train": 165301, "validation": 18422, "test": 15446}
# Root of a static FFmpeg build laid out as <root>/extracted/bin/ffmpeg.
# Override with the VGGSOUND_FFMPEG_ROOT environment variable.
DEFAULT_FFMPEG_ROOT = Path(os.environ.get("VGGSOUND_FFMPEG_ROOT", "tools/ffmpeg"))
_IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None, None]
_IMAGE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None, None]
_VALID_MODALITIES = ("audio", "visual")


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


def _run_bytes(argv: Sequence[str]) -> bytes:
    return subprocess.run(
        list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
    ).stdout


class VGGSoundDataGate:
    """Paths and split records used by the VGGSound datasets."""

    def __init__(
        self,
        data_root: str,
        *,
        ffmpeg_root: Path = DEFAULT_FFMPEG_ROOT,
        preprocessed_cache_root: Optional[str] = None,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.artifact_dir = self.data_root / "prepared_v1"
        self.media_root = self.data_root / "media_v1"
        self.ffmpeg = Path(ffmpeg_root).expanduser().resolve() / "extracted" / "bin" / "ffmpeg"
        self.class_map = {
            int(key): value
            for key, value in json.loads(
                (self.artifact_dir / "class_map.json").read_text(encoding="utf-8")
            ).items()
        }
        self.preprocessed_cache = None
        if preprocessed_cache_root:
            self.preprocessed_cache = VGGSoundPreprocessedCache(
                Path(preprocessed_cache_root).expanduser().resolve(), self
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
        split = _normalise_split(split)
        return _read_tsv(self.manifest_path_for(split))

    def sample_ids(self, split: str) -> Tuple[str, ...]:
        return tuple(row["clip_id"] for row in self.records(split))

    def media_path(self, row: Mapping[str, str]) -> Path:
        shard = Path(row["archive"]).name.replace(".tar.gz", "")
        return self.media_root / shard / row["clip_id"]


def _decode_audio(path: str, ffmpeg: Path) -> np.ndarray:
    raw = _run_bytes(
        [
            str(ffmpeg), "-v", "error", "-i", path, "-map", "0:a:0", "-vn",
            "-ac", "1", "-ar", "16000", "-t", "10", "-f", "f32le", "pipe:1",
        ]
    )
    samples = np.frombuffer(raw, dtype="<f4").copy()
    if samples.size < 160000:
        samples = np.pad(samples, (0, 160000 - samples.size))
    else:
        samples = samples[:160000]
    return samples.astype(np.float32)


def preprocess_audio(path: str, ffmpeg: Path = None) -> torch.Tensor:
    ffmpeg = DEFAULT_FFMPEG_ROOT / "extracted" / "bin" / "ffmpeg" if ffmpeg is None else Path(ffmpeg)
    samples = _decode_audio(path, ffmpeg)
    mel = librosa.feature.melspectrogram(
        y=samples,
        sr=16000,
        n_fft=400,
        win_length=400,
        hop_length=160,
        n_mels=128,
        power=2.0,
        center=True,
    )
    values = np.log(mel + 1e-7).astype(np.float32)
    return torch.from_numpy(values).unsqueeze(0)


def preprocess_visual(path: str, ffmpeg: Path = None) -> torch.Tensor:
    ffmpeg = DEFAULT_FFMPEG_ROOT / "extracted" / "bin" / "ffmpeg" if ffmpeg is None else Path(ffmpeg)
    frames = decode_visual_uint8(path, ffmpeg)
    values = frames.astype(np.float32) / 255.0
    values = (values - _IMAGE_MEAN) / _IMAGE_STD
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


def decode_visual_uint8(path: str, ffmpeg: Path = None) -> np.ndarray:
    ffmpeg = DEFAULT_FFMPEG_ROOT / "extracted" / "bin" / "ffmpeg" if ffmpeg is None else Path(ffmpeg)
    raw = _run_bytes(
        [
            str(ffmpeg), "-v", "error", "-i", path, "-map", "0:v:0", "-an",
            "-vf", "fps=1,scale=224:224:force_original_aspect_ratio=increase,crop=224:224",
            "-frames:v", "10", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ]
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 224, 224, 3)
    if frames.shape[0] < 10:
        frames = np.concatenate(
            [frames, np.repeat(frames[-1:], 10 - frames.shape[0], axis=0)], axis=0
        )
    values = frames[:10].transpose(3, 0, 1, 2)
    return np.asarray(values, dtype=np.uint8)


class VGGSoundPreprocessedCache:
    """Memory-mapped train/validation cache for the frozen preprocessing policy."""

    schema = "vggsound_preprocessed_cache_v1"

    def __init__(self, root: Path, gate: VGGSoundDataGate) -> None:
        self.root = Path(root).expanduser().resolve()
        self.gate = gate
        self._arrays: Dict[Tuple[str, str], np.ndarray] = {}

    def _array(self, split: str, modality: str) -> np.ndarray:
        split = _normalise_split(split)
        if split == "test":
            raise ValueError("preprocessed cache must never serve test")
        key = (split, modality)
        if key not in self._arrays:
            suffix = "audio_float32.npy" if modality == "audio" else "visual_uint8.npy"
            path = self.root / "{}_{}".format(split, suffix)
            self._arrays[key] = np.load(str(path), mmap_mode="r")
        return self._arrays[key]

    def audio(self, split: str, item: int) -> torch.Tensor:
        values = np.array(self._array(split, "audio")[item], dtype=np.float32, copy=True)
        return torch.from_numpy(values)

    def visual(self, split: str, item: int) -> torch.Tensor:
        frames = np.array(self._array(split, "visual")[item], dtype=np.uint8, copy=True)
        values = frames.astype(np.float32) / 255.0
        values = (values - _IMAGE_MEAN) / _IMAGE_STD
        return torch.from_numpy(np.asarray(values, dtype=np.float32))

    def metadata(self) -> Mapping[str, Any]:
        return {
            "schema": self.schema,
            "root": str(self.root),
            "splits": ["train", "validation"],
        }


class _VGGSoundBase(Dataset):
    def __init__(self, gate: VGGSoundDataGate, split: str) -> None:
        self.gate = gate
        self.split = _normalise_split(split)
        self.records = gate.records(self.split)

    def __len__(self) -> int:
        return len(self.records)


class VGGSoundFusedDataset(_VGGSoundBase):
    def __getitem__(self, item: int) -> Mapping[str, Any]:
        row = self.records[item]
        path = self.gate.media_path(row)
        cache = self.gate.preprocessed_cache
        return {
            "inputs": {
                "audio": (
                    preprocess_audio(str(path), self.gate.ffmpeg)
                    if cache is None
                    else cache.audio(self.split, item)
                ),
                "visual": (
                    preprocess_visual(str(path), self.gate.ffmpeg)
                    if cache is None
                    else cache.visual(self.split, item)
                ),
            },
            "label": torch.tensor(int(row["class_id"]), dtype=torch.long),
            "sample_id": row["clip_id"],
        }


class VGGSoundTargetDataset(Dataset):
    """Inner dataset stores only one target raw path, label, and sample ID."""

    def __init__(self, gate: VGGSoundDataGate, split: str, modality: str) -> None:
        modality = str(modality).lower()
        if modality not in _VALID_MODALITIES:
            raise ValueError("target modality must be audio or visual")
        self.modality = modality
        self.ffmpeg = gate.ffmpeg
        self.split = _normalise_split(split)
        self.cache = gate.preprocessed_cache
        self.target_records = tuple(
            (str(gate.media_path(row)), int(row["class_id"]), row["clip_id"])
            for row in gate.records(self.split)
        )

    def __len__(self) -> int:
        return len(self.target_records)

    def __getitem__(self, item: int) -> TargetBatch:
        path, class_id, sample_id = self.target_records[item]
        values = (
            self.cache.audio(self.split, item)
            if self.cache is not None and self.modality == "audio"
            else self.cache.visual(self.split, item)
            if self.cache is not None
            else preprocess_audio(path, self.ffmpeg)
            if self.modality == "audio"
            else preprocess_visual(path, self.ffmpeg)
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
    "EXPECTED_SIZES", "LABELS", "PREPROCESSING_POLICY", "PROTOCOL_ID",
    "SPLIT_ID", "VGGSoundDataGate", "VGGSoundFusedDataset",
    "VGGSoundTargetDataset", "collate_fused", "collate_target",
    "VGGSoundPreprocessedCache", "decode_visual_uint8", "preprocess_audio",
    "preprocess_visual",
]
