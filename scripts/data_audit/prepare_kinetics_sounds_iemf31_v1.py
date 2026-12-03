#!/usr/bin/env python3
"""Materialize and freeze the user-selected IEMF Kinetics-Sounds 31-class data.

The downloaded IEMF ZIP is the source of truth.  Its embedded train/test lists
and label IDs are preserved exactly.  The project-only validation membership is
formed from whole source-video groups inside IEMF train; IEMF test remains
untouched and sealed for final evaluation.

The archive contains two content-identical representations of test media:
``test`` uses source-video basenames and ``test_ori`` uses full clip basenames.
Only ``train`` and ``test`` are materialized because those are the paths bound
to IEMF's embedded lists.  Skipping the redundant ``test_ori`` copy does not
remove an IEMF sample.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import wave
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple


PROTOCOL_ID = "kinetics_sounds_iemf31_simplified_mask_v1"
SPLIT_ID = "kinetics_sounds_iemf31_seed999_source_group_train90_val10_v1"
ARCHIVE_SHA256 = "a12b794871d6ec546df583eee364eeed68fe747d8d03bfd54ead3d9059602855"
ARCHIVE_BYTES = 10_679_342_825
IEMF_COMMIT = "e11b05cf846dddd72ea6784640b8914a75cfb9fd"
IEMF_PREFIX = "mnt/home/hexiang/kinetics_sound"
IEMF_TRAIN_LIST_SHA256 = "fbbde88def9b8c41357a182c30be312a9dd4344d46cc061c742f66287ed1db8c"
IEMF_TEST_LIST_SHA256 = "19a7b4206f22a1e949298cc820dad68146bc6dcebfaf13ec144d95abe9fc6fae"
EXPECTED_IEMF_SIZES = {"train": 14_772, "test": 2_594}
LABEL_TO_CLASS = {
    0: "blowing nose",
    1: "blowing out candles",
    2: "bowling",
    3: "chopping wood",
    4: "dribbling basketball",
    5: "laughing",
    6: "mowing lawn",
    7: "playing accordion",
    8: "playing bagpipes",
    9: "playing bass guitar",
    10: "playing clarinet",
    11: "playing drums",
    12: "playing guitar",
    13: "playing harmonica",
    14: "playing keyboard",
    15: "playing organ",
    16: "playing piano",
    17: "playing saxophone",
    18: "playing trombone",
    19: "playing trumpet",
    20: "playing violin",
    21: "playing xylophone",
    22: "ripping paper",
    23: "shoveling snow",
    24: "shuffling cards",
    25: "singing",
    26: "stomping grapes",
    27: "tap dancing",
    28: "tapping guitar",
    29: "tapping pen",
    30: "tickling",
}
MANIFEST_FIELDS = (
    "sample_id",
    "source_video_id",
    "iemf_list_id",
    "iemf_source_split",
    "assigned_split",
    "class_id",
    "class_name",
    "audio_relpath",
    "video_relpath",
    "audio_bytes",
    "audio_crc32",
    "frames_bytes",
    "frames_crc32_sha256",
    "audio_zero_signal",
)


class IEMFPreparationError(ValueError):
    """Raised when materialization or frozen membership validation fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise IEMFPreparationError(message)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_tsv(
    path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output, fieldnames=list(fields), delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row[field] for field in fields})
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_iemf_list(raw: bytes, split: str) -> List[Tuple[str, int, int]]:
    expected_hash = (
        IEMF_TRAIN_LIST_SHA256 if split == "train" else IEMF_TEST_LIST_SHA256
    )
    require(sha256_bytes(raw) == expected_hash, "embedded {} list hash drifted".format(split))
    result: List[Tuple[str, int, int]] = []
    seen = set()
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        parts = line.split(",")
        require(
            len(parts) == 3,
            "{} list line {} does not have three columns".format(split, line_number),
        )
        sample_id, raw_frames, raw_label = parts
        require(sample_id and sample_id not in seen, "{} list repeats an ID".format(split))
        seen.add(sample_id)
        frame_count = int(raw_frames)
        label = int(raw_label)
        require(frame_count == 10, "{} row does not request 10 frames".format(split))
        require(label in LABEL_TO_CLASS, "{} row has an unknown label".format(split))
        result.append((sample_id, frame_count, label))
    require(
        len(result) == EXPECTED_IEMF_SIZES[split],
        "{} embedded list size changed".format(split),
    )
    return result


def source_video_id(sample_id: str) -> str:
    require(len(sample_id) > 11 and sample_id[11] == "_", "invalid IEMF sample ID")
    return sample_id[:11]


def rank_source(source_id: str) -> str:
    return hashlib.sha256(("seed999:" + source_id).encode("utf-8")).hexdigest()


def crc32_hex(value: int) -> str:
    return "{:08x}".format(int(value) & 0xFFFFFFFF)


def expected_row(
    *,
    split: str,
    sample_id: str,
    label: int,
    info_by_name: Mapping[str, zipfile.ZipInfo],
) -> Tuple[MutableMapping[str, Any], Dict[str, str]]:
    class_name = LABEL_TO_CLASS[label]
    source_id = source_video_id(sample_id)
    media_stem = sample_id if split == "train" else source_id
    audio_member = "{}/{}/audio/{}/{}.wav".format(
        IEMF_PREFIX, split, class_name, media_stem
    )
    video_member = "{}/{}/video/{}/{}".format(
        IEMF_PREFIX, split, class_name, media_stem
    )
    frame_members = [
        "{}/frame_{}.jpg".format(video_member, index) for index in range(10)
    ]
    names = [audio_member] + frame_members
    missing = [name for name in names if name not in info_by_name]
    require(not missing, "IEMF row lacks media: {}".format(missing[:2]))
    audio_info = info_by_name[audio_member]
    frame_infos = [info_by_name[name] for name in frame_members]
    frame_crc_digest = hashlib.sha256()
    for info in frame_infos:
        frame_crc_digest.update(crc32_hex(info.CRC).encode("ascii"))
    row: MutableMapping[str, Any] = {
        "sample_id": sample_id,
        "source_video_id": source_id,
        "iemf_list_id": sample_id,
        "iemf_source_split": split,
        "assigned_split": "test" if split == "test" else "pending",
        "class_id": label,
        "class_name": class_name,
        "audio_relpath": "{}/audio/{}/{}.wav".format(split, class_name, media_stem),
        "video_relpath": "{}/video/{}/{}".format(split, class_name, media_stem),
        "audio_bytes": audio_info.file_size,
        "audio_crc32": crc32_hex(audio_info.CRC),
        "frames_bytes": sum(info.file_size for info in frame_infos),
        "frames_crc32_sha256": frame_crc_digest.hexdigest(),
        "audio_zero_signal": "pending",
    }
    material_members = {
        audio_member: row["audio_relpath"],
        **{
            member: "{}/frame_{}.jpg".format(row["video_relpath"], index)
            for index, member in enumerate(frame_members)
        },
    }
    return row, material_members


def build_membership(
    archive: zipfile.ZipFile,
) -> Tuple[
    Dict[str, List[MutableMapping[str, Any]]],
    Dict[str, str],
    Mapping[str, Any],
]:
    infos = [info for info in archive.infolist() if not info.is_dir()]
    info_by_name = {info.filename: info for info in infos}
    require(len(info_by_name) == len(infos), "archive repeats a member name")
    embedded = {}
    for split in ("train", "test"):
        name = "{}/my_{}.txt".format(IEMF_PREFIX, split)
        require(name in info_by_name, "archive lacks embedded {} list".format(split))
        embedded[split] = read_iemf_list(archive.read(name), split)

    rows: Dict[str, List[MutableMapping[str, Any]]] = {"train": [], "test": []}
    material_members: Dict[str, str] = {}
    for split in ("train", "test"):
        for sample_id, _frame_count, label in embedded[split]:
            row, members = expected_row(
                split=split,
                sample_id=sample_id,
                label=label,
                info_by_name=info_by_name,
            )
            rows[split].append(row)
            # ``members`` has exactly 11 paths, so probe those keys against the
            # accumulated registry.  Rebuilding a set from the growing
            # registry here would make this otherwise linear audit quadratic.
            overlap = set(members).intersection(material_members)
            require(not overlap, "two IEMF rows map to the same media member")
            material_members.update(members)

    train_sources = {row["source_video_id"] for row in rows["train"]}
    test_sources = {row["source_video_id"] for row in rows["test"]}
    require(not (train_sources & test_sources), "IEMF train/test source videos overlap")

    groups: Dict[str, List[MutableMapping[str, Any]]] = defaultdict(list)
    for row in rows["train"]:
        groups[str(row["source_video_id"])].append(row)
    by_primary_class: Dict[int, List[Tuple[str, List[MutableMapping[str, Any]]]]] = (
        defaultdict(list)
    )
    mixed_label_groups = 0
    for source_id, group_rows in groups.items():
        counts = Counter(int(row["class_id"]) for row in group_rows)
        if len(counts) > 1:
            mixed_label_groups += 1
        primary = sorted(counts, key=lambda label: (-counts[label], label))[0]
        by_primary_class[primary].append((source_id, group_rows))
    validation_sources = set()
    selected_groups_by_primary_class = {}
    for label in LABEL_TO_CLASS:
        candidates = sorted(
            by_primary_class[label],
            key=lambda item: (rank_source(item[0]), item[0]),
        )
        require(candidates, "class {} has no train source group".format(label))
        count = max(1, (len(candidates) + 5) // 10)
        selected = candidates[:count]
        validation_sources.update(source_id for source_id, _group_rows in selected)
        selected_groups_by_primary_class[str(label)] = count
    for row in rows["train"]:
        row["assigned_split"] = (
            "validation"
            if row["source_video_id"] in validation_sources
            else "train"
        )
    split_rows = {
        "train": sorted(
            (row for row in rows["train"] if row["assigned_split"] == "train"),
            key=lambda row: row["sample_id"],
        ),
        "validation": sorted(
            (row for row in rows["train"] if row["assigned_split"] == "validation"),
            key=lambda row: row["sample_id"],
        ),
        "test": sorted(rows["test"], key=lambda row: row["sample_id"]),
    }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        left_ids = {row["sample_id"] for row in split_rows[left]}
        right_ids = {row["sample_id"] for row in split_rows[right]}
        left_sources = {row["source_video_id"] for row in split_rows[left]}
        right_sources = {row["source_video_id"] for row in split_rows[right]}
        require(not (left_ids & right_ids), "assigned split sample IDs overlap")
        require(not (left_sources & right_sources), "assigned split source videos overlap")
    require(
        len(split_rows["train"]) + len(split_rows["validation"])
        == EXPECTED_IEMF_SIZES["train"],
        "validation policy changed IEMF train membership",
    )
    policy = {
        "description": (
            "whole source-video groups; dominant-label stratification; per label "
            "first max(1,(G+5)//10) groups by sha256('seed999:'+source_video_id)"
        ),
        "seed": 999,
        "train_source_group_count": len(groups),
        "validation_source_group_count": len(validation_sources),
        "mixed_label_source_group_count": mixed_label_groups,
        "selected_groups_by_primary_class": selected_groups_by_primary_class,
        "iemf_test_membership_changed": False,
    }
    return split_rows, material_members, policy


def run_unzip(archive: Path, data_root: Path, media_root: Path) -> None:
    if media_root.is_dir():
        return
    require(not media_root.exists(), "materialized media target exists but is not a directory")
    staging = data_root / ".iemf31_materialization_staging"
    staging.mkdir(parents=True, exist_ok=True)
    command = [
        "unzip",
        "-q",
        "-o",
        str(archive),
        IEMF_PREFIX + "/train/*",
        IEMF_PREFIX + "/test/*",
        "-d",
        str(staging),
    ]
    completed = subprocess.run(command, check=False)
    require(completed.returncode == 0, "selective IEMF ZIP extraction failed")
    extracted = staging / IEMF_PREFIX
    require((extracted / "train").is_dir(), "selective extraction lacks train")
    require((extracted / "test").is_dir(), "selective extraction lacks test")
    temporary_media = data_root / ".media_iemf31_v1_ready"
    require(not temporary_media.exists(), "stale ready-to-rename media directory exists")
    temporary_media.mkdir()
    os.replace(extracted / "train", temporary_media / "train")
    os.replace(extracted / "test", temporary_media / "test")
    os.replace(temporary_media, media_root)
    shutil.rmtree(staging)


def wav_is_zero(path: Path) -> bool:
    with wave.open(str(path), "rb") as handle:
        require(handle.getnchannels() == 1, "materialized WAV is not mono")
        require(handle.getframerate() == 16_000, "materialized WAV is not 16 kHz")
        require(handle.getsampwidth() == 2, "materialized WAV is not PCM16")
        require(handle.getnframes() > 0, "materialized WAV is empty")
        while True:
            block = handle.readframes(65_536)
            if not block:
                break
            if any(block):
                # PCM16 zero is encoded as two zero bytes per sample.
                return False
    return True


def validate_materialization(
    media_root: Path,
    split_rows: Mapping[str, Sequence[MutableMapping[str, Any]]],
    material_members: Mapping[str, str],
    info_by_name: Mapping[str, zipfile.ZipInfo],
) -> Mapping[str, Any]:
    expected_paths = set(material_members.values())
    observed_paths = set()
    observed_bytes = 0
    for parent, directories, files in os.walk(str(media_root)):
        directories.sort()
        for name in sorted(files):
            path = Path(parent) / name
            relative = path.relative_to(media_root).as_posix()
            require(relative in expected_paths, "materialization contains an extra file")
            observed_paths.add(relative)
            observed_bytes += path.stat().st_size
    require(observed_paths == expected_paths, "materialization is missing expected files")

    zero_rows = []
    all_rows = list(split_rows["train"]) + list(split_rows["validation"]) + list(
        split_rows["test"]
    )
    for index, row in enumerate(all_rows, start=1):
        audio_path = media_root / str(row["audio_relpath"])
        require(audio_path.stat().st_size == int(row["audio_bytes"]), "WAV size drifted")
        is_zero = wav_is_zero(audio_path)
        row["audio_zero_signal"] = "true" if is_zero else "false"
        if is_zero:
            zero_rows.append(
                {
                    "assigned_split": row["assigned_split"],
                    "iemf_source_split": row["iemf_source_split"],
                    "sample_id": row["sample_id"],
                    "source_video_id": row["source_video_id"],
                    "class_id": row["class_id"],
                    "class_name": row["class_name"],
                    "audio_relpath": row["audio_relpath"],
                }
            )
        if index % 2_000 == 0:
            print("validated WAVs {}/{}".format(index, len(all_rows)), flush=True)

    expected_bytes = sum(info_by_name[name].file_size for name in material_members)
    require(observed_bytes == expected_bytes, "materialized byte total differs from ZIP members")
    zero_by_source_split = Counter(row["iemf_source_split"] for row in zero_rows)
    require(
        zero_by_source_split == {"train": 170, "test": 36},
        "all-zero WAV population changed from the accepted IEMF audit",
    )
    return {
        "file_count": len(observed_paths),
        "bytes": observed_bytes,
        "zero_signal_rows": zero_rows,
        "zero_signal_count": len(zero_rows),
        "zero_signal_by_iemf_source_split": dict(sorted(zero_by_source_split.items())),
    }


def prepare(args: argparse.Namespace) -> Mapping[str, Any]:
    data_root = args.data_root.resolve()
    archive_path = args.archive.resolve()
    output_root = data_root / "prepared_iemf31_v1"
    media_root = data_root / "media_iemf31_v1"
    require(archive_path.is_file(), "IEMF archive is absent")
    require(archive_path.stat().st_size == ARCHIVE_BYTES, "IEMF archive size drifted")
    if args.verify_archive_sha256:
        require(sha256_file(archive_path) == ARCHIVE_SHA256, "IEMF archive SHA256 drifted")

    with zipfile.ZipFile(str(archive_path), "r") as archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        info_by_name = {info.filename: info for info in infos}
        split_rows, material_members, validation_policy = build_membership(archive)
    if args.materialize:
        run_unzip(archive_path, data_root, media_root)
    require(media_root.is_dir(), "IEMF media is not materialized; pass --materialize")
    material = validate_materialization(
        media_root, split_rows, material_members, info_by_name
    )

    output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output_root / "class_map.json",
        {str(label): class_name for label, class_name in LABEL_TO_CLASS.items()},
    )
    all_iemf_train = sorted(
        list(split_rows["train"]) + list(split_rows["validation"]),
        key=lambda row: row["sample_id"],
    )
    all_iemf_test = sorted(split_rows["test"], key=lambda row: row["sample_id"])
    atomic_tsv(output_root / "iemf_train_full.tsv", MANIFEST_FIELDS, all_iemf_train)
    atomic_tsv(output_root / "iemf_test_full.tsv", MANIFEST_FIELDS, all_iemf_test)
    for split in ("train", "validation", "test"):
        atomic_tsv(
            output_root / (split + ".tsv"), MANIFEST_FIELDS, split_rows[split]
        )
    zero_fields = (
        "assigned_split",
        "iemf_source_split",
        "sample_id",
        "source_video_id",
        "class_id",
        "class_name",
        "audio_relpath",
    )
    atomic_tsv(
        output_root / "zero_signal_wavs.tsv",
        zero_fields,
        sorted(material["zero_signal_rows"], key=lambda row: row["sample_id"]),
    )
    split_artifact_hashes = {
        split: sha256_file(output_root / (split + ".tsv"))
        for split in ("train", "validation", "test")
    }
    split_hash = sha256_bytes(
        json.dumps(
            split_artifact_hashes, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    artifacts = {
        name: sha256_file(output_root / name)
        for name in (
            "class_map.json",
            "iemf_train_full.tsv",
            "iemf_test_full.tsv",
            "train.tsv",
            "validation.tsv",
            "test.tsv",
            "zero_signal_wavs.tsv",
        )
    }
    report = {
        "schema": "kinetics_sounds_iemf31_data_gate_v1",
        "status": "passed",
        "protocol_id": PROTOCOL_ID,
        "split_id": SPLIT_ID,
        "split_hash": split_hash,
        "source": {
            "name": "Brain-Cog-Lab/IEMF",
            "repository": "https://github.com/Brain-Cog-Lab/IEMF",
            "commit": IEMF_COMMIT,
            "archive_path": str(archive_path),
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "embedded_train_list_sha256": IEMF_TRAIN_LIST_SHA256,
            "embedded_test_list_sha256": IEMF_TEST_LIST_SHA256,
        },
        "class_count": len(LABEL_TO_CLASS),
        "labels": sorted(LABEL_TO_CLASS),
        "iemf_membership_sizes": EXPECTED_IEMF_SIZES,
        "assigned_split_sizes": {
            split: len(split_rows[split]) for split in ("train", "validation", "test")
        },
        "class_histograms": {
            split: dict(
                sorted(
                    Counter(
                        str(row["class_id"]) for row in split_rows[split]
                    ).items(),
                    key=lambda item: int(item[0]),
                )
            )
            for split in ("train", "validation", "test")
        },
        "validation_policy": validation_policy,
        "sample_ids_pairwise_disjoint": True,
        "source_video_ids_pairwise_disjoint": True,
        "test_membership_is_exact_iemf": True,
        "train_plus_validation_membership_is_exact_iemf_train": True,
        "missing_ogm_ge_rows_intentionally_not_added": 30,
        "absent_34class_semantic_classes_intentionally_not_added": [
            "typing",
            "fingerpicking",
            "patting",
        ],
        "materialization": {
            "root": str(media_root),
            "mode": "IEMF train/test only; redundant content-identical test_ori omitted",
            "file_count": material["file_count"],
            "bytes": material["bytes"],
            "zero_signal_count": material["zero_signal_count"],
            "zero_signal_by_iemf_source_split": material[
                "zero_signal_by_iemf_source_split"
            ],
            "zero_signal_policy": "preserve and report; never silently drop or repair",
        },
        "preprocessing_contract": {
            "audio": (
                "source mono 16k PCM16; repeat waveform three times; truncate to "
                "3 seconds; log-mel128 n_fft400 win400 hop160"
            ),
            "visual": (
                "all ten IEMF frame_0..frame_9 JPEGs; RGB resize 224x224; "
                "ImageNet normalization; shared-frame encoder mean pooling"
            ),
        },
        "artifacts_sha256": artifacts,
        "split_artifacts_sha256": split_artifact_hashes,
        "test_loader_constructed": False,
        "test_metrics_emitted": False,
    }
    atomic_json(output_root / "gate_report.json", report)
    gate_report_sha256 = sha256_file(output_root / "gate_report.json")
    protocol_manifest = {
        "schema": "kinetics_sounds_iemf31_runtime_data_gate_manifest_v1",
        "protocol_id": PROTOCOL_ID,
        "data_root": str(data_root),
        "source_files": {
            "iemf_archive": {
                "path": str(archive_path),
                "sha256": ARCHIVE_SHA256,
            },
            "gate_report": {
                "path": str(output_root / "gate_report.json"),
                "sha256": gate_report_sha256,
            },
        },
        "sample_manifest": {
            "iemf_train_full": {
                "path": str(output_root / "iemf_train_full.tsv"),
                "sha256": artifacts["iemf_train_full.tsv"],
            },
            "iemf_test_full": {
                "path": str(output_root / "iemf_test_full.tsv"),
                "sha256": artifacts["iemf_test_full.tsv"],
            },
            "split_manifests": {
                split: {
                    "path": str(output_root / (split + ".tsv")),
                    "sha256": artifacts[split + ".tsv"],
                }
                for split in ("train", "validation", "test")
            },
        },
        "primary_split": {
            "id": SPLIT_ID,
            "sha256": split_hash,
            "records": {
                split: {
                    "membership": {
                        "path": str(output_root / (split + ".tsv")),
                        "sha256": artifacts[split + ".tsv"],
                    },
                    "count": len(split_rows[split]),
                }
                for split in ("train", "validation", "test")
            },
        },
        "class_map": {
            "path": str(output_root / "class_map.json"),
            "sha256": artifacts["class_map.json"],
        },
        "zero_signal_report": {
            "path": str(output_root / "zero_signal_wavs.tsv"),
            "sha256": artifacts["zero_signal_wavs.tsv"],
            "policy": "preserved",
        },
        "materialized_media": {
            "path": str(output_root / "gate_report.json"),
            "sha256": gate_report_sha256,
            "live_root": str(media_root),
            "file_count": material["file_count"],
            "bytes": material["bytes"],
        },
    }
    atomic_json(
        data_root / "protocol_v1" / "data_gate_manifest.json",
        protocol_manifest,
    )
    return report


def parse_args(argv: Sequence[str] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/KINETICS_SOUNDS"),
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(
            "data/KINETICS_SOUNDS/source/"
            "iemf_31class_candidate/archive/kinetics_sound.zip"
        ),
    )
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--verify-archive-sha256", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] = None) -> int:
    report = prepare(parse_args(argv))
    print(
        json.dumps(
            {
                "status": report["status"],
                "protocol_id": report["protocol_id"],
                "split_id": report["split_id"],
                "split_hash": report["split_hash"],
                "assigned_split_sizes": report["assigned_split_sizes"],
                "zero_signal_count": report["materialization"]["zero_signal_count"],
                "artifacts_sha256": report["artifacts_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
