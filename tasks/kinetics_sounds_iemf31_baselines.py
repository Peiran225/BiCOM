"""Kinetics-Sounds IEMF31 binding for the related-work baseline bench.

The ten method engines in :mod:`tasks.cremad_baselines` operate only on logits,
features and gradients, so they carry over unchanged.  This module supplies the
parts that do not: the IEMF31 data gate and loaders, the 31-class heads, and a
model factory that reproduces the initialization of the completed IEMF31
Full-Version no-cross-attention runs so that ``joint`` is directly comparable to
the existing ``rho=0`` anchor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

from dataloader.kinetics_sounds_iemf31_v1 import (
    LABELS,
    KineticsSoundsIEMF31DataGate,
    KineticsSoundsIEMF31FusedDataset,
    collate_fused,
)
from model.full_version import AVResNetFullVersionModel, MODALITY_ORDER
from experiment_runtime import seed_everything
from tasks.cremad_baselines import DatasetBinding

DATASET = "KINETICS_SOUNDS_IEMF31"
PROTOCOL_ID = "kinetics_sounds_iemf31_related_work_baselines_v1"
NUM_CLASSES = 31


@dataclass(frozen=True)
class _ModelSpec:
    """The subset of the Full-Version config that the model factory reads.

    The frozen IEMF31 Full-Version config rejects any seed other than 999
    because its completed runs are a fixed contract.  The baseline bench needs
    several seeds, so it carries its own spec with the identical architecture
    fields instead of loosening that contract.
    """

    seed: int = 999
    attention_dim: int = 128
    attention_heads: int = 4
    attention_dropout: float = 0.0
    residual_scale_init: float = 0.1
    visual_token_grid: Tuple[int, int] = (7, 7)
    cross_attention_after: str = "none"

    # Accepted and ignored so the shared ``core_config`` call site stays common.
    batch_size: int = 32
    epochs: int = 10
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_theta: float = 1e-2
    lr_shared: float = 1e-3
    split_variant: str = "primary"
    num_workers: int = 2


def _new_model(spec: _ModelSpec, cross_attention_after: str) -> AVResNetFullVersionModel:
    return AVResNetFullVersionModel.for_dataset(
        "Kinetics-Sounds",
        attention_dim=spec.attention_dim,
        attention_heads=spec.attention_heads,
        attention_dropout=spec.attention_dropout,
        residual_scale_init=spec.residual_scale_init,
        visual_token_grid=spec.visual_token_grid,
        cross_attention_after=cross_attention_after,
    )


def build_model(spec: _ModelSpec) -> AVResNetFullVersionModel:
    """Mirror ``tasks.kinetics_sounds_iemf31_full_version.build_full_version_model``.

    The layer2 reference is constructed first and its backbones and head are
    copied over, so a ``none`` model carries the same weights it would have had
    in the completed depth ablation at the same seed.
    """

    seed_everything(spec.seed)
    reference = _new_model(spec, "layer2")
    if spec.cross_attention_after == "layer2":
        return reference

    seed_everything(spec.seed)
    model = _new_model(spec, spec.cross_attention_after)
    for modality in MODALITY_ORDER:
        model.branches[modality].backbone.load_state_dict(
            reference.branches[modality].backbone.state_dict()
        )
    model.head.load_state_dict(reference.head.state_dict())
    seed_everything(spec.seed)
    return model


def _gate(data_root: str, *, split_variant: str = "primary", preprocessed_cache_dir=None) -> Any:
    if split_variant != "primary":
        raise ValueError("IEMF31 exposes only the frozen primary split")
    return KineticsSoundsIEMF31DataGate(data_root, preprocessed_cache_dir=preprocessed_cache_dir)


KINETICS_BINDING = DatasetBinding(
    name=DATASET,
    protocol_id=PROTOCOL_ID,
    labels=LABELS,
    num_classes=NUM_CLASSES,
    gate_factory=_gate,
    dataset_factory=KineticsSoundsIEMF31FusedDataset,
    collate=collate_fused,
    core_config_factory=_ModelSpec,
    # Kinetics-Sounds fuses through a two-layer MLP, not a single linear head.
    head_linear_shapes=((1024, 512), (512, NUM_CLASSES)),
)


__all__ = [
    "DATASET",
    "KINETICS_BINDING",
    "NUM_CLASSES",
    "PROTOCOL_ID",
    "build_model",
]
