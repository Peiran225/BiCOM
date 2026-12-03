"""RAVDESS binding for the related-work baseline bench.

The ten method engines in :mod:`tasks.cremad_baselines` are dataset-agnostic,
so this only supplies the RAVDESS data gate and loaders, the 8-class heads, and
a model factory reproducing the initialization of the completed RAVDESS
Full-Version no-cross-attention run, so ``joint`` is directly comparable to the
existing BiLevel anchor at the same seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

from dataloader.ravdess_v1 import (
    LABELS,
    RAVDESSDataGate,
    RAVDESSFusedDataset,
    collate_fused,
)
from experiment_runtime import seed_everything
from model.full_version import AVResNetFullVersionModel, MODALITY_ORDER
from tasks.cremad_baselines import DatasetBinding

DATASET = "RAVDESS"
PROTOCOL_ID = "ravdess_related_work_baselines_v1"
NUM_CLASSES = 8


@dataclass(frozen=True)
class _ModelSpec:
    """Architecture fields the model factory reads, plus the accepted-and-ignored rest."""

    seed: int = 999
    attention_dim: int = 128
    attention_heads: int = 4
    attention_dropout: float = 0.0
    residual_scale_init: float = 0.1
    visual_token_grid: Tuple[int, int] = (7, 7)
    cross_attention_after: str = "none"

    batch_size: int = 32
    epochs: int = 20
    optimizer: str = "adamw"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_theta: float = 3e-4
    lr_shared: float = 1e-3
    split_variant: str = "primary"
    num_workers: int = 0


def _new_model(spec: _ModelSpec, cross_attention_after: str) -> AVResNetFullVersionModel:
    return AVResNetFullVersionModel.for_dataset(
        DATASET,
        attention_dim=spec.attention_dim,
        attention_heads=spec.attention_heads,
        attention_dropout=spec.attention_dropout,
        residual_scale_init=spec.residual_scale_init,
        visual_token_grid=spec.visual_token_grid,
        cross_attention_after=cross_attention_after,
    )


def build_model(spec: _ModelSpec) -> AVResNetFullVersionModel:
    """Mirror ``tasks.ravdess_full_version.build_full_version_model``.

    The layer2 reference is built first and its backbones and head copied over,
    so a ``none`` model carries the weights it would have had in the completed
    depth ablation at the same seed.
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


RAVDESS_BINDING = DatasetBinding(
    name=DATASET,
    protocol_id=PROTOCOL_ID,
    labels=LABELS,
    num_classes=NUM_CLASSES,
    gate_factory=RAVDESSDataGate,
    dataset_factory=RAVDESSFusedDataset,
    collate=collate_fused,
    core_config_factory=_ModelSpec,
    head_linear_shapes=((1024, NUM_CLASSES),),
)


__all__ = [
    "DATASET",
    "NUM_CLASSES",
    "PROTOCOL_ID",
    "RAVDESS_BINDING",
    "build_model",
]
