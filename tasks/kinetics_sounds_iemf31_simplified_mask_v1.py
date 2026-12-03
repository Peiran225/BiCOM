"""Kinetics-Sounds IEMF 31-class simplified-mask runtime.

The optimization/checkpoint engine is shared with the audited VGGSound A/V
runtime.  Dataset identity, class count, preprocessing, split and artifacts are
bound to the user-selected Brain-Cog-Lab/IEMF package.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, Mapping, Optional

import torch

from dataloader.kinetics_sounds_iemf31_v1 import (
    KineticsSoundsIEMF31DataGate,
    KineticsSoundsIEMF31FusedDataset,
    KineticsSoundsIEMF31TargetDataset,
    LABELS,
    PREPROCESSING_POLICY,
    PROTOCOL_ID,
    collate_fused,
    collate_target,
)
from tasks.simplified_mask_bilevel import (
    INNER_SELECTION_BEST_ITERATE,
    INNER_SELECTION_LAST,
    LEARNABLE_MASK,
    POSITIVE_PART_SQUARED,
)
from tasks.vggsound_simplified_mask_v1 import (
    METHOD_BILEVEL,
    METHOD_NORMAL,
    RESULT_LABEL,
    VGGSoundRunConfig,
    VGGSoundV1Task,
    evaluate as _evaluate,
    run_training,
)


CLAIM_SCOPE = "author_approved_missing_mechanism_extension"
CLAIM_TEXT = (
    "Kinetics-Sounds IEMF 31-class data variant with the author-approved "
    "simplified-mask mechanism; not a 34-class PDF numerical reproduction"
)


@dataclass(frozen=True)
class KineticsSoundsIEMF31RunConfig(VGGSoundRunConfig):
    """The shared A/V runtime contract with IEMF31-specific serialization."""

    channels_last: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.channels_last and (self.mode != "fair_tuned" or self.method != METHOD_BILEVEL):
            raise ValueError("channels-last acceleration requires fair_tuned BiLevel")

    def to_dict(self) -> Dict[str, Any]:
        result = super().to_dict()
        if not self.channels_last:
            result.pop("channels_last")
        result.update(
            {
                "protocol_id": PROTOCOL_ID,
                "claim_text": CLAIM_TEXT,
                "preprocessing_policy": PREPROCESSING_POLICY,
                "core_architecture": (
                    "AVResNetSimplifiedMaskModel/concat/"
                    "shared_MLP_1024x512x31"
                ),
                "dataset_variant": "Brain-Cog-Lab/IEMF exact 31-class membership",
            }
        )
        return result


REFERENCE_MODES: Mapping[str, KineticsSoundsIEMF31RunConfig] = {
    "normal": KineticsSoundsIEMF31RunConfig(
        mode="normal",
        method=METHOD_NORMAL,
        description="IEMF31 canonical concat shared classifier; fused CE only",
        normal_learning_rate=3e-3,
    ),
    "full_v3": KineticsSoundsIEMF31RunConfig(
        mode="full_v3",
        method=METHOD_BILEVEL,
        description=(
            "IEMF31 persistent-U simplified-mask full-v3; fresh target streams, "
            "fixed rho, positive-part squared gaps"
        ),
        lr_theta=3e-3,
        lr_shared=3e-4,
        lr_u_audio=5e-3,
        lr_u_visual=3e-3,
        rho=20.0,
        inner_steps=1,
        penalty_mode=POSITIVE_PART_SQUARED,
        persistent_u=True,
        fresh_inner_batches=True,
        missing_mechanism=LEARNABLE_MASK,
    ),
}
ALL_MODES: Mapping[str, KineticsSoundsIEMF31RunConfig] = REFERENCE_MODES


def reference_mode(
    name: str,
    *,
    epochs: Optional[int] = None,
    num_workers: Optional[int] = None,
    split_variant: str = "primary",
    precision: Optional[str] = None,
) -> KineticsSoundsIEMF31RunConfig:
    if name not in ALL_MODES:
        raise KeyError("unknown Kinetics-Sounds IEMF31 mode {!r}".format(name))
    overrides: Dict[str, Any] = {"split_variant": split_variant}
    if epochs is not None:
        overrides["epochs"] = int(epochs)
    if num_workers is not None:
        overrides["num_workers"] = int(num_workers)
    if precision is not None:
        overrides["precision"] = precision
    return replace(ALL_MODES[name], **overrides)


def fair_tuned_config(
    *,
    method: str,
    epochs: int,
    batch_size: int,
    seed: int,
    num_workers: int,
    split_variant: str = "primary",
    optimizer: str = "sgd",
    learning_rate: Optional[float] = None,
    lr_theta: Optional[float] = None,
    lr_theta_audio: Optional[float] = None,
    lr_theta_visual: Optional[float] = None,
    lr_shared: Optional[float] = None,
    lr_u_audio: Optional[float] = None,
    lr_u_visual: Optional[float] = None,
    rho: Optional[float] = None,
    inner_steps: Optional[int] = None,
    inner_selection: Optional[str] = None,
    reference_context_grad: Optional[bool] = None,
    comparison_batch: Optional[str] = None,
    precision: str = "fp32",
    channels_last: bool = False,
    readout: str = "shared_mask",
    reference_mode: str = "online_u",
    reference_audio: Optional[float] = None,
    reference_visual: Optional[float] = None,
    penalty_mode: str = POSITIVE_PART_SQUARED,
    lse_mu: Optional[float] = None,
    unimodal_standalone: Optional[str] = None,
    standalone_head: str = "free",
) -> KineticsSoundsIEMF31RunConfig:
    """Construct one preregistered validation-only search cell."""

    if comparison_batch is None:
        comparison_batch = "disjoint" if method == METHOD_BILEVEL else "inner"
    if comparison_batch not in ("inner", "common", "disjoint"):
        raise ValueError("unknown comparison batch policy: " + comparison_batch)
    if comparison_batch != "inner" and method != METHOD_BILEVEL:
        raise ValueError("common comparison batches require BiLevel")
    if inner_selection is None:
        inner_selection = INNER_SELECTION_BEST_ITERATE if method == METHOD_BILEVEL else INNER_SELECTION_LAST
    if reference_context_grad is None:
        reference_context_grad = method == METHOD_BILEVEL
    if reference_context_grad and method != METHOD_BILEVEL:
        raise ValueError("reference-context gradients require BiLevel")
    if method != METHOD_BILEVEL and (lr_theta_audio is not None or lr_theta_visual is not None):
        raise ValueError("independent encoder LRs require fair_tuned BiLevel")
    if channels_last and method != METHOD_BILEVEL:
        raise ValueError("channels-last acceleration requires fair_tuned BiLevel")
    if method == METHOD_NORMAL:
        return KineticsSoundsIEMF31RunConfig(
            mode="fair_tuned",
            method=method,
            description="validation-only IEMF31 Normal search cell",
            split_variant=split_variant,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            num_workers=num_workers,
            optimizer=optimizer,
            precision=precision,
            normal_learning_rate=learning_rate,
        )
    return KineticsSoundsIEMF31RunConfig(
        mode="fair_tuned",
        method=method,
        description="validation-only IEMF31 persistent-U BiLevel search cell",
        split_variant=split_variant,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        optimizer=optimizer,
        precision=precision,
        channels_last=channels_last,
        lr_theta=lr_theta,
        lr_theta_audio=lr_theta_audio,
        lr_theta_visual=lr_theta_visual,
        lr_shared=lr_shared,
        lr_u_audio=lr_u_audio,
        lr_u_visual=lr_u_visual,
        rho=rho,
        inner_steps=inner_steps,
        inner_selection=inner_selection,
        reference_context_grad=reference_context_grad,
        comparison_batch=comparison_batch,
        penalty_mode=penalty_mode,
        readout=readout, reference_mode=reference_mode,
        reference_audio=reference_audio, reference_visual=reference_visual,
        lse_mu=lse_mu, unimodal_standalone=unimodal_standalone,
        standalone_head=standalone_head,
        persistent_u=True,
        fresh_inner_batches=True,
        missing_mechanism=LEARNABLE_MASK,
    )


class KineticsSoundsIEMF31V1Task(VGGSoundV1Task):
    """Bind the shared A/V task engine to the exact IEMF31 gate."""

    data_gate_class = KineticsSoundsIEMF31DataGate
    fused_dataset_class = KineticsSoundsIEMF31FusedDataset
    target_dataset_class = KineticsSoundsIEMF31TargetDataset
    fused_collate = staticmethod(collate_fused)
    target_collate = staticmethod(collate_target)
    dataset_name = "KINETICS_SOUNDS_IEMF31"
    model_dataset_name = "KINETICSSOUNDS"
    protocol_id = PROTOCOL_ID
    claim_scope = CLAIM_SCOPE
    labels = LABELS
    expected_head = ((1024, 512), (512, 31))

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if self.config.channels_last:
            # Parameter objects stay bound to their existing optimizers; only
            # convolution tensor strides change. Persist this numerical policy.
            self.model.to(memory_format=torch.channels_last)
            self.auxiliaries.to(memory_format=torch.channels_last)


def evaluate(
    model: Any,
    loader: Iterable[Any],
    *,
    split: str,
    device: torch.device,
    auxiliary_heads: Optional[torch.nn.ModuleDict] = None,
) -> Mapping[str, Any]:
    return _evaluate(model, loader, split=split, device=device, labels=LABELS, auxiliary_heads=auxiliary_heads)


__all__ = [
    "ALL_MODES",
    "CLAIM_SCOPE",
    "CLAIM_TEXT",
    "KineticsSoundsIEMF31RunConfig",
    "KineticsSoundsIEMF31V1Task",
    "METHOD_BILEVEL",
    "METHOD_NORMAL",
    "PROTOCOL_ID",
    "REFERENCE_MODES",
    "RESULT_LABEL",
    "evaluate",
    "fair_tuned_config",
    "reference_mode",
    "run_training",
]
