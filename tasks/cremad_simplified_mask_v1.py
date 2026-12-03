"""CREMA-D local-extension adapter for the paper-first v1 runtime.

This module is intentionally separate from ``tasks.CREMAD_task``.  The legacy
task can route through sum fusion, raw pad-zero forwards, and a validation set
containing test-tail examples; none of those paths satisfy the v1 reference.
"""

from __future__ import annotations

import json
import csv
import time
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataloader.cremad_v1 import (
    CREMADDataGate,
    CREMADFusedDataset,
    CREMADPairedTargetDataset,
    CREMADTargetDataset,
    LABELS,
    PREPROCESSING_POLICY,
    PROTOCOL_ID,
    collate_fused,
    collate_paired_target,
    collate_target,
)
from experiment_runtime import (
    CheckpointManager,
    CheckpointMetadata,
    ResumableBatchSampler,
    RunIdentity,
    SplitMetricAccumulator,
    seed_everything,
)
from model.simplified_mask import (
    AVResNetSimplifiedMaskModel,
    AVResNetSumFusionAblationModel,
)
from tasks.simplified_mask_bilevel import (
    FIXED_ZERO_TOKEN,
    GapDiagnostics,
    GapThetaBatchNormPolicy,
    IndependentInnerStreams,
    LEARNABLE_MASK,
    OptimizerConfig,
    POSITIVE_PART_SQUARED,
    POSITIVE_PART_LINEAR,
    LSE,
    validate_ladder_options,
    RAW_SQUARED,
    RAW_PAD_ZERO,
    PersistentAuxiliaryEncoders,
    SimplifiedMaskBiLevelEngine,
    TargetBatch,
    UUpdateMode,
    build_bilevel_optimizers,
    build_normal_optimizer,
    reset_auxiliary_u,
    INNER_SELECTION_BEST_ITERATE,
    INNER_SELECTION_LAST,
    INNER_SELECTION_MODES,
    validate_inner_steps,
)


METHOD_NORMAL = "Normal"
METHOD_BILEVEL = "BiLevel"
RESULT_LABEL = "paper_reference/simplified_mask"
CLAIM_SCOPE = "paper_first_local_extension"
CLAIM_TEXT = "CREMA-D local extension; not a paper numerical reproduction"

# The formal selected-ablation matrix registers these labels.  Each
# ablation mode below differs from ``full_v3`` on exactly one controlled axis.
ABLATION_RESET_U = "protocol_ablation/reset_u"
ABLATION_RAW_SQUARED_GAP = "protocol_ablation/raw_squared_gap"
ABLATION_SUM_FUSION = "protocol_ablation/sum_fusion"
ABLATION_PAD_ZERO = "protocol_ablation/pad_zero"
ABLATION_FIXED_ZERO_TOKEN = "protocol_ablation/fixed_zero_token"
ABLATION_BN_BUFFER_UPDATES = "protocol_ablation/bn_buffer_updates"
PROTOCOL_ABLATION_LABELS = frozenset(
    {
        ABLATION_RESET_U,
        ABLATION_RAW_SQUARED_GAP,
        ABLATION_SUM_FUSION,
        ABLATION_PAD_ZERO,
        ABLATION_FIXED_ZERO_TOKEN,
        ABLATION_BN_BUFFER_UPDATES,
    }
)


@dataclass(frozen=True)
class CREMADRunConfig:
    mode: str
    method: str
    description: str
    result_label: str = RESULT_LABEL
    claim_scope: str = CLAIM_SCOPE
    split_variant: str = "primary"
    seed: int = 999
    batch_size: int = 32
    epochs: int = 20
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    normal_learning_rate: Optional[float] = None
    lr_theta: Optional[float] = None
    lr_theta_audio: Optional[float] = None
    lr_theta_visual: Optional[float] = None
    lr_shared: Optional[float] = None
    lr_u_audio: Optional[float] = None
    lr_u_visual: Optional[float] = None
    rho: Optional[float] = None
    inner_steps: Optional[int] = None
    penalty_mode: Optional[str] = None
    persistent_u: bool = False
    fresh_inner_batches: bool = False
    fusion_kind: str = "concat"
    missing_mechanism: str = "none"
    gap_theta_bn_policy: str = GapThetaBatchNormPolicy.PRESERVE_BUFFERS.value
    inner_selection: str = INNER_SELECTION_LAST
    # Missing fields in historical saved configs mean detached reference context.
    reference_context_grad: bool = False
    comparison_batch: str = "inner"
    num_workers: int = 0
    readout: str = "shared_mask"
    reference_mode: str = "online_u"
    reference_audio: Optional[float] = None
    reference_visual: Optional[float] = None
    lse_mu: Optional[float] = None
    unimodal_standalone: Optional[str] = None
    standalone_head: str = "free"

    @property
    def ladder_enabled(self) -> bool:
        return (self.readout != "shared_mask" or self.reference_mode != "online_u"
                or self.penalty_mode in (LSE, POSITIVE_PART_LINEAR)
                or self.unimodal_standalone is not None)

    def __post_init__(self) -> None:
        validate_ladder_options(self.readout, self.reference_mode, self.reference_audio,
                                self.reference_visual, self.penalty_mode, self.lse_mu,
                                self.unimodal_standalone, self.standalone_head)
        if self.readout == "aux_heads" and self.optimizer != "adamw":
            raise ValueError("aux_heads requires AdamW for the round-two protocol")
        if self.ladder_enabled and (self.mode != "fair_tuned" or self.method != METHOD_BILEVEL):
            raise ValueError("ladder options require fair_tuned BiLevel")
        if self.comparison_batch not in ("inner", "common", "disjoint"):
            raise ValueError("unknown comparison batch policy: " + self.comparison_batch)
        if self.comparison_batch != "inner" and (self.mode != "fair_tuned" or self.method != METHOD_BILEVEL):
            raise ValueError("common comparison batches require fair_tuned BiLevel")
        for rate in (self.lr_theta_audio, self.lr_theta_visual):
            if rate is not None:
                if self.mode != "fair_tuned" or self.method != METHOD_BILEVEL:
                    raise ValueError("independent encoder LRs require fair_tuned BiLevel")
                if not math.isfinite(float(rate)) or float(rate) <= 0:
                    raise ValueError("encoder learning rates must be finite and positive")
        if self.reference_context_grad and (self.mode != "fair_tuned" or self.method != METHOD_BILEVEL):
            raise ValueError("reference-context gradients require fair_tuned BiLevel")
        if self.method not in (METHOD_NORMAL, METHOD_BILEVEL):
            raise ValueError("method must be Normal or BiLevel")
        if self.split_variant not in ("primary", "actor_disjoint"):
            raise ValueError("split_variant must be primary or actor_disjoint")
        if self.claim_scope != CLAIM_SCOPE:
            raise ValueError("CREMA-D v1 results must remain explicitly labelled local extension")
        if self.result_label != RESULT_LABEL and self.result_label not in PROTOCOL_ABLATION_LABELS:
            raise ValueError("CREMA-D v1 result label must be the reference or a registered protocol ablation")
        if self.seed < 0 or self.num_workers < 0 or self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("seed/workers must be non-negative and batch/epochs positive")
        if self.optimizer not in ("sgd", "adamw"):
            raise ValueError("CREMA-D optimizer must be validation-selected SGD or AdamW")
        if self.momentum < 0 or self.weight_decay < 0:
            raise ValueError("momentum and weight decay cannot be negative")
        if self.fusion_kind not in ("concat", "sum_of_logits"):
            raise ValueError("CREMA-D fusion must be concat or sum_of_logits")
        GapThetaBatchNormPolicy(self.gap_theta_bn_policy)
        if self.inner_selection not in INNER_SELECTION_MODES:
            raise ValueError("inner_selection must be one of {}".format(INNER_SELECTION_MODES))

        if self.method == METHOD_NORMAL:
            if self.normal_learning_rate is None or not math.isfinite(
                float(self.normal_learning_rate)
            ) or float(self.normal_learning_rate) <= 0:
                raise ValueError("Normal requires a finite positive learning rate")
            forbidden = (
                self.lr_theta,
                self.lr_shared,
                self.lr_u_audio,
                self.lr_u_visual,
                self.rho,
                self.inner_steps,
                self.penalty_mode,
            )
            if any(value is not None for value in forbidden):
                raise ValueError("Normal cannot configure masks, U, gaps, or BiLevel rates")
            if self.persistent_u or self.fresh_inner_batches:
                raise ValueError("Normal must not create masks/U/inner streams")
            if (
                self.fusion_kind != "concat"
                or self.missing_mechanism != "none"
                or self.gap_theta_bn_policy
                != GapThetaBatchNormPolicy.PRESERVE_BUFFERS.value
            ):
                raise ValueError("Normal reference uses concat and has no lower missing mechanism")
        else:
            validate_inner_steps(self.inner_steps)  # type: ignore[arg-type]
            rates = (self.lr_theta, self.lr_shared, self.lr_u_audio, self.lr_u_visual)
            if any(
                value is None
                or not math.isfinite(float(value))
                or float(value) <= 0
                for value in rates
            ):
                raise ValueError("BiLevel requires four finite positive learning rates")
            if self.rho is None or not math.isfinite(float(self.rho)) or float(self.rho) < 0:
                raise ValueError("BiLevel rho must be finite and non-negative")
            if self.penalty_mode not in (POSITIVE_PART_SQUARED, RAW_SQUARED, POSITIVE_PART_LINEAR, LSE):
                raise ValueError("unsupported BiLevel gap penalty")
            if not self.fresh_inner_batches:
                raise ValueError("BiLevel v1 requires fresh registered inner batches")
            if self.missing_mechanism not in (
                LEARNABLE_MASK,
                FIXED_ZERO_TOKEN,
                RAW_PAD_ZERO,
            ):
                raise ValueError("BiLevel requires a registered missing mechanism")
            self._assert_single_variable_ablation()
            if self.normal_learning_rate is not None:
                raise ValueError("BiLevel cannot configure Normal's optimizer")

    def _assert_single_variable_ablation(self) -> None:
        """Each registered ablation may differ from full_v3 on exactly one axis."""

        if self.result_label == ABLATION_RESET_U:
            if not self._matches_reference_except(persistent_u=False):
                raise ValueError("reset_u ablation may vary only the U update mode (RESET_TO_THETA)")
        elif self.result_label == ABLATION_RAW_SQUARED_GAP:
            if not self._matches_reference_except(penalty_mode=RAW_SQUARED):
                raise ValueError("raw_squared_gap ablation may vary only the gap penalty transform")
        elif self.result_label == ABLATION_SUM_FUSION:
            if not self._matches_reference_except(fusion_kind="sum_of_logits"):
                raise ValueError("sum_fusion ablation may vary only fusion/head architecture")
        elif self.result_label == ABLATION_PAD_ZERO:
            if not self._matches_reference_except(missing_mechanism=RAW_PAD_ZERO):
                raise ValueError("pad_zero ablation may vary only the raw missing mechanism")
        elif self.result_label == ABLATION_FIXED_ZERO_TOKEN:
            if not self._matches_reference_except(missing_mechanism=FIXED_ZERO_TOKEN):
                raise ValueError("fixed_zero_token ablation may vary only the feature slot")
        elif self.result_label == ABLATION_BN_BUFFER_UPDATES:
            if not self._matches_reference_except(
                gap_theta_bn_policy=GapThetaBatchNormPolicy.LEGACY_UPDATE_BUFFERS.value
            ):
                raise ValueError("bn_buffer_updates may vary only the gap-theta BN policy")
        else:
            if not self._matches_reference_except(**({"penalty_mode": self.penalty_mode} if self.ladder_enabled else {})):
                raise ValueError("full-v3 reference requires persistent U and positive-part squared gap")

    def _matches_reference_except(self, **changes: Any) -> bool:
        expected = {
            "persistent_u": True,
            "penalty_mode": POSITIVE_PART_SQUARED,
            "fusion_kind": "concat",
            "missing_mechanism": LEARNABLE_MASK,
            "gap_theta_bn_policy": GapThetaBatchNormPolicy.PRESERVE_BUFFERS.value,
        }
        expected.update(changes)
        return all(getattr(self, key) == value for key, value in expected.items())

    @property
    def u_update_mode(self) -> str:
        """RESET_TO_THETA for the reset_u ablation, PERSISTENT otherwise."""

        if self.method == METHOD_BILEVEL and not self.persistent_u:
            return UUpdateMode.RESET_TO_THETA.value
        return UUpdateMode.PERSISTENT.value

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        if self.standalone_head == "free":
            result.pop("standalone_head")
        # Preserve historical config serialization and checkpoint identity.
        if not self.ladder_enabled:
            for key in ("readout", "reference_mode", "reference_audio", "reference_visual", "lse_mu", "unimodal_standalone"):
                result.pop(key)
        else:
            result["reference_context_grad_effective"] = self.reference_context_grad and self.reference_mode == "online_u" and self.unimodal_standalone is None
        if self.comparison_batch == "inner":
            result.pop("comparison_batch")
        if not self.reference_context_grad:
            result.pop("reference_context_grad")
        if self.lr_theta_audio is None and self.lr_theta_visual is None:
            result.pop("lr_theta_audio")
            result.pop("lr_theta_visual")
        result.update(
            {
                "protocol_id": PROTOCOL_ID,
                "claim_text": CLAIM_TEXT,
                "preprocessing_policy": PREPROCESSING_POLICY,
                "selection_metric": "validation_macro_f1",
                "test_policy": "sealed_until_explicit_final_test_reload",
                "core_architecture": (
                    "AVResNetSimplifiedMaskModel/concat/shared_Linear_1024x6"
                    if self.fusion_kind == "concat"
                    else "AVResNetSumFusionAblationModel/sum_of_logits/2xLinear_512x6"
                ),
                "u_update_mode": self.u_update_mode,
            }
        )
        return result


REFERENCE_MODES: Mapping[str, CREMADRunConfig] = {
    "normal": CREMADRunConfig(
        mode="normal",
        method=METHOD_NORMAL,
        description="canonical concat shared classifier; fused CE only",
        normal_learning_rate=3e-3,
    ),
    "full_v3": CREMADRunConfig(
        mode="full_v3",
        method=METHOD_BILEVEL,
        description=(
            "persistent-U simplified-mask full-v3; fresh target streams, fixed rho, "
            "positive-part squared gaps"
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


ABLATION_MODES: Mapping[str, CREMADRunConfig] = {
    "reset_u": CREMADRunConfig(
        mode="reset_u",
        method=METHOD_BILEVEL,
        description=(
            "single-variable protocol ablation vs full_v3: reset U to theta and clear "
            "its optimizer state every outer iteration (UUpdateMode.RESET_TO_THETA)"
        ),
        result_label=ABLATION_RESET_U,
        lr_theta=3e-3,
        lr_shared=3e-4,
        lr_u_audio=5e-3,
        lr_u_visual=3e-3,
        rho=20.0,
        inner_steps=1,
        penalty_mode=POSITIVE_PART_SQUARED,
        persistent_u=False,
        fresh_inner_batches=True,
        missing_mechanism=LEARNABLE_MASK,
    ),
    "raw_squared_gap": CREMADRunConfig(
        mode="raw_squared_gap",
        method=METHOD_BILEVEL,
        description=(
            "single-variable protocol ablation vs full_v3: raw squared gap penalty "
            "without the positive-part clamp"
        ),
        result_label=ABLATION_RAW_SQUARED_GAP,
        lr_theta=3e-3,
        lr_shared=3e-4,
        lr_u_audio=5e-3,
        lr_u_visual=3e-3,
        rho=20.0,
        inner_steps=1,
        penalty_mode=RAW_SQUARED,
        persistent_u=True,
        fresh_inner_batches=True,
        missing_mechanism=LEARNABLE_MASK,
    ),
    "sum_fusion": CREMADRunConfig(
        mode="sum_fusion", method=METHOD_BILEVEL,
        description="CREMA-D ambiguity ablation: historical per-modality Linear logits summed",
        result_label=ABLATION_SUM_FUSION, lr_theta=3e-3, lr_shared=3e-4,
        lr_u_audio=5e-3, lr_u_visual=3e-3, rho=20.0, inner_steps=1,
        penalty_mode=POSITIVE_PART_SQUARED, persistent_u=True,
        fresh_inner_batches=True, fusion_kind="sum_of_logits",
        missing_mechanism=LEARNABLE_MASK,
    ),
    "pad_zero": CREMADRunConfig(
        mode="pad_zero", method=METHOD_BILEVEL,
        description="CREMA-D ambiguity ablation: zero missing raw input and execute both encoders",
        result_label=ABLATION_PAD_ZERO, lr_theta=3e-3, lr_shared=3e-4,
        lr_u_audio=5e-3, lr_u_visual=3e-3, rho=20.0, inner_steps=1,
        penalty_mode=POSITIVE_PART_SQUARED, persistent_u=True,
        fresh_inner_batches=True, missing_mechanism=RAW_PAD_ZERO,
    ),
    "fixed_zero_token": CREMADRunConfig(
        mode="fixed_zero_token", method=METHOD_BILEVEL,
        description="single-variable ablation: fixed zero encoded feature slot; persistent U retained",
        result_label=ABLATION_FIXED_ZERO_TOKEN, lr_theta=3e-3, lr_shared=3e-4,
        lr_u_audio=5e-3, lr_u_visual=3e-3, rho=20.0, inner_steps=1,
        penalty_mode=POSITIVE_PART_SQUARED, persistent_u=True,
        fresh_inner_batches=True, missing_mechanism=FIXED_ZERO_TOKEN,
    ),
    "bn_buffer_updates": CREMADRunConfig(
        mode="bn_buffer_updates", method=METHOD_BILEVEL,
        description="single-variable ablation: gap-only theta forward advances BN buffers",
        result_label=ABLATION_BN_BUFFER_UPDATES, lr_theta=3e-3, lr_shared=3e-4,
        lr_u_audio=5e-3, lr_u_visual=3e-3, rho=20.0, inner_steps=1,
        penalty_mode=POSITIVE_PART_SQUARED, persistent_u=True,
        fresh_inner_batches=True, missing_mechanism=LEARNABLE_MASK,
        gap_theta_bn_policy=GapThetaBatchNormPolicy.LEGACY_UPDATE_BUFFERS.value,
    ),
}


ALL_MODES: Mapping[str, CREMADRunConfig] = {**REFERENCE_MODES, **ABLATION_MODES}


def reference_mode(
    name: str,
    *,
    epochs: Optional[int] = None,
    num_workers: Optional[int] = None,
    split_variant: str = "primary",
) -> CREMADRunConfig:
    if name not in ALL_MODES:
        raise KeyError("unknown CREMA-D v1 mode {!r}".format(name))
    overrides: Dict[str, Any] = {"split_variant": split_variant}
    if epochs is not None:
        overrides["epochs"] = int(epochs)
    if num_workers is not None:
        overrides["num_workers"] = int(num_workers)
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
    readout: str = "shared_mask",
    reference_mode: str = "online_u",
    reference_audio: Optional[float] = None,
    reference_visual: Optional[float] = None,
    penalty_mode: str = POSITIVE_PART_SQUARED,
    lse_mu: Optional[float] = None,
    unimodal_standalone: Optional[str] = None,
    standalone_head: str = "free",
) -> CREMADRunConfig:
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
    if method == METHOD_NORMAL:
        return CREMADRunConfig(
            mode="fair_tuned",
            method=method,
            description="validation-only Normal search cell for the local extension",
            split_variant=split_variant,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            num_workers=num_workers,
            optimizer=optimizer,
            normal_learning_rate=learning_rate,
        )
    return CREMADRunConfig(
        mode="fair_tuned",
        method=method,
        description="validation-only persistent-U BiLevel search cell for the local extension",
        split_variant=split_variant,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        optimizer=optimizer,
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


class CoreStateAdapter:
    """Expose only the Normal/BiLevel common core to checkpointing."""

    def __init__(self, model: AVResNetSimplifiedMaskModel) -> None:
        self.model = model

    def state_dict(self) -> Mapping[str, torch.Tensor]:
        return self.model.core_state_dict()

    def load_state_dict(self, state: Mapping[str, torch.Tensor], strict: bool = True) -> Any:
        expected = set(self.model.core_state_dict())
        if strict and set(state) != expected:
            raise ValueError("checkpoint common-core keys differ from model")
        merged = self.model.state_dict()
        for key, value in state.items():
            if key not in expected:
                if strict:
                    raise ValueError("unexpected common-core key: {}".format(key))
                continue
            merged[key] = value
        return self.model.load_state_dict(merged, strict=True)


def _seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


class CheckpointableInnerStreams(IndependentInnerStreams):
    """Advance sampler cursors only after their preceding U step commits."""

    def __init__(
        self,
        sources: Mapping[str, Iterable[TargetBatch]],
        samplers: Mapping[str, ResumableBatchSampler],
    ) -> None:
        super().__init__(sources)
        if set(samplers) != set(sources):
            raise ValueError("inner sampler/source modality mismatch")
        self.samplers = dict(samplers)
        self.pending = {modality: False for modality in sources}

    def _commit_pending(self, modality: str) -> None:
        if self.pending[modality]:
            self.samplers[modality].mark_consumed()
            self.pending[modality] = False

    def next(self, modality: str) -> TargetBatch:
        self._commit_pending(modality)
        batch = super().next(modality)
        self.pending[modality] = True
        return batch

    def flush_consumed(self) -> None:
        for modality in self.pending:
            self._commit_pending(modality)


def _architecture_signature(
    model: AVResNetSimplifiedMaskModel,
    auxiliaries: Optional[PersistentAuxiliaryEncoders],
    config: CREMADRunConfig,
) -> Mapping[str, Any]:
    return {
        "template": "AVResNetSimplifiedMaskModel",
        "dataset": "CREMAD",
        "modality_order": list(model.modality_names),
        "feature_dims": dict(model.feature_dims),
        "fusion": config.fusion_kind,
        "core": [[key, list(shape)] for key, shape in model.core_signature()],
        "head_linear_shapes": [list(shape) for shape in model.head_linear_shapes()],
        "head_trainable_parameters": sum(
            parameter.numel() for parameter in model.head.parameters()
        ),
        "auxiliary": {
            "masks": [[key, list(shape)] for key, shape in model.auxiliary_signature()],
            "persistent_u": []
            if auxiliaries is None
            else [[key, list(shape)] for key, shape in auxiliaries.signature()],
            **({"aux_heads": [[m, [model.feature_dims[m], model.head_linear_shapes()[-1][1]]]
                              for m in model.modality_names]} if config.readout == "aux_heads" else {}),
            "missing_mechanism": config.missing_mechanism,
        },
        "claim_scope": CLAIM_SCOPE,
    }


class CREMADV1Task:
    """Own the canonical model, audited loaders, optimizers and artifacts."""

    def __init__(
        self,
        *,
        config: CREMADRunConfig,
        data_root: str,
        artifact_root: str,
        config_id: str,
        device: torch.device,
        resume: bool = False,
        model_factory: Optional[Callable[[bool], AVResNetSimplifiedMaskModel]] = None,
        preprocessed_cache_dir: Optional[str] = None,
    ) -> None:
        self.config = config
        self.device = device
        self.repo_root = Path(__file__).resolve().parents[1]
        self.gate = CREMADDataGate(
            data_root,
            split_variant=config.split_variant,
            preprocessed_cache_dir=preprocessed_cache_dir,
        )
        seed_everything(config.seed)
        create_masks = (
            config.method == METHOD_BILEVEL
            and config.missing_mechanism == LEARNABLE_MASK
        )
        if model_factory is None:
            if config.fusion_kind == "sum_of_logits":
                model_factory = lambda masks: AVResNetSumFusionAblationModel(
                    create_masks=masks
                )
            else:
                model_factory = lambda masks: AVResNetSimplifiedMaskModel.for_dataset(
                    "CREMAD", create_masks=masks
                )
        self.model = model_factory(create_masks).to(device)
        if tuple(self.model.modality_names) != ("audio", "visual"):
            raise AssertionError("CREMA-D modality order must be audio, visual")
        if dict(self.model.feature_dims) != {"audio": 512, "visual": 512}:
            raise AssertionError("CREMA-D encoders must expose two 512-d slots")
        expected_head = (
            ((1024, 6),)
            if config.fusion_kind == "concat"
            else ((512, 6), (512, 6))
        )
        if self.model.head_linear_shapes() != expected_head:
            raise AssertionError(
                "CREMA-D {} head differs from {}".format(
                    config.fusion_kind, expected_head
                )
            )
        if config.method == METHOD_NORMAL and self.model.has_learnable_masks:
            raise AssertionError("Normal must not create learnable masks")
        if config.method == METHOD_BILEVEL and config.missing_mechanism == LEARNABLE_MASK:
            if not self.model.has_learnable_masks:
                raise AssertionError("learnable-mask BiLevel must create masks")
            for mask in self.model.mask_tokens.values():
                if tuple(mask.shape) != (512,) or torch.count_nonzero(mask).item() != 0:
                    raise AssertionError("CREMA-D masks must be zero-initialized 512-vectors")
        elif self.model.has_learnable_masks:
            raise AssertionError("fixed-zero/raw-pad-zero modes must not create masks")

        self.core_state = CoreStateAdapter(self.model)
        self.auxiliaries: Optional[PersistentAuxiliaryEncoders] = None
        self.auxiliary_heads: Optional[nn.ModuleDict] = None
        self.engine: Optional[SimplifiedMaskBiLevelEngine] = None
        if config.method == METHOD_NORMAL:
            optimizer = build_normal_optimizer(
                self.model,
                learning_rate=float(config.normal_learning_rate),
                kind=config.optimizer,
                momentum=config.momentum,
                weight_decay=config.weight_decay,
            )
            self.optimizers: Dict[str, torch.optim.Optimizer] = {"core": optimizer}
        else:
            self.auxiliaries = PersistentAuxiliaryEncoders(self.model).to(device)
            optimizer_config = OptimizerConfig(
                kind=config.optimizer,
                lr_theta=float(config.lr_theta),
                lr_theta_by_modality=(
                    {} if config.lr_theta_audio is None and config.lr_theta_visual is None
                    else {"audio": float(config.lr_theta_audio if config.lr_theta_audio is not None else config.lr_theta),
                          "visual": float(config.lr_theta_visual if config.lr_theta_visual is not None else config.lr_theta)}
                ),
                lr_shared=float(config.lr_shared),
                lr_u={
                    "audio": float(config.lr_u_audio),
                    "visual": float(config.lr_u_visual),
                },
                momentum=config.momentum,
                weight_decay=config.weight_decay,
            )
            self.optimizers = build_bilevel_optimizers(
                self.model,
                self.auxiliaries,
                optimizer_config,
                missing_value=config.missing_mechanism,
            )
            if config.readout == "aux_heads":
                # Construct after the common model and U: their RNG sequence is unchanged.
                self.auxiliary_heads = nn.ModuleDict({
                    m: nn.Linear(self.model.feature_dims[m], self.model.head_linear_shapes()[-1][1])
                    for m in self.model.modality_names
                }).to(device)
                self.optimizers["aux_heads"] = torch.optim.AdamW(
                    [{"params": head.parameters()} for head in self.auxiliary_heads.values()],
                    lr=float(config.lr_shared), weight_decay=config.weight_decay,
                )
            self.engine = SimplifiedMaskBiLevelEngine(
                model=self.model,
                auxiliaries=self.auxiliaries,
                optimizers=self.optimizers,
                rho={"audio": float(config.rho), "visual": float(config.rho)},
                inner_steps_T=validate_inner_steps(config.inner_steps),  # type: ignore[arg-type]
                penalty_mode=str(config.penalty_mode),
                gap_theta_bn_policy=config.gap_theta_bn_policy,
                inner_selection=config.inner_selection,
                reference_context_grad=config.reference_context_grad,
                comparison_batch=config.comparison_batch,
                sampling_seed=config.seed,
                readout=config.readout,
                reference_mode=config.reference_mode,
                reference_audio=config.reference_audio,
                reference_visual=config.reference_visual,
                lse_mu=config.lse_mu,
                unimodal_standalone=config.unimodal_standalone,
                standalone_head=config.standalone_head,
                auxiliary_heads=self.auxiliary_heads,
                missing_value=config.missing_mechanism,
            )
        self.schedulers: Dict[str, Any] = {}

        self.train_dataset = CREMADFusedDataset(self.gate, "train")
        self.outer_sampler = ResumableBatchSampler(
            self.train_dataset,
            config.batch_size,
            shuffle=True,
            drop_last=False,
            seed=config.seed,
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_sampler=self.outer_sampler,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_fused,
            worker_init_fn=_seed_worker,
        )
        self.validation_dataset = CREMADFusedDataset(self.gate, "validation")
        self.validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_fused,
            worker_init_fn=_seed_worker,
        )

        self.inner_samplers: Dict[str, ResumableBatchSampler] = {}
        self.inner_loaders: Dict[str, DataLoader] = {}
        if config.method == METHOD_BILEVEL:
            for offset, modality in enumerate(("audio", "visual"), start=1):
                if config.missing_mechanism == RAW_PAD_ZERO:
                    dataset = CREMADPairedTargetDataset(self.gate, "train", modality)
                    inner_collate = collate_paired_target
                else:
                    dataset = CREMADTargetDataset(self.gate, "train", modality)
                    inner_collate = collate_target
                sampler = ResumableBatchSampler(
                    dataset,
                    config.batch_size,
                    shuffle=True,
                    drop_last=False,
                    seed=config.seed + 1009 * offset,
                )
                self.inner_samplers[modality] = sampler
                self.inner_loaders[modality] = DataLoader(
                    dataset,
                    batch_sampler=sampler,
                    num_workers=config.num_workers,
                    pin_memory=device.type == "cuda",
                    collate_fn=inner_collate,
                    worker_init_fn=_seed_worker,
                )

        identity = RunIdentity(
            dataset="CREMAD",
            method=config.method,
            protocol_id=PROTOCOL_ID,
            config_id=config_id,
            seed=config.seed,
        )
        metadata = CheckpointMetadata(
            identity=identity,
            config=config.to_dict(),
            architecture_signature=_architecture_signature(self.model, self.auxiliaries, config),
            labels=LABELS,
        )
        self.checkpoints = CheckpointManager(artifact_root, metadata, resume=resume)

    @property
    def checkpoint_masks(self) -> Mapping[str, torch.Tensor]:
        if not self.model.has_learnable_masks:
            return {}
        return dict(self.model.mask_tokens.items())

    @property
    def checkpoint_auxiliaries(self) -> Mapping[str, nn.Module]:
        if self.auxiliaries is None:
            return {}
        result = {
            modality: self.auxiliaries[modality]
            for modality in self.model.modality_names
        }
        if self.auxiliary_heads is not None:
            result["aux_heads"] = self.auxiliary_heads
        return result

    @property
    def checkpoint_samplers(self) -> Mapping[str, Any]:
        result: Dict[str, Any] = {"outer": self.outer_sampler}
        for modality, sampler in self.inner_samplers.items():
            result["inner:" + modality] = sampler
        return result

    def make_inner_streams(self) -> CheckpointableInnerStreams:
        if not self.inner_loaders:
            raise RuntimeError("Normal has no independent inner streams")
        return CheckpointableInnerStreams(self.inner_loaders, self.inner_samplers)

    def reset_auxiliary_u_from_theta(self) -> None:
        """RESET_TO_THETA arm: copy theta into U and clear its optimizer state.

        Delegates to the shared engine interface so the reset semantics stay in
        one place; only the ``reset_u`` ablation (``persistent_u`` false) calls it.
        """

        if self.auxiliaries is None or self.engine is None:
            raise RuntimeError("Normal has no auxiliary U to reset")
        reset_auxiliary_u(
            self.model,
            self.auxiliaries,
            self.optimizers,
            clear_optimizer_state=True,
        )

    def make_test_loader(self) -> DataLoader:
        # Sole construction site for the selected protocol's sealed test dataset.
        dataset = CREMADFusedDataset(self.gate, "test")
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=collate_fused,
            worker_init_fn=_seed_worker,
        )

    def restore(self, checkpoint: str = "last", strict_cuda_rng: bool = True) -> Any:
        payload = self.checkpoints.load_payload(checkpoint, map_location="cpu")
        restored_outer_iteration = int(
            payload["state"]["extra"].get("engine_outer_iteration", -1)
        )
        del payload
        position = self.checkpoints.restore(
            checkpoint=checkpoint,
            core_model=self.core_state,
            masks=self.checkpoint_masks,
            auxiliary_u=self.checkpoint_auxiliaries,
            optimizers=self.optimizers,
            schedulers=self.schedulers,
            samplers=self.checkpoint_samplers,
            map_location=self.device,
            strict_cuda_rng=strict_cuda_rng,
        )
        if self.engine is not None:
            self.engine.outer_iteration = (
                position.global_step
                if restored_outer_iteration < 0
                else restored_outer_iteration
            )
        return position


def evaluate(
    model: AVResNetSimplifiedMaskModel,
    loader: Iterable[Any],
    *,
    split: str,
    device: torch.device,
    auxiliary_heads: Optional[nn.ModuleDict] = None,
) -> Mapping[str, Any]:
    """Compute split-level fused and modality diagnostic metrics."""

    model.eval()
    if auxiliary_heads is not None:
        auxiliary_heads.eval()
    names = ["fused", "audio_zero", "visual_zero"]
    if auxiliary_heads is not None:
        names.extend(("audio_aux", "visual_aux"))
    if model.has_learnable_masks:
        names.extend(("audio_mask", "visual_mask"))
    meters = {name: SplitMetricAccumulator(LABELS, split) for name in names}
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            encoded = {
                modality: model.encode_modality(modality, batch.inputs[modality])
                for modality in model.modality_names
            }
            logits: Dict[str, torch.Tensor] = {
                "fused": model.fuse_encoded(encoded),
                "audio_zero": model.classify_masked_feature(
                    "audio", encoded["audio"], missing_value="zero"
                ),
                "visual_zero": model.classify_masked_feature(
                    "visual", encoded["visual"], missing_value="zero"
                ),
            }
            if auxiliary_heads is not None:
                logits.update({m + "_aux": auxiliary_heads[m](encoded[m]) for m in model.modality_names})
            if model.has_learnable_masks:
                logits.update(
                    {
                        "audio_mask": model.classify_masked_feature(
                            "audio", encoded["audio"], missing_value="mask"
                        ),
                        "visual_mask": model.classify_masked_feature(
                            "visual", encoded["visual"], missing_value="mask"
                        ),
                    }
                )
            for name, values in logits.items():
                loss = criterion(values, batch.labels.long())
                meters[name].update(
                    batch.labels,
                    logits=values,
                    loss=loss,
                    loss_reduction="mean",
                )
    computed = {name: meter.compute().to_dict() for name, meter in meters.items()}
    return {
        **({"aux_heads": {m: computed[m + "_aux"] for m in model.modality_names}}
           if auxiliary_heads is not None else {}),
        "split": str(split),
        "fused": computed["fused"],
        "literal_zero": {
            "audio": computed["audio_zero"],
            "visual": computed["visual_zero"],
        },
        "learned_mask": None
        if not model.has_learnable_masks
        else {
            "audio": computed["audio_mask"],
            "visual": computed["visual_mask"],
        },
    }


def _train_normal_epoch(
    task: CREMADV1Task, *, epoch: int, emit: Callable[[str], None]
) -> Mapping[str, Any]:
    task.model.train()
    optimizer = task.optimizers["core"]
    criterion = nn.CrossEntropyLoss()
    sample_count = 0
    loss_sum = 0.0
    correct = 0
    for batch in task.train_loader:
        batch = batch.to(task.device)
        optimizer.zero_grad(set_to_none=True)
        logits = task.model.forward_fused(batch.inputs)
        loss = criterion(logits, batch.labels.long())
        loss.backward()
        optimizer.step()
        task.outer_sampler.mark_consumed()
        size = int(batch.labels.numel())
        sample_count += size
        loss_sum += float(loss.detach().item()) * size
        correct += int((logits.argmax(dim=1) == batch.labels).sum().item())
        if task.outer_sampler.consumed_batches % 50 == 0:
            emit(
                json.dumps(
                    {
                        "kind": "train_progress",
                        "epoch": epoch,
                        "outer_batches": task.outer_sampler.consumed_batches,
                        "outer_batches_total": len(task.outer_sampler),
                        "loss": float(loss.detach().item()),
                    },
                    sort_keys=True,
                )
            )
    return {
        "num_samples": sample_count,
        "num_outer_steps": task.outer_sampler.consumed_batches,
        "loss": loss_sum / sample_count,
        "accuracy": correct / sample_count,
    }


def _train_bilevel_epoch(
    task: CREMADV1Task, *, epoch: int, emit: Callable[[str], None]
) -> Mapping[str, Any]:
    assert task.engine is not None
    task.engine.diagnostics = GapDiagnostics(task.model.modality_names)
    streams = task.make_inner_streams() if task.engine.needs_inner else None
    resets_u = not task.config.persistent_u
    fused_loss_sum = 0.0
    total_loss_sum = 0.0
    steps = 0
    if task.device.type == "cuda":
        torch.cuda.synchronize(task.device)
    started = time.perf_counter()
    for outer_batch in task.train_loader:
        if resets_u:
            task.reset_auxiliary_u_from_theta()
        diagnostics = task.engine.step(outer_batch, streams)
        if streams is not None:
            streams.flush_consumed()
        task.outer_sampler.mark_consumed()
        fused_loss_sum += diagnostics.fused_loss
        total_loss_sum += diagnostics.total_loss
        steps += 1
        if steps % 50 == 0:
            emit(
                json.dumps(
                    {
                        "kind": "train_progress",
                        "epoch": epoch,
                        "outer_batches": steps,
                        "outer_batches_total": len(task.outer_sampler),
                        "fused_loss": diagnostics.fused_loss,
                        "total_loss": diagnostics.total_loss,
                        "gap_raw": diagnostics.gap_raw,
                        "mask_gradient_norm": diagnostics.gradient_norms["mask"],
                    },
                    sort_keys=True,
                )
            )
    if task.device.type == "cuda":
        torch.cuda.synchronize(task.device)
    return {
        "sec_per_epoch": time.perf_counter() - started,
        **({"standalone_train_ce": total_loss_sum / steps} if task.config.unimodal_standalone else {}),
        "num_outer_steps": steps,
        "fused_loss_mean_per_batch": fused_loss_sum / steps,
        "total_loss_mean_per_batch": total_loss_sum / steps,
        "bilevel": task.engine.diagnostics.summary(),
    }


def run_training(
    task: CREMADV1Task,
    *,
    start_epoch: int = 1,
    global_step: int = 0,
    emit: Optional[Callable[[str], None]] = None,
    retain_epochs: Iterable[int] = (),
) -> Mapping[str, Any]:
    """Train to the frozen budget and atomically maintain last/best files."""

    if emit is None:
        emit = print
    last_record: Dict[str, Any] = {}
    for epoch in range(int(start_epoch), task.config.epochs + 1):
        if task.config.method == METHOD_NORMAL:
            train_record = _train_normal_epoch(task, epoch=epoch, emit=emit)
        else:
            train_record = _train_bilevel_epoch(task, epoch=epoch, emit=emit)
        epoch_steps = int(train_record["num_outer_steps"])
        global_step += epoch_steps
        validation = evaluate(
            task.model,
            task.validation_loader,
            split="validation",
            device=task.device,
            auxiliary_heads=task.auxiliary_heads,
        )
        if task.config.unimodal_standalone:
            validation = dict(validation)
            validation["multimodal_fused"] = validation["fused"]
            validation["fused"] = validation["learned_mask"][task.config.unimodal_standalone]
            validation["selection_readout"] = task.config.unimodal_standalone + "_mask"
        fused = validation["fused"]
        if task.engine is not None:
            row = {"epoch": epoch, "val_macro_f1": fused["macro_f1"], "val_accuracy": fused["accuracy"],
                   **train_record["bilevel"].get("ladder", {}), "sec_per_epoch": train_record["sec_per_epoch"]}
            if task.config.unimodal_standalone:
                row["standalone_train_ce"] = train_record["standalone_train_ce"]
            csv_path = task.checkpoints.paths.run_dir / (task.checkpoints.paths.run_dir.parent.name + ".csv")
            with csv_path.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if handle.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
        checkpoint_paths = task.checkpoints.save_epoch(
            epoch=epoch,
            global_step=global_step,
            validation_metrics=fused,
            core_model=task.core_state,
            masks=task.checkpoint_masks,
            auxiliary_u=task.checkpoint_auxiliaries,
            optimizers=task.optimizers,
            schedulers=task.schedulers,
            samplers=task.checkpoint_samplers,
            extra_state={
                "mode": task.config.mode,
                "result_label": task.config.result_label,
                "claim_scope": task.config.claim_scope,
                "split_id": task.gate.split_id,
                "engine_outer_iteration": 0
                if task.engine is None
                else task.engine.outer_iteration,
                "train": train_record,
                "validation_diagnostics": validation,
            },
            epoch_complete=True,
            retain_epoch=epoch in retain_epochs,
        )
        record = {
            "kind": "epoch",
            "epoch": epoch,
            "epoch_budget": task.config.epochs,
            "train": train_record,
            "validation": validation,
            "checkpoint": checkpoint_paths,
        }
        emit(json.dumps(record, sort_keys=True))
        emit(
            "[{epoch:03d}/{budget:03d}]-Validation-Acc:{acc:.6f}"
            "-Acc_a:{acc_a:.6f}-Acc_v:{acc_v:.6f}"
            "-mF1:{f1:.6f}-mF1_a:{f1_a:.6f}-mF1_v:{f1_v:.6f}".format(
                epoch=epoch,
                budget=task.config.epochs,
                acc=fused["accuracy"],
                acc_a=validation["literal_zero"]["audio"]["accuracy"],
                acc_v=validation["literal_zero"]["visual"]["accuracy"],
                f1=fused["macro_f1"],
                f1_a=validation["literal_zero"]["audio"]["macro_f1"],
                f1_v=validation["literal_zero"]["visual"]["macro_f1"],
            )
        )
        last_record = record
    if start_epoch > task.config.epochs:
        raise ValueError("resume checkpoint is already at/beyond the requested epoch budget")
    artifacts = task.checkpoints.assert_complete_artifacts()
    return {
        "last_epoch": last_record,
        "artifacts": artifacts,
        "global_step": global_step,
    }


__all__ = [
    "ABLATION_MODES",
    "ABLATION_RAW_SQUARED_GAP",
    "ABLATION_RESET_U",
    "ALL_MODES",
    "CLAIM_SCOPE",
    "CLAIM_TEXT",
    "CREMADRunConfig",
    "CREMADV1Task",
    "CoreStateAdapter",
    "METHOD_BILEVEL",
    "METHOD_NORMAL",
    "PROTOCOL_ABLATION_LABELS",
    "REFERENCE_MODES",
    "RESULT_LABEL",
    "evaluate",
    "fair_tuned_config",
    "reference_mode",
    "run_training",
]
