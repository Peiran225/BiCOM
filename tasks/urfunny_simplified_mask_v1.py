"""UR-Funny paper-first adapter for the simplified-mask v1 runtime.

This module is intentionally separate from ``tasks.URFunny_task`` and
``tasks.urfunny_bilevel_train``.  The legacy path routes through
``Later_Fusion_Model_Sum`` and reads sequence token 0 without a padding mask;
neither satisfies the v1 reference.  Here Normal and BiLevel share one canonical
three-modality ``d=768, H=8, L=4`` Transformer with padding-aware pooling, a
concat ``2304 -> 1024 -> 2`` MLP head, and (for BiLevel only) three
zero-initialized 768-d mask tokens plus persistent per-modality U encoders.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataloader.urfunny_v1 import (
    LABELS,
    MODALITY_ORDER,
    PREPROCESSING_POLICY,
    PROTOCOL_ID,
    SOURCE_FEATURE_DIMS,
    URFunnyDataGate,
    URFunnyFusedDataset,
    URFunnyTargetDataset,
    collate_fused,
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
from model.simplified_mask import SequenceTransformerSimplifiedMaskModel
from tasks.simplified_mask_bilevel import (
    FIXED_ZERO_TOKEN,
    GapDiagnostics,
    IndependentInnerStreams,
    INNER_SELECTION_BEST_ITERATE,
    INNER_SELECTION_LAST,
    INNER_SELECTION_MODES,
    LEARNABLE_MASK,
    OptimizerConfig,
    POSITIVE_PART_SQUARED,
    RAW_SQUARED,
    PersistentAuxiliaryEncoders,
    SimplifiedMaskBiLevelEngine,
    TargetBatch,
    UUpdateMode,
    build_bilevel_optimizers,
    build_normal_optimizer,
    reset_auxiliary_u,
    validate_inner_steps,
)
from model.simplified_mask import HeadSpec


METHOD_NORMAL = "Normal"
METHOD_BILEVEL = "BiLevel"
RESULT_LABEL = "paper_reference/simplified_mask"
CLAIM_SCOPE = "paper_reference"
CLAIM_TEXT = "UR-Funny paper-first reference; not a PDF numerical reproduction"

ABLATION_CLAIM_SCOPE = "protocol_ablation"

# Protocol-ablation taxonomy realized *by URFunnyV1Task* (see the manifest
# The formal selected-ablation matrix registers these labels.  Each
# REQUIRED_PROTOCOL_ABLATIONS["urfunny"]).  Each BiLevel ablation below differs
# from ``full_v3`` on exactly one controlled axis; ``linear_head`` is a Normal
# ablation that differs from the Normal reference only in the shared-head
# architecture. ``independent_head`` is realized by
# ``tasks.urfunny_protocol_ablations_v1``.
ABLATION_RESET_U = "protocol_ablation/reset_u"
ABLATION_RAW_SQUARED_GAP = "protocol_ablation/raw_squared_gap"
ABLATION_FIXED_ZERO_TOKEN = "protocol_ablation/fixed_zero_token"
ABLATION_LINEAR_HEAD = "protocol_ablation/linear_head"
PROTOCOL_ABLATION_LABELS = frozenset(
    {
        ABLATION_RESET_U,
        ABLATION_RAW_SQUARED_GAP,
        ABLATION_FIXED_ZERO_TOKEN,
        ABLATION_LINEAR_HEAD,
    }
)

HEAD_CANONICAL_MLP = "canonical_mlp"
HEAD_LEGACY_LINEAR = "legacy_linear"
CANONICAL_HEAD_LINEAR_SHAPES = ((2304, 1024), (1024, 2))
LEGACY_LINEAR_HEAD_SPEC = HeadSpec(2)  # single Linear(2304, 2)
LEGACY_LINEAR_HEAD_LINEAR_SHAPES = ((2304, 2),)


@dataclass(frozen=True)
class URFunnyRunConfig:
    mode: str
    method: str
    description: str
    result_label: str = RESULT_LABEL
    claim_scope: str = CLAIM_SCOPE
    seed: int = 999
    batch_size: int = 32
    epochs: int = 20
    optimizer: str = "adamw"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    normal_learning_rate: Optional[float] = None
    lr_theta: Optional[float] = None
    lr_shared: Optional[float] = None
    lr_u_audio: Optional[float] = None
    lr_u_visual: Optional[float] = None
    lr_u_text: Optional[float] = None
    rho: Optional[float] = None
    inner_steps: Optional[int] = None
    penalty_mode: Optional[str] = None
    persistent_u: bool = False
    fresh_inner_batches: bool = False
    missing_mechanism: str = LEARNABLE_MASK
    head_variant: str = HEAD_CANONICAL_MLP
    num_workers: int = 0
    comparison_batch: str = "inner"
    lr_theta_audio: Optional[float] = None
    lr_theta_visual: Optional[float] = None
    lr_theta_text: Optional[float] = None
    inner_selection: str = INNER_SELECTION_LAST
    reference_context_grad: bool = False

    def __post_init__(self) -> None:
        if self.comparison_batch not in ("inner", "common"):
            raise ValueError("comparison_batch must be inner or common")
        if self.comparison_batch != "inner" and (self.mode != "fair_tuned" or self.method != METHOD_BILEVEL):
            raise ValueError("common comparison is a fair_tuned BiLevel option")
        rates = tuple(getattr(self, "lr_theta_" + m) for m in ('audio', 'visual', 'text'))
        if any(v is not None and (not math.isfinite(v) or v <= 0) for v in rates):
            raise ValueError("per-modality outer learning rates must be finite and positive")
        if self.inner_selection not in INNER_SELECTION_MODES:
            raise ValueError("invalid inner selection")
        if self.mode != "fair_tuned" and (any(v is not None for v in rates) or self.inner_selection != INNER_SELECTION_LAST or self.reference_context_grad):
            raise ValueError("new search controls require fair_tuned mode")
        if self.method == METHOD_NORMAL and (any(v is not None for v in rates) or self.inner_selection != INNER_SELECTION_LAST or self.reference_context_grad):
            raise ValueError("Normal cannot configure BiLevel search controls")
        if self.method not in (METHOD_NORMAL, METHOD_BILEVEL):
            raise ValueError("method must be Normal or BiLevel")
        if self.head_variant not in (HEAD_CANONICAL_MLP, HEAD_LEGACY_LINEAR):
            raise ValueError("head_variant must be canonical_mlp or legacy_linear")
        if self.missing_mechanism not in (LEARNABLE_MASK, FIXED_ZERO_TOKEN):
            raise ValueError("missing_mechanism must be a learnable mask or fixed zero token")
        if self.result_label == RESULT_LABEL:
            if self.claim_scope != CLAIM_SCOPE:
                raise ValueError("the UR-Funny reference must remain labelled paper_reference")
        elif self.result_label in PROTOCOL_ABLATION_LABELS:
            if self.claim_scope != ABLATION_CLAIM_SCOPE:
                raise ValueError("UR-Funny protocol ablations must be labelled protocol_ablation")
        else:
            raise ValueError("UR-Funny v1 result label must be the reference or a registered protocol ablation")
        if self.seed < 0 or self.num_workers < 0 or self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("seed/workers must be non-negative and batch/epochs positive")
        if self.optimizer not in ("sgd", "adamw"):
            raise ValueError("UR-Funny optimizer must be validation-selected SGD or AdamW")
        if self.momentum < 0 or self.weight_decay < 0:
            raise ValueError("momentum and weight decay cannot be negative")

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
                self.lr_u_text,
                self.rho,
                self.inner_steps,
                self.penalty_mode,
            )
            if any(value is not None for value in forbidden):
                raise ValueError("Normal cannot configure masks, U, gaps, or BiLevel rates")
            if self.persistent_u or self.fresh_inner_batches:
                raise ValueError("Normal must not create masks/U/inner streams")
            if self.missing_mechanism != LEARNABLE_MASK:
                raise ValueError("Normal has no lower-level missing mechanism to configure")
            self._assert_normal_single_variable()
        else:
            validate_inner_steps(self.inner_steps)  # type: ignore[arg-type]
            rates = (
                self.lr_theta,
                self.lr_shared,
                self.lr_u_audio,
                self.lr_u_visual,
                self.lr_u_text,
            )
            if any(
                value is None
                or not math.isfinite(float(value))
                or float(value) <= 0
                for value in rates
            ):
                raise ValueError("BiLevel requires five finite positive learning rates")
            if self.rho is None or not math.isfinite(float(self.rho)) or float(self.rho) < 0:
                raise ValueError("BiLevel rho must be finite and non-negative")
            if self.penalty_mode not in (POSITIVE_PART_SQUARED, RAW_SQUARED):
                raise ValueError("BiLevel gap penalty must be positive-part squared or raw squared")
            if not self.fresh_inner_batches:
                raise ValueError("BiLevel v1 requires fresh target-only inner batches")
            if self.head_variant != HEAD_CANONICAL_MLP:
                raise ValueError("BiLevel arms keep the canonical two-layer MLP head")
            self._assert_bilevel_single_variable()
            if self.normal_learning_rate is not None:
                raise ValueError("BiLevel cannot configure Normal's optimizer")

    def _assert_normal_single_variable(self) -> None:
        """The Normal reference and the head ablation differ only in the head."""

        if self.result_label == ABLATION_LINEAR_HEAD:
            if self.head_variant != HEAD_LEGACY_LINEAR:
                raise ValueError("linear_head ablation must use the legacy single-Linear head")
        elif self.result_label == RESULT_LABEL:
            if self.head_variant != HEAD_CANONICAL_MLP:
                raise ValueError("the Normal reference must use the canonical MLP head")
        else:
            raise ValueError("only the Normal reference or the linear_head ablation are Normal runs")

    def _assert_bilevel_single_variable(self) -> None:
        """Each registered BiLevel ablation differs from full_v3 on one axis."""

        if self.result_label == ABLATION_RESET_U:
            if not self._matches_reference_except(persistent_u=False):
                raise ValueError("reset_u ablation may vary only the U update mode (RESET_TO_THETA)")
        elif self.result_label == ABLATION_RAW_SQUARED_GAP:
            if not self._matches_reference_except(penalty_mode=RAW_SQUARED):
                raise ValueError("raw_squared_gap ablation may vary only the gap penalty transform")
        elif self.result_label == ABLATION_FIXED_ZERO_TOKEN:
            if not self._matches_reference_except(missing_mechanism=FIXED_ZERO_TOKEN):
                raise ValueError("fixed_zero_token ablation may vary only the missing feature slot")
        elif self.result_label == RESULT_LABEL:
            if not self._matches_reference_except():
                raise ValueError("full-v3 reference requires persistent U, positive-part squared gap, learnable mask")
        else:
            raise ValueError("linear_head is a Normal-method ablation, not a BiLevel arm")

    def _matches_reference_except(self, **changes: Any) -> bool:
        expected = {
            "persistent_u": True,
            "penalty_mode": POSITIVE_PART_SQUARED,
            "missing_mechanism": LEARNABLE_MASK,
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
        if self.comparison_batch == "inner":
            result.pop("comparison_batch")
        # Preserve serialized identities of historical reference configurations.
        for modality in ('audio', 'visual', 'text'):
            if getattr(self, "lr_theta_" + modality) is None:
                result.pop("lr_theta_" + modality)
        if self.inner_selection == INNER_SELECTION_LAST:
            result.pop("inner_selection")
        if not self.reference_context_grad:
            result.pop("reference_context_grad")
        if self.head_variant == HEAD_LEGACY_LINEAR:
            head_signature = "legacy_Linear_2304x2"
        else:
            head_signature = "shared_MLP_2304x1024x2"
        result.update(
            {
                "protocol_id": PROTOCOL_ID,
                "claim_text": CLAIM_TEXT,
                "preprocessing_policy": PREPROCESSING_POLICY,
                "selection_metric": "validation_macro_f1",
                "test_policy": "sealed_until_explicit_final_test_reload",
                "core_architecture": (
                    "SequenceTransformerSimplifiedMaskModel/H8L4/concat/" + head_signature
                ),
                "u_update_mode": self.u_update_mode,
            }
        )
        return result


REFERENCE_MODES: Mapping[str, URFunnyRunConfig] = {
    # UR-Funny has no PDF-specified optimizer/LR schedule; these anchors are
    # validation-tunable placeholders and are overridden by the search winners.
    "normal": URFunnyRunConfig(
        mode="normal",
        method=METHOD_NORMAL,
        description="canonical H8/L4 concat two-layer MLP; fused CE only",
        optimizer="adamw",
        normal_learning_rate=1e-4,
    ),
    "full_v3": URFunnyRunConfig(
        mode="full_v3",
        method=METHOD_BILEVEL,
        description=(
            "persistent-U simplified-mask full-v3; fresh target streams, fixed rho, "
            "positive-part squared gaps"
        ),
        optimizer="adamw",
        lr_theta=1e-5,
        lr_shared=1e-5,
        lr_u_audio=1e-4,
        lr_u_visual=1e-4,
        lr_u_text=1e-4,
        rho=20.0,
        inner_steps=1,
        penalty_mode=POSITIVE_PART_SQUARED,
        persistent_u=True,
        fresh_inner_batches=True,
    ),
}


_ABLATION_RATES = dict(
    lr_theta=1e-5,
    lr_shared=1e-5,
    lr_u_audio=1e-4,
    lr_u_visual=1e-4,
    lr_u_text=1e-4,
    rho=20.0,
    inner_steps=1,
)


ABLATION_MODES: Mapping[str, URFunnyRunConfig] = {
    "reset_u": URFunnyRunConfig(
        mode="reset_u",
        method=METHOD_BILEVEL,
        description=(
            "single-variable protocol ablation vs full_v3: reset U to theta and clear "
            "its optimizer state every outer iteration (UUpdateMode.RESET_TO_THETA)"
        ),
        result_label=ABLATION_RESET_U,
        claim_scope=ABLATION_CLAIM_SCOPE,
        optimizer="adamw",
        penalty_mode=POSITIVE_PART_SQUARED,
        persistent_u=False,
        fresh_inner_batches=True,
        missing_mechanism=LEARNABLE_MASK,
        **_ABLATION_RATES,
    ),
    "raw_squared_gap": URFunnyRunConfig(
        mode="raw_squared_gap",
        method=METHOD_BILEVEL,
        description=(
            "single-variable protocol ablation vs full_v3: raw squared gap penalty "
            "without the positive-part clamp"
        ),
        result_label=ABLATION_RAW_SQUARED_GAP,
        claim_scope=ABLATION_CLAIM_SCOPE,
        optimizer="adamw",
        penalty_mode=RAW_SQUARED,
        persistent_u=True,
        fresh_inner_batches=True,
        missing_mechanism=LEARNABLE_MASK,
        **_ABLATION_RATES,
    ),
    "fixed_zero_token": URFunnyRunConfig(
        mode="fixed_zero_token",
        method=METHOD_BILEVEL,
        description=(
            "single-variable protocol ablation vs full_v3: the missing feature slot is a "
            "fixed zero token; zero learnable mask parameters are created or optimized"
        ),
        result_label=ABLATION_FIXED_ZERO_TOKEN,
        claim_scope=ABLATION_CLAIM_SCOPE,
        optimizer="adamw",
        penalty_mode=POSITIVE_PART_SQUARED,
        persistent_u=True,
        fresh_inner_batches=True,
        missing_mechanism=FIXED_ZERO_TOKEN,
        **_ABLATION_RATES,
    ),
    "linear_head": URFunnyRunConfig(
        mode="linear_head",
        method=METHOD_NORMAL,
        description=(
            "single-variable protocol ablation vs the Normal reference: legacy single "
            "Linear(2304,2) head instead of the canonical 2304->1024->2 MLP"
        ),
        result_label=ABLATION_LINEAR_HEAD,
        claim_scope=ABLATION_CLAIM_SCOPE,
        optimizer="adamw",
        normal_learning_rate=1e-4,
        head_variant=HEAD_LEGACY_LINEAR,
    ),
}


ALL_MODES: Mapping[str, URFunnyRunConfig] = {**REFERENCE_MODES, **ABLATION_MODES}


def reference_mode(
    name: str,
    *,
    epochs: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> URFunnyRunConfig:
    if name not in ALL_MODES:
        raise KeyError("unknown UR-Funny v1 mode {!r}".format(name))
    overrides: Dict[str, Any] = {}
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
    optimizer: str = "adamw",
    learning_rate: Optional[float] = None,
    lr_theta: Optional[float] = None,
    lr_shared: Optional[float] = None,
    lr_u_audio: Optional[float] = None,
    lr_u_visual: Optional[float] = None,
    lr_u_text: Optional[float] = None,
    rho: Optional[float] = None,
    inner_steps: Optional[int] = None,
    lr_theta_audio: Optional[float] = None,
    lr_theta_visual: Optional[float] = None,
    lr_theta_text: Optional[float] = None,
    inner_selection: Optional[str] = None,
    reference_context_grad: Optional[bool] = None,
    comparison_batch: str = "inner",
) -> URFunnyRunConfig:
    """Construct one preregistered validation-only search cell."""

    if inner_selection is None:
        inner_selection = INNER_SELECTION_BEST_ITERATE if method == METHOD_BILEVEL else INNER_SELECTION_LAST
    if reference_context_grad is None:
        reference_context_grad = method == METHOD_BILEVEL
    if method == METHOD_NORMAL and (any(v is not None for v in (lr_theta_audio, lr_theta_visual, lr_theta_text)) or inner_selection != INNER_SELECTION_LAST or reference_context_grad):
        raise ValueError("Normal cannot configure BiLevel search controls")
    if method == METHOD_NORMAL:
        return URFunnyRunConfig(
            mode="fair_tuned",
            method=method,
            description="validation-only Normal search cell for the paper-first reference",
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            num_workers=num_workers,
            optimizer=optimizer,
            normal_learning_rate=learning_rate,
        )
    return URFunnyRunConfig(
        mode="fair_tuned",
        method=method,
        description="validation-only persistent-U BiLevel search cell for the paper-first reference",
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        optimizer=optimizer,
        lr_theta=lr_theta,
        lr_shared=lr_shared,
        lr_u_audio=lr_u_audio,
        lr_u_visual=lr_u_visual,
        lr_u_text=lr_u_text,
        rho=rho,
        inner_steps=inner_steps,
        lr_theta_audio=lr_theta_audio,
        lr_theta_visual=lr_theta_visual,
        lr_theta_text=lr_theta_text,
        inner_selection=inner_selection,
        reference_context_grad=reference_context_grad,
        comparison_batch=comparison_batch,
        penalty_mode=POSITIVE_PART_SQUARED,
        persistent_u=True,
        fresh_inner_batches=True,
    )


class CoreStateAdapter:
    """Expose only the Normal/BiLevel common core to checkpointing."""

    def __init__(self, model: SequenceTransformerSimplifiedMaskModel) -> None:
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
    model: SequenceTransformerSimplifiedMaskModel,
    auxiliaries: Optional[PersistentAuxiliaryEncoders],
    config: URFunnyRunConfig,
) -> Mapping[str, Any]:
    return {
        "template": "SequenceTransformerSimplifiedMaskModel",
        "dataset": "URFUNNY",
        "modality_order": list(model.modality_names),
        "feature_dims": dict(model.feature_dims),
        "transformer": {"d_model": model.d_model, "n_head": model.nhead, "num_layers": model.num_layers},
        "input_dims": dict(model.input_dims),
        "fusion": "concat",
        "head_variant": config.head_variant,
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
            "missing_mechanism": config.missing_mechanism,
        },
        "claim_scope": config.claim_scope,
    }


class URFunnyV1Task:
    """Own the canonical model, audited loaders, optimizers and artifacts."""

    def __init__(
        self,
        *,
        config: URFunnyRunConfig,
        data_root: str,
        artifact_root: str,
        config_id: str,
        device: torch.device,
        resume: bool = False,
        model_factory: Optional[Callable[[bool], SequenceTransformerSimplifiedMaskModel]] = None,
    ) -> None:
        self.config = config
        self.device = device
        self.repo_root = Path(__file__).resolve().parents[1]
        self.gate = URFunnyDataGate(data_root)
        seed_everything(config.seed)
        create_masks = (
            config.method == METHOD_BILEVEL
            and config.missing_mechanism == LEARNABLE_MASK
        )
        head_spec = (
            LEGACY_LINEAR_HEAD_SPEC
            if config.head_variant == HEAD_LEGACY_LINEAR
            else None
        )
        if model_factory is None:
            model_factory = lambda masks: SequenceTransformerSimplifiedMaskModel.for_dataset(
                "URFUNNY", create_masks=masks, head_spec=head_spec
            )
        self.model = model_factory(create_masks).to(device)
        if tuple(self.model.modality_names) != MODALITY_ORDER:
            raise AssertionError("UR-Funny modality order must be audio, visual, text")
        if dict(self.model.feature_dims) != {name: 768 for name in MODALITY_ORDER}:
            raise AssertionError("UR-Funny encoders must expose three 768-d slots")
        if (self.model.d_model, self.model.nhead, self.model.num_layers) != (768, 8, 4):
            raise AssertionError("UR-Funny Transformer must be d=768, H=8, L=4")
        expected_head = (
            LEGACY_LINEAR_HEAD_LINEAR_SHAPES
            if config.head_variant == HEAD_LEGACY_LINEAR
            else CANONICAL_HEAD_LINEAR_SHAPES
        )
        if self.model.head_linear_shapes() != expected_head:
            raise AssertionError(
                "UR-Funny {} head differs from {}".format(config.head_variant, expected_head)
            )
        if config.method == METHOD_NORMAL and self.model.has_learnable_masks:
            raise AssertionError("Normal must not create learnable masks")
        if config.method == METHOD_BILEVEL and config.missing_mechanism == LEARNABLE_MASK:
            if not self.model.has_learnable_masks:
                raise AssertionError("learnable-mask BiLevel must create masks")
            if set(self.model.mask_tokens) != set(MODALITY_ORDER):
                raise AssertionError("BiLevel must create one mask per modality")
            for mask in self.model.mask_tokens.values():
                if tuple(mask.shape) != (768,) or torch.count_nonzero(mask).item() != 0:
                    raise AssertionError("UR-Funny masks must be zero-initialized 768-vectors")
        elif self.model.has_learnable_masks:
            raise AssertionError("fixed-zero-token BiLevel must not create masks")

        self.core_state = CoreStateAdapter(self.model)
        self.auxiliaries: Optional[PersistentAuxiliaryEncoders] = None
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
                lr_theta_by_modality={m: float(getattr(config, "lr_theta_" + m) or config.lr_theta) for m in ('audio', 'visual', 'text')},
                lr_shared=float(config.lr_shared),
                lr_u={
                    "audio": float(config.lr_u_audio),
                    "visual": float(config.lr_u_visual),
                    "text": float(config.lr_u_text),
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
            self.engine = SimplifiedMaskBiLevelEngine(
                model=self.model,
                auxiliaries=self.auxiliaries,
                optimizers=self.optimizers,
                rho={name: float(config.rho) for name in MODALITY_ORDER},
                inner_steps_T=validate_inner_steps(config.inner_steps),  # type: ignore[arg-type]
                comparison_batch=config.comparison_batch,
                penalty_mode=str(config.penalty_mode),
                inner_selection=config.inner_selection,
                reference_context_grad=config.reference_context_grad,
                missing_value=config.missing_mechanism,
            )
        self.schedulers: Dict[str, Any] = {}

        self.train_dataset = URFunnyFusedDataset(self.gate, "train")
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
        self.validation_dataset = URFunnyFusedDataset(self.gate, "validation")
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
            for offset, modality in enumerate(MODALITY_ORDER, start=1):
                dataset = URFunnyTargetDataset(self.gate, "train", modality)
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
                    collate_fn=collate_target,
                    worker_init_fn=_seed_worker,
                )

        identity = RunIdentity(
            dataset="URFUNNY",
            method=config.method,
            protocol_id=PROTOCOL_ID,
            config_id=config_id,
            seed=config.seed,
        )
        metadata = CheckpointMetadata(
            identity=identity,
            config=config.to_dict(),
            architecture_signature=_architecture_signature(
                self.model,
                self.auxiliaries,
                config,
            ),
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
        return {
            modality: self.auxiliaries[modality]
            for modality in self.model.modality_names
        }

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
        dataset = URFunnyFusedDataset(self.gate, "test")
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
    model: SequenceTransformerSimplifiedMaskModel,
    loader: Iterable[Any],
    *,
    split: str,
    device: torch.device,
) -> Mapping[str, Any]:
    """Compute split-level fused and per-modality diagnostic metrics."""

    model.eval()
    modalities = tuple(model.modality_names)
    names = ["fused"] + ["{}_zero".format(name) for name in modalities]
    if model.has_learnable_masks:
        names.extend("{}_mask".format(name) for name in modalities)
    meters = {name: SplitMetricAccumulator(LABELS, split) for name in names}
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            encoded = {
                modality: model.encode_modality(
                    modality, batch.inputs[modality], lengths=batch.lengths[modality]
                )
                for modality in modalities
            }
            logits: Dict[str, torch.Tensor] = {"fused": model.fuse_encoded(encoded)}
            for modality in modalities:
                logits["{}_zero".format(modality)] = model.classify_masked_feature(
                    modality, encoded[modality], missing_value="zero"
                )
            if model.has_learnable_masks:
                for modality in modalities:
                    logits["{}_mask".format(modality)] = model.classify_masked_feature(
                        modality, encoded[modality], missing_value="mask"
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
        "split": str(split),
        "fused": computed["fused"],
        "literal_zero": {
            modality: computed["{}_zero".format(modality)] for modality in modalities
        },
        "learned_mask": None
        if not model.has_learnable_masks
        else {modality: computed["{}_mask".format(modality)] for modality in modalities},
    }


def _train_normal_epoch(
    task: URFunnyV1Task, *, epoch: int, emit: Callable[[str], None]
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
        logits = task.model.forward_fused(batch.inputs, batch.lengths)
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
    task: URFunnyV1Task, *, epoch: int, emit: Callable[[str], None]
) -> Mapping[str, Any]:
    assert task.engine is not None
    task.engine.diagnostics = GapDiagnostics(task.model.modality_names)
    streams = task.make_inner_streams()
    resets_u = not task.config.persistent_u
    fused_loss_sum = 0.0
    total_loss_sum = 0.0
    steps = 0
    for outer_batch in task.train_loader:
        if resets_u:
            task.reset_auxiliary_u_from_theta()
        diagnostics = task.engine.step(outer_batch, streams)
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
    return {
        "num_outer_steps": steps,
        "fused_loss_mean_per_batch": fused_loss_sum / steps,
        "total_loss_mean_per_batch": total_loss_sum / steps,
        "bilevel": task.engine.diagnostics.summary(),
    }


def run_training(
    task: URFunnyV1Task,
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
        )
        fused = validation["fused"]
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
        zero = validation["literal_zero"]
        emit(
            "[{epoch:03d}/{budget:03d}]-Validation-Acc:{acc:.6f}"
            "-Acc_a:{acc_a:.6f}-Acc_v:{acc_v:.6f}-Acc_t:{acc_t:.6f}"
            "-mF1:{f1:.6f}".format(
                epoch=epoch,
                budget=task.config.epochs,
                acc=fused["accuracy"],
                acc_a=zero["audio"]["accuracy"],
                acc_v=zero["visual"]["accuracy"],
                acc_t=zero["text"]["accuracy"],
                f1=fused["macro_f1"],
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
    "ABLATION_FIXED_ZERO_TOKEN",
    "ABLATION_LINEAR_HEAD",
    "ABLATION_MODES",
    "ABLATION_RAW_SQUARED_GAP",
    "ABLATION_RESET_U",
    "ALL_MODES",
    "CLAIM_SCOPE",
    "CLAIM_TEXT",
    "CoreStateAdapter",
    "HEAD_CANONICAL_MLP",
    "HEAD_LEGACY_LINEAR",
    "METHOD_BILEVEL",
    "METHOD_NORMAL",
    "PROTOCOL_ABLATION_LABELS",
    "REFERENCE_MODES",
    "RESULT_LABEL",
    "URFunnyRunConfig",
    "URFunnyV1Task",
    "evaluate",
    "fair_tuned_config",
    "reference_mode",
    "run_training",
]
