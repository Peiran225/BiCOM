"""VGGSound author-extension simplified-mask runtime.

Only the canonical concat Normal/full-v3 paths are public.  The core follows
the registered ResNet-18 architecture; the mask mechanism is an explicitly
author-approved extension rather than a PDF numerical reproduction.
"""

from __future__ import annotations

import json
import csv
import time
import math
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataloader.vggsound_v1 import (
    VGGSoundDataGate,
    VGGSoundFusedDataset,
    VGGSoundPreprocessedCache,
    VGGSoundTargetDataset,
    LABELS,
    PREPROCESSING_POLICY,
    PROTOCOL_ID,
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
from model.simplified_mask import AVResNetSimplifiedMaskModel
from tasks.simplified_mask_bilevel import (
    GapDiagnostics,
    GapThetaBatchNormPolicy,
    IndependentInnerStreams,
    LEARNABLE_MASK,
    OptimizerConfig,
    POSITIVE_PART_SQUARED,
    POSITIVE_PART_LINEAR,
    LSE,
    validate_ladder_options,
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
RESULT_LABEL = "author_extension/simplified_mask"
CLAIM_SCOPE = "author_approved_missing_mechanism_extension"
CLAIM_TEXT = "VGGSound author-approved simplified-mask extension; not a PDF numerical reproduction"
PRECISION_FP32 = "fp32"
PRECISION_BF16 = "bf16"


@dataclass(frozen=True)
class PrecisionPolicy:
    """Runtime precision policy for the VGGSound validation-only probe."""

    name: str = PRECISION_FP32

    def __post_init__(self) -> None:
        if self.name not in (PRECISION_FP32, PRECISION_BF16):
            raise ValueError("precision must be 'fp32' or 'bf16'")

    def activate(self, device: torch.device) -> "ActivePrecisionPolicy":
        if self.name == PRECISION_BF16:
            if device.type != "cuda":
                raise RuntimeError("bf16 precision requires a CUDA device")
            if not torch.cuda.is_available():
                raise RuntimeError("bf16 precision requires torch.cuda.is_available()")
            supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            if not bool(supported):
                raise RuntimeError("bf16 precision requested but CUDA bf16 is not supported")
        return ActivePrecisionPolicy(self.name, device)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "master_parameters": "fp32",
            "optimizer_state": "fp32",
            "grad_scaler": "disabled",
            "autocast": "cuda_bfloat16" if self.name == PRECISION_BF16 else "disabled",
        }


class ActivePrecisionPolicy:
    """Callable autocast provider plus first-observation dtype evidence."""

    def __init__(self, name: str, device: torch.device) -> None:
        self.name = name
        self.device = device
        self.observations: Dict[str, Dict[str, Any]] = {}

    @property
    def autocast_enabled(self) -> bool:
        return self.name == PRECISION_BF16

    def autocast_context(self) -> Any:
        if not self.autocast_enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def observe(self, name: str, tensor: torch.Tensor) -> None:
        if name in self.observations:
            return
        self.observations[name] = {
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "device_type": tensor.device.type,
            "shape": list(tensor.shape),
            "finite": bool(torch.isfinite(tensor.detach()).all().item()),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            **PrecisionPolicy(self.name).to_dict(),
            "device_type": self.device.type,
            "autocast_enabled": self.autocast_enabled,
            "autocast_dtype": "bfloat16" if self.autocast_enabled else None,
            "runtime_observations": dict(self.observations),
        }


@dataclass(frozen=True)
class VGGSoundRunConfig:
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
    precision: str = PRECISION_FP32
    preprocessed_cache_root: Optional[str] = None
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
        if self.split_variant != "primary":
            raise ValueError("VGGSound exposes only the frozen clip/source-disjoint split")
        if self.claim_scope != CLAIM_SCOPE:
            raise ValueError("VGGSound v1 must remain author_extension/simplified_mask")
        if self.result_label != RESULT_LABEL:
            raise ValueError("VGGSound v1 exposes only the author-extension label")
        if self.mode != "fair_tuned" and self.seed != 999:
            raise ValueError("VGGSOUND reference modes require seed=999")
        if self.seed < 0 or self.num_workers < 0 or self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("seed/workers must be non-negative and batch/epochs positive")
        if self.optimizer not in ("sgd", "adamw"):
            raise ValueError("VGGSOUND optimizer must be validation-selected SGD or AdamW")
        PrecisionPolicy(self.precision)
        if self.momentum < 0 or self.weight_decay < 0:
            raise ValueError("momentum and weight decay cannot be negative")
        if self.fusion_kind != "concat":
            raise ValueError("VGGSOUND v1 exposes only concat fusion")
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
            if self.penalty_mode not in (POSITIVE_PART_SQUARED, POSITIVE_PART_LINEAR, LSE):
                raise ValueError("unsupported VGGSOUND v1 gap penalty")
            if not self.fresh_inner_batches:
                raise ValueError("BiLevel v1 requires fresh registered inner batches")
            if self.missing_mechanism != LEARNABLE_MASK:
                raise ValueError("VGGSOUND v1 requires the learnable feature mask")
            if not self.persistent_u:
                raise ValueError("VGGSOUND v1 requires persistent U")
            if self.gap_theta_bn_policy != GapThetaBatchNormPolicy.PRESERVE_BUFFERS.value:
                raise ValueError("VGGSOUND v1 gap-only theta forward must preserve BN buffers")
            if self.normal_learning_rate is not None:
                raise ValueError("BiLevel cannot configure Normal's optimizer")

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
                "core_architecture": "AVResNetSimplifiedMaskModel/concat/shared_Linear_1024x309",
                "u_update_mode": self.u_update_mode,
                "precision_policy": PrecisionPolicy(self.precision).to_dict(),
                "preprocessed_cache": None
                if self.preprocessed_cache_root in (None, "")
                else {
                    "schema": VGGSoundPreprocessedCache.schema,
                    "root": str(self.preprocessed_cache_root),
                    "splits": ["train", "validation"],
                    "test_cache_created": False,
                },
            }
        )
        return result


REFERENCE_MODES: Mapping[str, VGGSoundRunConfig] = {
    "normal": VGGSoundRunConfig(
        mode="normal",
        method=METHOD_NORMAL,
        description="canonical concat shared classifier; fused CE only",
        normal_learning_rate=3e-3,
    ),
    "full_v3": VGGSoundRunConfig(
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


# Current scope exposes only the unified Normal and simplified-mask BiLevel arms.
ALL_MODES: Mapping[str, VGGSoundRunConfig] = REFERENCE_MODES


def reference_mode(
    name: str,
    *,
    epochs: Optional[int] = None,
    num_workers: Optional[int] = None,
    precision: Optional[str] = None,
    preprocessed_cache_root: Optional[str] = None,
    split_variant: str = "primary",
) -> VGGSoundRunConfig:
    if name not in ALL_MODES:
        raise KeyError("unknown VGGSOUND v1 mode {!r}".format(name))
    overrides: Dict[str, Any] = {"split_variant": split_variant}
    if epochs is not None:
        overrides["epochs"] = int(epochs)
    if num_workers is not None:
        overrides["num_workers"] = int(num_workers)
    if precision is not None:
        overrides["precision"] = str(precision)
    if preprocessed_cache_root is not None:
        overrides["preprocessed_cache_root"] = str(preprocessed_cache_root)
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
    lr_shared: Optional[float] = None,
    lr_u_audio: Optional[float] = None,
    lr_u_visual: Optional[float] = None,
    rho: Optional[float] = None,
    inner_steps: Optional[int] = None,
    inner_selection: Optional[str] = None,
    reference_context_grad: Optional[bool] = None,
    precision: str = PRECISION_FP32,
    preprocessed_cache_root: Optional[str] = None,
) -> VGGSoundRunConfig:
    """Construct one preregistered validation-only search cell."""

    if inner_selection is None:
        inner_selection = INNER_SELECTION_BEST_ITERATE if method == METHOD_BILEVEL else INNER_SELECTION_LAST
    if reference_context_grad is None:
        reference_context_grad = method == METHOD_BILEVEL
    if reference_context_grad and method != METHOD_BILEVEL:
        raise ValueError("reference-context gradients require BiLevel")
    if method == METHOD_NORMAL:
        return VGGSoundRunConfig(
            mode="fair_tuned",
            method=method,
            description="validation-only Normal search cell for the author extension",
            split_variant=split_variant,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            num_workers=num_workers,
            optimizer=optimizer,
            precision=precision,
            preprocessed_cache_root=preprocessed_cache_root,
            normal_learning_rate=learning_rate,
        )
    return VGGSoundRunConfig(
        mode="fair_tuned",
        method=method,
        description="validation-only persistent-U BiLevel search cell for the author extension",
        split_variant=split_variant,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        optimizer=optimizer,
        precision=precision,
        preprocessed_cache_root=preprocessed_cache_root,
        lr_theta=lr_theta,
        lr_shared=lr_shared,
        lr_u_audio=lr_u_audio,
        lr_u_visual=lr_u_visual,
        rho=rho,
        inner_steps=inner_steps,
        inner_selection=inner_selection,
        reference_context_grad=reference_context_grad,
        penalty_mode=POSITIVE_PART_SQUARED,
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
    config: VGGSoundRunConfig,
    *,
    dataset_name: str = "VGGSOUND",
    claim_scope: str = CLAIM_SCOPE,
) -> Mapping[str, Any]:
    return {
        "template": "AVResNetSimplifiedMaskModel",
        "dataset": dataset_name,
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
        "claim_scope": claim_scope,
    }


class VGGSoundV1Task:
    """Own the canonical model, audited loaders, optimizers and artifacts."""

    data_gate_class = VGGSoundDataGate
    fused_dataset_class = VGGSoundFusedDataset
    target_dataset_class = VGGSoundTargetDataset
    fused_collate = staticmethod(collate_fused)
    target_collate = staticmethod(collate_target)
    dataset_name = "VGGSOUND"
    model_dataset_name = "VGGSOUND"
    protocol_id = PROTOCOL_ID
    claim_scope = CLAIM_SCOPE
    labels = LABELS
    expected_head = ((1024, 309),)

    def __init__(
        self,
        *,
        config: VGGSoundRunConfig,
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
        self.precision = PrecisionPolicy(config.precision).activate(device)
        gate_options = {}
        if preprocessed_cache_dir is not None:
            gate_options["preprocessed_cache_dir"] = preprocessed_cache_dir
        if config.preprocessed_cache_root not in (None, ""):
            gate_options["preprocessed_cache_root"] = config.preprocessed_cache_root
        self.gate = self.data_gate_class(data_root, **gate_options)
        seed_everything(config.seed)
        create_masks = config.method == METHOD_BILEVEL
        if model_factory is None:
            model_factory = lambda masks: AVResNetSimplifiedMaskModel.for_dataset(
                self.model_dataset_name, create_masks=masks
            )
        self.model = model_factory(create_masks).to(device)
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
            for name, parameter in self.auxiliaries.named_parameters():
                if parameter.dtype != torch.float32:
                    raise AssertionError("auxiliary master parameter {} is not fp32".format(name))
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
                autocast_context=self.precision.autocast_context,
                dtype_observer=self.precision.observe,
            )
        self.schedulers: Dict[str, Any] = {}

        self.train_dataset = self.fused_dataset_class(self.gate, "train")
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
            collate_fn=self.fused_collate,
            worker_init_fn=_seed_worker,
        )
        self.validation_dataset = self.fused_dataset_class(self.gate, "validation")
        self.validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=self.fused_collate,
            worker_init_fn=_seed_worker,
        )

        self.inner_samplers: Dict[str, ResumableBatchSampler] = {}
        self.inner_loaders: Dict[str, DataLoader] = {}
        if config.method == METHOD_BILEVEL:
            for offset, modality in enumerate(("audio", "visual"), start=1):
                dataset = self.target_dataset_class(self.gate, "train", modality)
                inner_collate = self.target_collate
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
            dataset=self.dataset_name,
            method=config.method,
            protocol_id=self.protocol_id,
            config_id=config_id,
            seed=config.seed,
        )
        metadata = CheckpointMetadata(
            identity=identity,
            config={
                **config.to_dict(),
                **(
                    {}
                    if config.preprocessed_cache_root in (None, "")
                    else {
                        "preprocessed_cache_runtime": self.gate.preprocessed_cache.metadata()
                    }
                ),
            },
            architecture_signature=_architecture_signature(
                self.model,
                self.auxiliaries,
                config,
                dataset_name=self.dataset_name,
                claim_scope=self.claim_scope,
            ),
            labels=self.labels,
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
        dataset = self.fused_dataset_class(self.gate, "test")
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=self.fused_collate,
            worker_init_fn=_seed_worker,
        )

    def restore(self, checkpoint: str = "last", strict_cuda_rng: bool = True) -> Any:
        payload = self.checkpoints.load_payload(checkpoint, map_location="cpu")
        restored_outer_iteration = int(
            payload["state"]["extra"].get("engine_outer_iteration", -1)
        )
        restored_precision = payload["state"]["extra"].get("precision")
        if restored_precision is not None:
            restored_name = restored_precision.get("name")
            if restored_name != self.config.precision:
                raise ValueError(
                    "checkpoint precision {} differs from run precision {}".format(
                        restored_name, self.config.precision
                    )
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
    labels: Iterable[int] = LABELS,
    precision: Optional[ActivePrecisionPolicy] = None,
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
    fixed_labels = tuple(labels)
    meters = {name: SplitMetricAccumulator(fixed_labels, split) for name in names}
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            context = nullcontext() if precision is None else precision.autocast_context()
            with context:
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
                if precision is not None:
                    precision.observe("{}:fused_logits".format(split), logits["fused"])
                losses = {
                    name: criterion(values, batch.labels.long())
                    for name, values in logits.items()
                }
            for name, values in logits.items():
                meters[name].update(
                    batch.labels,
                    logits=values,
                    loss=losses[name],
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
    task: VGGSoundV1Task, *, epoch: int, emit: Callable[[str], None]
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
        with task.precision.autocast_context():
            logits = task.model.forward_fused(batch.inputs)
            task.precision.observe("train:fused_logits", logits)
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
    task: VGGSoundV1Task, *, epoch: int, emit: Callable[[str], None]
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
    task: VGGSoundV1Task,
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
            labels=task.labels,
            precision=task.precision,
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
                "engine_outer_iteration": 0
                if task.engine is None
                else task.engine.outer_iteration,
                "precision": task.precision.to_dict(),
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
        "precision": task.precision.to_dict(),
    }


__all__ = [
    "ALL_MODES",
    "CLAIM_SCOPE",
    "CLAIM_TEXT",
    "PRECISION_BF16",
    "PRECISION_FP32",
    "PrecisionPolicy",
    "VGGSoundRunConfig",
    "VGGSoundV1Task",
    "CoreStateAdapter",
    "METHOD_BILEVEL",
    "METHOD_NORMAL",
    "REFERENCE_MODES",
    "RESULT_LABEL",
    "evaluate",
    "fair_tuned_config",
    "reference_mode",
    "run_training",
]
