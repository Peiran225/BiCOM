"""AV-MNIST adapter for the independent paper-first v1 runner.

This module connects the canonical model/trainer to the audited 54k/6k/10k
data artifacts and the shared experiment runtime.  It deliberately does not
modify or route through the legacy ``AVMNIST_Task``.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataloader.avmnist_v1 import (
    AVMNISTDataGate,
    AVMNISTFusedDataset,
    AVMNISTTargetDataset,
    LABELS,
    NORMALISATION_POLICY,
    PROTOCOL_ID,
    SPLIT_ID,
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
    INNER_SELECTION_BEST_ITERATE,
    INNER_SELECTION_LAST,
    INNER_SELECTION_MODES,
    OptimizerConfig,
    POSITIVE_PART_SQUARED,
    PersistentAuxiliaryEncoders,
    RAW_SQUARED,
    SimplifiedMaskBiLevelEngine,
    TargetBatch,
    UUpdateMode,
    build_bilevel_optimizers,
    build_normal_optimizer,
    reset_auxiliary_u,
    validate_inner_steps,
)


TABLE_NAME = "Table 3"
METHOD_NORMAL = "Normal"
METHOD_BILEVEL = "BiLevel"
LINEAR_RAW_GAP = "raw_linear_gap"


@dataclass(frozen=True)
class AVMNISTRunConfig:
    mode: str
    method: str
    result_label: str
    description: str
    seed: int = 999
    batch_size: int = 32
    epochs: int = 20
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    normal_learning_rate: Optional[float] = None
    lr_theta: Optional[float] = None
    lr_shared: Optional[float] = None
    lr_u_audio: Optional[float] = None
    lr_u_visual: Optional[float] = None
    rho: Optional[float] = None
    inner_steps: Optional[int] = None
    penalty_mode: Optional[str] = None
    # Explicit three-arm U-update strategy (None only for Normal).  Replaces the
    # old ``persistent_u`` boolean, which could not distinguish reset-to-theta
    # from reset-keep-state.  Stored as the enum value string for JSON-clean
    # config serialization; ``persistent_u`` remains a read-only compatibility
    # property below.
    u_update_mode: Optional[str] = None
    gap_theta_bn_policy: str = GapThetaBatchNormPolicy.PRESERVE_BUFFERS.value
    fresh_inner_batches: bool = False
    num_workers: int = 0
    lr_theta_audio: Optional[float] = None
    lr_theta_visual: Optional[float] = None
    inner_selection: str = INNER_SELECTION_LAST
    reference_context_grad: bool = False
    comparison_batch: str = "inner"

    @property
    def persistent_u(self) -> bool:
        return self.u_update_mode == UUpdateMode.PERSISTENT.value

    def __post_init__(self) -> None:
        if self.comparison_batch not in ("inner", "common"):
            raise ValueError("comparison_batch must be inner or common")
        if self.comparison_batch != "inner" and (self.mode != "fair_tuned" or self.method != METHOD_BILEVEL):
            raise ValueError("common comparison requires fair_tuned BiLevel")
        rates = tuple(getattr(self, "lr_theta_" + m) for m in ('audio', 'visual'))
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
        if self.seed < 0 or self.batch_size <= 0 or self.epochs <= 0 or self.num_workers < 0:
            raise ValueError("seed/workers must be non-negative and batch/epochs positive")
        if self.optimizer not in (("sgd", "adamw") if self.mode == "fair_tuned" else ("sgd",)) or self.momentum != 0.9 or self.weight_decay != 1e-4:
            raise ValueError("AV-MNIST v1 freezes SGD(momentum=0.9, weight_decay=1e-4)")
        reference_bn = GapThetaBatchNormPolicy.PRESERVE_BUFFERS.value
        if self.method == METHOD_NORMAL:
            if self.normal_learning_rate is None or self.normal_learning_rate <= 0:
                raise ValueError("Normal requires a positive learning rate")
            forbidden = (
                self.lr_theta,
                self.lr_shared,
                self.lr_u_audio,
                self.lr_u_visual,
                self.rho,
                self.inner_steps,
                self.penalty_mode,
                self.u_update_mode,
            )
            if any(value is not None for value in forbidden):
                raise ValueError("Normal cannot configure masks, U, gaps, or BiLevel learning rates")
            if self.gap_theta_bn_policy != reference_bn or self.fresh_inner_batches:
                raise ValueError("Normal does not create auxiliary U or inner streams")
        else:
            validate_inner_steps(self.inner_steps)  # type: ignore[arg-type]
            rates = (self.lr_theta, self.lr_shared, self.lr_u_audio, self.lr_u_visual)
            if any(value is None or not math.isfinite(float(value)) or float(value) <= 0 for value in rates):
                raise ValueError("BiLevel requires four finite positive learning rates")
            if self.rho is None or not math.isfinite(self.rho) or self.rho < 0:
                raise ValueError("BiLevel rho must be finite and non-negative")
            if self.penalty_mode not in (POSITIVE_PART_SQUARED, LINEAR_RAW_GAP, RAW_SQUARED):
                raise ValueError("unsupported Table 3 gap/penalty mode")
            if self.normal_learning_rate is not None:
                raise ValueError("BiLevel cannot configure Normal's optimizer")
            valid_u_modes = {mode.value for mode in UUpdateMode}
            if self.u_update_mode not in valid_u_modes:
                raise ValueError("BiLevel requires an explicit u_update_mode: {}".format(sorted(valid_u_modes)))
            # ``GapThetaBatchNormPolicy(value)`` rejects any unregistered policy.
            GapThetaBatchNormPolicy(self.gap_theta_bn_policy)
            if self.persistent_u and not self.fresh_inner_batches:
                raise ValueError("persistent-U reference requires fresh target-only inner batches")

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        if self.comparison_batch == "inner":
            result.pop("comparison_batch")
        # Preserve serialized identities of historical reference configurations.
        for modality in ('audio', 'visual'):
            if getattr(self, "lr_theta_" + modality) is None:
                result.pop("lr_theta_" + modality)
        if self.inner_selection == INNER_SELECTION_LAST:
            result.pop("inner_selection")
        if not self.reference_context_grad:
            result.pop("reference_context_grad")
        result.update(
            {
                "persistent_u": self.persistent_u,
                "protocol_id": PROTOCOL_ID,
                "split_id": SPLIT_ID,
                "normalisation_policy": NORMALISATION_POLICY,
                "table_name": TABLE_NAME,
                "selection_metric": "validation_macro_f1",
                "test_policy": "sealed_until_explicit_final_test_reload",
            }
        )
        return result


TABLE3_MODES: Mapping[str, AVMNISTRunConfig] = {
    "table3_normal": AVMNISTRunConfig(
        mode="table3_normal",
        method=METHOD_NORMAL,
        result_label="paper_reference/simplified_mask",
        description="canonical concat two-layer MLP, fused CE only",
        normal_learning_rate=1e-3,
    ),
    "table3_bilevel_t1": AVMNISTRunConfig(
        mode="table3_bilevel_t1",
        method=METHOD_BILEVEL,
        result_label="protocol_ablation/reset_u_raw_linear_gap",
        description="Table 3 historical T=1 row made explicit: reset U, same outer target batch, raw linear gap",
        lr_theta=1e-3,
        lr_shared=3e-4,
        lr_u_audio=1e-3,
        lr_u_visual=3e-3,
        rho=0.01,
        inner_steps=1,
        penalty_mode=LINEAR_RAW_GAP,
        u_update_mode=UUpdateMode.RESET_TO_THETA.value,
        fresh_inner_batches=False,
    ),
    "table3_bilevel_t5": AVMNISTRunConfig(
        mode="table3_bilevel_t5",
        method=METHOD_BILEVEL,
        result_label="protocol_ablation/reset_u_raw_linear_gap",
        description="Table 3 historical T=5 row made explicit: reset U, repeated outer target batch, raw linear gap",
        lr_theta=1e-3,
        lr_shared=3e-4,
        lr_u_audio=1e-3,
        lr_u_visual=3e-3,
        rho=0.01,
        inner_steps=5,
        penalty_mode=LINEAR_RAW_GAP,
        u_update_mode=UUpdateMode.RESET_TO_THETA.value,
        fresh_inner_batches=False,
    ),
    "table3_bilevel_squared_rho0p5_t5": AVMNISTRunConfig(
        mode="table3_bilevel_squared_rho0p5_t5",
        method=METHOD_BILEVEL,
        result_label="protocol_ablation/reset_u_positive_part_squared",
        description="Table 3 squared-gap row: reset U, repeated outer target batch, rho=0.5, T=5",
        lr_theta=1e-3,
        lr_shared=3e-4,
        lr_u_audio=1e-3,
        lr_u_visual=3e-3,
        rho=0.5,
        inner_steps=5,
        penalty_mode=POSITIVE_PART_SQUARED,
        u_update_mode=UUpdateMode.RESET_TO_THETA.value,
        fresh_inner_batches=False,
    ),
    "table3_bilevel_v3_lrua1e3": AVMNISTRunConfig(
        mode="table3_bilevel_v3_lrua1e3",
        method=METHOD_BILEVEL,
        result_label="protocol_ablation/reset_u",
        description="Table 3 v3 inner-LR control: fresh target streams but reset U each outer iteration",
        lr_theta=3e-3,
        lr_shared=3e-4,
        lr_u_audio=1e-3,
        lr_u_visual=3e-3,
        rho=20.0,
        inner_steps=5,
        penalty_mode=POSITIVE_PART_SQUARED,
        u_update_mode=UUpdateMode.RESET_TO_THETA.value,
        fresh_inner_batches=True,
    ),
    "table3_full_v3": AVMNISTRunConfig(
        mode="table3_full_v3",
        method=METHOD_BILEVEL,
        result_label="paper_reference/simplified_mask",
        description="full-v3 reference: persistent U, fresh target streams, fixed rho, positive-part squared gap",
        lr_theta=3e-3,
        lr_shared=3e-4,
        lr_u_audio=5e-3,
        lr_u_visual=3e-3,
        rho=20.0,
        inner_steps=5,
        penalty_mode=POSITIVE_PART_SQUARED,
        u_update_mode=UUpdateMode.PERSISTENT.value,
        fresh_inner_batches=True,
    ),
}


def table3_mode(name: str, *, epochs: Optional[int] = None, num_workers: Optional[int] = None) -> AVMNISTRunConfig:
    if name not in TABLE3_MODES:
        raise KeyError("unknown Table 3 mode {!r}".format(name))
    overrides: Dict[str, Any] = {}
    if epochs is not None:
        overrides["epochs"] = int(epochs)
    if num_workers is not None:
        overrides["num_workers"] = int(num_workers)
    return replace(TABLE3_MODES[name], **overrides)


# Section 10 core-algorithm ablations.  Each entry is the canonical full-v3
# reference with exactly ONE algorithmic axis flipped, built via ``replace`` so
# the single-variable-diff invariant holds by construction.  These live in their
# own registry (not TABLE3_MODES, which is frozen at the six historical rows) and
# carry protocol_ablation result labels registered in the AV-MNIST manifest
# taxonomy.  NOTE: the ``legacy_bn_buffer_updates`` mode key follows the Section
# 10 wording, but its result_label uses the manifest-registered
# ``protocol_ablation/bn_buffer_updates`` rather than a self-invented label.
_FULL_V3_REFERENCE = TABLE3_MODES["table3_full_v3"]

ABLATION_MODES: Mapping[str, AVMNISTRunConfig] = {
    "raw_squared_gap": replace(
        _FULL_V3_REFERENCE,
        mode="raw_squared_gap",
        result_label="protocol_ablation/raw_squared_gap",
        description="Section 10 ablation: full-v3 with raw squared gap (no positive-part correction)",
        penalty_mode=RAW_SQUARED,
    ),
    "reset_u": replace(
        _FULL_V3_REFERENCE,
        mode="reset_u",
        result_label="protocol_ablation/reset_u",
        description="Section 10 ablation: full-v3 but reset U to theta each outer iteration (clears U optimizer state)",
        u_update_mode=UUpdateMode.RESET_TO_THETA.value,
    ),
    "reset_u_keep_state": replace(
        _FULL_V3_REFERENCE,
        mode="reset_u_keep_state",
        result_label="protocol_ablation/reset_u_keep_state",
        description="Section 10 ablation: full-v3 but reset U params to theta each outer iteration while keeping U optimizer state",
        u_update_mode=UUpdateMode.RESET_KEEP_STATE.value,
    ),
    "legacy_bn_buffer_updates": replace(
        _FULL_V3_REFERENCE,
        mode="legacy_bn_buffer_updates",
        result_label="protocol_ablation/bn_buffer_updates",
        description="Section 10 ablation: full-v3 but the gap-only theta forward advances BN running buffers",
        gap_theta_bn_policy=GapThetaBatchNormPolicy.LEGACY_UPDATE_BUFFERS.value,
    ),
}


def ablation_mode(name: str, *, epochs: Optional[int] = None, num_workers: Optional[int] = None) -> AVMNISTRunConfig:
    if name not in ABLATION_MODES:
        raise KeyError("unknown Section 10 ablation mode {!r}".format(name))
    overrides: Dict[str, Any] = {}
    if epochs is not None:
        overrides["epochs"] = int(epochs)
    if num_workers is not None:
        overrides["num_workers"] = int(num_workers)
    return replace(ABLATION_MODES[name], **overrides)


def fair_tuned_config(
    *,
    method: str,
    epochs: int,
    batch_size: int,
    seed: int,
    num_workers: int,
    learning_rate: Optional[float] = None,
    lr_theta: Optional[float] = None,
    lr_shared: Optional[float] = None,
    lr_u_audio: Optional[float] = None,
    lr_u_visual: Optional[float] = None,
    rho: Optional[float] = None,
    inner_steps: Optional[int] = None,
    lr_theta_audio: Optional[float] = None,
    lr_theta_visual: Optional[float] = None,
    inner_selection: Optional[str] = None,
    reference_context_grad: Optional[bool] = None,
    optimizer: str = "sgd",
    comparison_batch: str = "inner",
) -> AVMNISTRunConfig:
    """Construct a validation-search cell using the same reference runner."""

    if inner_selection is None:
        inner_selection = INNER_SELECTION_BEST_ITERATE if method == METHOD_BILEVEL else INNER_SELECTION_LAST
    if reference_context_grad is None:
        reference_context_grad = method == METHOD_BILEVEL
    if method == METHOD_NORMAL and (any(v is not None for v in (lr_theta_audio, lr_theta_visual)) or inner_selection != INNER_SELECTION_LAST or reference_context_grad):
        raise ValueError("Normal cannot configure BiLevel search controls")
    if method == METHOD_NORMAL:
        return AVMNISTRunConfig(
            mode="fair_tuned",
            method=method,
            result_label="paper_reference/simplified_mask",
            description="validation-only Normal search cell",
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            num_workers=num_workers,
            normal_learning_rate=learning_rate,
            optimizer=optimizer,
            comparison_batch=comparison_batch,
        )
    return AVMNISTRunConfig(
        mode="fair_tuned",
        method=method,
        result_label="paper_reference/simplified_mask",
        description="validation-only persistent-U BiLevel search cell",
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
        lr_theta=lr_theta,
        lr_shared=lr_shared,
        lr_u_audio=lr_u_audio,
        lr_u_visual=lr_u_visual,
        rho=rho,
        inner_steps=inner_steps,
        lr_theta_audio=lr_theta_audio,
        lr_theta_visual=lr_theta_visual,
        inner_selection=inner_selection,
        reference_context_grad=reference_context_grad,
        optimizer=optimizer,
        comparison_batch=comparison_batch,
        penalty_mode=POSITIVE_PART_SQUARED,
        u_update_mode=UUpdateMode.PERSISTENT.value,
        fresh_inner_batches=True,
    )


class CoreStateAdapter:
    """Expose only common encoders/head to the shared checkpoint runtime."""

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
    """Mark inner sampler batches only after the previous U step committed."""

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


class OuterBatchTargetStreams:
    """Explicit legacy ablation: reuse one outer batch as target-only views."""

    def __init__(self, outer_batch: Any) -> None:
        self.outer_batch = outer_batch
        self.sources = {"audio": self, "visual": self}
        self.sample_id_history = {"audio": [], "visual": []}

    def next(self, modality: str) -> TargetBatch:
        if modality not in self.sources:
            raise KeyError(modality)
        batch = TargetBatch(
            modality=modality,
            inputs=self.outer_batch.inputs[modality],
            labels=self.outer_batch.labels,
            sample_ids=self.outer_batch.sample_ids,
            lengths=None,
        )
        self.sample_id_history[modality].append(tuple(self.outer_batch.sample_ids))
        return batch


class Table3BiLevelEngine(SimplifiedMaskBiLevelEngine):
    """Adds the named historical raw-linear-gap ablation to the common engine."""

    def __init__(self, *args: Any, configured_penalty_mode: str, **kwargs: Any) -> None:
        super().__init__(*args, penalty_mode=POSITIVE_PART_SQUARED, **kwargs)
        self.configured_penalty_mode = configured_penalty_mode
        self.penalty_mode = configured_penalty_mode

    def _penalty(self, gap_raw: torch.Tensor) -> torch.Tensor:
        if self.configured_penalty_mode == LINEAR_RAW_GAP:
            return gap_raw
        if self.configured_penalty_mode == RAW_SQUARED:
            return gap_raw.square()
        return torch.clamp_min(gap_raw, 0.0).square()


def _architecture_signature(
    model: AVResNetSimplifiedMaskModel,
    auxiliaries: Optional[PersistentAuxiliaryEncoders],
) -> Mapping[str, Any]:
    return {
        "template": "AVResNetSimplifiedMaskModel",
        "dataset": "AVMNIST",
        "core": [[key, list(shape)] for key, shape in model.core_signature()],
        "head_linear_shapes": [list(shape) for shape in model.head_linear_shapes()],
        "head_trainable_parameters": sum(parameter.numel() for parameter in model.head.parameters()),
        "auxiliary": {
            "masks": [[key, list(shape)] for key, shape in model.auxiliary_signature()],
            "persistent_u": [] if auxiliaries is None else [
                [key, list(shape)] for key, shape in auxiliaries.signature()
            ],
        },
    }


class AVMNISTV1Task:
    """Own model, samplers, loaders, optimizers, and checkpoint identity."""

    def __init__(
        self,
        *,
        config: AVMNISTRunConfig,
        data_root: str,
        artifact_root: str,
        config_id: str,
        device: torch.device,
        resume: bool = False,
    ) -> None:
        self.config = config
        self.device = device
        self.repo_root = Path(__file__).resolve().parents[1]
        self.gate = AVMNISTDataGate(data_root)
        seed_everything(config.seed)
        self.model = AVResNetSimplifiedMaskModel.for_dataset(
            "AVMNIST", create_masks=config.method == METHOD_BILEVEL
        ).to(device)
        if self.model.head_linear_shapes() != ((1024, 100), (100, 10)):
            raise AssertionError("AV-MNIST v1 head is not canonical 1024->100->10")
        if sum(parameter.numel() for parameter in self.model.head.parameters()) != 103_510:
            raise AssertionError("AV-MNIST canonical shared head must have 103510 parameters")
        self.core_state = CoreStateAdapter(self.model)

        self.auxiliaries: Optional[PersistentAuxiliaryEncoders] = None
        self.engine: Optional[Table3BiLevelEngine] = None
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
                lr_theta_by_modality={m: float(getattr(config, "lr_theta_" + m) or config.lr_theta) for m in ('audio', 'visual')},
                lr_shared=float(config.lr_shared),
                lr_u={
                    "audio": float(config.lr_u_audio),
                    "visual": float(config.lr_u_visual),
                },
                momentum=config.momentum,
                weight_decay=config.weight_decay,
            )
            self.optimizers = build_bilevel_optimizers(
                self.model, self.auxiliaries, optimizer_config
            )
            self.engine = Table3BiLevelEngine(
                model=self.model,
                auxiliaries=self.auxiliaries,
                optimizers=self.optimizers,
                rho={"audio": float(config.rho), "visual": float(config.rho)},
                inner_steps_T=validate_inner_steps(config.inner_steps),  # type: ignore[arg-type]
                configured_penalty_mode=str(config.penalty_mode),
                inner_selection=config.inner_selection,
                reference_context_grad=config.reference_context_grad,
                comparison_batch=config.comparison_batch,
                gap_theta_bn_policy=config.gap_theta_bn_policy,
            )
        self.schedulers: Dict[str, Any] = {}

        self.train_dataset = AVMNISTFusedDataset(self.gate, "train")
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
        self.validation_dataset = AVMNISTFusedDataset(self.gate, "validation")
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
        if config.method == METHOD_BILEVEL and config.fresh_inner_batches:
            for offset, modality in enumerate(("audio", "visual"), start=1):
                dataset = AVMNISTTargetDataset(self.gate, "train", modality)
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
            dataset="AVMNIST",
            method=config.method,
            protocol_id=PROTOCOL_ID,
            config_id=config_id,
            seed=config.seed,
        )
        metadata = CheckpointMetadata(
            identity=identity,
            config=config.to_dict(),
            architecture_signature=_architecture_signature(self.model, self.auxiliaries),
            labels=LABELS,
        )
        self.checkpoints = CheckpointManager(
            artifact_root, metadata, resume=resume
        )

    @property
    def checkpoint_masks(self) -> Mapping[str, torch.Tensor]:
        if not self.model.has_learnable_masks:
            return {}
        return dict(self.model.mask_tokens.items())

    @property
    def checkpoint_auxiliaries(self) -> Mapping[str, nn.Module]:
        if self.auxiliaries is None:
            return {}
        return {modality: self.auxiliaries[modality] for modality in self.model.modality_names}

    @property
    def checkpoint_samplers(self) -> Mapping[str, Any]:
        result: Dict[str, Any] = {"outer": self.outer_sampler}
        for modality, sampler in self.inner_samplers.items():
            result["inner:" + modality] = sampler
        return result

    def make_inner_streams(self) -> CheckpointableInnerStreams:
        if not self.inner_loaders:
            raise RuntimeError("this mode does not use independent inner streams")
        return CheckpointableInnerStreams(self.inner_loaders, self.inner_samplers)

    def make_test_loader(self) -> DataLoader:
        # This is the sole construction site for the official test dataset.
        dataset = AVMNISTFusedDataset(self.gate, "test")
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=collate_fused,
            worker_init_fn=_seed_worker,
        )

    def reset_u_from_theta(self, clear_optimizer_state: bool = True) -> None:
        if self.auxiliaries is None:
            raise RuntimeError("Normal has no auxiliary U")
        reset_auxiliary_u(
            self.model,
            self.auxiliaries,
            self.optimizers,
            clear_optimizer_state=clear_optimizer_state,
        )

    def restore(self, checkpoint: str = "last", strict_cuda_rng: bool = True) -> Any:
        # Read non-RNG extra state first; CheckpointManager.restore deliberately
        # restores RNG last so the next stochastic operation is reproducible.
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
) -> Mapping[str, Any]:
    """Compute fused, literal-zero, and (BiLevel-only) learned-mask metrics."""

    model.eval()
    names = ["fused", "audio_zero", "visual_zero"]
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
        "split": str(split),
        "fused": computed["fused"],
        "literal_zero": {
            "audio": computed["audio_zero"],
            "visual": computed["visual_zero"],
        },
        "learned_mask": (
            None
            if not model.has_learnable_masks
            else {
                "audio": computed["audio_mask"],
                "visual": computed["visual_mask"],
            }
        ),
        "compatibility": {
            "Acc": computed["fused"]["accuracy"],
            "Acc_a": computed["audio_zero"]["accuracy"],
            "Acc_v": computed["visual_zero"]["accuracy"],
            "selection_eligible": False,
            "definition": "literal-zero compatibility diagnostics; not used for selection",
        },
    }


def _train_normal_epoch(
    task: AVMNISTV1Task, *, epoch: int, emit: Any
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
        if task.outer_sampler.consumed_batches % 100 == 0:
            emit(json.dumps({
                "kind": "train_progress",
                "epoch": epoch,
                "outer_batches": task.outer_sampler.consumed_batches,
                "outer_batches_total": len(task.outer_sampler),
                "loss": float(loss.detach().item()),
            }, sort_keys=True))
    return {
        "num_samples": sample_count,
        "loss": loss_sum / sample_count,
        "accuracy": correct / sample_count,
    }


def _train_bilevel_epoch(
    task: AVMNISTV1Task, *, epoch: int, emit: Any
) -> Mapping[str, Any]:
    assert task.engine is not None
    task.engine.diagnostics = GapDiagnostics(task.model.modality_names)
    streams = task.make_inner_streams() if task.config.fresh_inner_batches else None
    fused_loss_sum = 0.0
    total_loss_sum = 0.0
    steps = 0
    u_update_mode = None if task.config.u_update_mode is None else UUpdateMode(task.config.u_update_mode)
    for outer_batch in task.train_loader:
        if u_update_mode is not None and u_update_mode.resets_each_iteration:
            task.reset_u_from_theta(clear_optimizer_state=u_update_mode.clears_optimizer_state)
        active_streams: Any
        if streams is None:
            active_streams = OuterBatchTargetStreams(outer_batch)
        else:
            active_streams = streams
        diagnostics = task.engine.step(outer_batch, active_streams)
        if streams is not None:
            streams.flush_consumed()
        task.outer_sampler.mark_consumed()
        fused_loss_sum += diagnostics.fused_loss
        total_loss_sum += diagnostics.total_loss
        steps += 1
        if steps % 100 == 0:
            emit(json.dumps({
                "kind": "train_progress",
                "epoch": epoch,
                "outer_batches": steps,
                "outer_batches_total": len(task.outer_sampler),
                "fused_loss": diagnostics.fused_loss,
                "total_loss": diagnostics.total_loss,
                "gap_raw": diagnostics.gap_raw,
                "mask_gradient_norm": diagnostics.gradient_norms["mask"],
            }, sort_keys=True))
    return {
        "num_outer_steps": steps,
        "fused_loss_mean_per_batch": fused_loss_sum / steps,
        "total_loss_mean_per_batch": total_loss_sum / steps,
        "bilevel": task.engine.diagnostics.summary(),
    }


def run_training(
    task: AVMNISTV1Task,
    *,
    start_epoch: int = 1,
    global_step: int = 0,
    emit: Optional[Any] = None,
    retain_epochs: Iterable[int] = (),
) -> Mapping[str, Any]:
    """Train through the configured epoch budget and save both artifacts."""

    if emit is None:
        emit = print
    last_record: Dict[str, Any] = {}
    for epoch in range(int(start_epoch), task.config.epochs + 1):
        if task.config.method == METHOD_NORMAL:
            train_record = _train_normal_epoch(task, epoch=epoch, emit=emit)
            epoch_steps = int(math.ceil(54_000 / task.config.batch_size))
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
                "engine_outer_iteration": (
                    0 if task.engine is None else task.engine.outer_iteration
                ),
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
        raise ValueError("resume checkpoint is already at or beyond the requested epoch budget")
    artifacts = task.checkpoints.assert_complete_artifacts()
    return {
        "last_epoch": last_record,
        "artifacts": artifacts,
        "global_step": global_step,
    }


__all__ = [
    "ABLATION_MODES",
    "AVMNISTRunConfig",
    "AVMNISTV1Task",
    "CoreStateAdapter",
    "GapThetaBatchNormPolicy",
    "LINEAR_RAW_GAP",
    "METHOD_BILEVEL",
    "METHOD_NORMAL",
    "RAW_SQUARED",
    "TABLE3_MODES",
    "TABLE_NAME",
    "UUpdateMode",
    "ablation_mode",
    "evaluate",
    "fair_tuned_config",
    "run_training",
    "table3_mode",
]
