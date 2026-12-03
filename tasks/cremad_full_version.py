"""CREMA-D full-version cross-attention BiLevel training.

Unlike the simplified-mask objective, every lower-level forward receives the
real paired audio and visual inputs.  Updating ``U_audio`` substitutes only the
audio branch and freezes the visual theta branch and shared classifier;
``U_visual`` is symmetric.  When enabled, both directional cross-attention
paths still run.
"""

from __future__ import annotations

import copy
import json
import math
import random
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer, SGD
from torch.utils.data import DataLoader, SequentialSampler

from dataloader.cremad_v1 import (
    CREMADDataGate,
    CREMADFusedDataset,
    LABELS,
    PREPROCESSING_POLICY,
    collate_fused,
)
from experiment_runtime import (
    CheckpointManager,
    CheckpointMetadata,
    ResumableBatchSampler,
    RunIdentity,
    SplitMetricAccumulator,
    seed_everything,
)
from model.full_version import (
    AVResNetFullVersionModel,
    CROSS_ATTENTION_LOCATIONS,
    MODALITY_ORDER,
)
from tasks.simplified_mask_bilevel import (
    FusedBatch,
    IndependentInnerStreams,
    POSITIVE_PART_SQUARED,
    preserve_batchnorm_buffers,
    validate_inner_steps,
)


METHOD_BILEVEL = "BiLevel"
PROTOCOL_ID = "cremad_full_version_v1"
RESULT_LABEL = "local_extension/full_version_cross_attention"
CLAIM_SCOPE = "full_version_local_extension"
CLAIM_TEXT = (
    "CREMA-D full-version local extension with paired inner inputs and "
    "bidirectional cross-attention; not a paper numerical reproduction"
)
SELECTION_SOURCE = (
    "logs/search/rho1_s1s3_20260803/CREMAD/selected.json#stage2"
)
U_ATTENTION_INDEPENDENT = "independent"
U_ATTENTION_SHARED_FROZEN = "shared_frozen"
U_ATTENTION_SCOPES = (
    U_ATTENTION_INDEPENDENT,
    U_ATTENTION_SHARED_FROZEN,
)


@dataclass(frozen=True)
class CREMADFullVersionConfig:
    """Current validation-selected simplified parameters applied to full version."""

    seed: int = 999
    batch_size: int = 32
    epochs: int = 20
    optimizer: str = "adamw"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_theta: float = 3e-4
    lr_shared: float = 3e-5
    lr_u_audio: float = 1e-3
    lr_u_visual: float = 1e-3
    rho_audio: float = 1.0
    rho_visual: float = 1.0
    inner_steps: int = 5
    split_variant: str = "primary"
    num_workers: int = 0
    cross_attention_after: str = "layer2"
    attention_dim: int = 128
    attention_heads: int = 4
    attention_dropout: float = 0.0
    residual_scale_init: float = 0.1
    visual_token_grid: Tuple[int, int] = (7, 7)
    u_attention_scope: str = U_ATTENTION_INDEPENDENT

    def __post_init__(self) -> None:
        if self.seed < 0 or self.num_workers < 0:
            raise ValueError("seed and num_workers must be non-negative")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if self.optimizer not in ("sgd", "adamw"):
            raise ValueError("optimizer must be sgd or adamw")
        if self.momentum < 0 or self.weight_decay < 0:
            raise ValueError("momentum and weight_decay cannot be negative")
        for name in (
            "lr_theta",
            "lr_shared",
            "lr_u_audio",
            "lr_u_visual",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError("{} must be finite and positive".format(name))
        for name in ("rho_audio", "rho_visual"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError("{} must be finite and non-negative".format(name))
        validate_inner_steps(self.inner_steps)
        if self.split_variant not in ("primary", "actor_disjoint"):
            raise ValueError("split_variant must be primary or actor_disjoint")
        if self.cross_attention_after not in CROSS_ATTENTION_LOCATIONS:
            raise ValueError(
                "cross_attention_after must be one of {}".format(
                    CROSS_ATTENTION_LOCATIONS
                )
            )
        if self.attention_dim <= 0 or self.attention_heads <= 0:
            raise ValueError("attention dimensions must be positive")
        if self.attention_dim % self.attention_heads != 0:
            raise ValueError("attention_dim must be divisible by attention_heads")
        if not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError("attention_dropout must be in [0, 1)")
        if len(self.visual_token_grid) != 2 or any(
            int(value) <= 0 for value in self.visual_token_grid
        ):
            raise ValueError("visual_token_grid must contain two positive values")
        if self.u_attention_scope not in U_ATTENTION_SCOPES:
            raise ValueError(
                "u_attention_scope must be one of {}".format(
                    U_ATTENTION_SCOPES
                )
            )
        if (
            self.u_attention_scope == U_ATTENTION_SHARED_FROZEN
            and self.cross_attention_after == "none"
        ):
            raise ValueError(
                "shared_frozen U attention requires cross-attention"
            )

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        # Preserve byte-for-byte metadata compatibility with every completed
        # independent-attention checkpoint.  The new field is persisted only
        # for the explicitly named ownership ablation.
        attention_scope = result.pop("u_attention_scope")
        if attention_scope != U_ATTENTION_INDEPENDENT:
            result["u_attention_scope"] = attention_scope
        result.update(
            {
                "method": METHOD_BILEVEL,
                "protocol_id": PROTOCOL_ID,
                "result_label": RESULT_LABEL,
                "claim_scope": CLAIM_SCOPE,
                "claim_text": CLAIM_TEXT,
                "selection_source": SELECTION_SOURCE,
                "selection_stage": "stage2",
                "selection_status_at_launch": "stage3_in_progress",
                "preprocessing_policy": PREPROCESSING_POLICY,
                "penalty_mode": POSITIVE_PART_SQUARED,
                "persistent_u": True,
                "inner_input": "paired_audio_visual",
                "cross_attention_after": (
                    "none"
                    if self.cross_attention_after == "none"
                    else "resnet_" + self.cross_attention_after
                ),
                "fusion": "concat_shared_linear_1024x6",
                "test_policy": "sealed_until_explicit_future_final_test_runner",
            }
        )
        return result


class FullVersionAuxiliaryBranches(nn.Module):
    """Persistent target-side branch copies for a paired full-version model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.branches = nn.ModuleDict(
            {
                modality: copy.deepcopy(model.branches[modality])
                for modality in model.modality_names
            }
        )
        self.initialization_count = 1

    def __getitem__(self, modality: str) -> nn.Module:
        return self.branches[modality]

    def signature(self) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
        return tuple(
            (key, tuple(value.shape)) for key, value in self.state_dict().items()
        )


class FullVersionEncoderOnlyAuxiliaryBranches(FullVersionAuxiliaryBranches):
    """Persistent U branches whose incoming attention stays owned by theta."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        for branch in self.branches.values():
            # ``encode_early``/``encode_late`` remain a complete target encoder.
            # The model receives an explicit frozen-theta attention override for
            # every U forward, so no duplicate U attention parameters exist.
            branch.cross_attention = nn.Identity()


def _make_optimizer(
    parameters: Iterable[nn.Parameter],
    *,
    learning_rate: float,
    config: CREMADFullVersionConfig,
) -> Optimizer:
    parameters = list(parameters)
    if config.optimizer == "sgd":
        return SGD(
            parameters,
            lr=float(learning_rate),
            momentum=float(config.momentum),
            weight_decay=float(config.weight_decay),
        )
    return AdamW(
        parameters,
        lr=float(learning_rate),
        weight_decay=float(config.weight_decay),
    )


def build_full_version_optimizers(
    model: AVResNetFullVersionModel,
    auxiliaries: FullVersionAuxiliaryBranches,
    config: CREMADFullVersionConfig,
) -> Dict[str, Optimizer]:
    return {
        "theta": _make_optimizer(
            model.theta_parameters(),
            learning_rate=config.lr_theta,
            config=config,
        ),
        "shared": _make_optimizer(
            model.shared_parameters(),
            learning_rate=config.lr_shared,
            config=config,
        ),
        "u:audio": _make_optimizer(
            auxiliaries["audio"].parameters(),
            learning_rate=config.lr_u_audio,
            config=config,
        ),
        "u:visual": _make_optimizer(
            auxiliaries["visual"].parameters(),
            learning_rate=config.lr_u_visual,
            config=config,
        ),
    }


@contextmanager
def _temporarily_frozen(parameters: Iterable[nn.Parameter]):
    parameters = list(parameters)
    original = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(parameters, original):
            parameter.requires_grad_(requires_grad)


def _gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    squared = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            squared += float(parameter.grad.detach().float().pow(2).sum().item())
    return math.sqrt(squared)


def _other_modality(
    modality: str,
    modality_order: Sequence[str] = MODALITY_ORDER,
) -> str:
    if len(modality_order) != 2 or modality not in modality_order:
        raise KeyError("unknown paired modality {!r}".format(modality))
    return modality_order[1] if modality == modality_order[0] else modality_order[0]


def _sample_ids(sample_ids: Any) -> Tuple[Any, ...]:
    if isinstance(sample_ids, torch.Tensor):
        return tuple(sample_ids.detach().cpu().reshape(-1).tolist())
    if isinstance(sample_ids, (list, tuple)):
        return tuple(sample_ids)
    return (sample_ids,)


@dataclass
class FullVersionStepDiagnostics:
    outer_iteration: int
    batch_size: int
    fused_correct: int
    fused_loss: float
    total_loss: float
    gap_raw: Mapping[str, float]
    penalties: Mapping[str, float]
    inner_loss_before: Mapping[str, Tuple[float, ...]]
    inner_loss_after: Mapping[str, Tuple[float, ...]]
    inner_sample_ids: Mapping[str, Tuple[Tuple[Any, ...], ...]]
    gap_sample_ids: Mapping[str, Tuple[Any, ...]]
    gradient_norms: Mapping[str, float]


class FullVersionBiLevelEngine:
    """One synchronous full-version BiLevel outer update."""

    def __init__(
        self,
        *,
        model: nn.Module,
        auxiliaries: FullVersionAuxiliaryBranches,
        optimizers: Mapping[str, Optimizer],
        rho: Mapping[str, float],
        inner_steps_T: int,
        criterion: Optional[nn.Module] = None,
        autocast_context: Optional[Callable[[], Any]] = None,
        dtype_observer: Optional[Callable[[str, torch.Tensor], None]] = None,
        auxiliary_attention_scope: str = U_ATTENTION_INDEPENDENT,
    ) -> None:
        self.modality_order = tuple(model.modality_names)
        if len(self.modality_order) != 2:
            raise ValueError("full-version engine requires exactly two modalities")
        self.model = model
        self.auxiliaries = auxiliaries
        self.optimizers = dict(optimizers)
        self.rho = {
            modality: float(rho[modality]) for modality in self.modality_order
        }
        self.inner_steps_T = validate_inner_steps(inner_steps_T)
        self.criterion = nn.CrossEntropyLoss() if criterion is None else criterion
        self.autocast_context = (
            nullcontext if autocast_context is None else autocast_context
        )
        self.dtype_observer = dtype_observer
        if auxiliary_attention_scope not in U_ATTENTION_SCOPES:
            raise ValueError(
                "auxiliary_attention_scope must be one of {}".format(
                    U_ATTENTION_SCOPES
                )
            )
        if (
            auxiliary_attention_scope == U_ATTENTION_SHARED_FROZEN
            and not bool(getattr(model, "cross_attention_enabled", False))
        ):
            raise ValueError(
                "shared_frozen auxiliary attention requires cross-attention"
            )
        self.auxiliary_attention_scope = auxiliary_attention_scope
        self.outer_iteration = 0

    def _observe(self, name: str, tensor: torch.Tensor) -> None:
        if self.dtype_observer is not None:
            self.dtype_observer(name, tensor)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _forward_fused(
        self,
        batch: FusedBatch,
        *,
        branch_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_overrides: Optional[Mapping[str, nn.Module]] = None,
    ) -> torch.Tensor:
        kwargs: Dict[str, Any] = {}
        if batch.lengths:
            kwargs["lengths"] = batch.lengths
        if branch_overrides:
            kwargs["branch_overrides"] = branch_overrides
        if cross_attention_overrides:
            kwargs["cross_attention_overrides"] = cross_attention_overrides
        return self.model.forward_fused(batch.inputs, **kwargs)

    def _u_attention_overrides(
        self,
        modality: str,
    ) -> Optional[Mapping[str, nn.Module]]:
        if self.auxiliary_attention_scope == U_ATTENTION_INDEPENDENT:
            return None
        return {
            modality: self.model.branches[modality].cross_attention,
        }

    @staticmethod
    def _penalty(gap_raw: torch.Tensor) -> torch.Tensor:
        return torch.clamp_min(gap_raw, 0.0).square()

    def inner_update(self, modality: str, batch: FusedBatch) -> Tuple[float, float]:
        """Update only ``U_modality`` while all theta/shared parameters are frozen."""

        batch = batch.to(self.device)
        other = _other_modality(modality, self.modality_order)
        optimizer = self.optimizers["u:" + modality]
        for name in self.modality_order:
            self.optimizers["u:" + name].zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)

        with _temporarily_frozen(self.model.parameters()):
            # The non-target theta branch supplies real cross-modal context but
            # is fully frozen, including its persistent BatchNorm buffers.
            with preserve_batchnorm_buffers(self.model.branches[other]):
                with self.autocast_context():
                    logits = self._forward_fused(
                        batch,
                        branch_overrides={modality: self.auxiliaries[modality]},
                        cross_attention_overrides=self._u_attention_overrides(
                            modality
                        ),
                    )
                    self._observe("inner:{}:logits".format(modality), logits)
                    loss = self.criterion(logits, batch.labels.long())
            loss.backward()
            optimizer.step()

            # Measure the committed U state without advancing any BN buffer a
            # second time solely for diagnostics.
            with ExitStack() as stack:
                stack.enter_context(
                    preserve_batchnorm_buffers(self.model.branches[other])
                )
                stack.enter_context(
                    preserve_batchnorm_buffers(self.auxiliaries[modality])
                )
                with torch.no_grad():
                    with self.autocast_context():
                        after_logits = self._forward_fused(
                            batch,
                            branch_overrides={modality: self.auxiliaries[modality]},
                            cross_attention_overrides=self._u_attention_overrides(
                                modality
                            ),
                        )
                        self._observe(
                            "inner:{}:after_logits".format(modality),
                            after_logits,
                        )
                        after_loss = self.criterion(
                            after_logits, batch.labels.long()
                        )

        self.model.zero_grad(set_to_none=True)
        return float(loss.detach().item()), float(after_loss.detach().item())

    def compute_gap_for_modality(
        self,
        modality: str,
        batch: FusedBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``L(theta)-L(U_i)`` on one identical paired batch.

        The non-target theta branch is a fixed context for this modality's gap,
        while the shared classifier remains part of the outer problem.
        """

        batch = batch.to(self.device)
        other = _other_modality(modality, self.modality_order)
        with _temporarily_frozen(self.model.branches[other].parameters()):
            with preserve_batchnorm_buffers(self.model.branches):
                with self.autocast_context():
                    theta_logits = self._forward_fused(batch)
                    self._observe(
                        "gap:{}:theta_logits".format(modality), theta_logits
                    )
                    theta_loss = self.criterion(
                        theta_logits, batch.labels.long()
                    )

        with ExitStack() as stack:
            stack.enter_context(preserve_batchnorm_buffers(self.model.branches))
            stack.enter_context(
                preserve_batchnorm_buffers(self.auxiliaries[modality])
            )
            with torch.no_grad():
                with self.autocast_context():
                    u_logits = self._forward_fused(
                        batch,
                        branch_overrides={modality: self.auxiliaries[modality]},
                        cross_attention_overrides=self._u_attention_overrides(
                            modality
                        ),
                    )
                    self._observe("gap:{}:u_logits".format(modality), u_logits)
                    u_loss = self.criterion(u_logits, batch.labels.long())
        return theta_loss - u_loss, theta_loss, u_loss

    def step(
        self,
        outer_batch: FusedBatch,
        inner_streams: IndependentInnerStreams,
    ) -> FullVersionStepDiagnostics:
        self.model.train()
        self.auxiliaries.train()

        last_batches: Dict[str, FusedBatch] = {}
        inner_before: Dict[str, List[float]] = {
            modality: [] for modality in self.modality_order
        }
        inner_after: Dict[str, List[float]] = {
            modality: [] for modality in self.modality_order
        }
        inner_ids: Dict[str, List[Tuple[Any, ...]]] = {
            modality: [] for modality in self.modality_order
        }
        for modality in self.modality_order:
            for _ in range(self.inner_steps_T):
                batch = inner_streams.next(modality)
                before, after = self.inner_update(modality, batch)
                inner_before[modality].append(before)
                inner_after[modality].append(after)
                inner_ids[modality].append(_sample_ids(batch.sample_ids))
                last_batches[modality] = batch

        for modality in self.modality_order:
            self.optimizers["u:" + modality].zero_grad(set_to_none=True)
        self.optimizers["theta"].zero_grad(set_to_none=True)
        self.optimizers["shared"].zero_grad(set_to_none=True)

        outer_batch = outer_batch.to(self.device)
        with self.autocast_context():
            fused_logits = self._forward_fused(outer_batch)
            self._observe("outer:fused_logits", fused_logits)
            fused_loss = self.criterion(
                fused_logits, outer_batch.labels.long()
            )
        total_loss = fused_loss
        gaps: Dict[str, torch.Tensor] = {}
        penalties: Dict[str, torch.Tensor] = {}
        gap_ids: Dict[str, Tuple[Any, ...]] = {}
        for modality in self.modality_order:
            batch = last_batches[modality]
            gap_raw, _theta_loss, _u_loss = self.compute_gap_for_modality(
                modality, batch
            )
            penalty = self._penalty(gap_raw)
            gaps[modality] = gap_raw
            penalties[modality] = penalty
            total_loss = total_loss + self.rho[modality] * penalty
            gap_ids[modality] = _sample_ids(batch.sample_ids)

        total_loss.backward()
        gradient_norms = {
            "theta": _gradient_norm(self.model.theta_parameters()),
            "shared": _gradient_norm(self.model.shared_parameters()),
        }
        self.optimizers["theta"].step()
        self.optimizers["shared"].step()
        self.outer_iteration += 1

        return FullVersionStepDiagnostics(
            outer_iteration=self.outer_iteration,
            batch_size=int(outer_batch.labels.numel()),
            fused_correct=int(
                (fused_logits.argmax(dim=1) == outer_batch.labels).sum().item()
            ),
            fused_loss=float(fused_loss.detach().item()),
            total_loss=float(total_loss.detach().item()),
            gap_raw={
                modality: float(value.detach().item())
                for modality, value in gaps.items()
            },
            penalties={
                modality: float(value.detach().item())
                for modality, value in penalties.items()
            },
            inner_loss_before={
                modality: tuple(values) for modality, values in inner_before.items()
            },
            inner_loss_after={
                modality: tuple(values) for modality, values in inner_after.items()
            },
            inner_sample_ids={
                modality: tuple(values) for modality, values in inner_ids.items()
            },
            gap_sample_ids=gap_ids,
            gradient_norms=gradient_norms,
        )


def _require_fixed_loader_order(loader: Iterable[Any]) -> None:
    if isinstance(loader, DataLoader) and not isinstance(
        loader.sampler, SequentialSampler
    ):
        raise ValueError(
            "full-version validation embedding diagnostics require a fixed "
            "non-shuffled DataLoader order"
        )


def evaluate(
    model: AVResNetFullVersionModel,
    loader: Iterable[Any],
    *,
    split: str,
    device: torch.device,
    labels: Sequence[int] = LABELS,
    precision: Optional[Any] = None,
) -> Mapping[str, Any]:
    """Evaluate logits and whole-split representation alignment exactly once."""

    _require_fixed_loader_order(loader)
    model.eval()
    meter = SplitMetricAccumulator(labels, split)
    collector = model.new_validation_embedding_accumulator()
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            context = (
                nullcontext()
                if precision is None
                else precision.autocast_context()
            )
            with context:
                encoded = model.forward_features(batch.inputs)
                logits = model.fuse_encoded(encoded)
                if precision is not None:
                    precision.observe(
                        "{}:fused_logits".format(split), logits
                    )
                loss = criterion(logits, batch.labels.long())
            meter.update(
                batch.labels,
                logits=logits,
                loss=loss,
                loss_reduction="mean",
            )
            collector.update(
                encoded["audio"],
                encoded["visual"],
                batch.labels,
            )

    return {
        "split": str(split),
        "fused": meter.compute().to_dict(),
        "representation_alignment": collector.compute(),
    }


def evaluate_and_emit_validation_epoch(
    model: AVResNetFullVersionModel,
    loader: Iterable[Any],
    *,
    epoch: int,
    device: torch.device,
    emit: Callable[[str], None],
    precision: Optional[Any] = None,
) -> Dict[str, Any]:
    if int(epoch) <= 0:
        raise ValueError("epoch must be positive")
    record: Dict[str, Any] = {
        "kind": "validation_epoch",
        "epoch": int(epoch),
        "validation": evaluate(
            model,
            loader,
            split="validation",
            device=device,
            precision=precision,
        ),
    }
    emit(json.dumps(record, sort_keys=True))
    return record


def _seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


class CheckpointableFullVersionInnerStreams(IndependentInnerStreams):
    """Commit each inner sampler cursor only after its U update succeeds."""

    def __init__(
        self,
        sources: Mapping[str, Iterable[FusedBatch]],
        samplers: Mapping[str, ResumableBatchSampler],
    ) -> None:
        super().__init__(sources)
        self.samplers = dict(samplers)
        self.pending = {modality: False for modality in sources}

    def _commit_pending(self, modality: str) -> None:
        if self.pending[modality]:
            self.samplers[modality].mark_consumed()
            self.pending[modality] = False

    def next(self, modality: str) -> FusedBatch:
        self._commit_pending(modality)
        batch = super().next(modality)
        self.pending[modality] = True
        return batch  # type: ignore[return-value]

    def flush_consumed(self) -> None:
        for modality in self.pending:
            self._commit_pending(modality)


def _architecture_signature(
    model: AVResNetFullVersionModel,
    auxiliaries: FullVersionAuxiliaryBranches,
    config: CREMADFullVersionConfig,
) -> Mapping[str, Any]:
    result = {
        "template": "AVResNetFullVersionModel",
        "dataset": "CREMAD",
        "modality_order": list(model.modality_names),
        "feature_dims": dict(model.feature_dims),
        "cross_attention_after": (
            "none"
            if config.cross_attention_after == "none"
            else "resnet_" + config.cross_attention_after
        ),
        "cross_attention_directions": (
            []
            if config.cross_attention_after == "none"
            else ["visual_to_audio", "audio_to_visual"]
        ),
        "attention_dim": config.attention_dim,
        "attention_heads": config.attention_heads,
        "visual_token_grid": list(config.visual_token_grid),
        "core": [[key, list(shape)] for key, shape in model.core_signature()],
        "auxiliary": [
            [key, list(shape)] for key, shape in auxiliaries.signature()
        ],
        "head_linear_shapes": [list(shape) for shape in model.head_linear_shapes()],
    }
    if config.u_attention_scope != U_ATTENTION_INDEPENDENT:
        result["u_attention_scope"] = config.u_attention_scope
    return result


def _new_full_version_model(
    config: CREMADFullVersionConfig,
    cross_attention_after: str,
) -> AVResNetFullVersionModel:
    return AVResNetFullVersionModel.for_dataset(
        "CREMAD",
        attention_dim=config.attention_dim,
        attention_heads=config.attention_heads,
        attention_dropout=config.attention_dropout,
        residual_scale_init=config.residual_scale_init,
        visual_token_grid=config.visual_token_grid,
        cross_attention_after=cross_attention_after,
    )


def build_full_version_model(
    config: CREMADFullVersionConfig,
) -> AVResNetFullVersionModel:
    """Build one ablation model with common layer2 backbone/head weights.

    The completed layer2 run was initialized by constructing the audio
    backbone, audio attention, visual backbone, visual attention, and head in
    that order.  Attention parameter counts differ by insertion stage and
    would otherwise perturb the visual-backbone and head initialization even
    under the same global seed.  Reconstructing the layer2 reference on CPU
    and copying only the two backbones and concat head removes that confound.
    """

    seed_everything(config.seed)
    reference = _new_full_version_model(config, "layer2")
    if config.cross_attention_after == "layer2":
        return reference

    seed_everything(config.seed)
    model = _new_full_version_model(config, config.cross_attention_after)
    for modality in MODALITY_ORDER:
        model.branches[modality].backbone.load_state_dict(
            reference.branches[modality].backbone.state_dict()
        )
    model.head.load_state_dict(reference.head.state_dict())
    # Align subsequent runtime RNG use across ablation variants.  Data order
    # already uses dedicated sampler generators, but keeping the global state
    # fixed makes the initialization contract explicit.
    seed_everything(config.seed)
    return model


class CREMADFullVersionTask:
    """Own the full model, persistent U branches, loaders and checkpoints."""

    labels = LABELS

    def __init__(
        self,
        *,
        config: CREMADFullVersionConfig,
        data_root: str,
        artifact_root: str,
        config_id: str,
        device: torch.device,
        resume: bool = False,
        model_factory: Optional[Callable[[], AVResNetFullVersionModel]] = None,
    ) -> None:
        self.config = config
        self.device = device
        self.gate = CREMADDataGate(
            data_root,
            split_variant=config.split_variant,
        )
        seed_everything(config.seed)
        if model_factory is None:
            model_factory = lambda: build_full_version_model(config)
        self.model = model_factory().to(device)
        if tuple(self.model.modality_names) != MODALITY_ORDER:
            raise AssertionError("CREMA-D modality order must be audio, visual")
        if dict(self.model.feature_dims) != {"audio": 512, "visual": 512}:
            raise AssertionError("full-version branches must expose two 512-d embeddings")
        if self.model.head_linear_shapes() != ((1024, 6),):
            raise AssertionError("full-version CREMA-D head must be Linear(1024, 6)")
        if self.model.has_learnable_masks:
            raise AssertionError("full version must not create mask tokens")

        auxiliary_class = (
            FullVersionAuxiliaryBranches
            if config.u_attention_scope == U_ATTENTION_INDEPENDENT
            else FullVersionEncoderOnlyAuxiliaryBranches
        )
        self.auxiliaries = auxiliary_class(self.model).to(device)
        self.optimizers = build_full_version_optimizers(
            self.model,
            self.auxiliaries,
            config,
        )
        self.engine = FullVersionBiLevelEngine(
            model=self.model,
            auxiliaries=self.auxiliaries,
            optimizers=self.optimizers,
            rho={
                "audio": config.rho_audio,
                "visual": config.rho_visual,
            },
            inner_steps_T=config.inner_steps,
            auxiliary_attention_scope=config.u_attention_scope,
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
        for offset, modality in enumerate(MODALITY_ORDER, start=1):
            dataset = CREMADFusedDataset(self.gate, "train")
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
                collate_fn=collate_fused,
                worker_init_fn=_seed_worker,
            )

        identity = RunIdentity(
            dataset="CREMAD",
            method=METHOD_BILEVEL,
            protocol_id=PROTOCOL_ID,
            config_id=config_id,
            seed=config.seed,
        )
        metadata = CheckpointMetadata(
            identity=identity,
            config=config.to_dict(),
            architecture_signature=_architecture_signature(
                self.model, self.auxiliaries, config
            ),
            labels=LABELS,
        )
        self.checkpoints = CheckpointManager(
            artifact_root,
            metadata,
            resume=resume,
        )

    @property
    def checkpoint_auxiliaries(self) -> Mapping[str, nn.Module]:
        return {
            modality: self.auxiliaries[modality]
            for modality in MODALITY_ORDER
        }

    @property
    def checkpoint_samplers(self) -> Mapping[str, Any]:
        result: Dict[str, Any] = {"outer": self.outer_sampler}
        result.update(
            {
                "inner:" + modality: sampler
                for modality, sampler in self.inner_samplers.items()
            }
        )
        return result

    def make_inner_streams(self) -> CheckpointableFullVersionInnerStreams:
        return CheckpointableFullVersionInnerStreams(
            self.inner_loaders,
            self.inner_samplers,
        )

    def make_test_loader(self) -> DataLoader:
        """Construct the sealed test loader only through ``FinalTestGate``."""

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
        position = self.checkpoints.restore(
            checkpoint=checkpoint,
            core_model=self.model,
            masks={},
            auxiliary_u=self.checkpoint_auxiliaries,
            optimizers=self.optimizers,
            schedulers=self.schedulers,
            samplers=self.checkpoint_samplers,
            map_location=self.device,
            strict_cuda_rng=strict_cuda_rng,
        )
        self.engine.outer_iteration = position.global_step
        return position


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _train_bilevel_epoch(
    task: CREMADFullVersionTask,
    *,
    epoch: int,
    emit: Callable[[str], None],
) -> Mapping[str, Any]:
    streams = task.make_inner_streams()
    fused_losses: List[float] = []
    total_losses: List[float] = []
    gaps = {modality: [] for modality in MODALITY_ORDER}
    penalties = {modality: [] for modality in MODALITY_ORDER}
    inner_before = {modality: [] for modality in MODALITY_ORDER}
    inner_after = {modality: [] for modality in MODALITY_ORDER}
    theta_gradients: List[float] = []
    shared_gradients: List[float] = []
    sample_count = 0
    correct = 0
    steps = 0

    for outer_batch in task.train_loader:
        diagnostics = task.engine.step(outer_batch, streams)
        streams.flush_consumed()
        task.outer_sampler.mark_consumed()
        steps += 1
        sample_count += diagnostics.batch_size
        correct += diagnostics.fused_correct
        fused_losses.append(diagnostics.fused_loss)
        total_losses.append(diagnostics.total_loss)
        theta_gradients.append(diagnostics.gradient_norms["theta"])
        shared_gradients.append(diagnostics.gradient_norms["shared"])
        for modality in MODALITY_ORDER:
            gaps[modality].append(diagnostics.gap_raw[modality])
            penalties[modality].append(diagnostics.penalties[modality])
            inner_before[modality].extend(diagnostics.inner_loss_before[modality])
            inner_after[modality].extend(diagnostics.inner_loss_after[modality])
        if steps % 25 == 0:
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
                    },
                    sort_keys=True,
                )
            )

    return {
        "num_samples": sample_count,
        "num_outer_steps": steps,
        "accuracy": correct / sample_count,
        "fused_loss_mean_per_batch": _mean(fused_losses),
        "total_loss_mean_per_batch": _mean(total_losses),
        "modalities": {
            modality: {
                "gap_raw_mean": _mean(gaps[modality]),
                "penalty_mean": _mean(penalties[modality]),
                "inner_loss_before_mean": _mean(inner_before[modality]),
                "inner_loss_after_mean": _mean(inner_after[modality]),
            }
            for modality in MODALITY_ORDER
        },
        "gradient_norms": {
            "theta_mean": _mean(theta_gradients),
            "shared_mean": _mean(shared_gradients),
        },
    }


def run_training(
    task: CREMADFullVersionTask,
    *,
    start_epoch: int = 1,
    global_step: int = 0,
    emit: Optional[Callable[[str], None]] = None,
) -> Mapping[str, Any]:
    if emit is None:
        emit = print
    precision = getattr(task, "precision", None)
    last_record: Dict[str, Any] = {}
    for epoch in range(int(start_epoch), task.config.epochs + 1):
        train_record = _train_bilevel_epoch(task, epoch=epoch, emit=emit)
        global_step += int(train_record["num_outer_steps"])
        validation = evaluate(
            task.model,
            task.validation_loader,
            split="validation",
            device=task.device,
            labels=getattr(task, "labels", LABELS),
            precision=precision,
        )
        fused = validation["fused"]
        checkpoint_paths = task.checkpoints.save_epoch(
            epoch=epoch,
            global_step=global_step,
            validation_metrics=fused,
            core_model=task.model,
            masks={},
            auxiliary_u=task.checkpoint_auxiliaries,
            optimizers=task.optimizers,
            schedulers=task.schedulers,
            samplers=task.checkpoint_samplers,
            extra_state={
                "engine_outer_iteration": task.engine.outer_iteration,
                "train": train_record,
                "validation_diagnostics": validation,
                "split_id": task.gate.split_id,
                **(
                    {}
                    if precision is None
                    else {"precision": precision.to_dict()}
                ),
            },
            epoch_complete=True,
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
        alignment = validation["representation_alignment"]
        emit(
            "[{epoch:03d}/{budget:03d}]-Validation-Acc:{acc:.6f}"
            "-mF1:{f1:.6f}-CKA:{cka:.6f}-WithinClassCKA:{within:.6f}"
            "-Cosine:{cosine:.6f}-CenteredCosine:{centered:.6f}".format(
                epoch=epoch,
                budget=task.config.epochs,
                acc=fused["accuracy"],
                f1=fused["macro_f1"],
                cka=alignment["linear_cka"],
                within=alignment["linear_cka_within_class"],
                cosine=alignment["cosine_paired_mean"],
                centered=alignment["cosine_centered_mean"],
            )
        )
        last_record = record
    if start_epoch > task.config.epochs:
        raise ValueError("resume checkpoint already reached the epoch budget")
    artifacts = task.checkpoints.assert_complete_artifacts()
    result = {
        "last_epoch": last_record,
        "artifacts": artifacts,
        "global_step": global_step,
    }
    if precision is not None:
        result["precision"] = precision.to_dict()
    return result


__all__ = [
    "CLAIM_SCOPE",
    "CLAIM_TEXT",
    "CREMADFullVersionConfig",
    "CREMADFullVersionTask",
    "FullVersionAuxiliaryBranches",
    "FullVersionBiLevelEngine",
    "FullVersionStepDiagnostics",
    "METHOD_BILEVEL",
    "PROTOCOL_ID",
    "RESULT_LABEL",
    "SELECTION_SOURCE",
    "build_full_version_model",
    "build_full_version_optimizers",
    "evaluate",
    "evaluate_and_emit_validation_epoch",
    "run_training",
]
