"""CREMA-D related-work baselines on the full-version no-cross-attention bench.

Every method here trains the same two-stream ResNet18 encoders and the same
shared concat ``Linear(1024, 6)`` fusion head that the BiLevel
``cross_attention_after="none"`` runs use, built through
``build_full_version_model`` so the initialization is bit-identical.  Only the
training objective and the gradient post-processing differ, which is the
comparison the paper asks for ("keep the underlying encoder and fusion
architectures fixed across methods and vary only the training objective").

Reference sources, per method:

``joint``       standard multimodal training, the control.
``multiloss``   flat multi-loss control ``L_fuse + lambda * sum_i L_i``.
``ogm_ge``      Peng et al., CVPR 2022; transcribed from the OGM-GE branch of
                the vendored AGM runner ``run/CREMAD_main.py``.
``agm``         Li et al., ICCV 2023; transcribed from the AGM branch of the
                same vendored runner plus ``model/CREMAD_net.py::GradMod``.
``mslr``        Yao and Mihalcea, ACL Findings 2022; transcribed from the MSLR
                branch of the vendored runner.
``mlgm``        Kontras et al., BMVC 2024, equations from the paper.
``mmpareto``    Wei and Hu, ICML 2024; transcribed from the official
                ``GeWu-Lab/MMPareto_ICML2024`` ``code/MMPareto.py``.
``arl``         Wei et al., ICCV 2025; transcribed from the official
                ``shicaiwei123/ICCV2025-ARL`` ``main_arl_variance.py``.
``mimo``        Fernando et al., 2026 (reference [8]); smoothed lexicographic
                penalty with precomputed standalone unimodal optima.
``mla``         Zhang et al., CVPR 2024; alternating unimodal adaptation.
``unimodal``    standalone single-modality training, used only to produce the
                MIMO reference losses.
"""

from __future__ import annotations

import json
import math
import random
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer, SGD
from torch.utils.data import DataLoader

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
from model.full_version import MODALITY_ORDER
from dataloader.ravdess_v1 import SPLIT_VARIANTS as RAVDESS_SPLIT_VARIANTS
from tasks.cremad_full_version import (
    CREMADFullVersionConfig,
    build_full_version_model,
)


PROTOCOL_ID = "cremad_related_work_baselines_v1"
RESULT_LABEL = "related_work_baseline/no_cross_attention"
CLAIM_SCOPE = "related_work_baseline_comparison"
CLAIM_TEXT = (
    "CREMA-D related-work baseline on the shared no-cross-attention bench; "
    "reimplementation on this repository's primary split, not a reproduction "
    "of the original papers' published numbers"
)

METHODS = (
    "joint",
    "multiloss",
    "ogm_ge",
    "agm",
    "mslr",
    "mlgm",
    "mmpareto",
    "arl",
    "mimo",
    "mla",
    "unimodal",
)

# Methods whose published objective needs its own lightweight unimodal heads.
# ``ogm_ge``/``agm``/``arl`` deliberately do not appear here: their reference
# implementations read modality-wise logits off the shared fusion head.
_NEEDS_UNIMODAL_HEADS = frozenset(
    ("multiloss", "mlgm", "mmpareto", "mimo", "unimodal")
)

FEATURE_DIM = 512
NUM_CLASSES = 6


@dataclass(frozen=True)
class DatasetBinding:
    """Everything the bench needs that differs between datasets.

    The ten method engines operate on logits, features and gradients only, so
    they are dataset-agnostic; this collects the parts that are not.
    """

    name: str
    protocol_id: str
    labels: Sequence[int]
    num_classes: int
    gate_factory: Callable[..., Any]
    dataset_factory: Callable[[Any, str], Any]
    collate: Callable[[Any], Any]
    core_config_factory: Callable[..., Any]
    head_linear_shapes: Tuple[Tuple[int, int], ...]

    def gate(self, data_root: str, *, split_variant: str,
             preprocessed_cache_dir: Optional[str] = None) -> Any:
        options = {"split_variant": split_variant}
        if preprocessed_cache_dir is not None:
            options["preprocessed_cache_dir"] = preprocessed_cache_dir
        return self.gate_factory(data_root, **options)

    def split(self, gate: Any, split: str) -> Any:
        return self.dataset_factory(gate, split)


CREMAD_BINDING = DatasetBinding(
    name="CREMAD",
    protocol_id="cremad_related_work_baselines_v1",
    labels=LABELS,
    num_classes=NUM_CLASSES,
    gate_factory=CREMADDataGate,
    dataset_factory=CREMADFusedDataset,
    collate=collate_fused,
    core_config_factory=CREMADFullVersionConfig,
    head_linear_shapes=((2 * FEATURE_DIM, NUM_CLASSES),),
)


@dataclass(frozen=True)
class CREMADBaselineConfig:
    """Bench-wide settings plus the hyperparameters of the selected method."""

    method: str = "joint"
    dataset: str = "cremad"
    seed: int = 999
    batch_size: int = 32
    epochs: int = 20
    optimizer: str = "adamw"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_theta: float = 3e-4
    lr_shared: float = 3e-5
    lr_auxiliary: float = 3e-5
    split_variant: str = "primary"
    num_workers: int = 0

    multiloss_lambda: float = 1.0
    ogm_alpha: float = 0.5
    agm_alpha: float = 0.5
    modulation_end_epoch: int = 20
    mslr_window: int = 5
    mslr_audio_init: float = 0.9
    mslr_visual_init: float = 1.1
    mlgm_alpha: float = 1.0
    mlgm_beta_max: float = 3.0
    mmpareto_gamma: float = 1.5
    arl_gamma: float = 4.0
    arl_temperature: float = 8.0
    arl_start_epoch: int = 5
    arl_clip_norm: float = 40.0
    mimo_lambda: float = 10.0
    mimo_mu: float = 0.5
    mimo_reference_audio: float = 0.0
    mimo_reference_visual: float = 0.0
    mimo_references: Optional[Mapping[str, float]] = None
    mla_alpha: float = 1e-2
    unimodal_modality: str = "audio"

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError("method must be one of {}".format(METHODS))
        if self.seed < 0 or self.num_workers < 0:
            raise ValueError("seed and num_workers must be non-negative")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if self.optimizer not in ("sgd", "adamw"):
            raise ValueError("optimizer must be sgd or adamw")
        if self.momentum < 0 or self.weight_decay < 0:
            raise ValueError("momentum and weight_decay cannot be negative")
        for name in ("lr_theta", "lr_shared", "lr_auxiliary"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError("{} must be finite and positive".format(name))
        if self.split_variant not in ("primary", "actor_disjoint", *RAVDESS_SPLIT_VARIANTS):
            raise ValueError("unsupported baseline split_variant")
        if self.multiloss_lambda < 0 or self.arl_gamma < 0 or self.mimo_lambda < 0:
            raise ValueError("loss weights cannot be negative")
        if self.mimo_mu <= 0:
            raise ValueError("mimo_mu must be positive")
        if self.mlgm_beta_max < 1:
            raise ValueError("mlgm_beta_max must be at least 1")
        if self.mslr_window <= 0:
            raise ValueError("mslr_window must be positive")
        if self.mla_alpha <= 0:
            raise ValueError("mla_alpha must be positive")
        if self.unimodal_modality not in ("audio", "visual", "text"):
            raise ValueError("unimodal_modality must be audio or visual")

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        if self.dataset == "cremad":
            result.pop("dataset")
        if self.mimo_references is None:
            result.pop("mimo_references")
        result.update(
            {
                "protocol_id": PROTOCOL_ID,
                "result_label": RESULT_LABEL,
                "claim_scope": CLAIM_SCOPE,
                "claim_text": CLAIM_TEXT,
                "preprocessing_policy": PREPROCESSING_POLICY,
                "cross_attention_after": "none",
                "fusion": (
                    "shared_linear_512x6"
                    if self.method == "mla"
                    else "concat_shared_linear_1024x6"
                ),
                "test_policy": "sealed_until_explicit_future_final_test_runner",
            }
        )
        if self.dataset in ("mosi", "urfunny"):
            result.update(protocol_id=self.dataset + "_related_work_baselines_v1",
                result_label="related_work_baseline/canonical_sequence",
                claim_text="Eight-method comparison on the same canonical sequence encoders",
                preprocessing_policy=self.dataset + "_official_prepared_features",
                fusion="shared_unimodal_entropy" if self.method == "mla" else "canonical_concat_mlp")
        if self.dataset == "avmnist":
            result.update(protocol_id="avmnist_related_work_baselines_v1", result_label="related_work_baseline/canonical_avmnist",
                claim_text="Eight-method comparison on canonical AV-MNIST encoders",
                preprocessing_policy="avmnist_div255", fusion="shared_unimodal_entropy" if self.method == "mla" else "concat_mlp_1024_100_10")
        return result

    def core_config(self, factory: Any = CREMADFullVersionConfig) -> Any:
        """The full-version config whose initialization this bench reuses."""

        return factory(
            seed=self.seed,
            batch_size=self.batch_size,
            epochs=self.epochs,
            optimizer=self.optimizer,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
            lr_theta=self.lr_theta,
            lr_shared=self.lr_shared,
            split_variant=self.split_variant,
            num_workers=self.num_workers,
            cross_attention_after="none",
        )


class BaselineAuxiliary(nn.Module):
    """Method-specific heads that never sit on the shared concat fused path."""

    def __init__(self, method: str, num_classes: int = NUM_CLASSES,
                 feature_dim: int = FEATURE_DIM, modalities: Sequence[str] = MODALITY_ORDER) -> None:
        super().__init__()
        self.method = str(method)
        self.num_classes = int(num_classes)
        self.unimodal = nn.ModuleDict()
        if self.method in _NEEDS_UNIMODAL_HEADS:
            self.unimodal = nn.ModuleDict(
                {
                    modality: nn.Linear(feature_dim, self.num_classes)
                    for modality in modalities
                }
            )
        self.shared = (
            nn.Linear(feature_dim, self.num_classes)
            if self.method == "mla"
            else None
        )

    def has_parameters(self) -> bool:
        return any(True for _ in self.parameters())

    def signature(self) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
        return tuple(
            (key, tuple(value.shape)) for key, value in self.state_dict().items()
        )


def _make_optimizer(
    parameters: Iterable[nn.Parameter],
    *,
    learning_rate: float,
    config: CREMADBaselineConfig,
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


def build_baseline_optimizers(
    model: nn.Module,
    auxiliary: BaselineAuxiliary,
    config: CREMADBaselineConfig,
) -> Dict[str, Optimizer]:
    optimizers = {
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
    }
    if auxiliary.has_parameters():
        optimizers["auxiliary"] = _make_optimizer(
            auxiliary.parameters(),
            learning_rate=config.lr_auxiliary,
            config=config,
        )
    return optimizers


@contextmanager
def _evaluating(module: nn.Module):
    """Run a forward under eval-mode BatchNorm, then restore training mode."""

    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def _branch_parameters(model: nn.Module, modality: str) -> List[nn.Parameter]:
    return [
        parameter
        for parameter in (model.branches if hasattr(model, "branches") else model.encoders)[modality].parameters()
        if parameter.requires_grad
    ]


def _scale_branch_gradients(
    model: nn.Module,
    coefficients: Mapping[str, float],
    *,
    gaussian_enhancement: bool = False,
) -> None:
    for modality, coefficient in coefficients.items():
        for parameter in _branch_parameters(model, modality):
            if parameter.grad is None:
                continue
            parameter.grad = parameter.grad * float(coefficient)
            if gaussian_enhancement:
                std = float(parameter.grad.std().item()) if parameter.grad.numel() > 1 else 0.0
                parameter.grad = parameter.grad + torch.zeros_like(
                    parameter.grad
                ).normal_(0, std + 1e-8)


def _flat_gradient(parameters: Sequence[nn.Parameter]) -> torch.Tensor:
    return torch.cat(
        [
            (
                torch.zeros_like(parameter).flatten()
                if parameter.grad is None
                else parameter.grad.detach().flatten()
            )
            for parameter in parameters
        ]
    )


def min_norm_two(first: torch.Tensor, second: torch.Tensor) -> Tuple[float, float]:
    """Closed-form min-norm element of the segment between two gradients.

    Matches ``MinNormSolver._min_norm_element_from2`` for the two-task case
    used by MMPareto: the returned pair weights ``first`` then ``second``.
    """

    v11 = float(first.dot(first))
    v12 = float(first.dot(second))
    v22 = float(second.dot(second))
    denominator = v11 + v22 - 2.0 * v12
    if denominator <= 1e-12:
        return 0.5, 0.5
    weight = (v22 - v12) / denominator
    weight = min(1.0, max(0.0, weight))
    return weight, 1.0 - weight


def ogm_ge_coefficients(
    audio_score: float,
    visual_score: float,
    alpha: float,
) -> Dict[str, float]:
    """OGM-GE's one-sided damping of whichever modality is ahead."""

    coefficients = {"audio": 1.0, "visual": 1.0}
    ratio_visual = visual_score / max(audio_score, 1e-12)
    if ratio_visual > 1.0:
        coefficients["visual"] = 1.0 - math.tanh(alpha * max(ratio_visual, 0.0))
    else:
        ratio_audio = 1.0 / max(ratio_visual, 1e-12)
        coefficients["audio"] = 1.0 - math.tanh(alpha * max(ratio_audio, 0.0))
    return coefficients


def mlgm_coefficient(ratio: float, alpha: float, beta_max: float) -> float:
    """``k = 1 + (beta - 1) tanh(alpha (r - 1))`` with MLGM's asymmetric caps."""

    beta = beta_max if ratio > 1.0 else 2.0
    return 1.0 + (beta - 1.0) * math.tanh(alpha * (ratio - 1.0))


def baseline_features(model: nn.Module, batch: Any) -> Mapping[str, torch.Tensor]:
    if hasattr(model, "forward_features"):
        return model.forward_features(batch.inputs)
    return {m: model.encode_modality(m, batch.inputs[m], batch.lengths.get(m))
            for m in model.modality_names}


def split_unimodal_logits(
    model: nn.Module,
    encoded: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Modality-wise logits read off the shared concat head.

    For a single linear head this is exactly the ``W_a f_a + b`` /
    ``W_v f_v + b`` decomposition used by OGM-GE and by the ARL
    ``ConcatFusion_AUXI`` module.  For a deeper head (Kinetics-Sounds uses
    ``1024 -> 512 -> 31``) the same zero-padding gives the natural
    generalization rather than an exact decomposition.  Either way it adds no
    parameters and is defined identically for every method on the bench.
    """

    result: Dict[str, torch.Tensor] = {}
    for modality in model.modality_names:
        masked = {
            name: (
                feature
                if name == modality
                else torch.zeros_like(feature)
            )
            for name, feature in encoded.items()
        }
        result[modality] = model.fuse_encoded(masked)
    return result


class BaselineEngine:
    """One optimization step of a single-level baseline objective."""

    method = "joint"

    def __init__(
        self,
        *,
        model: nn.Module,
        auxiliary: BaselineAuxiliary,
        optimizers: Mapping[str, Optimizer],
        config: CREMADBaselineConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.auxiliary = auxiliary
        self.optimizers = dict(optimizers)
        self.config = config
        self.device = device
        if tuple(model.modality_names) != ("audio", "visual") and config.method in ("agm", "mslr", "arl"):
            raise ValueError("this method is defined only for the historical audio/visual bench")
        if config.method == "mimo" and config.mimo_references is not None:
            if set(config.mimo_references) != set(model.modality_names) or not all(math.isfinite(v) for v in config.mimo_references.values()):
                raise ValueError("MIMO needs one finite reference per modality")
        self.criterion = nn.CrossEntropyLoss()
        self.iteration = 0
        self.epoch = 1

    # -- hooks ---------------------------------------------------------
    def start_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def end_epoch(self, validation: Mapping[str, Any]) -> None:
        return None

    def state_dict(self) -> Dict[str, Any]:
        return {"iteration": self.iteration}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.iteration = int(state.get("iteration", 0))

    # -- helpers -------------------------------------------------------
    def zero_grad(self) -> None:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

    def apply_step(self) -> None:
        for optimizer in self.optimizers.values():
            optimizer.step()

    def unimodal_logits(
        self,
        encoded: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if self.auxiliary.unimodal:
            return {
                modality: self.auxiliary.unimodal[modality](encoded[modality])
                for modality in self.model.modality_names
            }
        return split_unimodal_logits(self.model, encoded)

    def fused_logits(self, batch: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        encoded = baseline_features(self.model, batch)
        return self.model.fuse_encoded(encoded), dict(encoded)

    # -- step ----------------------------------------------------------
    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()
        logits, _encoded = self.fused_logits(batch)
        loss = self.criterion(logits, labels)
        loss.backward()
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(batch, logits, fused_loss=loss, total_loss=loss)

    def _diagnostics(
        self,
        batch: Any,
        logits: torch.Tensor,
        *,
        fused_loss: torch.Tensor,
        total_loss: torch.Tensor,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        record = {
            "batch_size": int(batch.labels.numel()),
            "correct": int((logits.argmax(dim=1) == batch.labels).sum().item()),
            "fused_loss": float(fused_loss.detach().item()),
            "total_loss": float(total_loss.detach().item()),
        }
        if extra:
            record.update(extra)
        return record


class JointEngine(BaselineEngine):
    method = "joint"


class MultiLossEngine(BaselineEngine):
    """``L_fuse + lambda * (L_audio + L_visual)`` with separate unimodal heads."""

    method = "multiloss"

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()
        logits, encoded = self.fused_logits(batch)
        fused_loss = self.criterion(logits, labels)
        unimodal = self.unimodal_logits(encoded)
        unimodal_losses = {
            modality: self.criterion(unimodal[modality], labels)
            for modality in self.model.modality_names
        }
        total = fused_loss + self.config.multiloss_lambda * sum(
            unimodal_losses.values()
        )
        total.backward()
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=fused_loss,
            total_loss=total,
            extra={
                "unimodal_loss": {
                    modality: float(value.detach().item())
                    for modality, value in unimodal_losses.items()
                }
            },
        )


class OGMGEEngine(BaselineEngine):
    """On-the-fly gradient modulation with Gaussian enhancement (CVPR 2022)."""

    method = "ogm_ge"

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()
        encoded = baseline_features(self.model, batch)
        logits = self.model.fuse_encoded(encoded)
        loss = self.criterion(logits, labels)
        loss.backward()

        coefficients = {m: 1.0 for m in self.model.modality_names}
        if self.epoch <= self.config.modulation_end_epoch:
            with torch.no_grad():
                split = split_unimodal_logits(self.model, encoded)
                scores = {
                    modality: float(
                        torch.softmax(split[modality], dim=1)
                        .gather(1, labels.view(-1, 1))
                        .sum()
                        .item()
                    )
                    for modality in self.model.modality_names
                }
            if len(self.model.modality_names) == 2:
                first, second = self.model.modality_names
                legacy = ogm_ge_coefficients(scores[first], scores[second], self.config.ogm_alpha)
                coefficients = {first: legacy["audio"], second: legacy["visual"]}
            else:
                coefficients = {}
                for m, score in scores.items():
                    others = sum(v for k, v in scores.items() if k != m) / (len(scores) - 1)
                    ratio = score / max(others, 1e-12)
                    coefficients[m] = 1.0 - math.tanh(self.config.ogm_alpha * ratio) if ratio > 1 else 1.0
            _scale_branch_gradients(
                self.model,
                coefficients,
                gaussian_enhancement=True,
            )

        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=loss,
            total_loss=loss,
            extra={"coefficients": dict(coefficients)},
        )


class AGMEngine(BaselineEngine):
    """Adaptive gradient modulation on zero-padding Shapley responses (ICCV 2023)."""

    method = "agm"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.running_score = {"audio": 0.0, "visual": 0.0}
        self.running_count = 0

    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state.update(
            {
                "running_score": dict(self.running_score),
                "running_count": self.running_count,
            }
        )
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        self.running_score = dict(state.get("running_score", self.running_score))
        self.running_count = int(state.get("running_count", 0))

    def _padded_logits(self, batch: Any, *, drop: Sequence[str]) -> torch.Tensor:
        inputs = {
            modality: (
                torch.zeros_like(tensor) if modality in drop else tensor
            )
            for modality, tensor in batch.inputs.items()
        }
        return self.model.fuse_encoded(self.model.forward_features(inputs))

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()

        total_out = self._padded_logits(batch, drop=())
        # AGM evaluates the padded responses with frozen BatchNorm statistics,
        # exactly as ``GradMod.forward`` switches ``self.net`` to eval mode.
        with _evaluating(self.model):
            pad_visual_out = self._padded_logits(batch, drop=("visual",))
            pad_audio_out = self._padded_logits(batch, drop=("audio",))

        response = {
            "audio": 0.5 * (total_out - pad_audio_out + pad_visual_out),
            "visual": 0.5 * (total_out - pad_visual_out + pad_audio_out),
        }
        logits = response["audio"] + response["visual"]
        loss = self.criterion(logits, labels)

        with torch.no_grad():
            score = {
                modality: float(
                    F.cross_entropy(response[modality], labels).item()
                )
                for modality in self.model.modality_names
            }
        ratio = {
            "audio": math.exp(
                min(score["visual"] - score["audio"], 10.0)
            ),
            "visual": math.exp(
                min(score["audio"] - score["visual"], 10.0)
            ),
        }
        optimal = {
            "audio": math.exp(
                min(
                    self.running_score["visual"] - self.running_score["audio"],
                    10.0,
                )
            ),
            "visual": math.exp(
                min(
                    self.running_score["audio"] - self.running_score["visual"],
                    10.0,
                )
            ),
        }
        coefficients = {
            modality: math.exp(
                self.config.agm_alpha
                * min(optimal[modality] - ratio[modality], 10.0)
            )
            for modality in self.model.modality_names
        }

        self.running_count += 1
        for modality in self.model.modality_names:
            previous = self.running_score[modality]
            self.running_score[modality] = (
                previous * (self.running_count - 1) / self.running_count
                + score[modality] / self.running_count
            )

        loss.backward()
        if self.epoch <= self.config.modulation_end_epoch:
            _scale_branch_gradients(self.model, coefficients)
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=loss,
            total_loss=loss,
            extra={"coefficients": dict(coefficients)},
        )


class MSLREngine(BaselineEngine):
    """Modality-specific learning rates driven by validation unimodal accuracy."""

    method = "mslr"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.memory: Dict[str, List[float]] = {
            modality: [] for modality in self.model.modality_names
        }
        self.ratio = {modality: 1.0 for modality in self.model.modality_names}
        self.initial = {
            "audio": self.config.mslr_audio_init,
            "visual": self.config.mslr_visual_init,
        }

    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state.update(
            {
                "memory": {k: list(v) for k, v in self.memory.items()},
                "ratio": dict(self.ratio),
            }
        )
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        self.memory = {k: list(v) for k, v in state.get("memory", self.memory).items()}
        self.ratio = dict(state.get("ratio", self.ratio))

    def end_epoch(self, validation: Mapping[str, Any]) -> None:
        accuracy = validation["modalities"]
        window = self.config.mslr_window
        for modality in self.model.modality_names:
            value = float(accuracy[modality]["accuracy"])
            history = self.memory[modality]
            if len(history) < window:
                history.append(value)
                continue
            mean = sum(history) / len(history)
            self.ratio[modality] = value / mean if mean > 0 else 1.0
            history.pop(0)
            history.append(value)

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()
        logits, _encoded = self.fused_logits(batch)
        loss = self.criterion(logits, labels)
        loss.backward()
        coefficients = {
            modality: self.initial[modality] * self.ratio[modality]
            for modality in self.model.modality_names
        }
        if self.epoch <= self.config.modulation_end_epoch:
            _scale_branch_gradients(self.model, coefficients)
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=loss,
            total_loss=loss,
            extra={"coefficients": dict(coefficients)},
        )


class MLGMEngine(BaselineEngine):
    """Multi-loss gradient modulation (BMVC 2024).

    ``k_i = 1 + (beta_i - 1) * tanh(alpha * (r_i - 1))`` where ``r_i`` compares
    modality ``i``'s summed true-class score against the other modality's.
    """

    method = "mlgm"

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()
        logits, encoded = self.fused_logits(batch)
        fused_loss = self.criterion(logits, labels)
        unimodal = self.unimodal_logits(encoded)
        unimodal_losses = {
            modality: self.criterion(unimodal[modality], labels)
            for modality in self.model.modality_names
        }
        total = fused_loss + sum(unimodal_losses.values())
        total.backward()

        with torch.no_grad():
            scores = {
                modality: float(
                    torch.softmax(unimodal[modality], dim=1)
                    .gather(1, labels.view(-1, 1))
                    .sum()
                    .item()
                )
                for modality in self.model.modality_names
            }
        coefficients: Dict[str, float] = {}
        for modality in self.model.modality_names:
            other_score = sum(v for m, v in scores.items() if m != modality) / (len(scores) - 1)
            ratio = other_score / max(scores[modality], 1e-12)
            coefficients[modality] = mlgm_coefficient(
                ratio, self.config.mlgm_alpha, self.config.mlgm_beta_max
            )
        if self.epoch <= self.config.modulation_end_epoch:
            _scale_branch_gradients(self.model, coefficients)
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=fused_loss,
            total_loss=total,
            extra={"coefficients": dict(coefficients)},
        )


class MMParetoEngine(BaselineEngine):
    """Pareto integration of the fused and unimodal gradients (ICML 2024)."""

    method = "mmpareto"

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        parameters = {
            modality: _branch_parameters(self.model, modality)
            for modality in self.model.modality_names
        }

        self.zero_grad()
        logits, encoded = self.fused_logits(batch)
        fused_loss = self.criterion(logits, labels)
        unimodal = self.unimodal_logits(encoded)
        unimodal_losses = {
            modality: self.criterion(unimodal[modality], labels)
            for modality in self.model.modality_names
        }

        fused_grads: Dict[str, List[torch.Tensor]] = {}
        unimodal_grads: Dict[str, List[torch.Tensor]] = {}
        fused_loss.backward(retain_graph=True)
        for modality in self.model.modality_names:
            fused_grads[modality] = [
                torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
                for p in parameters[modality]
            ]
        for modality in self.model.modality_names:
            self.zero_grad()
            unimodal_losses[modality].backward(retain_graph=True)
            unimodal_grads[modality] = [
                torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
                for p in parameters[modality]
            ]

        weights: Dict[str, Tuple[float, float]] = {}
        for modality in self.model.modality_names:
            flat_fused = torch.cat([g.flatten() for g in fused_grads[modality]])
            flat_unimodal = torch.cat(
                [g.flatten() for g in unimodal_grads[modality]]
            )
            cosine = float(
                F.cosine_similarity(flat_fused, flat_unimodal, dim=0).item()
            )
            weights[modality] = (
                (0.5, 0.5)
                if cosine > 0
                else min_norm_two(flat_fused, flat_unimodal)
            )

        self.zero_grad()
        total = fused_loss + sum(unimodal_losses.values())
        total.backward()
        gamma = self.config.mmpareto_gamma
        with torch.no_grad():
            for modality in self.model.modality_names:
                weight_fused, weight_unimodal = weights[modality]
                for index, parameter in enumerate(parameters[modality]):
                    if parameter.grad is None:
                        continue
                    summed_norm = float(parameter.grad.norm().item())
                    combined = (
                        2.0 * weight_fused * fused_grads[modality][index]
                        + 2.0 * weight_unimodal * unimodal_grads[modality][index]
                    )
                    combined_norm = float(combined.norm().item())
                    scale = (
                        summed_norm / combined_norm
                        if combined_norm > 0
                        and summed_norm / combined_norm > 1.0
                        else 1.0
                    )
                    parameter.grad = combined * scale * gamma
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=fused_loss,
            total_loss=total,
            extra={
                "pareto_weight": {
                    modality: list(value) for modality, value in weights.items()
                }
            },
        )


class ARLEngine(BaselineEngine):
    """Asymmetric representation learning (ICCV 2025).

    Uses the shared-head zero-padding regularizers of ``ConcatFusion_AUXI``
    and scales each encoder's gradient by ``1 + w_i``, matching the official
    ``GradScale`` autograd function.
    """

    method = "arl"

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()
        encoded = baseline_features(self.model, batch)
        logits = self.model.fuse_encoded(encoded)
        split = split_unimodal_logits(self.model, encoded)
        fused_loss = self.criterion(logits, labels)
        unimodal_losses = {
            modality: self.criterion(split[modality], labels)
            for modality in self.model.modality_names
        }
        active = self.epoch > self.config.arl_start_epoch
        weight_loss = self.config.arl_gamma if active else 1.0
        total = fused_loss + weight_loss * sum(unimodal_losses.values())

        with torch.no_grad():
            magnitude = {
                modality: float(
                    split[modality].abs().mean(dim=0).sum().item()
                )
                for modality in self.model.modality_names
            }
            magnitude_sum = sum(magnitude.values()) or 1.0
            magnitude = {k: v / magnitude_sum for k, v in magnitude.items()}
            entropy = {}
            for modality in self.model.modality_names:
                probability = torch.softmax(split[modality], dim=1)
                entropy[modality] = float(
                    (-probability * torch.log(probability + 1e-16))
                    .sum(dim=1)
                    .mean()
                    .item()
                )
            entropy_sum = sum(entropy.values()) or 1.0
            entropy = {
                k: max(v / entropy_sum, 0.3) for k, v in entropy.items()
            }
            inverse = {k: 1.0 / v for k, v in entropy.items()}
            inverse_sum = sum(inverse.values()) or 1.0
            inverse = {k: v / inverse_sum for k, v in inverse.items()}
            # Official pairing: the audio slot multiplies the *visual* logit
            # magnitude by the inverse audio entropy, and symmetrically.
            paired = torch.tensor(
                [
                    magnitude["visual"] * inverse["audio"],
                    magnitude["audio"] * inverse["visual"],
                ],
                dtype=torch.float32,
            )
            softmaxed = torch.softmax(paired * self.config.arl_temperature, dim=0)
            coefficients = (
                {
                    "audio": float(softmaxed[0].item()),
                    "visual": float(softmaxed[1].item()),
                }
                if active
                else {"audio": 0.5, "visual": 0.5}
            )

        total.backward()
        if active:
            _scale_branch_gradients(
                self.model,
                {k: 1.0 + v for k, v in coefficients.items()},
            )
        nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=self.config.arl_clip_norm
        )
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=fused_loss,
            total_loss=total,
            extra={"coefficients": dict(coefficients)},
        )


class MIMOEngine(BaselineEngine):
    """Smoothed lexicographic optimality-gap penalty with a fixed reference."""

    method = "mimo"

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        self.zero_grad()
        logits, encoded = self.fused_logits(batch)
        fused_loss = self.criterion(logits, labels)
        unimodal = self.unimodal_logits(encoded)
        reference = self.config.mimo_references or {
            "audio": self.config.mimo_reference_audio,
            "visual": self.config.mimo_reference_visual,
        }
        gaps = torch.stack(
            [
                self.criterion(unimodal[modality], labels) - reference[modality]
                for modality in self.model.modality_names
            ]
        )
        mu = self.config.mimo_mu
        penalty = mu * torch.logsumexp(gaps / mu, dim=0)
        total = fused_loss + self.config.mimo_lambda * penalty
        total.backward()
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(
            batch,
            logits,
            fused_loss=fused_loss,
            total_loss=total,
            extra={
                "gap": {
                    modality: float(gaps[index].detach().item())
                    for index, modality in enumerate(self.model.modality_names)
                },
                "penalty": float(penalty.detach().item()),
            },
        )


class MLAEngine(BaselineEngine):
    """Alternating unimodal adaptation with an RLS-projected shared head.

    Deviates from the rest of the bench in two ways that are intrinsic to the
    method: the fusion head is a single ``Linear(512, 6)`` shared by both
    modalities, and inference is the entropy-weighted sum of the two unimodal
    predictions rather than a concat fusion.
    """

    method = "mla"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        head = self.auxiliary.shared
        if head is None:
            raise ValueError("MLA requires the shared 512-d head")
        self.projection = torch.eye(
            head.in_features + 1, device=self.device, dtype=torch.float32
        )

    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state["projection"] = self.projection.detach().cpu()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        if "projection" in state:
            self.projection = state["projection"].to(self.device)

    def modality_logits(self, encoded: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            modality: self.auxiliary.shared(encoded[modality])
            for modality in self.model.modality_names
        }

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        modality = self.model.modality_names[self.iteration % len(self.model.modality_names)]
        self.zero_grad()
        encoded = baseline_features(self.model, batch)
        feature = encoded[modality]
        logits = self.auxiliary.shared(feature)
        loss = self.criterion(logits, labels)
        loss.backward()

        # Only the active modality's encoder moves this step.
        for other in self.model.modality_names:
            if other != modality:
                for parameter in _branch_parameters(self.model, other):
                    parameter.grad = None

        head = self.auxiliary.shared
        with torch.no_grad():
            mean_feature = feature.detach().mean(dim=0)
            augmented = torch.cat(
                [mean_feature, torch.ones(1, device=mean_feature.device)]
            ).to(self.projection.dtype)
            projected = self.projection @ augmented
            denominator = self.config.mla_alpha + float(augmented.dot(projected))
            update = torch.outer(projected, projected) / denominator
            if head.weight.grad is not None:
                stacked = torch.cat(
                    [head.weight.grad, head.bias.grad.view(-1, 1)], dim=1
                )
                stacked = stacked @ self.projection.to(stacked.dtype)
                head.weight.grad = stacked[:, :-1].contiguous()
                head.bias.grad = stacked[:, -1].contiguous()
            self.projection = self.projection - update

        self.apply_step()
        self.iteration += 1
        with torch.no_grad():
            fused = mla_fuse(self.modality_logits(encoded))
        return self._diagnostics(
            batch,
            fused,
            fused_loss=loss,
            total_loss=loss,
            extra={"active_modality": modality},
        )


class UnimodalEngine(BaselineEngine):
    """Standalone single-modality training used to produce MIMO's references."""

    method = "unimodal"

    def step(self, batch: Any) -> Dict[str, Any]:
        batch = batch.to(self.device)
        labels = batch.labels.long()
        modality = self.config.unimodal_modality
        self.zero_grad()
        encoded = baseline_features(self.model, batch)
        # The same head MIMO's ``L_i`` uses, so the reference loss it produces
        # is on the scale of the penalty it will later be subtracted from.
        logits = self.unimodal_logits(encoded)[modality]
        loss = self.criterion(logits, labels)
        loss.backward()
        for other in self.model.modality_names:
            if other != modality:
                for parameter in _branch_parameters(self.model, other):
                    parameter.grad = None
        self.apply_step()
        self.iteration += 1
        return self._diagnostics(batch, logits, fused_loss=loss, total_loss=loss)


ENGINES: Mapping[str, type] = {
    "joint": JointEngine,
    "multiloss": MultiLossEngine,
    "ogm_ge": OGMGEEngine,
    "agm": AGMEngine,
    "mslr": MSLREngine,
    "mlgm": MLGMEngine,
    "mmpareto": MMParetoEngine,
    "arl": ARLEngine,
    "mimo": MIMOEngine,
    "mla": MLAEngine,
    "unimodal": UnimodalEngine,
}


def mla_fuse(modality_logits: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """MLA's test-time entropy-weighted combination of unimodal predictions."""

    entropies = []
    ordered = list(modality_logits.values())
    for logits in ordered:
        probability = torch.softmax(logits, dim=1)
        entropies.append(
            (-probability * torch.log(probability + 1e-16)).sum(dim=1)
        )
    stacked = torch.stack(entropies, dim=1)
    weights = torch.softmax(stacked.max(dim=1, keepdim=True).values - stacked, dim=1)
    return sum(
        weights[:, index : index + 1] * ordered[index]
        for index in range(len(ordered))
    )


def _modality_logits_for_eval(
    model: nn.Module,
    auxiliary: BaselineAuxiliary,
    encoded: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """The modality readout the method's own paper reports."""

    if auxiliary.shared is not None:
        return {
            modality: auxiliary.shared(encoded[modality])
            for modality in model.modality_names
        }
    if auxiliary.unimodal:
        return {
            modality: auxiliary.unimodal[modality](encoded[modality])
            for modality in model.modality_names
        }
    return split_unimodal_logits(model, encoded)


def evaluate(
    model: nn.Module,
    auxiliary: BaselineAuxiliary,
    loader: Iterable[Any],
    *,
    split: str,
    device: torch.device,
    method: str,
    labels: Sequence[int] = LABELS,
) -> Mapping[str, Any]:
    """Fused metrics plus the modality-wise accuracies the paper reports."""

    model.eval()
    auxiliary.eval()
    meter = SplitMetricAccumulator(labels, split)
    criterion = nn.CrossEntropyLoss()
    modality_correct = {modality: 0 for modality in model.modality_names}
    modality_loss = {modality: 0.0 for modality in model.modality_names}
    split_correct = {modality: 0 for modality in model.modality_names}
    total = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            encoded = baseline_features(model, batch)
            modality_logits = _modality_logits_for_eval(model, auxiliary, encoded)
            split_logits = split_unimodal_logits(model, encoded)
            logits = (
                mla_fuse(modality_logits)
                if method == "mla"
                else model.fuse_encoded(encoded)
            )
            loss = criterion(logits, batch.labels.long())
            meter.update(
                batch.labels,
                logits=logits,
                loss=loss,
                loss_reduction="mean",
            )
            size = int(batch.labels.numel())
            total += size
            for modality in model.modality_names:
                predicted = modality_logits[modality].argmax(dim=1)
                modality_correct[modality] += int(
                    (predicted == batch.labels).sum().item()
                )
                modality_loss[modality] += float(
                    criterion(
                        modality_logits[modality], batch.labels.long()
                    ).item()
                ) * size
                split_correct[modality] += int(
                    (split_logits[modality].argmax(dim=1) == batch.labels)
                    .sum()
                    .item()
                )

    return {
        "split": str(split),
        "fused": meter.compute().to_dict(),
        # ``modalities`` is the readout the method's own paper reports;
        # ``modalities_shared_head`` is the concat-head split, which every
        # method on this bench defines, so it is the comparable column.
        "modalities": {
            modality: {
                "accuracy": modality_correct[modality] / total if total else 0.0,
                "loss": modality_loss[modality] / total if total else 0.0,
            }
            for modality in model.modality_names
        },
        "modalities_shared_head": {
            modality: {
                "accuracy": split_correct[modality] / total if total else 0.0,
            }
            for modality in model.modality_names
        },
    }


def _seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def _architecture_signature(
    model: nn.Module,
    auxiliary: BaselineAuxiliary,
    config: CREMADBaselineConfig,
    dataset: str = "CREMAD",
) -> Mapping[str, Any]:
    return {
        "template": type(model).__name__,
        "dataset": dataset,
        "method": config.method,
        "modality_order": list(model.modality_names),
        "feature_dims": dict(model.feature_dims),
        "cross_attention_after": "none",
        "core": [[key, list(shape)] for key, shape in model.core_signature()],
        "auxiliary": [[key, list(shape)] for key, shape in auxiliary.signature()],
        "head_linear_shapes": [
            list(shape) for shape in model.head_linear_shapes()
        ],
    }


class CREMADBaselineTask:
    """Loaders, model, auxiliary heads, engine and checkpoints for one method."""

    labels = LABELS

    def __init__(
        self,
        *,
        config: CREMADBaselineConfig,
        data_root: str,
        artifact_root: str,
        config_id: str,
        device: torch.device,
        resume: bool = False,
        binding: DatasetBinding = CREMAD_BINDING,
        model_builder: Optional[Callable[[Any], nn.Module]] = None,
        precision: Optional[Any] = None,
        preprocessed_cache_dir: Optional[str] = None,
    ) -> None:
        self.config = config
        self.device = device
        self.binding = binding
        self.labels = list(binding.labels)
        self.precision = precision
        self.gate = binding.gate(data_root, split_variant=config.split_variant,
                                 preprocessed_cache_dir=preprocessed_cache_dir)

        seed_everything(config.seed)
        builder = model_builder or build_full_version_model
        self.model = builder(
            config.core_config(binding.core_config_factory)
        ).to(device)
        if self.model.head_linear_shapes() != binding.head_linear_shapes:
            raise AssertionError(
                "baseline bench head must have linear shapes {}, got {}".format(
                    binding.head_linear_shapes, self.model.head_linear_shapes()
                )
            )
        if getattr(self.model, "cross_attention_enabled", False):
            raise AssertionError("baseline bench must run without cross-attention")
        self.auxiliary = BaselineAuxiliary(
            config.method, binding.num_classes,
            feature_dim=next(iter(self.model.feature_dims.values())),
            modalities=self.model.modality_names,
        ).to(device)
        self.optimizers = build_baseline_optimizers(
            self.model, self.auxiliary, config
        )
        self.engine = ENGINES[config.method](
            model=self.model,
            auxiliary=self.auxiliary,
            optimizers=self.optimizers,
            config=config,
            device=device,
        )
        self.schedulers: Dict[str, Any] = {}

        self.train_dataset = binding.split(self.gate, "train")
        self.sampler = ResumableBatchSampler(
            self.train_dataset,
            config.batch_size,
            shuffle=True,
            drop_last=False,
            seed=config.seed,
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_sampler=self.sampler,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=binding.collate,
            worker_init_fn=_seed_worker,
        )
        self.validation_dataset = binding.split(self.gate, "validation")
        self.validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=binding.collate,
            worker_init_fn=_seed_worker,
        )

        identity = RunIdentity(
            dataset=binding.name,
            method=config.method,
            protocol_id=binding.protocol_id,
            config_id=config_id,
            seed=config.seed,
        )
        metadata = CheckpointMetadata(
            identity=identity,
            config=config.to_dict(),
            architecture_signature=_architecture_signature(
                self.model, self.auxiliary, config, binding.name
            ),
            labels=list(binding.labels),
        )
        self.checkpoints = CheckpointManager(artifact_root, metadata, resume=resume)

    @property
    def checkpoint_auxiliaries(self) -> Mapping[str, nn.Module]:
        return {"auxiliary": self.auxiliary} if self.auxiliary.has_parameters() else {}

    @property
    def checkpoint_samplers(self) -> Mapping[str, Any]:
        return {"train": self.sampler}

    def make_test_loader(self) -> DataLoader:
        """Construct the sealed test loader only through ``FinalTestGate``."""

        dataset = self.binding.split(self.gate, "test")
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=self.binding.collate,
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
        self.engine.iteration = position.global_step
        return position


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _train_epoch(
    task: CREMADBaselineTask,
    *,
    epoch: int,
    emit: Callable[[str], None],
) -> Mapping[str, Any]:
    task.model.train()
    task.auxiliary.train()
    task.engine.start_epoch(epoch)

    fused_losses: List[float] = []
    total_losses: List[float] = []
    coefficients: Dict[str, List[float]] = {
        modality: [] for modality in task.model.modality_names
    }
    samples = 0
    correct = 0
    steps = 0

    for batch in task.train_loader:
        diagnostics = task.engine.step(batch)
        task.sampler.mark_consumed()
        steps += 1
        samples += diagnostics["batch_size"]
        correct += diagnostics["correct"]
        fused_losses.append(diagnostics["fused_loss"])
        total_losses.append(diagnostics["total_loss"])
        for modality, value in (diagnostics.get("coefficients") or {}).items():
            coefficients[modality].append(float(value))
        if steps % 25 == 0:
            emit(
                json.dumps(
                    {
                        "kind": "train_progress",
                        "epoch": epoch,
                        "batches": steps,
                        "batches_total": len(task.sampler),
                        "fused_loss": diagnostics["fused_loss"],
                        "total_loss": diagnostics["total_loss"],
                    },
                    sort_keys=True,
                )
            )

    return {
        "num_samples": samples,
        "num_steps": steps,
        "accuracy": correct / samples if samples else 0.0,
        "fused_loss_mean_per_batch": _mean(fused_losses),
        "total_loss_mean_per_batch": _mean(total_losses),
        "modulation_coefficient_mean": {
            modality: _mean(values)
            for modality, values in coefficients.items()
            if values
        },
    }


def run_training(
    task: CREMADBaselineTask,
    *,
    start_epoch: int = 1,
    global_step: int = 0,
    emit: Optional[Callable[[str], None]] = None,
) -> Mapping[str, Any]:
    if emit is None:
        emit = print
    if start_epoch > task.config.epochs:
        raise ValueError("resume checkpoint already reached the epoch budget")
    last_record: Dict[str, Any] = {}
    for epoch in range(int(start_epoch), task.config.epochs + 1):
        train_record = _train_epoch(task, epoch=epoch, emit=emit)
        global_step += int(train_record["num_steps"])
        validation = evaluate(
            task.model,
            task.auxiliary,
            task.validation_loader,
            split="validation",
            device=task.device,
            method=task.config.method,
            labels=task.labels,
        )
        task.engine.end_epoch(validation)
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
                "engine": task.engine.state_dict(),
                "train": train_record,
                "validation_diagnostics": validation,
                "split_id": task.gate.split_id,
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
        emit(
            "[{epoch:03d}/{budget:03d}]-{method}-Validation-Acc:{acc:.6f}"
            "-mF1:{f1:.6f}-Acc_a:{acc_a:.6f}-Acc_v:{acc_v:.6f}".format(
                epoch=epoch,
                budget=task.config.epochs,
                method=task.config.method,
                acc=fused["accuracy"],
                f1=fused["macro_f1"],
                acc_a=validation["modalities"].get("audio", {}).get("accuracy", 0.0),
                acc_v=validation["modalities"].get("visual", {}).get("accuracy", 0.0),
            )
        )
        last_record = record
    artifacts = task.checkpoints.assert_complete_artifacts()
    return {
        "last_epoch": last_record,
        "artifacts": artifacts,
        "global_step": global_step,
    }


__all__ = [
    "BaselineAuxiliary",
    "BaselineEngine",
    "CLAIM_SCOPE",
    "CLAIM_TEXT",
    "CREMADBaselineConfig",
    "CREMADBaselineTask",
    "ENGINES",
    "METHODS",
    "PROTOCOL_ID",
    "RESULT_LABEL",
    "build_baseline_optimizers",
    "evaluate",
    "min_norm_two",
    "mlgm_coefficient",
    "mla_fuse",
    "ogm_ge_coefficients",
    "run_training",
    "split_unimodal_logits",
]
