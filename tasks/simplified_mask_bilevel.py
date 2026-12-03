"""Reusable persistent-U trainer for the simplified-mask objective.

This module intentionally does not know about any dataset runner.  Dataset
adapters supply a fused outer batch and independent target-only inner streams.
The engine enforces the algorithmic contract shared by AV and sequence models:

* U is copied from theta exactly once, then both U and optimizer state persist;
* each inner forward receives only the target raw modality;
* theta/U gaps use the exact same target batch and U is detached;
* reference_context_grad retains the reference head/mask gradient when enabled;
* gap-only theta BatchNorm forwards preserve running buffers; and
* all outer gradients are computed before either outer optimizer steps.
"""

from __future__ import annotations

import copy
import enum
import math
import random
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer, SGD
from torch.utils.data import DataLoader, Dataset

from model.simplified_mask import CanonicalSimplifiedMaskModel


POSITIVE_PART_SQUARED = "positive_part_squared"
POSITIVE_PART_LINEAR = "positive_part_linear"
LSE = "lse"
RAW_SQUARED = "raw_squared"
LEARNABLE_MASK = "mask"
FIXED_ZERO_TOKEN = "zero"
RAW_PAD_ZERO = "raw_pad_zero"

# How the lower-level solution used in the gap is picked out of the inner
# trajectory.  ``LAST`` is the historical behavior: the gap compares theta
# against U^T on the last inner batch, so a single bad final step makes the gap
# negative and switches the penalty off.  ``BEST_ITERATE`` evaluates every
# iterate in {theta, U^0, ..., U^T} on one common batch and takes the lowest
# loss as the lower-level value, which is what "U approximates the best
# response" actually means.  Because theta is itself a feasible lower-level
# point, including it makes the reported gap non-negative by construction.
INNER_SELECTION_LAST = "last"
INNER_SELECTION_BEST_ITERATE = "best_iterate"
INNER_SELECTION_MODES = (INNER_SELECTION_LAST, INNER_SELECTION_BEST_ITERATE)
COMPARISON_BATCH_MODES = ("inner", "common", "disjoint")


def validate_ladder_options(readout, reference_mode, reference_audio, reference_visual,
                            penalty_mode, lse_mu, unimodal_standalone, standalone_head="free"):
    """Validate the new experiment options at config/engine construction."""
    if readout not in ("shared_mask", "fusion_zero", "aux_heads"):
        raise ValueError("unknown readout: " + readout)
    if reference_mode not in ("online_u", "fixed"):
        raise ValueError("unknown reference mode: " + reference_mode)
    if penalty_mode not in (None, POSITIVE_PART_SQUARED, RAW_SQUARED, POSITIVE_PART_LINEAR, LSE):
        raise ValueError("unknown penalty mode: " + str(penalty_mode))
    if reference_mode == "fixed" and unimodal_standalone is None:
        if any(v is None or not math.isfinite(v) for v in (reference_audio, reference_visual)):
            raise ValueError("fixed references require finite audio and visual values")
    if reference_mode == "online_u" and any(v is not None for v in (reference_audio, reference_visual)):
        raise ValueError("fixed reference values require reference_mode=fixed")
    if penalty_mode == LSE and (lse_mu is None or not math.isfinite(lse_mu) or lse_mu <= 0):
        raise ValueError("lse requires a finite positive lse_mu")
    if penalty_mode != LSE and lse_mu is not None:
        raise ValueError("lse_mu requires penalty_mode=lse")
    if unimodal_standalone not in (None, "audio", "visual"):
        raise ValueError("standalone modality must be audio or visual")
    if unimodal_standalone and readout != "shared_mask":
        raise ValueError("standalone f*_mask requires shared_mask readout")
    if readout == "aux_heads" and (reference_mode != "fixed" or penalty_mode != LSE):
        raise ValueError("aux_heads requires fixed references and lse penalty")
    if standalone_head not in ("free", "init_frozen"):
        raise ValueError("unknown standalone head mode: " + standalone_head)
    if standalone_head != "free" and unimodal_standalone is None:
        raise ValueError("init_frozen requires a standalone modality")


class GapThetaBatchNormPolicy(enum.Enum):
    """Whether the gap-only theta forward may advance BatchNorm running buffers.

    ``PRESERVE_BUFFERS`` is the canonical reference: gap evaluation uses
    train-mode statistics without mutating the persistent theta BN buffers.
    ``LEGACY_UPDATE_BUFFERS`` reproduces the historical behavior in which the
    gap-only theta forward advanced those running buffers; it exists only to
    back the ``bn_buffer_updates`` protocol ablation and must never be the
    reference/full-v3 setting.
    """

    PRESERVE_BUFFERS = "preserve_buffers"
    LEGACY_UPDATE_BUFFERS = "legacy_update_buffers"


class UUpdateMode(enum.Enum):
    """How the auxiliary U relates to theta across outer iterations.

    This single enum replaces an ambiguous ``persistent_u`` boolean so the three
    controlled arms of the "persistent U vs reset-to-theta/reset-state" ablation
    are mutually exclusive and explicit:

    * ``PERSISTENT`` -- reference/full-v3: U is initialized from theta exactly
      once and both its parameters and optimizer state carry across every outer
      iteration; no reset happens.
    * ``RESET_TO_THETA`` -- each outer iteration copies theta into U *and* clears
      the U optimizer state (the historical ``reset_u`` ablation).
    * ``RESET_KEEP_STATE`` -- each outer iteration copies theta into U but keeps
      the U optimizer state, isolating parameter reset from state reset.
    """

    PERSISTENT = "persistent"
    RESET_TO_THETA = "reset_to_theta"
    RESET_KEEP_STATE = "reset_keep_state"

    @property
    def resets_each_iteration(self) -> bool:
        return self is not UUpdateMode.PERSISTENT

    @property
    def clears_optimizer_state(self) -> bool:
        return self is UUpdateMode.RESET_TO_THETA


def reset_auxiliary_u(
    model: CanonicalSimplifiedMaskModel,
    auxiliaries: "PersistentAuxiliaryEncoders",
    optimizers: Mapping[str, Optimizer],
    *,
    clear_optimizer_state: bool,
) -> None:
    """Copy each theta encoder into its auxiliary U for one outer iteration.

    When ``clear_optimizer_state`` is true the per-modality U optimizer state is
    also emptied (``RESET_TO_THETA``); otherwise the state objects are retained
    in place (``RESET_KEEP_STATE``).  ``PERSISTENT`` runs never call this.
    """

    for modality in model.modality_names:
        auxiliaries[modality].load_state_dict(model.encoders[modality].state_dict())
        if clear_optimizer_state:
            optimizers[_u_optimizer_key(modality)].state.clear()


def validate_inner_steps(value: int) -> int:
    if int(value) < 1:
        raise ValueError("inner_steps_T must be positive")
    return value


@dataclass
class TargetBatch:
    """One target-only lower-level batch.

    There is no field in which a missing raw modality can be passed.  Sample IDs
    are retained on CPU for same-sample and freshness diagnostics.
    """

    modality: str
    inputs: torch.Tensor
    labels: torch.Tensor
    sample_ids: Any
    lengths: Optional[torch.Tensor] = None

    def pin_memory(self) -> "TargetBatch":
        return replace(self, inputs=self.inputs.pin_memory(), labels=self.labels.pin_memory(),
                       lengths=None if self.lengths is None else self.lengths.pin_memory())

    def to(self, device: torch.device) -> "TargetBatch":
        return TargetBatch(
            modality=self.modality,
            inputs=self.inputs.to(device, non_blocking=True),
            labels=self.labels.to(device, non_blocking=True),
            sample_ids=self.sample_ids,
            lengths=None if self.lengths is None else self.lengths.to(device, non_blocking=True),
        )


@dataclass
class PairedTargetBatch(TargetBatch):
    """A protocol-ablation batch that intentionally carries all raw modalities.

    Only the named ``raw_pad_zero`` ablation may consume this type.  Canonical
    simplified-mask engines continue to accept :class:`TargetBatch`, whose API
    cannot carry a missing raw modality.
    """

    paired_inputs: Mapping[str, torch.Tensor] = field(default_factory=dict)
    paired_lengths: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def pin_memory(self) -> "PairedTargetBatch":
        return replace(super().pin_memory(),
                       paired_inputs={k: v.pin_memory() for k, v in self.paired_inputs.items()},
                       paired_lengths={k: v.pin_memory() for k, v in self.paired_lengths.items()})

    def to(self, device: torch.device) -> "PairedTargetBatch":
        return PairedTargetBatch(
            modality=self.modality,
            inputs=self.inputs.to(device, non_blocking=True),
            labels=self.labels.to(device, non_blocking=True),
            sample_ids=self.sample_ids,
            lengths=None if self.lengths is None else self.lengths.to(device, non_blocking=True),
            paired_inputs={name: value.to(device, non_blocking=True) for name, value in self.paired_inputs.items()},
            paired_lengths={name: value.to(device, non_blocking=True) for name, value in self.paired_lengths.items()},
        )


@dataclass
class FusedBatch:
    inputs: Mapping[str, torch.Tensor]
    labels: torch.Tensor
    sample_ids: Any
    lengths: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def pin_memory(self) -> "FusedBatch":
        return replace(self, inputs={k: v.pin_memory() for k, v in self.inputs.items()},
                       labels=self.labels.pin_memory(),
                       lengths={k: v.pin_memory() for k, v in self.lengths.items()})

    def to(self, device: torch.device) -> "FusedBatch":
        return FusedBatch(
            inputs={name: value.to(device, non_blocking=True) for name, value in self.inputs.items()},
            labels=self.labels.to(device, non_blocking=True),
            sample_ids=self.sample_ids,
            lengths={name: value.to(device, non_blocking=True) for name, value in self.lengths.items()},
        )


def _sample_ids_tuple(sample_ids: Any) -> Tuple[Any, ...]:
    if isinstance(sample_ids, torch.Tensor):
        return tuple(sample_ids.detach().cpu().reshape(-1).tolist())
    if isinstance(sample_ids, np.ndarray):
        return tuple(sample_ids.reshape(-1).tolist())
    if isinstance(sample_ids, (list, tuple)):
        result = []
        for value in sample_ids:
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                result.append(value.item())
            else:
                result.append(value)
        return tuple(result)
    return (sample_ids,)


def _default_target_collate(items: Sequence[TargetBatch]) -> TargetBatch:
    first = items[0]
    inputs = torch.stack([item.inputs for item in items])
    labels = torch.stack([
        item.labels if isinstance(item.labels, torch.Tensor) else torch.as_tensor(item.labels)
        for item in items
    ]).reshape(len(items), -1)
    if labels.size(1) == 1:
        labels = labels[:, 0]
    lengths = None
    if first.lengths is not None:
        lengths = torch.stack([
            item.lengths if isinstance(item.lengths, torch.Tensor) else torch.as_tensor(item.lengths)
            for item in items
        ]).reshape(-1)
    return TargetBatch(
        modality=first.modality,
        inputs=inputs,
        labels=labels,
        sample_ids=[item.sample_ids for item in items],
        lengths=lengths,
    )


def _seed_inner_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def build_independent_inner_loaders(
    target_datasets: Mapping[str, Dataset],
    batch_size: int,
    base_seed: int,
    num_workers: int = 0,
    drop_last: bool = False,
    collate_fns: Optional[Mapping[str, Callable[[Sequence[Any]], TargetBatch]]] = None,
) -> Dict[str, DataLoader]:
    """Build independently seeded loaders over target-only datasets.

    No outer loader/generator is accepted or mutated.  Callers with variable
    length data can provide one target-specific collate function per modality.
    """

    collate_fns = {} if collate_fns is None else collate_fns

    loaders: Dict[str, DataLoader] = {}
    # Sorting makes the seed assignment stable even if a plain dict was built in
    # a different order.  Every modality owns a distinct torch.Generator.
    for index, modality in enumerate(sorted(target_datasets)):
        generator = torch.Generator()
        generator.manual_seed(int(base_seed) + 1009 * (index + 1))
        loaders[modality] = DataLoader(
            target_datasets[modality],
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=num_workers,
            drop_last=drop_last,
            collate_fn=collate_fns.get(modality, _default_target_collate),
            worker_init_fn=_seed_inner_worker,
        )
    return loaders


class IndependentInnerStreams:
    """Cycling, independently advancing target-modality batch streams."""

    def __init__(self, sources: Mapping[str, Iterable[TargetBatch]]) -> None:
        self.sources = dict(sources)
        self.iterators: Dict[str, Iterator[TargetBatch]] = {
            name: iter(source) for name, source in self.sources.items()
        }
        self.sample_id_history: Dict[str, List[Tuple[Any, ...]]] = {
            name: [] for name in self.sources
        }

    def next(self, modality: str) -> TargetBatch:
        try:
            batch = next(self.iterators[modality])
        except StopIteration:
            self.iterators[modality] = iter(self.sources[modality])
            batch = next(self.iterators[modality])
        self.sample_id_history[modality].append(_sample_ids_tuple(batch.sample_ids))
        return batch


class DisjointInnerStreams:
    """Replace conflicting rows without advancing the underlying stream again."""

    def __init__(self, base, outer_ids, datasets, dataset_ids, seed, outer_step):
        self.base = base
        self.excluded = set(outer_ids)
        self.datasets, self.dataset_ids = datasets, dataset_ids
        self.generators = {
            m: torch.Generator().manual_seed(int(seed) + 1000003 * int(outer_step) + 1009 * (i + 1))
            for i, m in enumerate(sorted(datasets))
        }
        self.batch_counts = dict.fromkeys(datasets, 0)
        self.row_counts = dict.fromkeys(datasets, 0)
        self.replaced_rows = 0

    def next(self, modality):
        batch = self.base.next(modality)
        ids = list(_sample_ids_tuple(batch.sample_ids))
        assert len(ids) == len(set(ids)) == len(batch.labels)
        self.batch_counts[modality] += 1
        self.row_counts[modality] += len(ids)
        conflicts = [i for i, sample_id in enumerate(ids) if sample_id in self.excluded]
        if not conflicts:
            return batch
        assert batch.inputs.device.type == 'cpu' and batch.lengths is None
        dataset, all_ids = self.datasets[modality], self.dataset_ids[modality]
        forbidden = self.excluded | set(ids)
        if sum(sample_id not in forbidden for sample_id in all_ids) < len(conflicts):
            raise ValueError('Insufficient distinct training samples outside C_k and the inner batch')
        order = torch.randperm(len(dataset), generator=self.generators[modality]).tolist()
        replacement_indices = [i for i in order if all_ids[i] not in forbidden][:len(conflicts)]
        inputs = torch.empty_like(batch.inputs, pin_memory=batch.inputs.is_pinned()).copy_(batch.inputs)
        labels = batch.labels.clone()
        for position, index in zip(conflicts, replacement_indices):
            row = dataset[index]
            assert row.sample_ids == all_ids[index]
            inputs[position].copy_(row.inputs)
            labels[position] = row.labels
            ids[position] = row.sample_ids
        assert not self.excluded.intersection(ids) and len(ids) == len(set(ids))
        self.replaced_rows += len(conflicts)
        return replace(batch, inputs=inputs, labels=labels, sample_ids=tuple(ids))


class PersistentAuxiliaryEncoders(nn.Module):
    """One deep-copied U encoder per modality, initialized exactly once."""

    def __init__(self, model: CanonicalSimplifiedMaskModel) -> None:
        super().__init__()
        self.encoders = nn.ModuleDict({
            modality: copy.deepcopy(model.encoders[modality])
            for modality in model.modality_names
        })
        self.initialization_count = 1

    def __getitem__(self, modality: str) -> nn.Module:
        return self.encoders[modality]

    def signature(self) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
        return tuple((key, tuple(value.shape)) for key, value in self.state_dict().items())


@dataclass(frozen=True)
class OptimizerConfig:
    kind: str = "sgd"
    lr_theta: float = 3e-3
    lr_shared: float = 3e-4
    lr_u: Mapping[str, float] = field(default_factory=dict)
    default_lr_u: float = 3e-3
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_theta_by_modality: Mapping[str, float] = field(default_factory=dict)

def _u_optimizer_key(modality: str) -> str:
    return "u:" + modality


def _make_optimizer(parameters: Iterable[nn.Parameter], lr: float, config: OptimizerConfig) -> Optimizer:
    params = list(parameters)
    if config.kind == "sgd":
        return SGD(
            params,
            lr=lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    return AdamW(params, lr=lr, weight_decay=config.weight_decay)


def bilevel_expected_parameter_groups(
    model: CanonicalSimplifiedMaskModel,
    auxiliaries: PersistentAuxiliaryEncoders,
) -> Dict[str, Iterable[nn.Parameter]]:
    groups: Dict[str, Iterable[nn.Parameter]] = {
        "theta": list(model.theta_parameters()),
        "shared": list(model.shared_parameters()),
    }
    for modality in model.modality_names:
        groups[_u_optimizer_key(modality)] = list(auxiliaries[modality].parameters())
    return groups


def build_bilevel_optimizers(
    model: CanonicalSimplifiedMaskModel,
    auxiliaries: PersistentAuxiliaryEncoders,
    config: OptimizerConfig,
    *,
    missing_value: str = LEARNABLE_MASK,
) -> Dict[str, Optimizer]:
    theta_parameters = model.theta_parameters()
    if config.lr_theta_by_modality:
        if set(config.lr_theta_by_modality) != set(model.modality_names):
            raise ValueError("independent encoder learning rates must cover every modality")
        theta_parameters = [
            {"params": list(model.encoders[modality].parameters()),
             "lr": float(config.lr_theta_by_modality[modality])}
            for modality in model.modality_names
        ]
    optimizers: Dict[str, Optimizer] = {
        "theta": _make_optimizer(theta_parameters, config.lr_theta, config),
        "shared": _make_optimizer(model.shared_parameters(), config.lr_shared, config),
    }
    for modality in model.modality_names:
        key = _u_optimizer_key(modality)
        optimizers[key] = _make_optimizer(
            auxiliaries[modality].parameters(), config.lr_u.get(modality, config.default_lr_u), config
        )
    return optimizers


def build_normal_optimizer(
    model: CanonicalSimplifiedMaskModel,
    learning_rate: float,
    kind: str = "sgd",
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
) -> Optimizer:
    config = OptimizerConfig(
        kind=kind,
        lr_theta=learning_rate,
        lr_shared=learning_rate,
        default_lr_u=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    return _make_optimizer(model.core_parameters(), learning_rate, config)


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


@contextmanager
def preserve_batchnorm_buffers(module: nn.Module):
    """Run train-mode activations without advancing persistent BN buffers.

    The temporary tensors are installed *before* the forward.  On exit we only
    restore the module's original buffer objects; we never ``copy_`` into a
    tensor used by that forward.  BatchNorm backward saves/version-checks its
    running tensors even though they do not require gradients, so a post-forward
    ``copy_`` would invalidate the saved version and make ``backward()`` fail.
    Autograd retains the temporary tensors through the graph after the module is
    pointed back at its untouched persistent buffers.
    """

    replacements = []
    for submodule in module.modules():
        if isinstance(submodule, nn.modules.batchnorm._BatchNorm):
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                original = submodule._buffers.get(name)
                if original is not None:
                    temporary = original.detach().clone()
                    replacements.append((submodule, name, original, temporary))
                    submodule._buffers[name] = temporary
    try:
        yield
    finally:
        # Assignment only changes the module's buffer reference.  Neither the
        # original persistent tensor nor the temporary tensor saved by autograd
        # is mutated here, so their version counters remain valid.
        for submodule, name, original, _temporary in reversed(replacements):
            submodule._buffers[name] = original


def _gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    squared = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        squared += float(parameter.grad.detach().norm(2).item()) ** 2
    return math.sqrt(squared)


class GapDiagnostics:
    """Accumulate the required gap, inner-loss, sample, and gradient evidence."""

    def __init__(self, modalities: Sequence[str]) -> None:
        self.modalities = tuple(modalities)
        self.gap_raw: Dict[str, List[float]] = {name: [] for name in modalities}
        self.penalties: Dict[str, List[float]] = {name: [] for name in modalities}
        self.inner_before: Dict[str, List[float]] = {name: [] for name in modalities}
        self.inner_after: Dict[str, List[float]] = {name: [] for name in modalities}
        self.inner_sample_ids: Dict[str, List[Tuple[Any, ...]]] = {name: [] for name in modalities}
        self.gap_theta_sample_ids: Dict[str, List[Tuple[Any, ...]]] = {name: [] for name in modalities}
        self.gap_u_sample_ids: Dict[str, List[Tuple[Any, ...]]] = {name: [] for name in modalities}
        # ``best_index`` is the position of the winning lower-level iterate:
        # -1 means theta itself won, 0 means the carried-over U^0, t means U^t.
        self.best_index: Dict[str, List[int]] = {name: [] for name in modalities}
        self.fused_losses: List[float] = []
        self.weighted_penalties: List[float] = []
        self.grad_theta: List[float] = []
        self.grad_shared_head: List[float] = []
        self.grad_shared_total: List[float] = []
        self.grad_mask: List[float] = []
        self.comparison_sampling: Dict[str, Any] = {}
        self.reference_context: Dict[str, List[Tuple[float, float, float, float]]] = {
            name: [] for name in modalities
        }
        self.ladder: Dict[str, List[float]] = {}
        self.coupled_penalty = False

    def record_ladder(self, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self.ladder.setdefault(name, []).append(float(value))

    def record_comparison(self, audit: Mapping[str, Any]) -> None:
        if not self.comparison_sampling:
            self.comparison_sampling = {
                "mode": audit["mode"], "outer_steps": 0, "inner_batches": 0,
                "inner_rows": 0, "replaced_rows": 0, "overlap_rows": 0,
            }
        self.comparison_sampling["outer_steps"] += 1
        for key in ("inner_batches", "inner_rows", "replaced_rows", "overlap_rows"):
            self.comparison_sampling[key] += audit[key]

    def record_inner(
        self, modality: str, before: float, after: float, sample_ids: Tuple[Any, ...]
    ) -> None:
        self.inner_before[modality].append(float(before))
        self.inner_after[modality].append(float(after))
        self.inner_sample_ids[modality].append(sample_ids)

    def record_gap(
        self,
        modality: str,
        gap_raw: float,
        penalty: Optional[float],
        theta_sample_ids: Tuple[Any, ...],
        u_sample_ids: Tuple[Any, ...],
        best_index: Optional[int] = None,
    ) -> None:
        self.gap_raw[modality].append(float(gap_raw))
        if penalty is not None:
            self.penalties[modality].append(float(penalty))
        else:
            self.coupled_penalty = True
        self.gap_theta_sample_ids[modality].append(theta_sample_ids)
        self.gap_u_sample_ids[modality].append(u_sample_ids)
        if best_index is not None:
            self.best_index[modality].append(int(best_index))

    def record_step(self, fused_loss: float, weighted_penalty: float) -> None:
        self.fused_losses.append(float(fused_loss))
        self.weighted_penalties.append(float(weighted_penalty))

    def record_reference_context(
        self, modality: str, current_loss: float, reference_loss: float,
        gradient_norm: float, weighted_gradient_norm: float,
    ) -> None:
        self.reference_context[modality].append(
            (current_loss, reference_loss, gradient_norm, weighted_gradient_norm)
        )

    def record_gradients(
        self,
        theta: float,
        shared_head: float,
        mask: float,
        shared_total: float,
    ) -> None:
        self.grad_theta.append(float(theta))
        self.grad_shared_head.append(float(shared_head))
        self.grad_shared_total.append(float(shared_total))
        self.grad_mask.append(float(mask))

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    def summary(self) -> Dict[str, Any]:
        modalities: Dict[str, Dict[str, Any]] = {}
        for modality in self.modalities:
            gaps = self.gap_raw[modality]
            negatives = [-value for value in gaps if value < 0]
            penalties = self.penalties[modality]
            if gaps:
                mean = self._mean(gaps)
                std = math.sqrt(self._mean([(value - mean) ** 2 for value in gaps]))
                minimum, maximum = min(gaps), max(gaps)
            else:
                mean = std = minimum = maximum = 0.0
            modalities[modality] = {
                "gap_raw_mean": mean,
                "gap_raw_std": std,
                "gap_raw_min": minimum,
                "gap_raw_max": maximum,
                "negative_gap_fraction": (
                    sum(value < 0 for value in gaps) / len(gaps) if gaps else 0.0
                ),
                "negative_gap_magnitude_mean": self._mean(negatives),
                "penalty_zero_fraction": (
                    sum(value == 0.0 for value in penalties) / len(penalties)
                    if penalties else (None if self.coupled_penalty else 0.0)
                ),
                "inner_loss_before_mean": self._mean(self.inner_before[modality]),
                "inner_loss_after_mean": self._mean(self.inner_after[modality]),
                "inner_batch_count": float(len(self.inner_sample_ids[modality])),
            }
            indices = self.best_index[modality]
            context = self.reference_context[modality]
            if context:
                modalities[modality].update({
                    "current_loss_mean": self._mean([row[0] for row in context]),
                    "reference_loss_mean": self._mean([row[1] for row in context]),
                    "reference_context_gradient_norm_mean": self._mean([row[2] for row in context]),
                    "weighted_reference_context_gradient_norm_mean": self._mean([row[3] for row in context]),
                })
            if indices:
                modalities[modality].update(
                    {
                        "best_iterate_index_mean": self._mean(indices),
                        "theta_wins_fraction": sum(i < 0 for i in indices) / len(indices),
                        "last_iterate_wins_fraction": (
                            sum(i == max(indices) for i in indices) / len(indices)
                            if max(indices) > 0 else 0.0
                        ),
                    }
                )
        fused = self.fused_losses
        penalised = self.weighted_penalties
        ratios = [p / f for p, f in zip(penalised, fused) if f > 0.0]
        return {
            **({"ladder": {k: self._mean(v) for k, v in self.ladder.items()}} if self.ladder else {}),
            **({"comparison_sampling": dict(self.comparison_sampling)} if self.comparison_sampling else {}),
            "modalities": modalities,
            "penalty_to_fused": {
                "fused_loss_mean": self._mean(fused),
                "weighted_penalty_mean": self._mean(penalised),
                "ratio_mean": self._mean(ratios),
                "ratio_max": max(ratios) if ratios else 0.0,
                "penalty_active_fraction": (
                    sum(value > 0.0 for value in penalised) / len(penalised)
                    if penalised else 0.0
                ),
            },
            "gradient_norms": {
                "theta_mean": self._mean(self.grad_theta),
                "shared_head_mean": self._mean(self.grad_shared_head),
                "mask_mean": self._mean(self.grad_mask),
                "shared_total_mean": self._mean(self.grad_shared_total),
            },
        }


@dataclass
class StepDiagnostics:
    outer_iteration: int
    fused_loss: float
    total_loss: float
    gap_raw: Mapping[str, float]
    penalties: Mapping[str, float]
    inner_loss_before: Mapping[str, Tuple[float, ...]]
    inner_loss_after: Mapping[str, Tuple[float, ...]]
    inner_sample_ids: Mapping[str, Tuple[Tuple[Any, ...], ...]]
    gap_theta_sample_ids: Mapping[str, Tuple[Any, ...]]
    gap_u_sample_ids: Mapping[str, Tuple[Any, ...]]
    gradient_norms: Mapping[str, float]
    comparison_sampling: Mapping[str, Any] = field(default_factory=dict)
    ladder: Mapping[str, float] = field(default_factory=dict)


class SimplifiedMaskBiLevelEngine:
    """A synchronous one-outer-step implementation of simplified-mask BiLevel."""

    def __init__(
        self,
        model: CanonicalSimplifiedMaskModel,
        auxiliaries: PersistentAuxiliaryEncoders,
        optimizers: Mapping[str, Optimizer],
        rho: Mapping[str, float],
        inner_steps_T: int,
        penalty_mode: str = POSITIVE_PART_SQUARED,
        criterion: Optional[nn.Module] = None,
        gap_theta_bn_policy: Any = GapThetaBatchNormPolicy.PRESERVE_BUFFERS,
        missing_value: Optional[str] = None,
        autocast_context: Optional[Callable[[], Any]] = None,
        dtype_observer: Optional[Callable[[str, torch.Tensor], None]] = None,
        inner_selection: str = INNER_SELECTION_LAST,
        reference_context_grad: bool = False,
        comparison_batch: str = "inner",
        sampling_seed: int = 0,
        readout: str = "shared_mask",
        reference_mode: str = "online_u",
        reference_audio: Optional[float] = None,
        reference_visual: Optional[float] = None,
        lse_mu: Optional[float] = None,
        unimodal_standalone: Optional[str] = None,
        standalone_head: str = "free",
        auxiliary_heads: Optional[nn.ModuleDict] = None,
        modality_dropout_probability: float = 0.0,
    ) -> None:
        validate_ladder_options(readout, reference_mode, reference_audio, reference_visual,
                                penalty_mode, lse_mu, unimodal_standalone, standalone_head)
        self.step_schedule = None
        self.readout = readout
        self.reference_mode = reference_mode
        self.fixed_references = {"audio": reference_audio, "visual": reference_visual}
        self.lse_mu = lse_mu
        self.unimodal_standalone = unimodal_standalone
        self.standalone_head = standalone_head
        self.auxiliary_heads = auxiliary_heads
        if readout == "aux_heads" and auxiliary_heads is None:
            raise ValueError("aux_heads readout requires auxiliary head modules")
        if standalone_head == "init_frozen":
            for parameter in model.shared_parameters():
                parameter.requires_grad_(False)
        if inner_selection not in INNER_SELECTION_MODES:
            raise ValueError("inner_selection must be one of {}".format(INNER_SELECTION_MODES))
        if comparison_batch not in COMPARISON_BATCH_MODES:
            raise ValueError("unknown comparison batch policy: " + comparison_batch)
        self.comparison_batch = comparison_batch
        self.common_comparison_batch = comparison_batch != "inner"
        self.sampling_seed = int(sampling_seed)
        self._comparison_datasets = None
        self._comparison_dataset_ids = None
        self.inner_selection = str(inner_selection)
        self.inner_steps_T = validate_inner_steps(inner_steps_T)
        self.modality_dropout_probability = float(modality_dropout_probability)
        self.gap_theta_bn_policy = GapThetaBatchNormPolicy(gap_theta_bn_policy)
        selected_missing_value = LEARNABLE_MASK if missing_value is None else missing_value
        if readout == "fusion_zero":
            selected_missing_value = FIXED_ZERO_TOKEN

        self.model = model
        self.auxiliaries = auxiliaries
        self.optimizers = dict(optimizers)
        self.rho = {name: float(rho[name]) for name in model.modality_names}
        if penalty_mode == LSE and len(set(self.rho.values())) != 1:
            raise ValueError("lse requires the same coefficient for both modalities")
        self.penalty_mode = penalty_mode
        self.missing_value = str(selected_missing_value)
        self.reference_context_grad = bool(reference_context_grad) and reference_mode == "online_u" and unimodal_standalone is None
        if self.common_comparison_batch and self.missing_value == RAW_PAD_ZERO:
            raise ValueError("common comparison requires an encoded-feature missing slot")
        if self.reference_context_grad and self.missing_value == RAW_PAD_ZERO:
            raise ValueError("reference-context gradients require an encoded-feature missing slot")
        self._last_reference_loss: Optional[torch.Tensor] = None
        self.criterion = nn.CrossEntropyLoss() if criterion is None else criterion
        self.autocast_context = nullcontext if autocast_context is None else autocast_context
        self.dtype_observer = dtype_observer
        self.outer_iteration = 0
        self.diagnostics = GapDiagnostics(model.modality_names)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _penalty(self, gap_raw: torch.Tensor) -> torch.Tensor:
        if self.penalty_mode == POSITIVE_PART_SQUARED:
            return torch.clamp_min(gap_raw, 0.0).square()
        if self.penalty_mode == POSITIVE_PART_LINEAR:
            # ReLU selects the zero subgradient at the truncation boundary.
            return torch.relu(gap_raw)
        if self.penalty_mode == LSE:
            return float(self.lse_mu) * torch.logsumexp(gap_raw / float(self.lse_mu), dim=0)
        return gap_raw.square()

    @property
    def needs_inner(self) -> bool:
        return self.reference_mode == "online_u" and self.unimodal_standalone is None and (self.step_schedule is not None or any(self.rho.values()))

    def _ladder_values(self, raw_gaps: Mapping[str, float], gaps: Mapping[str, torch.Tensor],
                       fused: float, penalty: float) -> Dict[str, float]:
        values = {"pen_over_fused": penalty / fused if fused > 0 else 0.0}
        weights = None
        if self.penalty_mode == LSE and gaps:
            scores = torch.stack(list(gaps.values())).detach()
            if self.reference_mode == "online_u":
                scores = scores.clamp_min(0)
            weights = torch.softmax(scores / float(self.lse_mu), 0)
        for i, (modality, gap) in enumerate(gaps.items()):
            raw = raw_gaps[modality]
            suffix = {"audio": "a", "visual": "v"}.get(modality, modality)
            active = float(raw > 0)
            if weights is not None:
                weight = float(weights[i].item())
                # Fixed-reference LSE is not truncated, including at negative gaps.
                pressure = self.rho[modality] * weight * (active if self.reference_mode == "online_u" else 1.0)
                values["lse_w_" + suffix] = weight
            elif self.penalty_mode == POSITIVE_PART_LINEAR:
                pressure = self.rho[modality] * active
            elif self.penalty_mode == POSITIVE_PART_SQUARED:
                pressure = 2 * self.rho[modality] * max(raw, 0)
            else:
                pressure = 2 * self.rho[modality] * raw
            values.update({"g_raw_" + suffix: raw, "active_" + suffix: active, "c_" + suffix: pressure})
        return values

    def _step_without_inner(self, outer_batch: FusedBatch) -> StepDiagnostics:
        """Fixed references and standalone fitting use one encoder forward per modality."""
        self.model.train()
        if self.auxiliary_heads is not None:
            self.auxiliary_heads.train()
        outer_batch = outer_batch.to(self.device)
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        modalities = ((self.unimodal_standalone,) if self.unimodal_standalone else self.model.modality_names)
        with self.autocast_context():
            encoded = {m: self.model.encode_modality(m, outer_batch.inputs[m], lengths=outer_batch.lengths.get(m))
                       for m in modalities}
            if self.unimodal_standalone:
                logits = self.model.classify_masked_feature(self.unimodal_standalone, encoded[self.unimodal_standalone], missing_value=LEARNABLE_MASK)
            else:
                logits = self.model.fuse_encoded(encoded)
            fused_loss = self.criterion(logits, outer_batch.labels.long())
            gaps = {}
            if self.unimodal_standalone is None and any(self.rho.values()):
                for m in modalities:
                    logits_m = (self.auxiliary_heads[m](encoded[m]) if self.readout == "aux_heads"
                                else self.model.classify_masked_feature(m, encoded[m], missing_value=self.missing_value))
                    loss = self.criterion(logits_m, outer_batch.labels.long())
                    gaps[m] = loss - float(self.fixed_references[m])
            total_loss = fused_loss
            penalties = {}
            if gaps and self.penalty_mode == LSE:
                joint = self._penalty(torch.stack(list(gaps.values())))
                total_loss = total_loss + next(iter(self.rho.values())) * joint
                # LSE is coupled; only its total is logged as a penalty.
            else:
                for m, gap in gaps.items():
                    penalties[m] = self._penalty(gap)
                    total_loss = total_loss + self.rho[m] * penalties[m]
        weighted = float((total_loss - fused_loss).detach().item())
        raw = {m: float(g.detach().item()) for m, g in gaps.items()}
        ids = _sample_ids_tuple(outer_batch.sample_ids)
        for m, value in raw.items():
            self.diagnostics.record_gap(m, value, None if self.penalty_mode == LSE else float(penalties[m].detach().item()), ids, ())
        ladder = self._ladder_values(raw, gaps, float(fused_loss.detach().item()), weighted)
        self.diagnostics.record_ladder(ladder)
        self.diagnostics.record_step(float(fused_loss.detach().item()), weighted)
        total_loss.backward()
        # Fixed-reference runs have no inner solve to hide diagnostic overhead.
        # Synchronize once per group instead of once per parameter tensor.
        def norm(parameters):
            values = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
            return float(torch.stack(values).norm(2).item()) if values else 0.0

        norms = {"theta": norm(self.model.theta_parameters()),
                 "shared_head": norm(self.model.head.parameters()),
                 "mask": norm(self.model.mask_parameters())}
        norms["shared_total"] = math.hypot(norms["shared_head"], norms["mask"])
        self.diagnostics.record_gradients(norms["theta"], norms["shared_head"], norms["mask"], norms["shared_total"])
        self.optimizers["theta"].step()
        self.optimizers["shared"].step()
        if self.auxiliary_heads is not None:
            self.optimizers["aux_heads"].step()
        self.outer_iteration += 1
        return StepDiagnostics(self.outer_iteration, float(fused_loss.detach().item()), float(total_loss.detach().item()),
                               raw, {m: float(p.detach().item()) for m, p in penalties.items()},
                               {}, {}, {}, {m: ids for m in gaps}, {}, norms, ladder=ladder)

    def inner_update(self, modality: str, batch: TargetBatch) -> Tuple[float, float]:
        """Take one target-only U step; no theta/shared/mask parameter gets a grad."""

        batch = batch.to(self.device)
        optimizer = self.optimizers[_u_optimizer_key(modality)]
        # Remove stale gradients from earlier modality steps without touching
        # optimizer state.  Thus immediately after this backward only u_i has a
        # gradient, matching the lower-level ownership contract literally.
        for name in self.model.modality_names:
            self.optimizers[_u_optimizer_key(name)].zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)

        with _temporarily_frozen(self.model.parameters()):
            with self.autocast_context():
                if self.missing_value == RAW_PAD_ZERO:
                    # The ablation executes missing theta encoders on zero raw input,
                    # but only U buffers may advance during an inner update.
                    with preserve_batchnorm_buffers(self.model.encoders):
                        logits = self.model.forward_raw_pad_zero(
                            modality,
                            batch.paired_inputs,
                            batch.paired_lengths,
                            encoder_override=self.auxiliaries[modality],
                        )
                else:
                    logits = self.model.forward_masked(
                        modality,
                        batch.inputs,
                        target_lengths=batch.lengths,
                        encoder_override=self.auxiliaries[modality],
                        missing_value=self.missing_value,
                    )
                if self.dtype_observer is not None:
                    self.dtype_observer("inner:{}:logits".format(modality), logits)
                loss = self.criterion(logits, batch.labels.long())
            loss.backward()
            optimizer.step()

            # This diagnostic uses train-mode activations but neither advances U's
            # BN buffers nor creates a second optimizer gradient.
            with preserve_batchnorm_buffers(self.auxiliaries[modality]):
                with torch.no_grad():
                    with self.autocast_context():
                        if self.missing_value == RAW_PAD_ZERO:
                            with preserve_batchnorm_buffers(self.model.encoders):
                                after_logits = self.model.forward_raw_pad_zero(
                                    modality,
                                    batch.paired_inputs,
                                    batch.paired_lengths,
                                    encoder_override=self.auxiliaries[modality],
                                )
                        else:
                            after_logits = self.model.forward_masked(
                                modality,
                                batch.inputs,
                                target_lengths=batch.lengths,
                                encoder_override=self.auxiliaries[modality],
                                missing_value=self.missing_value,
                            )
                        after_loss = self.criterion(after_logits, batch.labels.long())

        self.model.zero_grad(set_to_none=True)
        return float(loss.detach().item()), float(after_loss.detach().item())

    def u_loss_on(self, modality: str, batch: TargetBatch) -> float:
        """Evaluate the current U on one batch without touching any state.

        This is the probe ``best_iterate`` uses to compare inner iterates on a
        single common batch; it advances neither buffers nor gradients.
        """

        if self.reference_context_grad:
            # Retain only the head/mask graph of this exact candidate evaluation.
            # Later U updates cannot change its detached encoder features. Keeping
            # this graph also preserves the candidate's original dropout draw.
            self._last_reference_loss = self._reference_loss_with_context(modality, batch)
            return float(self._last_reference_loss.detach().item())

        batch = batch.to(self.device)
        with preserve_batchnorm_buffers(self.auxiliaries[modality]):
            with torch.no_grad():
                with self.autocast_context():
                    if self.missing_value == RAW_PAD_ZERO:
                        with preserve_batchnorm_buffers(self.model.encoders):
                            logits = self.model.forward_raw_pad_zero(
                                modality,
                                batch.paired_inputs,
                                batch.paired_lengths,
                                encoder_override=self.auxiliaries[modality],
                                detach_target_feature=True,
                            )
                    else:
                        feature = self.model.encode_modality(
                            modality,
                            batch.inputs,
                            lengths=batch.lengths,
                            encoder_override=self.auxiliaries[modality],
                        )
                        logits = self.model.classify_masked_feature(
                            modality, feature.detach(), missing_value=self.missing_value
                        )
                    loss = self.criterion(logits, batch.labels.long())
        return float(loss.detach().item())

    def _reference_loss_with_context(
        self, modality: str, batch: TargetBatch, *, loss_under_autocast: bool = True,
    ) -> torch.Tensor:
        batch = batch.to(self.device)
        with preserve_batchnorm_buffers(self.auxiliaries[modality]):
            with self.autocast_context():
                with torch.no_grad():
                    feature = self.model.encode_modality(
                        modality, batch.inputs, lengths=batch.lengths,
                        encoder_override=self.auxiliaries[modality],
                    )
                logits = self.model.classify_masked_feature(
                    modality, feature.detach(), missing_value=self.missing_value
                )
                if loss_under_autocast:
                    return self.criterion(logits, batch.labels.long())
        return self.criterion(logits, batch.labels.long())

    def compute_gap_for_modality(
        self,
        modality: str,
        batch: TargetBatch,
        u_loss_override: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (raw gap, theta loss, detached-U loss) on one identical batch.

        With ``u_loss_override`` the U forward is skipped and the supplied
        lower-level value -- the minimum over the inner trajectory, already
        measured on this same batch -- is used instead.
        """

        batch = batch.to(self.device)

        # Preserve theta BN buffers while retaining train-mode batch-statistics
        # activations and their gradient graph.  The ``bn_buffer_updates``
        # ablation replaces this snapshot/restore with a plain train-mode
        # forward so the gap-only pass advances the persistent theta buffers.
        if self.gap_theta_bn_policy is GapThetaBatchNormPolicy.PRESERVE_BUFFERS:
            theta_bn_context: Any = preserve_batchnorm_buffers(
                self.model.encoders
                if self.missing_value == RAW_PAD_ZERO
                else self.model.encoders[modality]
            )
        else:
            theta_bn_context = nullcontext()
        with theta_bn_context:
            with self.autocast_context():
                if self.missing_value == RAW_PAD_ZERO:
                    theta_logits = self.model.forward_raw_pad_zero(
                        modality, batch.paired_inputs, batch.paired_lengths
                    )
                else:
                    theta_feature = self.model.encode_modality(
                        modality, batch.inputs, lengths=batch.lengths
                    )
                    theta_logits = self.model.classify_masked_feature(
                        modality, theta_feature, missing_value=self.missing_value
                    )
                if self.dtype_observer is not None:
                    self.dtype_observer("gap:{}:theta_logits".format(modality), theta_logits)

        if u_loss_override is not None:
            theta_loss = self.criterion(theta_logits, batch.labels.long())
            if self.reference_context_grad:
                if not isinstance(u_loss_override, torch.Tensor) or not u_loss_override.requires_grad:
                    raise ValueError("reference-context mode requires the selected candidate loss graph")
                # Match the historical scalar conversion, including BF16 rounding,
                # while retaining the selected candidate's context derivative.
                u_loss = u_loss_override.to(dtype=theta_loss.dtype, device=theta_loss.device)
            else:
                u_loss = torch.as_tensor(
                    float(u_loss_override), dtype=theta_loss.dtype, device=theta_loss.device
                )
            # theta is itself a feasible lower-level point, so the value of the
            # lower-level problem is at most theta's own loss and the gap cannot
            # be negative.  Clamping here is that fact, not a cosmetic fix.
            return torch.clamp_min(theta_loss - u_loss, 0.0), theta_loss, u_loss

        if self.reference_context_grad:
            theta_loss = self.criterion(theta_logits, batch.labels.long())
            u_loss = self._reference_loss_with_context(modality, batch, loss_under_autocast=False)
            return theta_loss - u_loss, theta_loss, u_loss

        # U is a constant in the outer problem.  Its buffers also persist exactly
        # from the inner solver state rather than being advanced by gap evaluation.
        with preserve_batchnorm_buffers(self.auxiliaries[modality]):
            with torch.no_grad():
                with self.autocast_context():
                    if self.missing_value == RAW_PAD_ZERO:
                        with preserve_batchnorm_buffers(self.model.encoders):
                            u_logits = self.model.forward_raw_pad_zero(
                                modality,
                                batch.paired_inputs,
                                batch.paired_lengths,
                                encoder_override=self.auxiliaries[modality],
                                detach_target_feature=True,
                            )
                    else:
                        u_feature = self.model.encode_modality(
                            modality,
                            batch.inputs,
                            lengths=batch.lengths,
                            encoder_override=self.auxiliaries[modality],
                        )
                        u_logits = self.model.classify_masked_feature(
                            modality, u_feature.detach(), missing_value=self.missing_value
                        )
                    if self.dtype_observer is not None:
                        self.dtype_observer("gap:{}:u_logits".format(modality), u_logits)
        theta_loss = self.criterion(theta_logits, batch.labels.long())
        u_loss = self.criterion(u_logits, batch.labels.long())
        return theta_loss - u_loss, theta_loss, u_loss

    def forward_training_fused(self, batch: FusedBatch) -> torch.Tensor:
        probability = self.modality_dropout_probability
        if probability == 0:
            return self.model.forward_fused(batch.inputs, batch.lengths)
        if not 0 < probability <= 1 or any(self.rho.values()) or not self.model.has_learnable_masks:
            raise ValueError("modality dropout requires rho=0, learned masks and probability in (0,1]")
        features = {m: self.model.encode_modality(m, batch.inputs[m], batch.lengths.get(m))
                    for m in self.model.modality_names}
        count = batch.labels.numel()
        dropped = torch.rand(count, device=self.device) < probability
        chosen = torch.randint(len(features), (count,), device=self.device)
        masked = {m: torch.where((dropped & (chosen == i)).unsqueeze(1),
                                  self.model.mask_tokens[m].unsqueeze(0), features[m])
                  for i, m in enumerate(self.model.modality_names)}
        return self.model.fuse_encoded(masked)

    def step(
        self,
        outer_batch: FusedBatch,
        inner_streams: Optional[IndependentInnerStreams],
    ) -> StepDiagnostics:
        if self.step_schedule is not None:
            current = self.step_schedule[self.outer_iteration]
            self.rho = dict(current["rho"])
            self.inner_steps_T = current["T"]
            self.penalty_mode = POSITIVE_PART_LINEAR if current["power"] == 1 else POSITIVE_PART_SQUARED
        if self.reference_mode == "fixed" or self.unimodal_standalone is not None:
            return self._step_without_inner(outer_batch)
        self.model.train()
        self.auxiliaries.train()
        outer_ids = set(_sample_ids_tuple(outer_batch.sample_ids))
        filtered = None
        if self.comparison_batch == "disjoint" and any(self.rho.values()):
            assert inner_streams is not None
            if self._comparison_datasets is None:
                self._comparison_datasets = {m: loader.dataset for m, loader in inner_streams.sources.items()}
                self._comparison_dataset_ids = {
                    m: tuple(row[2] for row in dataset.target_records)
                    for m, dataset in self._comparison_datasets.items()
                }
                if any(len(ids) != len(set(ids)) for ids in self._comparison_dataset_ids.values()):
                    raise ValueError("disjoint sampling requires unique training sample IDs")
            filtered = DisjointInnerStreams(
                inner_streams, outer_ids, self._comparison_datasets,
                self._comparison_dataset_ids, self.sampling_seed, self.outer_iteration + 1,
            )
            inner_streams = filtered
        if self.common_comparison_batch:
            outer_batch = outer_batch.to(self.device)

        # Clear all auxiliary gradients before independently advancing each U.
        for modality in self.model.modality_names:
            self.optimizers[_u_optimizer_key(modality)].zero_grad(set_to_none=True)

        last_batches: Dict[str, TargetBatch] = {}
        inner_before: Dict[str, List[float]] = {name: [] for name in self.model.modality_names}
        inner_after: Dict[str, List[float]] = {name: [] for name in self.model.modality_names}
        step_sample_ids: Dict[str, List[Tuple[Any, ...]]] = {
            name: [] for name in self.model.modality_names
        }
        best_u_loss: Dict[str, float] = {}
        best_reference_loss: Dict[str, torch.Tensor] = {}
        best_u_index: Dict[str, int] = {}
        select_best = self.inner_selection == INNER_SELECTION_BEST_ITERATE
        # With zero penalty there is no lower-level contribution. In particular,
        # unused dropout/probe forwards must not change the fused path's RNG.
        gap_modalities = self.model.modality_names if any(self.rho.values()) else ()
        for modality in gap_modalities:
            assert inner_streams is not None
            # ``best_iterate`` pins the gap batch before any inner step so every
            # candidate iterate is scored on identical data. With comparison_batch
            # "inner", ``last`` instead uses the final inner update batch.
            comparison = (TargetBatch(
                modality=modality, inputs=outer_batch.inputs[modality],
                labels=outer_batch.labels, sample_ids=outer_batch.sample_ids,
                lengths=outer_batch.lengths.get(modality),
            ) if self.common_comparison_batch else None)
            probe_batch: Optional[TargetBatch] = None
            for index in range(self.inner_steps_T):
                # Reuse the transferred probe batch throughout best-iterate scoring.
                batch = inner_streams.next(modality).to(self.device)
                if select_best and index == 0:
                    probe_batch = comparison if comparison is not None else batch
                    best_u_loss[modality] = self.u_loss_on(modality, probe_batch)
                    if self.reference_context_grad:
                        best_reference_loss[modality] = self._last_reference_loss
                    best_u_index[modality] = 0
                before, after = self.inner_update(modality, batch)
                if select_best and probe_batch is not None:
                    candidate = self.u_loss_on(modality, probe_batch)
                    if candidate < best_u_loss[modality]:
                        best_u_loss[modality] = candidate
                        if self.reference_context_grad:
                            best_reference_loss[modality] = self._last_reference_loss
                        best_u_index[modality] = index + 1
                ids = _sample_ids_tuple(batch.sample_ids)
                inner_before[modality].append(before)
                inner_after[modality].append(after)
                step_sample_ids[modality].append(ids)
                self.diagnostics.record_inner(modality, before, after, ids)
                last_batches[modality] = batch
            if comparison is not None:
                last_batches[modality] = comparison
            elif select_best and probe_batch is not None:
                last_batches[modality] = probe_batch

        comparison_audit = {}
        if self.common_comparison_batch:
            actual_batches = [ids for batches in step_sample_ids.values() for ids in batches]
            overlap = sum(sum(sample_id in outer_ids for sample_id in ids) for ids in actual_batches)
            if self.comparison_batch == "disjoint" and overlap:
                raise AssertionError("inner update consumed a comparison sample")
            comparison_audit = {
                "mode": self.comparison_batch, "inner_batches": len(actual_batches),
                "inner_rows": sum(map(len, actual_batches)), "overlap_rows": overlap,
                "replaced_rows": filtered.replaced_rows if filtered is not None else 0,
            }
            self.diagnostics.record_comparison(comparison_audit)

        # Old inner gradients are cleared so the following outer backward is an
        # executable assertion that detached U receives no gradient.
        for modality in self.model.modality_names:
            self.optimizers[_u_optimizer_key(modality)].zero_grad(set_to_none=True)

        self.optimizers["theta"].zero_grad(set_to_none=True)
        self.optimizers["shared"].zero_grad(set_to_none=True)
        outer_batch = outer_batch.to(self.device)
        with self.autocast_context():
            fused_logits = self.forward_training_fused(outer_batch)
            if self.dtype_observer is not None:
                self.dtype_observer("outer:fused_logits", fused_logits)
            fused_loss = self.criterion(fused_logits, outer_batch.labels.long())

        total_loss = fused_loss
        gaps: Dict[str, torch.Tensor] = {}
        penalties: Dict[str, torch.Tensor] = {}
        gap_ids: Dict[str, Tuple[Any, ...]] = {}
        weighted_penalty_total = 0.0
        raw_gaps: Dict[str, float] = {}
        reference_norms: Dict[str, Tuple[float, float, float]] = {}
        for modality in gap_modalities:
            batch = last_batches[modality]
            override = (
                best_reference_loss[modality] if self.reference_context_grad
                else best_u_loss[modality]
            ) if select_best else None
            if override is None:
                # Subclasses override this method with the historical two-argument
                # signature, so the extra keyword is passed only where it applies.
                gap_raw, theta_loss, _u_loss = self.compute_gap_for_modality(modality, batch)
            else:
                gap_raw, theta_loss, _u_loss = self.compute_gap_for_modality(
                    modality, batch, u_loss_override=override
                )
            raw_gaps[modality] = float((theta_loss - _u_loss).detach().item())
            penalty = (gap_raw.new_zeros(()) if self.penalty_mode == LSE else self._penalty(gap_raw))
            gaps[modality] = gap_raw
            penalties[modality] = penalty
            total_loss = total_loss + self.rho[modality] * penalty
            weighted_penalty_total += self.rho[modality] * float(penalty.detach().item())
            ids = _sample_ids_tuple(batch.sample_ids)
            gap_ids[modality] = ids
            best_index: Optional[int] = None
            if select_best:
                # theta wins whenever no inner iterate beat it on the gap batch.
                best_index = (
                    -1
                    if float(theta_loss.detach().item()) <= best_u_loss[modality]
                    else best_u_index[modality]
                )
            self.diagnostics.record_gap(
                modality,
                float(gap_raw.detach().item()),
                None if self.penalty_mode == LSE else float(penalty.detach().item()),
                theta_sample_ids=ids,
                u_sample_ids=ids,
                best_index=best_index,
            )
            if self.reference_context_grad:
                reference_gradients = torch.autograd.grad(
                    _u_loss, tuple(self.model.shared_parameters()),
                    retain_graph=True, allow_unused=True,
                )
                reference_norm = math.sqrt(sum(
                    float(gradient.detach().float().square().sum().item())
                    for gradient in reference_gradients if gradient is not None
                ))
                reference_norms[modality] = (float(theta_loss.detach().item()), float(_u_loss.detach().item()), reference_norm)
                if self.penalty_mode in (POSITIVE_PART_SQUARED, RAW_SQUARED):
                    self.diagnostics.record_reference_context(
                        modality, float(theta_loss.detach().item()),
                        float(_u_loss.detach().item()), reference_norm,
                        2.0 * self.rho[modality] * (
                            max(float(gap_raw.detach().item()), 0.0)
                            if self.penalty_mode == POSITIVE_PART_SQUARED
                            else abs(float(gap_raw.detach().item()))
                        ) * reference_norm,
                    )
        if self.penalty_mode == LSE and gaps:
            # The original inner solve and candidate graphs are retained. ReLU
            # explicitly chooses a zero derivative when theta ties the reference.
            joint = self._penalty(torch.stack([torch.relu(g) for g in gaps.values()]))
            weighted = next(iter(self.rho.values())) * joint
            total_loss = fused_loss + weighted
            weighted_penalty_total = float(weighted.detach().item())
            penalties = {}
        ladder = self._ladder_values(raw_gaps, gaps, float(fused_loss.detach().item()), weighted_penalty_total)
        self.diagnostics.record_ladder(ladder)
        if self.penalty_mode in (LSE, POSITIVE_PART_LINEAR):
            for modality, (current, reference, norm) in reference_norms.items():
                suffix = {"audio": "a", "visual": "v"}.get(modality, modality)
                self.diagnostics.record_reference_context(modality, current, reference, norm, ladder["c_" + suffix] * norm)
        self.diagnostics.record_step(
            float(fused_loss.detach().item()), weighted_penalty_total
        )

        # One backward produces every theta/shared gradient at the same pre-step
        # state.  Only then are the two disjoint outer optimizers stepped.
        total_loss.backward()
        self._last_reference_loss = None

        theta_norm = _gradient_norm(self.model.theta_parameters())
        shared_head_norm = _gradient_norm(self.model.head.parameters())
        mask_norm = _gradient_norm(self.model.mask_parameters())
        shared_total_norm = _gradient_norm(self.model.shared_parameters())
        self.diagnostics.record_gradients(
            theta_norm, shared_head_norm, mask_norm, shared_total_norm
        )

        self.optimizers["theta"].step()
        self.optimizers["shared"].step()
        self.outer_iteration += 1

        return StepDiagnostics(
            outer_iteration=self.outer_iteration,
            comparison_sampling=comparison_audit,
            fused_loss=float(fused_loss.detach().item()),
            total_loss=float(total_loss.detach().item()),
            gap_raw={name: float(value.detach().item()) for name, value in gaps.items()},
            penalties={name: float(value.detach().item()) for name, value in penalties.items()},
            inner_loss_before={name: tuple(values) for name, values in inner_before.items()},
            inner_loss_after={name: tuple(values) for name, values in inner_after.items()},
            inner_sample_ids={name: tuple(values) for name, values in step_sample_ids.items()},
            gap_theta_sample_ids=dict(gap_ids),
            gap_u_sample_ids=dict(gap_ids),
            gradient_norms={
                "theta": theta_norm,
                "shared_head": shared_head_norm,
                "mask": mask_norm,
                "shared_total": shared_total_norm,
            },
            ladder=ladder,
        )


__all__ = [
    "COMPARISON_BATCH_MODES",
    "DisjointInnerStreams",
    "FusedBatch",
    "GapDiagnostics",
    "GapThetaBatchNormPolicy",
    "FIXED_ZERO_TOKEN",
    "INNER_SELECTION_BEST_ITERATE",
    "INNER_SELECTION_LAST",
    "INNER_SELECTION_MODES",
    "IndependentInnerStreams",
    "OptimizerConfig",
    "POSITIVE_PART_SQUARED",
    "POSITIVE_PART_LINEAR",
    "LSE",
    "PairedTargetBatch",
    "PersistentAuxiliaryEncoders",
    "RAW_SQUARED",
    "RAW_PAD_ZERO",
    "LEARNABLE_MASK",
    "SimplifiedMaskBiLevelEngine",
    "StepDiagnostics",
    "TargetBatch",
    "UUpdateMode",
    "bilevel_expected_parameter_groups",
    "build_bilevel_optimizers",
    "build_independent_inner_loaders",
    "build_normal_optimizer",
    "preserve_batchnorm_buffers",
    "reset_auxiliary_u",
    "validate_inner_steps",
    "validate_ladder_options",
]
