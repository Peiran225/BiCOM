"""Isolated, atomic, complete checkpoints for deterministic resume."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

import copy
import json
import os
import tempfile

import torch

from .metrics import SplitMetrics, metric_definition
from .rng import capture_rng_state, restore_rng_state
from .selection import ValidationSelector


CHECKPOINT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RunIdentity:
    dataset: str
    method: str
    protocol_id: str
    config_id: str
    seed: int

    def __post_init__(self) -> None:
        for name in ("dataset", "method", "protocol_id", "config_id"):
            object.__setattr__(self, name, str(getattr(self, name)))
        object.__setattr__(self, "seed", int(self.seed))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "method": self.method,
            "protocol_id": self.protocol_id,
            "config_id": self.config_id,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class ArtifactPaths:
    run_dir: Path
    last: Path
    best_val_macro_f1: Path

    @classmethod
    def for_run(cls, root: Union[str, Path], identity: RunIdentity) -> "ArtifactPaths":
        root_path = Path(root).expanduser().resolve()
        run_dir = (
            root_path
            / identity.dataset
            / identity.method
            / identity.protocol_id
            / identity.config_id
            / "seed_{}".format(identity.seed)
        )
        return cls(
            run_dir=run_dir,
            last=run_dir / "last.ckpt",
            best_val_macro_f1=run_dir / "best_val_macro_f1.ckpt",
        )


@dataclass(frozen=True)
class CheckpointMetadata:
    identity: RunIdentity
    config: Mapping[str, Any]
    architecture_signature: Any
    labels: Tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", copy.deepcopy(dict(self.config)))
        object.__setattr__(
            self, "architecture_signature", copy.deepcopy(self.architecture_signature)
        )
        object.__setattr__(self, "labels", tuple(int(value) for value in self.labels))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_id": self.identity.protocol_id,
            "config": copy.deepcopy(dict(self.config)),
            "architecture_signature": copy.deepcopy(self.architecture_signature),
            "metric_definition": metric_definition(self.labels),
        }


@dataclass(frozen=True)
class ResumePosition:
    saved_epoch: int
    next_epoch: int
    global_step: int
    epoch_complete: bool
    checkpoint_path: str


def atomic_torch_save(
    payload: Any,
    destination: Union[str, Path],
    *,
    save_fn: Callable[[Any, Any], None] = torch.save,
) -> Path:
    """Durably replace a torch artifact without exposing a partial destination."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=".{}.tmp-".format(destination.name), dir=str(destination.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            save_fn(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(destination))
        directory_fd = os.open(str(destination.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return destination


def atomic_hardlink_replace(
    source: Union[str, Path],
    destination: Union[str, Path],
) -> Path:
    """Durably point ``destination`` at the already-written ``source`` inode.

    A newly selected best checkpoint has byte-identical payload to ``last``.
    Serializing it a second time doubles both write traffic and quota usage.
    Linking through a unique temporary pathname and atomically replacing the
    destination preserves the same two-path API without storing the bytes
    twice.  A later ``last`` save uses atomic replacement and therefore cannot
    mutate an older best checkpoint that still shares the previous inode.
    """

    source = Path(source)
    destination = Path(destination)
    if not source.is_file():
        raise FileNotFoundError("hardlink source checkpoint is absent: {}".format(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.parent.resolve() != destination.parent.resolve():
        raise ValueError("checkpoint hardlink source and destination must share a directory")
    fd, temporary_name = tempfile.mkstemp(
        prefix=".{}.link-".format(destination.name), dir=str(destination.parent)
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.unlink()
        os.link(str(source), str(temporary))
        os.replace(str(temporary), str(destination))
        directory_fd = os.open(str(destination.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return destination


def _state_dict_of(value: Any) -> Mapping[str, Any]:
    return value.state_dict()


def _capture_named_stateful(values: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(key): _state_dict_of(value) for key, value in values.items()}


def _capture_masks(masks: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {str(key): value.detach().cpu().clone() for key, value in masks.items()}


def _capture_samplers(samplers: Mapping[str, Any]) -> Dict[str, Any]:
    result = {}
    for key, value in samplers.items():
        if isinstance(value, torch.Generator):
            result[str(key)] = {"kind": "torch_generator", "state": value.get_state().cpu()}
        else:
            result[str(key)] = {"kind": "state_dict", "state": value.state_dict()}
    return result


def _validation_dict(metrics: Any) -> Dict[str, Any]:
    if isinstance(metrics, SplitMetrics):
        result = metrics.to_dict()
    elif isinstance(metrics, Mapping):
        result = copy.deepcopy(dict(metrics))
    else:
        raise TypeError("validation metrics must be SplitMetrics or a mapping")
    if "split" not in result:
        raise ValueError("validation metrics must explicitly identify their split")
    if result["split"] in ("val", "valid", "dep"):
        result["split"] = "validation"
    if result["split"] != "validation":
        raise ValueError("checkpoint selection requires validation metrics")
    for key in ("macro_f1", "accuracy"):
        if key not in result:
            raise ValueError("validation metrics are missing {}".format(key))
        result[key] = float(result[key])
    return result


class CheckpointManager:
    """Write mandatory last/best checkpoints and restore their full state."""

    def __init__(
        self,
        artifact_root: Union[str, Path],
        metadata: CheckpointMetadata,
        *,
        resume: bool = False,
    ):
        self.metadata = metadata
        self.identity = metadata.identity
        self.paths = ArtifactPaths.for_run(artifact_root, self.identity)
        self.paths.run_dir.mkdir(parents=True, exist_ok=True)
        existing = [
            path
            for path in (self.paths.last, self.paths.best_val_macro_f1)
            if path.exists()
        ]
        if existing and not resume:
            raise FileExistsError(
                "run identity already has checkpoint artifacts; pass resume=True to reopen it: {}".format(
                    self.paths.run_dir
                )
            )
        self._restore_required_before_save = bool(existing)
        self.selector = ValidationSelector([self.identity.config_id])

    def save_epoch(
        self,
        *,
        epoch: int,
        global_step: int,
        validation_metrics: Any,
        core_model: Any,
        masks: Mapping[str, torch.Tensor],
        auxiliary_u: Mapping[str, Any],
        optimizers: Mapping[str, Any],
        schedulers: Mapping[str, Any],
        samplers: Mapping[str, Any],
        extra_state: Optional[Mapping[str, Any]] = None,
        epoch_complete: bool = True,
        retain_epoch: bool = False,
    ) -> Dict[str, Any]:
        if self._restore_required_before_save:
            raise RuntimeError("restore an existing run before saving additional epochs")
        epoch = int(epoch)
        global_step = int(global_step)
        validation = _validation_dict(validation_metrics)
        record = self.selector.make_record(
            self.identity.config_id,
            epoch,
            validation,
            str(self.paths.best_val_macro_f1),
        )
        improved = self.selector.would_improve(record)

        next_selector = ValidationSelector([self.identity.config_id])
        next_selector.load_state_dict(self.selector.state_dict())
        next_selector.consider(record)

        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "kind": "paper_first_training_checkpoint",
            "run": self.identity.to_dict(),
            "metadata": self.metadata.to_dict(),
            "progress": {
                "epoch": epoch,
                "global_step": global_step,
                "epoch_complete": bool(epoch_complete),
            },
            "selection": next_selector.state_dict(),
            "validation": validation,
            "state": {
                "core_model": _state_dict_of(core_model),
                "masks": _capture_masks(masks),
                "auxiliary_u": _capture_named_stateful(auxiliary_u),
                "optimizers": _capture_named_stateful(optimizers),
                "schedulers": _capture_named_stateful(schedulers),
                "rng": capture_rng_state(),
                "samplers": _capture_samplers(samplers),
                "extra": copy.deepcopy(dict(extra_state or {})),
            },
        }

        # last is mandatory on every call.  best is written only by the frozen
        # validation criterion; no test metric is accepted by this API.
        atomic_torch_save(payload, self.paths.last)
        if retain_epoch:
            atomic_hardlink_replace(
                self.paths.last,
                self.paths.run_dir / "epoch_{:03d}.ckpt".format(epoch),
            )
        if improved:
            atomic_hardlink_replace(self.paths.last, self.paths.best_val_macro_f1)
        self.selector = next_selector
        return {
            "last": str(self.paths.last),
            "best_val_macro_f1": str(self.paths.best_val_macro_f1),
            "best_updated": improved,
        }

    def _resolve_checkpoint(self, checkpoint: Union[str, Path]) -> Path:
        if str(checkpoint) == "last":
            return self.paths.last
        if str(checkpoint) in ("best", "best_val_macro_f1"):
            return self.paths.best_val_macro_f1
        return Path(checkpoint).expanduser().resolve()

    def load_payload(
        self, checkpoint: Union[str, Path] = "last", map_location: Any = "cpu"
    ) -> Mapping[str, Any]:
        path = self._resolve_checkpoint(checkpoint)
        payload = torch.load(str(path), map_location=map_location)
        self._validate_payload(payload)
        return payload

    def restore(
        self,
        *,
        checkpoint: Union[str, Path] = "last",
        core_model: Any,
        masks: Mapping[str, torch.Tensor],
        auxiliary_u: Mapping[str, Any],
        optimizers: Mapping[str, Any],
        schedulers: Mapping[str, Any],
        samplers: Mapping[str, Any],
        map_location: Any = "cpu",
        strict_cuda_rng: bool = True,
    ) -> ResumePosition:
        path = self._resolve_checkpoint(checkpoint)
        payload = self.load_payload(path, map_location=map_location)
        state = payload["state"]

        core_model.load_state_dict(state["core_model"], strict=True)
        self._restore_masks(masks, state["masks"])
        self._restore_named_stateful(auxiliary_u, state["auxiliary_u"])
        self._restore_named_stateful(optimizers, state["optimizers"])
        self._restore_named_stateful(schedulers, state["schedulers"])
        self._restore_samplers(samplers, state["samplers"])
        self.selector.load_state_dict(payload["selection"])
        # Restore RNG last so construction/loading above cannot perturb the next draw.
        restore_rng_state(state["rng"], strict_cuda=strict_cuda_rng)
        self._restore_required_before_save = False

        progress = payload["progress"]
        epoch = int(progress["epoch"])
        complete = bool(progress["epoch_complete"])
        return ResumePosition(
            saved_epoch=epoch,
            next_epoch=epoch + 1 if complete else epoch,
            global_step=int(progress["global_step"]),
            epoch_complete=complete,
            checkpoint_path=str(path),
        )

    def _validate_payload(self, payload: Any) -> None:
        if int(payload["schema_version"]) != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("unsupported checkpoint schema version")
        if dict(payload["run"]) != self.identity.to_dict():
            raise ValueError("checkpoint run identity does not match its artifact path")
        if dict(payload["metadata"]) != self.metadata.to_dict():
            raise ValueError("checkpoint metadata/config/signature does not match this run")
        ValidationSelector([self.identity.config_id]).load_state_dict(payload["selection"])

    @staticmethod
    def _restore_masks(
        targets: Mapping[str, torch.Tensor], saved: Mapping[str, torch.Tensor]
    ) -> None:
        with torch.no_grad():
            for key, target in targets.items():
                source = torch.as_tensor(saved[key])
                target.copy_(source.to(device=target.device, dtype=target.dtype))

    @staticmethod
    def _restore_named_stateful(
        targets: Mapping[str, Any], saved: Mapping[str, Any]
    ) -> None:
        for key, target in targets.items():
            target.load_state_dict(saved[key])

    @staticmethod
    def _restore_samplers(targets: Mapping[str, Any], saved: Mapping[str, Any]) -> None:
        for key, target in targets.items():
            entry = saved[key]
            if entry.get("kind") == "torch_generator":
                target.set_state(torch.as_tensor(entry["state"], dtype=torch.uint8).cpu())
            elif entry.get("kind") == "state_dict":
                target.load_state_dict(entry["state"])

    def assert_complete_artifacts(self) -> Dict[str, str]:
        self.load_payload("last", map_location="cpu")
        self.load_payload("best", map_location="cpu")
        return {
            "last": str(self.paths.last),
            "best_val_macro_f1": str(self.paths.best_val_macro_f1),
            "load_verified": True,
        }
