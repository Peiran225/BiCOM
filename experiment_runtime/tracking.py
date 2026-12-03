"""Optional Weights & Biases mirroring for JSONL experiment records.

The local ``metrics.jsonl`` file remains authoritative.  W&B is opt-in and is
imported lazily, so sealed searches and reproduction environments do not gain
a network dependency unless the runner explicitly enables tracking.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch


DEFAULT_WANDB_ENTITY = None  # use the logged-in W&B default entity
DEFAULT_WANDB_PROJECT = "BiCOM"


def flatten_numeric_metrics(
    value: Mapping[str, Any],
    *,
    prefix: str = "",
) -> Dict[str, Real]:
    """Flatten finite scalar leaves using W&B-friendly slash-separated keys.

    Large arrays such as confusion matrices and per-class rows remain in the
    authoritative JSONL record but are intentionally not duplicated as W&B
    scalar time series.
    """

    flattened: Dict[str, Real] = {}
    for key, item in value.items():
        path = "{}/{}".format(prefix, key) if prefix else str(key)
        if isinstance(item, Mapping):
            flattened.update(flatten_numeric_metrics(item, prefix=path))
        elif isinstance(item, torch.Tensor) and item.numel() == 1:
            scalar = float(item.detach().cpu().item())
            if math.isfinite(scalar):
                flattened[path] = scalar
        elif isinstance(item, Real) and not isinstance(item, bool):
            scalar = float(item)
            if math.isfinite(scalar):
                flattened[path] = item
    return flattened


class WandbMetricsLogger:
    """Mirror epoch JSON records to a resumable W&B run."""

    MODES = ("disabled", "online", "offline")

    def __init__(
        self,
        *,
        mode: str,
        run_dir: Path,
        config: Mapping[str, Any],
        project: str,
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        group: Optional[str] = None,
        tags: Sequence[str] = (),
    ) -> None:
        mode = str(mode).lower()
        if mode not in self.MODES:
            raise ValueError("wandb mode must be one of {}".format(self.MODES))
        self.mode = mode
        self.run_dir = Path(run_dir).expanduser().resolve()
        self._run = None
        if mode == "disabled":
            return
        if not str(project).strip():
            raise ValueError("wandb project must be non-empty when tracking is enabled")

        try:
            wandb = importlib.import_module("wandb")
        except ImportError as error:
            raise RuntimeError(
                "W&B tracking was enabled but the 'wandb' package is not installed; "
                "install it in the experiment environment or use --wandb-mode disabled"
            ) from error

        self.run_dir.mkdir(parents=True, exist_ok=True)
        # A run directory represents one immutable experiment identity in this
        # project.  Deriving the W&B id from it makes --resume last reconnect to
        # the same remote/offline run without storing credentials or mutable ids
        # in config.json.
        run_id = hashlib.sha256(str(self.run_dir).encode("utf-8")).hexdigest()[:16]
        init_kwargs: Dict[str, Any] = {
            "project": str(project),
            "name": run_name or self.run_dir.name,
            "id": run_id,
            "resume": "allow",
            "mode": mode,
            "dir": str(self.run_dir),
            "config": dict(config),
            "tags": list(tags),
        }
        if entity:
            init_kwargs["entity"] = str(entity)
        if group:
            init_kwargs["group"] = str(group)
        self._run = wandb.init(**init_kwargs)
        if self._run is None:
            raise RuntimeError("wandb.init returned no active run")

        define_metric = getattr(self._run, "define_metric", None)
        if callable(define_metric):
            define_metric("epoch")
            define_metric("train/*", step_metric="epoch")
            define_metric("validation/*", step_metric="epoch")

    @property
    def enabled(self) -> bool:
        return self._run is not None

    def log_record(self, record: Mapping[str, Any]) -> None:
        """Log scalar epoch/validation leaves from an existing JSON record."""

        if self._run is None:
            return
        kind = str(record.get("kind", ""))
        if kind not in ("epoch", "validation_epoch"):
            return
        epoch = int(record["epoch"])
        payload: Dict[str, Real] = {"epoch": epoch}
        if kind == "epoch" and isinstance(record.get("train"), Mapping):
            payload.update(
                flatten_numeric_metrics(record["train"], prefix="train")
            )
        if isinstance(record.get("validation"), Mapping):
            payload.update(
                flatten_numeric_metrics(
                    record["validation"], prefix="validation"
                )
            )
        self._run.log(payload, step=epoch, commit=True)

    def log_serialized_record(self, value: str) -> None:
        """Parse a JSONL emitter value and mirror recognized records."""

        if self._run is None or not value.startswith("{"):
            return
        try:
            record = json.loads(value)
        except json.JSONDecodeError:
            return
        if isinstance(record, Mapping):
            self.log_record(record)

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None


__all__ = [
    "DEFAULT_WANDB_ENTITY",
    "DEFAULT_WANDB_PROJECT",
    "WandbMetricsLogger",
    "flatten_numeric_metrics",
]
