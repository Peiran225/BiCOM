"""Validation-only model/config selection and its preregistered tie-break."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import math

from .metrics import SplitMetrics


TIE_BREAK = (
    "validation_macro_f1_desc",
    "validation_accuracy_desc",
    "epoch_asc",
    "preregistered_config_order_asc",
)


def _metrics_values(metrics: Any) -> Tuple[str, float, float]:
    if isinstance(metrics, SplitMetrics):
        split = metrics.split
        macro_f1 = metrics.macro_f1
        accuracy = metrics.accuracy
    elif isinstance(metrics, Mapping):
        if "split" not in metrics:
            raise ValueError("selection metrics must explicitly identify the validation split")
        split = str(metrics["split"])
        macro_f1 = metrics.get("macro_f1")
        accuracy = metrics.get("accuracy")
    else:
        raise TypeError("metrics must be SplitMetrics or a mapping")
    if split in ("val", "valid", "dep"):
        split = "validation"
    if split != "validation":
        raise ValueError("selection records must contain validation metrics only")
    if macro_f1 is None or accuracy is None:
        raise ValueError("validation macro_f1 and accuracy are both required")
    macro_f1 = float(macro_f1)
    accuracy = float(accuracy)
    if not math.isfinite(macro_f1) or not math.isfinite(accuracy):
        raise ValueError("selection metrics must be finite")
    if not 0.0 <= macro_f1 <= 1.0 or not 0.0 <= accuracy <= 1.0:
        raise ValueError("validation macro_f1 and accuracy must lie in [0, 1]")
    return split, macro_f1, accuracy


@dataclass(frozen=True)
class ValidationRecord:
    config_id: str
    config_order: int
    epoch: int
    macro_f1: float
    accuracy: float
    checkpoint_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> "ValidationRecord":
        return cls(
            config_id=str(state["config_id"]),
            config_order=int(state["config_order"]),
            epoch=int(state["epoch"]),
            macro_f1=float(state["macro_f1"]),
            accuracy=float(state["accuracy"]),
            checkpoint_path=(
                None if state.get("checkpoint_path") is None else str(state["checkpoint_path"])
            ),
        )


def record_rank(record: ValidationRecord) -> Tuple[float, float, int, int]:
    """A lexicographic rank where larger is always better."""

    return (
        record.macro_f1,
        record.accuracy,
        -record.epoch,
        -record.config_order,
    )


class ValidationSelector:
    """Select only from preregistered validation records."""

    def __init__(self, config_ids: Sequence[str]):
        ids = tuple(str(value) for value in config_ids)
        if not ids:
            raise ValueError("at least one preregistered config is required")
        if len(set(ids)) != len(ids):
            raise ValueError("preregistered config IDs must be unique")
        self.config_ids = ids
        self._order = {config_id: index for index, config_id in enumerate(ids)}
        self._best: Optional[ValidationRecord] = None
        self._records = []

    @property
    def best(self) -> Optional[ValidationRecord]:
        return self._best

    @property
    def records(self) -> Tuple[ValidationRecord, ...]:
        return tuple(self._records)

    def make_record(
        self,
        config_id: str,
        epoch: int,
        metrics: Any,
        checkpoint_path: Optional[str] = None,
    ) -> ValidationRecord:
        config_id = str(config_id)
        if config_id not in self._order:
            raise ValueError("config was not preregistered: {}".format(config_id))
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        _, macro_f1, accuracy = _metrics_values(metrics)
        return ValidationRecord(
            config_id=config_id,
            config_order=self._order[config_id],
            epoch=epoch,
            macro_f1=macro_f1,
            accuracy=accuracy,
            checkpoint_path=checkpoint_path,
        )

    def would_improve(self, record: ValidationRecord) -> bool:
        self._validate_record(record)
        return self._best is None or record_rank(record) > record_rank(self._best)

    def consider(self, record: ValidationRecord) -> bool:
        self._validate_record(record)
        improved = self._best is None or record_rank(record) > record_rank(self._best)
        self._records.append(record)
        if improved:
            self._best = record
        return improved

    def record(
        self,
        config_id: str,
        epoch: int,
        metrics: Any,
        checkpoint_path: Optional[str] = None,
    ) -> bool:
        return self.consider(self.make_record(config_id, epoch, metrics, checkpoint_path))

    def _validate_record(self, record: ValidationRecord) -> None:
        if record.config_id not in self._order:
            raise ValueError("config was not preregistered: {}".format(record.config_id))
        if record.config_order != self._order[record.config_id]:
            raise ValueError("record config_order disagrees with preregistration")
        if record.epoch < 0:
            raise ValueError("epoch must be non-negative")
        if not math.isfinite(record.macro_f1) or not math.isfinite(record.accuracy):
            raise ValueError("selection metrics must be finite")
        if not 0.0 <= record.macro_f1 <= 1.0 or not 0.0 <= record.accuracy <= 1.0:
            raise ValueError("validation macro_f1 and accuracy must lie in [0, 1]")

    def state_dict(self) -> Dict[str, Any]:
        return {
            "selected_by": "validation_macro_f1",
            "tie_break": list(TIE_BREAK),
            "config_ids": list(self.config_ids),
            "best": None if self._best is None else self._best.to_dict(),
            "records": [record.to_dict() for record in self._records],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("selected_by") != "validation_macro_f1":
            raise ValueError("checkpoint selection criterion is not validation_macro_f1")
        if tuple(state.get("tie_break", ())) != TIE_BREAK:
            raise ValueError("checkpoint tie-break does not match the preregistered rule")
        if tuple(state.get("config_ids", ())) != self.config_ids:
            raise ValueError("checkpoint config preregistration does not match")
        records = [ValidationRecord.from_dict(value) for value in state.get("records", ())]
        for record in records:
            self._validate_record(record)
        best_state = state.get("best")
        best = None if best_state is None else ValidationRecord.from_dict(best_state)
        if best is not None:
            self._validate_record(best)
            computed = max(records, key=record_rank) if records else None
            if computed != best:
                raise ValueError("stored best record is inconsistent with validation history")
        self._records = records
        self._best = best


def select_best(records: Iterable[ValidationRecord]) -> ValidationRecord:
    records = tuple(records)
    if not records:
        raise ValueError("cannot select from an empty record set")
    return max(records, key=record_rank)
