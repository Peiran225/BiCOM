"""Split-level classification metrics with fixed-label macro-F1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import math
import torch


_VALID_SPLITS = frozenset(("train", "validation", "test"))


def _normalise_split(split: str) -> str:
    aliases = {"val": "validation", "valid": "validation", "dep": "validation"}
    value = aliases.get(str(split).lower(), str(split).lower())
    if value not in _VALID_SPLITS:
        raise ValueError("split must be one of train/validation/test")
    return value


def _normalise_labels(labels: Iterable[int]) -> Tuple[int, ...]:
    result = tuple(int(label) for label in labels)
    if not result:
        raise ValueError("the fixed label set must not be empty")
    if len(set(result)) != len(result):
        raise ValueError("the fixed label set contains duplicate labels")
    return result


def metric_definition(labels: Iterable[int]) -> Dict[str, Any]:
    """Return the checkpoint/log definition of the canonical metric."""

    fixed_labels = _normalise_labels(labels)
    return {
        "selection_metric": "validation_macro_f1",
        "macro_f1": {
            "scope": "split_level",
            "labels": list(fixed_labels),
            "average": "macro",
            "class_weighting": "equal",
            "zero_division": 0,
        },
        "accuracy": {"scope": "sample_level", "aggregation": "correct_over_total"},
        "loss": {"scope": "sample_level", "aggregation": "sample_weighted_mean"},
    }


@dataclass(frozen=True)
class SplitMetrics:
    split: str
    labels: Tuple[int, ...]
    num_samples: int
    macro_f1: float
    accuracy: float
    loss: Optional[float]
    per_class: Tuple[Mapping[str, Any], ...]
    confusion_matrix: Tuple[Tuple[int, ...], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "labels": list(self.labels),
            "num_samples": self.num_samples,
            "macro_f1": self.macro_f1,
            "accuracy": self.accuracy,
            "loss": self.loss,
            "per_class": [dict(row) for row in self.per_class],
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
            "metric_definition": metric_definition(self.labels),
        }


class SplitMetricAccumulator:
    """Accumulate samples and compute metrics once for the complete split.

    A scalar batch loss is interpreted according to ``loss_reduction`` and is
    converted to a sample sum immediately.  This makes a final partial batch
    contribute in proportion to its sample count.
    """

    def __init__(self, labels: Sequence[int], split: str):
        self.labels = _normalise_labels(labels)
        self.split = _normalise_split(split)
        self._label_to_index = {label: index for index, label in enumerate(self.labels)}
        count = len(self.labels)
        self._confusion = torch.zeros((count, count), dtype=torch.int64)
        self._num_samples = 0
        self._correct = 0
        self._loss_sum = 0.0
        self._loss_samples = 0

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def update(
        self,
        targets: Any,
        *,
        logits: Optional[Any] = None,
        predictions: Optional[Any] = None,
        loss: Optional[Any] = None,
        loss_reduction: str = "mean",
    ) -> None:
        if (logits is None) == (predictions is None):
            raise ValueError("provide exactly one of logits or predictions")

        target_tensor = torch.as_tensor(targets).detach().cpu().reshape(-1)
        if target_tensor.numel() == 0:
            raise ValueError("empty batches are not valid metric updates")
        if target_tensor.is_floating_point():
            if not torch.equal(target_tensor, target_tensor.round()):
                raise ValueError("targets must contain integer class labels")
        target_tensor = target_tensor.to(torch.int64)

        if logits is not None:
            logit_tensor = torch.as_tensor(logits).detach().cpu()
            if logit_tensor.ndim < 2:
                raise ValueError("logits must have a final class dimension")
            if logit_tensor.shape[-1] != len(self.labels):
                raise ValueError(
                    "logit class dimension does not match the fixed label set: "
                    "{} != {}".format(logit_tensor.shape[-1], len(self.labels))
                )
            logit_tensor = logit_tensor.reshape(-1, len(self.labels))
            predicted_indices = logit_tensor.argmax(dim=-1).tolist()
            prediction_tensor = torch.tensor(
                [self.labels[index] for index in predicted_indices], dtype=torch.int64
            )
        else:
            prediction_tensor = torch.as_tensor(predictions).detach().cpu().reshape(-1)
            if prediction_tensor.is_floating_point():
                if not torch.equal(prediction_tensor, prediction_tensor.round()):
                    raise ValueError("predictions must contain integer class labels")
            prediction_tensor = prediction_tensor.to(torch.int64)

        if prediction_tensor.shape != target_tensor.shape:
            raise ValueError("predictions and targets must have the same number of samples")

        target_values = target_tensor.tolist()
        prediction_values = prediction_tensor.tolist()
        unknown_targets = sorted(set(target_values).difference(self._label_to_index))
        unknown_predictions = sorted(set(prediction_values).difference(self._label_to_index))
        if unknown_targets:
            raise ValueError("targets outside the fixed label set: {}".format(unknown_targets))
        if unknown_predictions:
            raise ValueError(
                "predictions outside the fixed label set: {}".format(unknown_predictions)
            )

        for target, prediction in zip(target_values, prediction_values):
            target_index = self._label_to_index[target]
            prediction_index = self._label_to_index[prediction]
            self._confusion[target_index, prediction_index] += 1

        batch_size = int(target_tensor.numel())
        self._num_samples += batch_size
        self._correct += int((prediction_tensor == target_tensor).sum().item())
        if loss is not None:
            self._add_loss(loss, batch_size, loss_reduction)
        elif self._loss_samples:
            raise ValueError("loss must be supplied for every batch once loss accumulation starts")

    def _add_loss(self, loss: Any, batch_size: int, reduction: str) -> None:
        reduction = str(reduction).lower()
        tensor = torch.as_tensor(loss).detach().cpu()
        if not torch.isfinite(tensor).all():
            raise ValueError("loss contains a non-finite value")

        if reduction == "mean":
            if tensor.numel() != 1:
                raise ValueError("mean-reduced loss must be scalar")
            contribution = float(tensor.item()) * batch_size
        elif reduction == "sum":
            if tensor.numel() != 1:
                raise ValueError("sum-reduced loss must be scalar")
            contribution = float(tensor.item())
        elif reduction == "none":
            if tensor.numel() != batch_size:
                raise ValueError("unreduced loss must contain exactly one value per sample")
            contribution = float(tensor.reshape(-1).sum().item())
        else:
            raise ValueError("loss_reduction must be mean, sum, or none")

        self._loss_sum += contribution
        self._loss_samples += batch_size

    def merge(self, other: "SplitMetricAccumulator") -> None:
        """Merge fold/shard accumulators before computing split-level metrics."""

        if self.labels != other.labels or self.split != other.split:
            raise ValueError("only accumulators with identical split and label set can be merged")
        if bool(self._loss_samples) != bool(other._loss_samples):
            raise ValueError("cannot merge loss-bearing and loss-free accumulators")
        self._confusion += other._confusion
        self._num_samples += other._num_samples
        self._correct += other._correct
        self._loss_sum += other._loss_sum
        self._loss_samples += other._loss_samples

    def compute(self) -> SplitMetrics:
        if self._num_samples == 0:
            raise ValueError("cannot compute metrics for an empty split")
        if self._loss_samples not in (0, self._num_samples):
            raise RuntimeError("loss was not accumulated for the complete split")

        class_rows = []
        f1_values = []
        for index, label in enumerate(self.labels):
            true_positive = int(self._confusion[index, index].item())
            predicted = int(self._confusion[:, index].sum().item())
            support = int(self._confusion[index, :].sum().item())
            precision = true_positive / predicted if predicted else 0.0
            recall = true_positive / support if support else 0.0
            denominator = precision + recall
            f1 = 2.0 * precision * recall / denominator if denominator else 0.0
            class_rows.append(
                {
                    "label": label,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": support,
                }
            )
            f1_values.append(f1)

        macro_f1 = math.fsum(f1_values) / len(self.labels)
        accuracy = self._correct / self._num_samples
        average_loss = None
        if self._loss_samples:
            average_loss = self._loss_sum / self._loss_samples

        confusion = tuple(
            tuple(int(value) for value in row.tolist()) for row in self._confusion
        )
        return SplitMetrics(
            split=self.split,
            labels=self.labels,
            num_samples=self._num_samples,
            macro_f1=macro_f1,
            accuracy=accuracy,
            loss=average_loss,
            per_class=tuple(class_rows),
            confusion_matrix=confusion,
        )
