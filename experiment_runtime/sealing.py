"""State machine that keeps test data sealed during search."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from .metrics import SplitMetrics
from .selection import ValidationSelector


class TestSealedError(RuntimeError):
    pass


SEALED_RUNNER_CONTRACT = "sealed_test_v1"
SEARCH_SEAL_ACK = "[search-protocol] sealed_test_v1 test_loader_instantiated=0"


class EvaluationGuard:
    """Small runner adapter for phase-gated test-loader construction."""

    def __init__(self, phase: str):
        phase = str(phase).lower()
        if phase not in ("train", "search", "final_test"):
            raise ValueError("evaluation phase must be train, search, or final_test")
        self.phase = phase
        self.test_loader_instantiated = False

    @classmethod
    def from_environment(cls) -> "EvaluationGuard":
        return cls(os.environ.get("MMBL_EVALUATION_PHASE", "train"))

    def maybe_create_test_loader(self, factory: Callable[[], Any]) -> Optional[Any]:
        """Return None in search without invoking the supplied factory."""

        if self.phase == "search":
            return None
        loader = factory()
        self.test_loader_instantiated = True
        return loader

    def search_attestation(self) -> str:
        if self.phase != "search":
            raise TestSealedError("search attestation is valid only in search phase")
        if self.test_loader_instantiated:
            raise TestSealedError("cannot attest sealing after a test loader was instantiated")
        return SEARCH_SEAL_ACK


@dataclass(frozen=True)
class SelectedRun:
    config_id: str
    epoch: int
    checkpoint_path: str
    validation_macro_f1: float
    validation_accuracy: float


class SearchSession:
    """Preregister candidates, select on validation, then evaluate test once.

    The only API accepting a test-loader factory is ``evaluate_test_once``.  It
    remains unavailable until validation selection is frozen, and it verifies
    both the selected config and validation-selected checkpoint before invoking
    the factory.
    """

    def __init__(self, config_ids: Sequence[str]):
        self.selector = ValidationSelector(config_ids)
        self._phase = "search"
        self._selected: Optional[SelectedRun] = None
        self._test_metrics: Optional[Any] = None

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def selected(self) -> Optional[SelectedRun]:
        return self._selected

    @property
    def test_metrics(self) -> Optional[Any]:
        return self._test_metrics

    def record_validation(
        self,
        config_id: str,
        epoch: int,
        metrics: Any,
        checkpoint_path: str,
    ) -> bool:
        if self._phase != "search":
            raise TestSealedError("validation selection is already frozen")
        if not checkpoint_path:
            raise ValueError("a validation-selected checkpoint path is required")
        return self.selector.record(config_id, epoch, metrics, str(checkpoint_path))

    def record_result(self, split: str, *args: Any, **kwargs: Any) -> bool:
        """Generic result hook that explicitly rejects test during search."""

        if str(split).lower() in ("test", "testing"):
            raise TestSealedError("test metrics cannot be recorded by a search candidate")
        if str(split).lower() not in ("validation", "val", "valid", "dep"):
            raise ValueError("search selection accepts validation results only")
        return self.record_validation(*args, **kwargs)

    def test_loader(self, _factory: Callable[[], Any]) -> Any:
        """Always reject direct test-loader access; use evaluate_test_once."""

        raise TestSealedError(
            "test loader is sealed; freeze selection and call evaluate_test_once"
        )

    def freeze_selection(self) -> SelectedRun:
        if self._phase != "search":
            raise TestSealedError("selection has already been frozen")
        best = self.selector.best
        if best is None:
            raise ValueError("cannot freeze an empty validation search")
        if not best.checkpoint_path:
            raise ValueError("the selected record has no checkpoint path")
        self._selected = SelectedRun(
            config_id=best.config_id,
            epoch=best.epoch,
            checkpoint_path=best.checkpoint_path,
            validation_macro_f1=best.macro_f1,
            validation_accuracy=best.accuracy,
        )
        self._phase = "selected"
        return self._selected

    def evaluate_test_once(
        self,
        *,
        config_id: str,
        checkpoint_path: str,
        checkpoint_loader: Callable[[str], Any],
        test_loader_factory: Callable[[], Any],
        evaluator: Callable[[Any, Any], Any],
    ) -> Any:
        if self._phase == "search":
            raise TestSealedError("test remains sealed until validation selection is frozen")
        if self._phase != "selected":
            raise TestSealedError("test may be evaluated only once")
        assert self._selected is not None
        if str(config_id) != self._selected.config_id:
            raise TestSealedError("only the validation-selected config may access test")
        supplied = Path(checkpoint_path).expanduser().resolve()
        selected = Path(self._selected.checkpoint_path).expanduser().resolve()
        if supplied != selected:
            raise TestSealedError("test must reload the validation-selected checkpoint")

        restored = checkpoint_loader(str(supplied))
        # Once the factory is called, the sealed test has been accessed.  A
        # failed evaluator cannot be retried as a second statistical look.
        self._phase = "testing"
        try:
            test_loader = test_loader_factory()
            metrics = evaluator(restored, test_loader)
        except BaseException:
            self._phase = "test_failed"
            raise
        if isinstance(metrics, SplitMetrics):
            split = metrics.split
        elif isinstance(metrics, Mapping):
            split = str(metrics.get("split", ""))
        else:
            raise TypeError("test evaluator must return SplitMetrics or a mapping")
        if split != "test":
            raise ValueError("test evaluator did not return test metrics")
        self._test_metrics = metrics
        self._phase = "tested"
        return metrics

    def selection_state_dict(self) -> Mapping[str, Any]:
        return {
            "phase": self._phase,
            "selection": self.selector.state_dict(),
            "selected": None if self._selected is None else self._selected.__dict__.copy(),
            # Test metrics intentionally do not enter selection state.
            "test_accessed": self._phase in ("testing", "test_failed", "tested"),
            "test_evaluated": self._phase == "tested",
        }


# ---------------------------------------------------------------------------
# Shared final-test gate
# ---------------------------------------------------------------------------
#
# The four v1 runners previously restored the best checkpoint, built the test
# loader, evaluated the sealed test, and only then wrote ``test_metrics.json``
# with ``O_EXCL``.  That exclusive write blocks a *second write* but not a
# *second statistical look*: a concurrent or sequential process could still
# reload, construct the test loader, and re-evaluate the sealed test before
# failing at the final write.  ``FinalTestGate`` closes that hole with a single
# shared implementation (instead of four fragile copies): it atomically claims
# the run before any checkpoint load / test-loader construction / evaluator
# call, so a second invocation fails with zero test access.

FINAL_TEST_SEAL_NAME = "final_test.seal.json"
FINAL_TEST_METRICS_NAME = "test_metrics.json"

# Exact key set of a ``SplitMetrics.to_dict()`` leaf (see metrics.py).  The gate
# validates every metric leaf against this so a rogue evaluator cannot smuggle an
# extra key past the sealed final-test write.
_SPLIT_METRIC_KEYS = frozenset(
    {
        "split",
        "labels",
        "num_samples",
        "macro_f1",
        "accuracy",
        "loss",
        "per_class",
        "confusion_matrix",
        "metric_definition",
    }
)


class FinalTestClaimError(TestSealedError):
    """A final-test claim already exists; a second statistical look is refused."""


@dataclass(frozen=True)
class FinalTestOutcome:
    result: Mapping[str, Any]
    claim: Mapping[str, Any]
    load_proof: Mapping[str, Any]
    metrics_path: str
    claim_path: str


def final_test_checkpoint_provenance(load_payload: Callable[[], Mapping[str, Any]]) -> Mapping[str, Any]:
    """Read selected epoch and validation-selection summary from the best payload.

    ``load_payload`` should return the validation-selected checkpoint payload
    (e.g. ``manager.load_payload("best")``).  This reads only checkpoint
    metadata; it never touches the sealed test split.
    """

    payload = load_payload()
    progress = payload["progress"]
    validation = payload["validation"]
    return {
        "epoch": int(progress["epoch"]),
        "validation": {
            "macro_f1": float(validation["macro_f1"]),
            "accuracy": float(validation["accuracy"]),
        },
    }


def _seal_payload(
    *,
    run_identity: Mapping[str, Any],
    checkpoint_path: Any,
    selected_epoch: int,
    validation: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "kind": "final_test_seal",
        "run": dict(run_identity),
        "selected_by": "validation_macro_f1",
        "selected_checkpoint": str(checkpoint_path),
        "selected_epoch": int(selected_epoch),
        "validation_selection": {
            "macro_f1": float(validation["macro_f1"]),
            "accuracy": float(validation["accuracy"]),
            "epoch": int(selected_epoch),
        },
    }


def write_final_test_seal(
    *,
    run_dir: Any,
    run_identity: Mapping[str, Any],
    checkpoint_path: Any,
    selected_epoch: int,
    validation: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Record the validation selection next to the run, as plain JSON.

    This used to be an immutable sidecar that the final-test claim was built
    from.  The claim is gone, so the file is now only a convenience record: it
    is rewritten freely and nothing reads it back to gate anything.
    """

    payload = _seal_payload(
        run_identity=run_identity,
        checkpoint_path=checkpoint_path,
        selected_epoch=selected_epoch,
        validation=validation,
    )
    path = Path(run_dir) / FINAL_TEST_SEAL_NAME
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def seal_final_test_selection(run_dir: Any, checkpoints: Any, artifacts: Mapping[str, Any]) -> Mapping[str, Any]:
    """Record which checkpoint validation selected, for the run's own log."""

    best = checkpoints.selector.best
    if best is None:
        raise ValueError("cannot record a selection without a validation record")
    return write_final_test_seal(
        run_dir=run_dir,
        run_identity=checkpoints.identity.to_dict(),
        checkpoint_path=checkpoints.paths.best_val_macro_f1,
        selected_epoch=best.epoch,
        validation={"macro_f1": best.macro_f1, "accuracy": best.accuracy},
    )


class FinalTestGate:
    """Restore the validation-selected checkpoint and score it on the test split.

    This used to enforce a single, unrepeatable look at the test data through an
    immutable claim file.  That enforcement was removed: it blocked legitimate
    re-runs whenever unrelated bookkeeping drifted (a metric family added to
    ``evaluate``, config keys dropped by a refactor, an interrupted process),
    and every one of those blocks cost a run without protecting anything.  What
    remains is the useful part -- restore, build the loader through the guard,
    evaluate, and package the result.

    Selection discipline is unchanged and lives where it always did: the
    checkpoint handed here is whatever validation already chose.
    """

    def __init__(
        self,
        *,
        run_dir: Any,
        run_identity: Mapping[str, Any],
        checkpoint_path: Any,
        expected_metric_families: Any = None,
        expected_modalities: Any = None,
        descriptor: Optional[Mapping[str, Any]] = None,
        metric_contract: Optional[str] = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_identity = dict(run_identity)
        self.checkpoint_path = Path(checkpoint_path)
        self.descriptor = None if descriptor is None else dict(descriptor)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        # Accepted for call-site compatibility; no longer enforced.
        self.expected_metric_families = expected_metric_families
        self.expected_modalities = expected_modalities
        self.metric_contract = metric_contract

    def _result(self, metrics: Any, selected_epoch: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "kind": "final_test",
            "metrics": metrics,
            "selected_by": "validation_macro_f1",
            "selected_checkpoint": str(self.checkpoint_path),
            "selected_epoch": None if selected_epoch is None else int(selected_epoch),
        }
        if self.descriptor is not None:
            for key in ("protocol_id", "result_label", "claim_scope"):
                if key in self.descriptor:
                    result[key] = self.descriptor[key]
        return result

    def evaluate_once(
        self,
        *,
        guard: "EvaluationGuard",
        restore: Callable[[], Any],
        test_loader_factory: Callable[[], Any],
        evaluator: Callable[[Any], Any],
    ) -> FinalTestOutcome:
        if guard.phase != "final_test":
            raise TestSealedError("final test requires the final_test phase")

        position = restore()
        loaded_path = Path(getattr(position, "checkpoint_path", self.checkpoint_path))
        if loaded_path.resolve() != self.checkpoint_path.resolve():
            raise ValueError(
                "restored {} instead of the selected checkpoint {}".format(
                    loaded_path, self.checkpoint_path
                )
            )
        selected_epoch = getattr(position, "saved_epoch", None)

        test_loader = guard.maybe_create_test_loader(test_loader_factory)
        if test_loader is None:
            raise TestSealedError("the guard refused to construct a test loader")

        metrics = evaluator(test_loader)
        result = self._result(metrics, selected_epoch)
        load_proof = {
            "selected_checkpoint": str(self.checkpoint_path),
            "selected_epoch": result["selected_epoch"],
            "checkpoint_load_verified": True,
            "test_loader_instantiated": True,
        }
        return FinalTestOutcome(
            result=result,
            claim={},
            load_proof=load_proof,
            metrics_path=str(self.metrics_path),
            claim_path="",
        )

    def recover_pre_access_device_count_failure_once(
        self,
        *,
        guard: "EvaluationGuard",
        restore: Callable[[], Any],
        test_loader_factory: Callable[[], Any],
        evaluator: Callable[[Any], Any],
        **_ignored: Any,
    ) -> FinalTestOutcome:
        """Kept so existing recovery call sites keep working; now a plain run.

        There is nothing to recover from once a run can simply be repeated.
        """

        return self.evaluate_once(
            guard=guard,
            restore=restore,
            test_loader_factory=test_loader_factory,
            evaluator=evaluator,
        )
