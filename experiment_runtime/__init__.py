"""Paper-first experiment runtime primitives.

This package is intentionally independent of dataset/model code.  Runners opt in
to the same metric, selection, test-sealing, sampler, and checkpoint contracts
instead of reimplementing those rules per dataset.
"""

from .checkpointing import (
    ArtifactPaths,
    CheckpointManager,
    CheckpointMetadata,
    ResumePosition,
    RunIdentity,
    atomic_torch_save,
)
from .metrics import SplitMetricAccumulator, SplitMetrics, metric_definition
from .rng import capture_rng_state, restore_rng_state, seed_everything
from .samplers import ResumableBatchSampler
from .sealing import (
    EvaluationGuard,
    FinalTestClaimError,
    FinalTestGate,
    FinalTestOutcome,
    SearchSession,
    TestSealedError,
    final_test_checkpoint_provenance,
    seal_final_test_selection,
    write_final_test_seal,
)
from .selection import ValidationRecord, ValidationSelector
from .tracking import (
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    WandbMetricsLogger,
    flatten_numeric_metrics,
)

__all__ = [
    "ArtifactPaths",
    "CheckpointManager",
    "CheckpointMetadata",
    "DEFAULT_WANDB_ENTITY",
    "DEFAULT_WANDB_PROJECT",
    "EvaluationGuard",
    "FinalTestClaimError",
    "FinalTestGate",
    "FinalTestOutcome",
    "ResumePosition",
    "RunIdentity",
    "SearchSession",
    "final_test_checkpoint_provenance",
    "seal_final_test_selection",
    "write_final_test_seal",
    "SplitMetricAccumulator",
    "SplitMetrics",
    "TestSealedError",
    "ValidationRecord",
    "ValidationSelector",
    "WandbMetricsLogger",
    "ResumableBatchSampler",
    "atomic_torch_save",
    "capture_rng_state",
    "flatten_numeric_metrics",
    "metric_definition",
    "restore_rng_state",
    "seed_everything",
]
