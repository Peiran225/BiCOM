# Paper-first experiment runtime

This package is the dataset-independent contract for repaired runners. It does
not make the legacy `run/*_main.py` files compliant merely by being imported.

## Evaluation

Accumulate predictions across the complete split, including the final partial
batch, and compute once:

```python
meter = SplitMetricAccumulator(labels=range(num_classes), split="validation")
for batch in validation_loader:
    logits = model(batch.inputs)
    loss = criterion(logits, batch.labels)  # mean-reduced batch loss
    meter.update(batch.labels, logits=logits, loss=loss, loss_reduction="mean")
validation_metrics = meter.compute()
```

`SplitMetrics` contains fixed-label macro-F1 (`zero_division=0`), global
accuracy, sample-weighted loss, per-class precision/recall/F1/support, and the
confusion matrix.

## Search/test sealing

Candidate runners read `EvaluationGuard.from_environment()`. In search phase
they call `maybe_create_test_loader(test_factory)`, which returns `None` without
invoking the factory, and log `guard.search_attestation()`. The search library
rejects a missing attestation or any emitted Test metric. After validation is
frozen, `SearchSession.evaluate_test_once` verifies the selected config and
`best_val_macro_f1.ckpt`, reloads it, constructs the test loader, and permits one
test evaluation.

(The hyperparameter-search drivers are not part of this release.)

## Checkpoint/resume

Create one `CheckpointManager` per `RunIdentity`. The derived directory includes
dataset, method, protocol, config ID, and seed. Call `save_epoch` after every
validation epoch; it always atomically replaces `last.ckpt` and updates
`best_val_macro_f1.ckpt` only under the registered validation tie-break.
When the current epoch is also the selected best, both pathnames hard-link the
same immutable payload, so the two-path restore/selection API consumes only one
copy of the bytes. A later atomic `last.ckpt` replacement preserves an older
best inode when validation does not improve.
Reopening an identity with existing artifacts requires explicit `resume=True`,
which prevents an accidental fresh run from overwriting the same cell/seed.

Pass all core model, masks, persistent U modules, optimizers, schedulers, and
samplers. Global Python/NumPy/torch/CUDA RNG state is captured automatically.
For exact shuffled-batch resume, use `ResumableBatchSampler` and call
`mark_consumed()` only after the optimizer step commits. Its state tracks the
consumed cursor, so prefetched but uncommitted batches replay after restart.

`restore` loads every state and restores RNG last. For mid-epoch stochastic data
augmentation with worker processes, the runner must additionally use
sample/epoch-deterministic augmentation; worker-local transform streams cannot
be reconstructed from the main-process RNG alone.
