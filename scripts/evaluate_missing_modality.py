#!/usr/bin/env python3
"""Complete-input and missing-modality evaluation of a trained run.

Thin command-line wrapper around ``tasks.unimodal_evaluation``.  It loads the
validation-selected checkpoint (``best_val_macro_f1.ckpt``) of a finished run,
extracts frozen encoder features and reports macro-F1/accuracy for

* ``fused``      -- all modalities present (complete inputs);
* ``a_<m>``      -- only modality ``m`` present, every other slot replaced;
* ``missing50``  -- half of the samples (fixed ``RandomState(0)`` draw) lose one
                    uniformly chosen modality.

Missing slots are filled with the learned mask tokens for BiLevel (BiCOM) runs
and with training-split feature means for Normal (joint) runs, exactly as in
``tasks.unimodal_evaluation.head_predictions``.

The test split is sealed by the training protocol; as with the runners'
``--final-test-only`` path, evaluating it requires
``MMBL_EVALUATION_PHASE=final_test``.  ``--split validation`` needs no flag.

Example::

    MMBL_EVALUATION_PHASE=final_test python scripts/evaluate_missing_modality.py \\
        --dataset cremad --data-root data/CREMAD \\
        --run-dir checkpoint/CREMAD/BiLevel/cremad_simplified_mask_v1/<config_id>/seed_999
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from experiment_runtime import EvaluationGuard  # noqa: E402
from tasks.unimodal_evaluation import (  # noqa: E402
    extract_features,
    head_predictions,
    metric,
    training_means,
)


SPECS = {
    "cremad": ("tasks.cremad_simplified_mask_v1", "CREMADRunConfig", "CREMADV1Task"),
    "kinetics": (
        "tasks.kinetics_sounds_iemf31_simplified_mask_v1",
        "KineticsSoundsIEMF31RunConfig",
        "KineticsSoundsIEMF31V1Task",
    ),
    "avmnist": ("tasks.avmnist_simplified_mask_v1", "AVMNISTRunConfig", "AVMNISTV1Task"),
    "mosi": ("tasks.cmu_mosi_simplified_mask_v1", "CMUMOSIRunConfig", "CMUMOSIV1Task"),
    "urfunny": ("tasks.urfunny_simplified_mask_v1", "URFunnyRunConfig", "URFunnyV1Task"),
}


def _loader(task, dataset, batch_size):
    collate = getattr(task, "fused_collate", None)
    if collate is None:
        collate = task.train_loader.collate_fn
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=0, collate_fn=collate)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", choices=sorted(SPECS), required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--run-dir", required=True,
                        help="<artifact_root>/<DATASET>/<Method>/<protocol>/<config_id>/seed_<seed>")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: <run-dir>/missing_modality_<split>.json)")
    args = parser.parse_args(argv)

    guard = EvaluationGuard.from_environment()
    if args.split == "test" and guard.phase != "final_test":
        raise SystemExit("test-split evaluation requires MMBL_EVALUATION_PHASE=final_test")

    module_name, config_name, task_name = SPECS[args.dataset]
    module = importlib.import_module(module_name)
    run_dir = Path(args.run_dir).expanduser().resolve()
    stored = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    config_cls = getattr(module, config_name)
    names = {f.name for f in fields(config_cls)}
    config = config_cls(**{k: v for k, v in stored.items() if k in names})

    device = torch.device(args.device)
    task = getattr(module, task_name)(
        config=config,
        data_root=args.data_root,
        artifact_root=str(run_dir.parents[4]),
        config_id=run_dir.parent.name,
        device=device,
        resume=True,
    )
    if task.checkpoints.paths.run_dir != run_dir:
        raise SystemExit("run directory does not match its config.json identity: {} != {}".format(
            task.checkpoints.paths.run_dir, run_dir))
    position = task.restore("best", strict_cuda_rng=False)

    model = task.model
    modalities = tuple(model.modality_names)
    method = "bilevel" if model.has_learnable_masks else "joint"
    means = None
    if method != "bilevel":
        train = extract_features(model, _loader(task, task.train_dataset, args.batch_size), device)
        means = training_means(train, modalities, device)

    if args.split == "test":
        eval_loader = guard.maybe_create_test_loader(task.make_test_loader)
    else:
        eval_loader = _loader(task, task.validation_dataset, args.batch_size)
    data = extract_features(model, eval_loader, device)
    predictions = head_predictions(model, None, method, data, means, modalities, device)
    labels = list(getattr(module, "LABELS", getattr(task, "labels", None)))
    results = {name: metric(data["targets"], pred, labels, args.split)
               for name, pred in predictions.items()}

    report = {
        "dataset": args.dataset,
        "run_dir": str(run_dir),
        "checkpoint": position.checkpoint_path,
        "selected_epoch": position.saved_epoch,
        "split": args.split,
        "missing_fill": "learned_mask" if method == "bilevel" else "train_mean",
        "metrics": results,
    }
    output = Path(args.output) if args.output else run_dir / "missing_modality_{}.json".format(args.split)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, values in results.items():
        print("{:>12s}  macro_f1={:.4f}  acc={:.4f}".format(name, values["macro_f1"], values["accuracy"]))
    print("wrote", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
