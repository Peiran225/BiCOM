#!/usr/bin/env python3
"""Independent sealed-test runner for AV-MNIST simplified-mask v1.

Examples (paper-style environment):

  python -m run.avmnist_simplified_mask_v1 --mode table3_normal --EPOCHS 1 \
      --expt_name smoke_normal_v1
  python -m run.avmnist_simplified_mask_v1 --mode table3_full_v3 --EPOCHS 1 \
      --expt_name smoke_full_v3_v1

No training invocation constructs the official test dataset.  Final test is a
separate explicit process with ``MMBL_EVALUATION_PHASE=final_test``, ``--resume
best``, and ``--final-test-only``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from experiment_runtime.sealing import SEARCH_SEAL_ACK
from tasks.avmnist_simplified_mask_v1 import (
    ABLATION_MODES,
    METHOD_BILEVEL,
    METHOD_NORMAL,
    TABLE3_MODES,
    AVMNISTRunConfig,
    AVMNISTV1Task,
    ablation_mode,
    evaluate,
    fair_tuned_config,
    run_training,
    table3_mode,
)


def _coalesce(name: str, first: Any, second: Any, default: Any = None) -> Any:
    values = [value for value in (first, second) if value is not None]
    if len(values) == 2 and values[0] != values[1]:
        raise ValueError("conflicting {} aliases: {} != {}".format(name, values[0], values[1]))
    return values[0] if values else default


def _assert_fixed(name: str, supplied: Any, expected: Any) -> None:
    if supplied is None:
        return
    if isinstance(expected, float):
        if float(supplied) != expected:
            raise ValueError("{} is frozen to {} for this Table 3 mode".format(name, expected))
    elif supplied != expected:
        raise ValueError("{} is frozen to {} for this Table 3 mode".format(name, expected))


def resolve_config(args: argparse.Namespace) -> AVMNISTRunConfig:
    epochs = _coalesce("epochs", args.epochs, args.EPOCHS)
    batch_size = _coalesce("batch size", args.batch_size, args.batch_size_dash)
    seed = _coalesce("seed", args.seed, args.random_seed)
    lr_shared = _coalesce("shared LR", args.lr_shared, args.lr_s)
    inner_steps = _coalesce("inner steps", args.inner_steps, args.inner_steps_T)
    learning_rate = _coalesce("Normal learning rate", args.learning_rate, args.normal_learning_rate)

    if args.mode != "fair_tuned":
        if args.comparison_batch != "inner":
            raise ValueError("common comparison requires fair_tuned mode")
        if args.reference_context_grad or args.inner_selection not in (None, "last") or any(getattr(args, "lr_theta_" + m) is not None for m in ('audio', 'visual')):
            raise ValueError("new search controls require fair_tuned mode")
        # The six historical Table 3 rows stay frozen in TABLE3_MODES; the four
        # Section 10 core-algorithm ablations live in their own ABLATION_MODES
        # registry and carry independent ``protocol_ablation/*`` result labels.
        if args.mode in ABLATION_MODES:
            config = ablation_mode(
                args.mode,
                epochs=epochs,
                num_workers=args.num_workers,
            )
        else:
            config = table3_mode(
                args.mode,
                epochs=epochs,
                num_workers=args.num_workers,
            )
        _assert_fixed("method", args.methods, config.method)
        _assert_fixed("batch_size", batch_size, config.batch_size)
        _assert_fixed("seed", seed, config.seed)
        _assert_fixed("optimizer", args.optim, config.optimizer)
        if config.method == METHOD_NORMAL:
            _assert_fixed("learning_rate", learning_rate, config.normal_learning_rate)
        else:
            _assert_fixed("lr_theta", args.lr_theta, config.lr_theta)
            _assert_fixed("lr_shared/lr_s", lr_shared, config.lr_shared)
            _assert_fixed("lr_u_audio/lr_u_a", args.lr_u_a, config.lr_u_audio)
            _assert_fixed("lr_u_visual/lr_u_v", args.lr_u_v, config.lr_u_visual)
            _assert_fixed("rho/rho_init", args.rho_init, config.rho)
            _assert_fixed("inner_steps/T", inner_steps, config.inner_steps)
        return config

    method = args.methods
    if method not in (METHOD_NORMAL, METHOD_BILEVEL):
        raise ValueError("fair_tuned search requires --methods Normal or BiLevel")
    return fair_tuned_config(
        method=method,
        epochs=int(epochs if epochs is not None else 20),
        batch_size=int(batch_size if batch_size is not None else 32),
        seed=int(seed if seed is not None else 999),
        num_workers=int(args.num_workers),
        learning_rate=learning_rate,
        lr_theta=args.lr_theta,
        lr_shared=lr_shared,
        lr_u_audio=args.lr_u_a,
        lr_u_visual=args.lr_u_v,
        rho=args.rho_init,
        inner_steps=inner_steps,
        lr_theta_audio=args.lr_theta_audio,
        lr_theta_visual=args.lr_theta_visual,
        inner_selection=args.inner_selection,
        reference_context_grad=args.reference_context_grad,
        optimizer=args.optim or "sgd",
        comparison_batch=args.comparison_batch,
    )


def _write_config(path: Path, config: Mapping[str, Any], resume: bool) -> None:
    encoded = json.dumps(config, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if not resume:
            raise FileExistsError("run config already exists: {}".format(path))
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("resume config.json differs from reconstructed run config")
        return
    path.write_text(encoded, encoding="utf-8")


def parse_args(argv: Optional[Any] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=tuple(TABLE3_MODES) + tuple(ABLATION_MODES) + ("fair_tuned",),
        required=True,
    )
    parser.add_argument("--data-root", "--data_root", dest="data_root", default="data/AVMNIST/avmnist")
    parser.add_argument(
        "--artifact-root",
        "--expt_dir",
        dest="artifact_root",
        default="checkpoint/Table3",
    )
    parser.add_argument("--config-id", "--expt_name", dest="config_id", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0)
    parser.add_argument("--resume", choices=("last", "best"), default=None)
    parser.add_argument("--final-test-only", action="store_true")

    # Native and legacy-search-compatible spellings.  Defaults remain None so
    # frozen Table 3 modes can reject an accidental override.
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--EPOCHS", type=int, default=None)
    parser.add_argument("--batch-size", dest="batch_size_dash", type=int, default=None)
    parser.add_argument("--batch_size", dest="batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random_seed", type=int, default=None)
    parser.add_argument("--methods", choices=(METHOD_NORMAL, METHOD_BILEVEL), default=None)
    parser.add_argument("--optim", choices=("sgd", "adamw"), default=None)
    parser.add_argument("--comparison-batch", choices=("inner", "common"), default="inner")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--normal-learning-rate", dest="normal_learning_rate", type=float, default=None)
    parser.add_argument("--lr_theta", type=float, default=None)
    parser.add_argument("--lr-theta-audio", type=float, default=None)
    parser.add_argument("--lr-theta-visual", type=float, default=None)
    parser.add_argument(
        "--inner-selection", choices=("last", "best_iterate"), default=None,
        help="lower-level selection (default: best_iterate for fair_tuned BiLevel)",
    )
    parser.add_argument(
        "--reference-context-grad", action=argparse.BooleanOptionalAction, default=None,
        help="retain reference head/mask gradients (default: on for fair_tuned BiLevel)",
    )
    parser.add_argument("--retain-epochs", type=int, nargs="*", default=())
    parser.add_argument("--lr-shared", dest="lr_shared", type=float, default=None)
    parser.add_argument("--lr_s", type=float, default=None)
    parser.add_argument("--lr_u_a", type=float, default=None)
    parser.add_argument("--lr_u_v", type=float, default=None)
    parser.add_argument("--rho_init", type=float, default=None)
    parser.add_argument("--inner-steps", dest="inner_steps", type=int, default=None)
    parser.add_argument("--inner_steps_T", type=int, default=None)

    # Accepted only to keep the new entrypoint consumable by the shared search
    # config; these values are asserted rather than used for legacy routing.
    parser.add_argument("--dataset", choices=("AV-MNIST", "AVMNIST"), default="AV-MNIST")
    parser.add_argument("--modality", choices=("Multimodal",), default="Multimodal")
    parser.add_argument(
        "--fusion_type",
        choices=("late_fusion", "late_fusion_shared_head", "canonical_concat_mlp"),
        default="canonical_concat_mlp",
    )
    return parser.parse_args(argv)


def main(
    argv: Optional[Any] = None,
    *,
    _formal_selected_config: Optional[AVMNISTRunConfig] = None,
) -> int:
    args = parse_args(argv)
    if _formal_selected_config is None:
        config = resolve_config(args)
    else:
        # This Python-only injection point is used exclusively after the formal
        # selected-ablation driver has verified its immutable manifest and exact
        # argv.  No CLI spelling exposes it, and no runner hyperparameter may be
        # supplied alongside it.
        if args.mode != _formal_selected_config.mode:
            raise ValueError("formal selected config mode differs from runner argv")
        forbidden = (
            args.epochs, args.EPOCHS, args.batch_size, args.batch_size_dash,
            args.seed, args.random_seed, args.methods, args.optim,
            args.learning_rate, args.normal_learning_rate, args.lr_theta,
            args.lr_shared, args.lr_s, args.lr_u_a, args.lr_u_v,
            args.rho_init, args.inner_steps, args.inner_steps_T,
        )
        if any(value is not None for value in forbidden):
            raise ValueError("formal selected config forbids runner hyperparameter overrides")
        if args.reference_context_grad is not None or args.inner_selection is not None or any(getattr(args, "lr_theta_" + m) is not None for m in ('audio', 'visual')):
            raise ValueError("formal selected config forbids runner overrides")
        config = _formal_selected_config
    if args.final_test_only and args.resume != "best":
        raise ValueError("final test requires --resume best")
    if args.resume == "best" and not args.final_test_only:
        raise ValueError("best checkpoint may only be opened by --final-test-only")

    if config.seed == 999:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")

    config_id = args.config_id or "{}_epochs{}".format(config.mode, config.epochs)
    task = AVMNISTV1Task(
        config=config,
        data_root=args.data_root,
        artifact_root=args.artifact_root,
        config_id=config_id,
        device=device,
        resume=args.resume is not None,
    )
    run_dir = task.checkpoints.paths.run_dir
    persisted_config = config.to_dict()
    _write_config(
        run_dir / "config.json",
        persisted_config,
        resume=args.resume is not None,
    )
    metrics_path = run_dir / "metrics.jsonl"

    def emit(value: str) -> None:
        print(value, flush=True)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(value + "\n")
            handle.flush()

    emit(json.dumps({
        "kind": "run_start",
        "config": persisted_config,
        "run_dir": str(run_dir),
    }, sort_keys=True))
    if not args.final_test_only:
        emit(SEARCH_SEAL_ACK)

    if args.final_test_only:
        task.restore("best", strict_cuda_rng=device.type == "cuda")
        test_metrics = evaluate(task.model, task.make_test_loader(), split="test", device=device)
        emit(json.dumps({"kind": "final_test", "metrics": test_metrics}, sort_keys=True))
        emit(
            "[Final-Test]-Acc:{:.6f}-Acc_a:{:.6f}-Acc_v:{:.6f}-mF1:{:.6f}".format(
                test_metrics["fused"]["accuracy"],
                test_metrics["literal_zero"]["audio"]["accuracy"],
                test_metrics["literal_zero"]["visual"]["accuracy"],
                test_metrics["fused"]["macro_f1"],
            )
        )
        return 0

    start_epoch = 1
    global_step = 0
    if args.resume == "last":
        position = task.restore("last", strict_cuda_rng=device.type == "cuda")
        start_epoch = position.next_epoch
        global_step = position.global_step
        emit(json.dumps({
            "kind": "resume",
            "checkpoint": position.checkpoint_path,
            "saved_epoch": position.saved_epoch,
            "next_epoch": position.next_epoch,
            "global_step": global_step,
        }, sort_keys=True))
    result = run_training(
        task,
        start_epoch=start_epoch,
        global_step=global_step,
        emit=emit, retain_epochs=args.retain_epochs,
    )
    emit(json.dumps({"kind": "run_complete", **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
