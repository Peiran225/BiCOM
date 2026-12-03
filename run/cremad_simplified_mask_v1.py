#!/usr/bin/env python3
"""Sealed CREMA-D simplified-mask v1 local-extension runner.

Training and search processes never instantiate the selected split's test
dataset.  Final test evaluation is a separate explicit process that must reload
``best_val_macro_f1.ckpt`` under ``MMBL_EVALUATION_PHASE=final_test``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from experiment_runtime import (
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    EvaluationGuard,
    FinalTestGate,
    WandbMetricsLogger,
    seal_final_test_selection,
)
from tasks.cremad_simplified_mask_v1 import (
    ALL_MODES,
    CLAIM_SCOPE,
    CLAIM_TEXT,
    METHOD_BILEVEL,
    METHOD_NORMAL,
    PROTOCOL_ID,
    RESULT_LABEL,
    CREMADRunConfig,
    CREMADV1Task,
    evaluate,
    fair_tuned_config,
    reference_mode,
    run_training,
)


from tasks.scheduled_bilevel import add_schedule_arguments, scheduled_config, attach_schedule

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
            raise ValueError("{} is frozen to {} for this reference mode".format(name, expected))
    elif supplied != expected:
        raise ValueError("{} is frozen to {} for this reference mode".format(name, expected))


def resolve_config(args: argparse.Namespace) -> CREMADRunConfig:
    epochs = _coalesce("epochs", args.epochs, args.EPOCHS)
    batch_size = _coalesce("batch size", args.batch_size, args.batch_size_dash)
    seed = _coalesce("seed", args.seed, args.random_seed)
    lr_shared = _coalesce("shared LR", args.lr_shared, args.lr_s)
    inner_steps = _coalesce("inner steps", args.inner_steps, args.inner_steps_T)
    learning_rate = _coalesce(
        "Normal learning rate", args.learning_rate, args.normal_learning_rate
    )

    ladder_requested = (args.readout != "shared_mask" or args.reference_mode != "online_u"
                        or args.penalty_mode is not None or args.unimodal_standalone is not None or args.standalone_head != "free"
                        or args.reference_audio is not None or args.reference_visual is not None or args.lse_mu is not None)
    if ladder_requested and (args.mode != "fair_tuned" or args.methods != METHOD_BILEVEL):
        raise ValueError("ladder options require fair_tuned BiLevel")
    if args.mode != "fair_tuned":
        if args.comparison_batch not in (None, "inner"):
            raise ValueError("common comparison batches require fair_tuned mode")
        if args.reference_context_grad:
            raise ValueError("reference-context gradients require fair_tuned mode")
        if args.lr_theta_audio is not None or args.lr_theta_visual is not None:
            raise ValueError("independent encoder LRs require fair_tuned mode")
        config = reference_mode(
            args.mode,
            epochs=epochs,
            num_workers=args.num_workers,
            split_variant=args.split_variant,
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
            _assert_fixed("inner_selection", args.inner_selection, config.inner_selection)
        return config

    if args.methods not in (METHOD_NORMAL, METHOD_BILEVEL):
        raise ValueError("fair_tuned search requires --methods Normal or BiLevel")
    return fair_tuned_config(
        method=args.methods,
        epochs=int(epochs if epochs is not None else 20),
        batch_size=int(batch_size if batch_size is not None else 32),
        seed=int(seed if seed is not None else 999),
        num_workers=int(args.num_workers),
        split_variant=args.split_variant,
        optimizer=str(args.optim or "sgd"),
        learning_rate=learning_rate,
        lr_theta=args.lr_theta,
        lr_theta_audio=args.lr_theta_audio,
        lr_theta_visual=args.lr_theta_visual,
        lr_shared=lr_shared,
        lr_u_audio=args.lr_u_a,
        lr_u_visual=args.lr_u_v,
        rho=args.rho_init,
        inner_steps=inner_steps,
        inner_selection=args.inner_selection,
        reference_context_grad=args.reference_context_grad,
        comparison_batch=args.comparison_batch,
        readout=args.readout, reference_mode=args.reference_mode,
        reference_audio=args.reference_audio, reference_visual=args.reference_visual,
        penalty_mode=args.penalty_mode or "positive_part_squared", lse_mu=args.lse_mu,
        unimodal_standalone=args.unimodal_standalone,
        standalone_head=args.standalone_head,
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
        "--mode", choices=tuple(ALL_MODES) + ("fair_tuned",), required=True
    )
    parser.add_argument("--data-root", "--data_root", dest="data_root", default="data/CREMAD")
    parser.add_argument(
        "--artifact-root",
        "--expt_dir",
        dest="artifact_root",
        default="checkpoint/cremad_simplified_mask_v1/experiments",
    )
    parser.add_argument("--config-id", "--expt_name", dest="config_id", default=None)
    parser.add_argument("--split-variant", "--split", dest="split_variant", choices=("primary", "actor_disjoint"), default="primary")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0)
    parser.add_argument("--preprocessed-cache-dir", default=None,
                        help="validated FP32 training-input cache; validation/test still use raw inputs")
    parser.add_argument("--resume", choices=("last", "best"), default=None)
    parser.add_argument("--final-test-only", action="store_true")
    wandb_toggle = parser.add_mutually_exclusive_group()
    wandb_toggle.add_argument(
        "--wandb",
        dest="wandb",
        action="store_true",
        help="enable W&B logging (disabled by default; requires the wandb package)",
    )
    wandb_toggle.add_argument(
        "--no-wandb",
        dest="wandb",
        action="store_false",
        help="disable W&B for this run (default) unless --wandb-mode overrides it",
    )
    parser.set_defaults(wandb=False)
    parser.add_argument(
        "--wandb-mode",
        choices=WandbMetricsLogger.MODES,
        default=None,
        help="explicit W&B transport mode (default: online with --wandb, else disabled)",
    )
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--wandb-entity", default=DEFAULT_WANDB_ENTITY)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-tags", nargs="*", default=())

    parser.add_argument("--retain-epochs", type=int, nargs="*", default=(),
                        help="retain full epoch states for fixed-context diagnostics")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--EPOCHS", type=int, default=None)
    parser.add_argument("--batch-size", dest="batch_size_dash", type=int, default=None)
    parser.add_argument("--batch_size", dest="batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random_seed", type=int, default=None)
    parser.add_argument("--methods", choices=(METHOD_NORMAL, METHOD_BILEVEL), default=None)
    parser.add_argument("--optim", choices=("sgd", "adamw"), default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--normal-learning-rate", dest="normal_learning_rate", type=float, default=None)
    parser.add_argument("--lr_theta", type=float, default=None)
    parser.add_argument("--lr-theta-audio", type=float, default=None)
    parser.add_argument("--lr-theta-visual", type=float, default=None)
    parser.add_argument("--lr-shared", dest="lr_shared", type=float, default=None)
    parser.add_argument("--lr_s", type=float, default=None)
    parser.add_argument("--lr_u_a", type=float, default=None)
    parser.add_argument("--lr_u_v", type=float, default=None)
    parser.add_argument("--rho_init", type=float, default=None)
    parser.add_argument("--inner-steps", dest="inner_steps", type=int, default=None)
    parser.add_argument("--inner_steps_T", type=int, default=None)
    parser.add_argument(
        "--comparison-batch", choices=("inner", "common", "disjoint"), default=None,
        help="comparison data: modality inner batch, common outer batch, or common outer batch "
             "disjoint from every same-step inner update (default for fair_tuned BiLevel)",
    )
    parser.add_argument(
        "--reference-context-grad", action=argparse.BooleanOptionalAction, default=None,
        help="retain reference head/mask gradients (default: enabled for fair_tuned BiLevel)",
    )
    parser.add_argument(
        "--inner-selection",
        dest="inner_selection",
        choices=("last", "best_iterate"),
        default=None,
        help="lower-level solution used in the gap (default: best_iterate for fair_tuned BiLevel): the last inner iterate, or "
             "the lowest-loss iterate in {theta, U^0..U^T} scored on one batch",
    )

    # Search-compatible legacy spellings are accepted only as declarations;
    # they never route through the legacy model/runner.
    parser.add_argument("--dataset", choices=("CREMAD", "CREMA-D"), default="CREMAD")
    parser.add_argument("--modality", choices=("Multimodal",), default="Multimodal")
    parser.add_argument(
        "--fusion_type",
        choices=("canonical_concat_shared", "late_fusion_shared_head"),
        default="canonical_concat_shared",
    )
    parser.add_argument("--readout", choices=("shared_mask", "fusion_zero", "aux_heads"), default="shared_mask")
    parser.add_argument("--reference-mode", choices=("online_u", "fixed"), default="online_u")
    parser.add_argument("--reference-audio", type=float)
    parser.add_argument("--reference-visual", type=float)
    parser.add_argument("--penalty-mode", choices=("positive_part_squared", "positive_part_linear", "lse"))
    parser.add_argument("--lse-mu", type=float)
    parser.add_argument("--unimodal-standalone", choices=("audio", "visual"))
    parser.add_argument("--standalone-head", choices=("free", "init_frozen"), default="free")
    add_schedule_arguments(parser)
    return parser.parse_args(argv)


def main(
    argv: Optional[Any] = None,
    *,
    _formal_selected_config: Optional[CREMADRunConfig] = None,
) -> int:
    args = parse_args(argv)
    if _formal_selected_config is None:
        config = scheduled_config(resolve_config(args), args)
    else:
        if args.rho_schedule is not None or args.rho_warmup or args.rho_max is not None or args.rho_reverse or args.variant != "reference":
            raise ValueError("formal selected config forbids schedule overrides")
        if args.comparison_batch is not None:
            _assert_fixed("comparison_batch", args.comparison_batch, _formal_selected_config.comparison_batch)
        if args.mode != _formal_selected_config.mode:
            raise ValueError("formal selected config mode differs from runner argv")
        forbidden = (
            args.epochs, args.EPOCHS, args.batch_size, args.batch_size_dash,
            args.seed, args.random_seed, args.methods, args.optim,
            args.learning_rate, args.normal_learning_rate, args.lr_theta, args.lr_theta_audio, args.lr_theta_visual,
            args.lr_shared, args.lr_s, args.lr_u_a, args.lr_u_v,
            args.rho_init, args.inner_steps, args.inner_steps_T,
        )
        if any(value is not None for value in forbidden):
            raise ValueError("formal selected config forbids runner hyperparameter overrides")
        if args.split_variant != _formal_selected_config.split_variant:
            raise ValueError("formal selected config split differs from runner argv")
        if args.reference_context_grad is not None or args.inner_selection is not None:
            raise ValueError("formal selected config forbids runner overrides")
        if (args.readout != "shared_mask" or args.reference_mode != "online_u" or args.standalone_head != "free"
                or any(v is not None for v in (args.penalty_mode, args.reference_audio, args.reference_visual, args.lse_mu, args.unimodal_standalone))):
            raise ValueError("formal selected config forbids ladder overrides")
        config = _formal_selected_config
    if args.final_test_only and config.unimodal_standalone:
        raise ValueError("standalone reference fitting has no Test evaluation in the ladder protocol")
    if args.final_test_only and args.resume != "best":
        raise ValueError("final test requires --resume best")
    if args.resume == "best" and not args.final_test_only:
        raise ValueError("best checkpoint may only be opened by --final-test-only")

    guard = EvaluationGuard.from_environment()
    if args.final_test_only and guard.phase != "final_test":
        raise ValueError("final test requires MMBL_EVALUATION_PHASE=final_test")
    if not args.final_test_only and guard.phase == "final_test":
        raise ValueError("final_test phase requires --final-test-only")

    if config.seed == 999:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")

    config_id = args.config_id or "{}_{}_epochs{}".format(
        config.mode, config.split_variant, config.epochs
    )
    task = CREMADV1Task(
        config=config,
        data_root=args.data_root,
        artifact_root=args.artifact_root,
        config_id=config_id,
        device=device,
        resume=args.resume is not None,
        preprocessed_cache_dir=args.preprocessed_cache_dir,
    )
    attach_schedule(task)
    run_dir = task.checkpoints.paths.run_dir
    persisted_config = {
        **config.to_dict(),
    }
    _write_config(run_dir / "config.json", persisted_config, resume=args.resume is not None)
    if args.resume is None:
        _write_config(run_dir / "manifest.json", {
            "command": [sys.executable, "-m", "run.cremad_simplified_mask_v1"] + list(sys.argv[1:] if argv is None else argv),
            "flags": {name: getattr(config, name) for name in (
                "readout", "reference_mode", "reference_audio", "reference_visual",
                "penalty_mode", "lse_mu", "unimodal_standalone", "standalone_head", "rho")},
        }, resume=False)
    metrics_path = run_dir / "metrics.jsonl"
    wandb_mode = args.wandb_mode or ("online" if args.wandb else "disabled")
    wandb_logger = WandbMetricsLogger(
        mode=wandb_mode,
        run_dir=run_dir,
        config={
            **persisted_config,
            "tracking_evaluation_phase": guard.phase,
            "tracking_config_id": config_id,
        },
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.wandb_run_name or config_id,
        group=args.wandb_group,
        tags=args.wandb_tags,
    )

    def emit(value: str) -> None:
        print(value, flush=True)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(value + "\n")
            handle.flush()
        wandb_logger.log_serialized_record(value)

    emit(
        json.dumps(
            {
                "kind": "run_start",
                "protocol_id": PROTOCOL_ID,
                "result_label": config.result_label,
                "claim_scope": CLAIM_SCOPE,
                "claim_text": CLAIM_TEXT,
                "config": persisted_config,
                "run_dir": str(run_dir),
                "preprocessed_cache_dir": args.preprocessed_cache_dir,
                "evaluation_phase": guard.phase,
                "test_loader_instantiated": False,
            },
            sort_keys=True,
        )
    )

    if guard.phase == "search":
        test_loader = guard.maybe_create_test_loader(task.make_test_loader)
        if test_loader is not None:
            raise AssertionError("search unexpectedly constructed CREMA-D test")
        emit(guard.search_attestation())
    elif guard.phase == "train":
        emit("[train-protocol] sealed_test_v1 test_loader_instantiated=0")

    if args.final_test_only:
        gate = FinalTestGate(
            run_dir=run_dir,
            run_identity=task.checkpoints.identity.to_dict(),
            checkpoint_path=task.checkpoints.paths.best_val_macro_f1,
            expected_metric_families={"split", "fused", "literal_zero", "learned_mask"}
            | ({"aux_heads"} if task.auxiliary_heads is not None else set()),
            expected_modalities={"audio", "visual"},
            descriptor={
                "protocol_id": PROTOCOL_ID,
                "result_label": config.result_label,
                "claim_scope": config.claim_scope,
            },
        )
        outcome = gate.evaluate_once(
            guard=guard,
            restore=lambda: task.restore("best", strict_cuda_rng=device.type == "cuda"),
            test_loader_factory=task.make_test_loader,
            evaluator=lambda test_loader: evaluate(
                task.model, test_loader, split="test", device=device, auxiliary_heads=task.auxiliary_heads
            ),
        )
        test_metrics = outcome.result["metrics"]
        emit(json.dumps({"kind": "final_test_checkpoint_load", **outcome.load_proof}, sort_keys=True))
        emit(json.dumps(outcome.result, sort_keys=True))
        emit(
            "[Final-Test]-Acc:{:.6f}-Acc_a:{:.6f}-Acc_v:{:.6f}-mF1:{:.6f}".format(
                test_metrics["fused"]["accuracy"],
                test_metrics["literal_zero"]["audio"]["accuracy"],
                test_metrics["literal_zero"]["visual"]["accuracy"],
                test_metrics["fused"]["macro_f1"],
            )
        )
        wandb_logger.finish()
        return 0

    start_epoch = 1
    global_step = 0
    if args.resume == "last":
        position = task.restore("last", strict_cuda_rng=device.type == "cuda")
        start_epoch = position.next_epoch
        global_step = position.global_step
        emit(
            json.dumps(
                {
                    "kind": "resume",
                    "checkpoint": position.checkpoint_path,
                    "saved_epoch": position.saved_epoch,
                    "next_epoch": position.next_epoch,
                    "global_step": global_step,
                },
                sort_keys=True,
            )
        )
    result = run_training(
        task,
        start_epoch=start_epoch,
        global_step=global_step,
        emit=emit, retain_epochs=args.retain_epochs,
    )
    seal_final_test_selection(run_dir, task.checkpoints, result["artifacts"])
    emit(json.dumps({"kind": "run_complete", **result}, sort_keys=True))
    wandb_logger.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
