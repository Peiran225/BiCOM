#!/usr/bin/env python3
"""Train one related-work baseline on a no-cross-attention bench.

Defaults to CREMA-D; ``--dataset kinetics`` switches the data binding, the
31-class heads and the IEMF31 optimizer defaults.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from dataloader.ravdess_v1 import SPLIT_VARIANTS as RAVDESS_SPLIT_VARIANTS

from experiment_runtime import (
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    EvaluationGuard,
    FinalTestGate,
    WandbMetricsLogger,
    seal_final_test_selection,
)
from tasks.cremad_baselines import (
    CREMAD_BINDING,
    CLAIM_SCOPE,
    CLAIM_TEXT,
    CREMADBaselineConfig,
    CREMADBaselineTask,
    METHODS,
    PROTOCOL_ID,
    RESULT_LABEL,
    build_full_version_model,
    evaluate,
    run_training,
)
from tasks.kinetics_sounds_iemf31_baselines import (
    KINETICS_BINDING,
    build_model as build_kinetics_model,
)
from tasks.ravdess_baselines import (
    RAVDESS_BINDING,
    build_model as build_ravdess_model,
)

from tasks.sequence_baselines import MOSI_BINDING, URFUNNY_BINDING, build_mosi, build_urfunny
from tasks.avmnist_baselines import AVMNIST_BINDING, build_model as build_avmnist

# Per-dataset binding, model factory and training defaults.
DATASETS = {
    "cremad": {
        "binding": CREMAD_BINDING,
        "builder": build_full_version_model,
        "data_root": "data/CREMAD",
        "artifact_root": "checkpoint/cremad_baselines/experiments",
        "epochs": 20,
        "optimizer": "adamw",
        "lr_theta": 3e-4,
        "lr_shared": 3e-5,
    },
    "kinetics": {
        "binding": KINETICS_BINDING,
        "builder": build_kinetics_model,
        "data_root": "data/KINETICS_SOUNDS",
        "artifact_root": "checkpoint/kinetics_sounds_iemf31_baselines/experiments",
        "epochs": 10,
        "optimizer": "sgd",
        "lr_theta": 1e-2,
        "lr_shared": 1e-3,
    },
    "ravdess": {
        "binding": RAVDESS_BINDING,
        "builder": build_ravdess_model,
        "data_root": "data/RAVDESS",
        "artifact_root": "checkpoint/ravdess_baselines/experiments",
        "epochs": 20,
        "optimizer": "adamw",
        "lr_theta": 3e-4,
        "lr_shared": 1e-3,
    },
}

for _key, _binding, _builder, _root in (
    ("mosi", MOSI_BINDING, build_mosi, "data/CMU_MOSI"),
    ("urfunny", URFUNNY_BINDING, build_urfunny, "data/URFUNNY"),
    ("avmnist", AVMNIST_BINDING, build_avmnist, "data/AVMNIST/avmnist"),
):
    DATASETS[_key] = dict(binding=_binding, builder=_builder, data_root=_root,
        artifact_root="checkpoint/" + _key + "_baselines/experiments",
        epochs=20, optimizer="adamw", lr_theta=3e-4, lr_shared=3e-5)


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
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="cremad")
    parser.add_argument("--split", default="primary",
                        choices=sorted({"primary", "actor_disjoint", *RAVDESS_SPLIT_VARIANTS}))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--config-id", default=None)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default=None)
    parser.add_argument("--lr-theta", type=float, default=None)
    parser.add_argument("--lr-shared", type=float, default=None)
    parser.add_argument("--lr-auxiliary", type=float, default=3e-5)

    parser.add_argument("--multiloss-lambda", type=float, default=1.0)
    parser.add_argument("--ogm-alpha", type=float, default=0.5)
    parser.add_argument("--agm-alpha", type=float, default=0.5)
    parser.add_argument("--modulation-end-epoch", type=int, default=20)
    parser.add_argument("--mlgm-alpha", type=float, default=1.0)
    parser.add_argument("--mlgm-beta-max", type=float, default=3.0)
    parser.add_argument("--mmpareto-gamma", type=float, default=1.5)
    parser.add_argument("--arl-gamma", type=float, default=4.0)
    parser.add_argument("--arl-temperature", type=float, default=8.0)
    parser.add_argument("--mimo-lambda", type=float, default=10.0)
    parser.add_argument("--mimo-mu", type=float, default=0.5)
    parser.add_argument("--mimo-references", type=json.loads, default=None)
    parser.add_argument("--mimo-reference-audio", type=float, default=0.0)
    parser.add_argument("--mimo-reference-visual", type=float, default=0.0)
    parser.add_argument("--mla-alpha", type=float, default=1e-2)
    parser.add_argument(
        "--unimodal-modality",
        choices=("audio", "visual", "text"),
        default="audio",
    )

    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preprocessed-cache-dir", default=None,
                        help="validated FP32 training inputs; validation/test use raw inputs")
    parser.add_argument("--resume", choices=("last", "best"), default=None)
    parser.add_argument("--final-test-only", action="store_true")

    wandb_toggle = parser.add_mutually_exclusive_group()
    wandb_toggle.add_argument("--wandb", dest="wandb", action="store_true")
    wandb_toggle.add_argument("--no-wandb", dest="wandb", action="store_false")
    parser.set_defaults(wandb=False)
    parser.add_argument(
        "--wandb-mode",
        choices=WandbMetricsLogger.MODES,
        default=None,
    )
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--wandb-entity", default=DEFAULT_WANDB_ENTITY)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-group", default="cremad_related_work_baselines")
    parser.add_argument("--wandb-tags", nargs="*", default=None)
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> CREMADBaselineConfig:
    spec = DATASETS[args.dataset]
    if args.dataset != "ravdess" and args.split not in ("primary", "actor_disjoint"):
        raise ValueError("RAVDESS actor resplits require --dataset ravdess")
    return CREMADBaselineConfig(
        method=args.method,
        dataset=args.dataset if args.dataset in ("mosi", "urfunny", "avmnist") else "cremad",
        split_variant=args.split,
        seed=args.seed,
        epochs=spec["epochs"] if args.epochs is None else args.epochs,
        optimizer=spec["optimizer"] if args.optimizer is None else args.optimizer,
        lr_theta=spec["lr_theta"] if args.lr_theta is None else args.lr_theta,
        lr_shared=spec["lr_shared"] if args.lr_shared is None else args.lr_shared,
        lr_auxiliary=args.lr_auxiliary,
        num_workers=args.num_workers,
        multiloss_lambda=args.multiloss_lambda,
        ogm_alpha=args.ogm_alpha,
        agm_alpha=args.agm_alpha,
        modulation_end_epoch=args.modulation_end_epoch,
        mlgm_alpha=args.mlgm_alpha,
        mlgm_beta_max=args.mlgm_beta_max,
        mmpareto_gamma=args.mmpareto_gamma,
        arl_gamma=args.arl_gamma,
        arl_temperature=args.arl_temperature,
        mimo_lambda=args.mimo_lambda,
        mimo_mu=args.mimo_mu,
        mimo_references=args.mimo_references,
        mimo_reference_audio=args.mimo_reference_audio,
        mimo_reference_visual=args.mimo_reference_visual,
        mla_alpha=args.mla_alpha,
        unimodal_modality=args.unimodal_modality,
    )


def default_config_id(config: CREMADBaselineConfig) -> str:
    parts = [config.method]
    if config.method == "multiloss":
        parts.append("lam{:g}".format(config.multiloss_lambda))
    elif config.method == "ogm_ge":
        parts.append("alpha{:g}".format(config.ogm_alpha))
    elif config.method == "agm":
        parts.append("alpha{:g}".format(config.agm_alpha))
    elif config.method == "mlgm":
        parts.append(
            "alpha{:g}_beta{:g}".format(config.mlgm_alpha, config.mlgm_beta_max)
        )
    elif config.method == "mmpareto":
        parts.append("gamma{:g}".format(config.mmpareto_gamma))
    elif config.method == "arl":
        parts.append(
            "gamma{:g}_T{:g}".format(config.arl_gamma, config.arl_temperature)
        )
    elif config.method == "mimo":
        parts.append("lam{:g}_mu{:g}".format(config.mimo_lambda, config.mimo_mu))
    elif config.method == "mla":
        parts.append("alpha{:g}".format(config.mla_alpha))
    elif config.method == "unimodal":
        parts.append(config.unimodal_modality)
    parts.append("seed{:d}".format(config.seed))
    return "_".join(parts)


def main(argv: Optional[Any] = None) -> int:
    args = parse_args(argv)
    if args.final_test_only and args.resume != "best":
        raise ValueError("final test requires --resume best")
    if args.resume == "best" and not args.final_test_only:
        raise ValueError("best checkpoint may only be opened by --final-test-only")

    guard = EvaluationGuard.from_environment()
    if args.final_test_only and guard.phase != "final_test":
        raise ValueError("final test requires MMBL_EVALUATION_PHASE=final_test")
    if not args.final_test_only and guard.phase == "final_test":
        raise ValueError("final_test phase requires --final-test-only")

    config = build_config(args)
    config_id = args.config_id or default_config_id(config)
    if config.seed == 999:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")

    spec = DATASETS[args.dataset]
    task = CREMADBaselineTask(
        config=config,
        data_root=args.data_root or spec["data_root"],
        artifact_root=args.artifact_root or spec["artifact_root"],
        config_id=config_id,
        device=device,
        resume=args.resume is not None,
        binding=spec["binding"],
        model_builder=spec["builder"],
        preprocessed_cache_dir=args.preprocessed_cache_dir,
    )
    run_dir = task.checkpoints.paths.run_dir
    persisted_config = config.to_dict()
    _write_config(
        run_dir / "config.json",
        persisted_config,
        resume=args.resume is not None,
    )
    metrics_path = run_dir / "metrics.jsonl"
    wandb_mode = (
        "disabled"
        if args.final_test_only
        else args.wandb_mode or ("online" if args.wandb else "disabled")
    )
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
        tags=(
            args.wandb_tags
            if args.wandb_tags is not None
            else (
                "CREMA-D",
                "related-work-baseline",
                "no-cross-attention",
                "method-" + config.method,
                "seed{:d}".format(config.seed),
            )
        ),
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
                "result_label": RESULT_LABEL,
                "claim_scope": CLAIM_SCOPE,
                "claim_text": CLAIM_TEXT,
                "config": persisted_config,
                "preprocessed_cache_dir": args.preprocessed_cache_dir,
                "run_dir": str(run_dir),
                "evaluation_phase": guard.phase,
                "test_loader_instantiated": False,
            },
            sort_keys=True,
        )
    )

    if args.final_test_only:
        gate = FinalTestGate(
            run_dir=run_dir,
            run_identity=task.checkpoints.identity.to_dict(),
            checkpoint_path=task.checkpoints.paths.best_val_macro_f1,
            expected_metric_families={
                "split",
                "fused",
                "modalities",
                "modalities_shared_head",
            },
            expected_modalities=set(task.model.modality_names),
            descriptor={
                "protocol_id": PROTOCOL_ID,
                "result_label": RESULT_LABEL,
                "claim_scope": CLAIM_SCOPE,
            },
            metric_contract="fused_only",
        )
        outcome = gate.evaluate_once(
            guard=guard,
            restore=lambda: task.restore(
                "best", strict_cuda_rng=device.type == "cuda"
            ),
            test_loader_factory=task.make_test_loader,
            evaluator=lambda test_loader: evaluate(
                task.model,
                task.auxiliary,
                test_loader,
                split="test",
                device=device,
                method=config.method,
                labels=task.labels,
            ),
        )
        test_metrics = outcome.result["metrics"]
        emit(
            json.dumps(
                {"kind": "final_test_checkpoint_load", **outcome.load_proof},
                sort_keys=True,
            )
        )
        emit(json.dumps(outcome.result, sort_keys=True))
        emit(
            "[Final-Test]-{}-Acc:{:.6f}-mF1:{:.6f}-Acc_a:{:.6f}-Acc_v:{:.6f}".format(
                config.method,
                test_metrics["fused"]["accuracy"],
                test_metrics["fused"]["macro_f1"],
                test_metrics["modalities"].get("audio", {}).get("accuracy", 0.0),
                test_metrics["modalities"].get("visual", {}).get("accuracy", 0.0),
            )
        )
        wandb_logger.finish()
        return 0

    if guard.phase == "search":
        emit(guard.search_attestation())
    else:
        emit("[train-protocol] sealed_test_v1 test_loader_instantiated=0")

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
        emit=emit,
    )
    seal_final_test_selection(run_dir, task.checkpoints, result["artifacts"])
    emit(json.dumps({"kind": "run_complete", **result}, sort_keys=True))
    wandb_logger.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
