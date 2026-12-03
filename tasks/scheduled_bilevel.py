"""Optional A/V schedules without experiment-directory dependencies."""
from dataclasses import dataclass, fields

from tasks.bilevel_schedules import validate, variant_sequence
from tasks.cremad_simplified_mask_v1 import CREMADRunConfig
from tasks.kinetics_sounds_iemf31_simplified_mask_v1 import KineticsSoundsIEMF31RunConfig


class ScheduleConfig:
    def __post_init__(self):
        super().__post_init__()
        if self.mode != "fair_tuned" or self.method != "BiLevel":
            raise ValueError("Schedules require fair_tuned BiLevel")
        if self.reference_mode != "online_u" or self.unimodal_standalone is not None:
            raise ValueError("Schedules require online auxiliary encoders")
        if self.penalty_mode != "positive_part_squared":
            raise ValueError("Schedules start from the squared-penalty configuration")
        validate(vars(self))
        if self.variant not in ("reference", "linear_then_squared", "ramp_inner_T", "visual_early"):
            raise ValueError("Unknown schedule variant")
        if self.rho_reverse and self.variant != "reference":
            raise ValueError("Variant schedules use forward progress")


@dataclass(frozen=True)
class ScheduledCREMADConfig(ScheduleConfig, CREMADRunConfig):
    rho_schedule: str = "constant"
    rho_warmup: float = 0.0
    rho_max: float = 1.0
    rho_reverse: bool = False
    variant: str = "reference"


@dataclass(frozen=True)
class ScheduledKineticsConfig(ScheduleConfig, KineticsSoundsIEMF31RunConfig):
    rho_schedule: str = "constant"
    rho_warmup: float = 0.0
    rho_max: float = 1.0
    rho_reverse: bool = False
    variant: str = "reference"


def add_schedule_arguments(parser):
    parser.add_argument("--rho-schedule", choices=("constant", "S1", "S2", "S3"))
    parser.add_argument("--rho-warmup", type=float, default=0.0)
    parser.add_argument("--rho-max", type=float)
    parser.add_argument("--rho-reverse", action="store_true")
    parser.add_argument("--variant", default="reference",
                        choices=("reference", "linear_then_squared", "ramp_inner_T", "visual_early"))


def scheduled_config(config, args):
    if args.rho_schedule is None:
        if args.rho_warmup or args.rho_max is not None or args.rho_reverse or args.variant != "reference":
            raise ValueError("Schedule options require --rho-schedule")
        return config
    cls = ScheduledKineticsConfig if isinstance(config, KineticsSoundsIEMF31RunConfig) else ScheduledCREMADConfig
    values = {f.name: getattr(config, f.name) for f in fields(config)}
    values.update(rho_schedule=args.rho_schedule, rho_warmup=args.rho_warmup,
                  rho_max=config.rho if args.rho_max is None else args.rho_max,
                  rho_reverse=args.rho_reverse, variant=args.variant)
    return cls(**values)


def attach_schedule(task):
    """Use the checkpointed outer iteration, so resumed runs keep phase boundaries."""
    if not isinstance(task.config, ScheduleConfig):
        return
    task.engine.step_schedule = variant_sequence(
        vars(task.config), task.config.epochs * len(task.train_loader))
