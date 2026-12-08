r"""immimic_train_diffusion.py.

Co-train a LeRobot Diffusion Policy on robot + human demonstrations with ImMimic
(DTW human<->robot mapping + latent/action MixUp). See kinova_lfd/imitation/immimic/ImMimic.md.

Both datasets live under ``_data/``. The robot dataset is a ``record_gen3.py`` recording; the human
dataset is a ``record_human_demo.py`` recording processed with
``track_human_demo.py --stages hand`` and calibrated to the robot base frame (camera_pose/).
Policy inputs/outputs use a shared space: EE position + rot6d + gripper (10-d).

Example::

    PYTHONPATH=lerobot/src:$PYTHONPATH python scripts/imitation/immimic_train_diffusion.py \\
      --robot-dataset gen3_pick_pink_block --human-dataset human_pick_pink_block \\
      --cameras tabletop --mapping action --batch-size 32

    # check data, DTW mapping and one training batch without training
    python scripts/imitation/immimic_train_diffusion.py --robot-dataset immimic_dummy_robot \\
      --human-dataset human_demo --validate-only --device cpu --num-workers 0

    # ablations: plain co-training (no MixUp), robot only
    ... --no-mixup
    ... --human-dataset none

Written by Will Solow, 2026.
"""

import argparse
import sys
from pathlib import Path

from kinova_lfd.baselines.immimic import ImMimicTrainConfig, MixupSchedule, RetargetConfig, train


def _stride(value: str) -> float | str:
    if value in ("dtw", "fps"):
        return value
    return float(value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ImMimic co-training of a LeRobot Diffusion Policy (robot + human).")
    p.add_argument("--robot-dataset", required=True, help="Robot dataset name under _data/ or path.")
    p.add_argument(
        "--human-dataset", default=None, help="Human dataset name under _data/ or path ('none' = robot only)."
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", default=None, help="Default: outputs/train/immimic_<robot>_<human>.")
    p.add_argument(
        "--cameras",
        nargs="+",
        default=["tabletop"],
        help="Policy cameras (short names). Human demos only have tabletop; others are zero-filled.",
    )
    p.add_argument("--resize-h", type=int, default=96)
    p.add_argument("--resize-w", type=int, default=128)
    p.add_argument("--robot-episodes", type=int, nargs="+", default=None)
    p.add_argument("--human-episodes", type=int, nargs="+", default=None)

    g = p.add_argument_group("horizons / strides")
    g.add_argument("--n-obs-steps", type=int, default=2)
    g.add_argument("--horizon", type=int, default=16)
    g.add_argument("--n-action-steps", type=int, default=8)
    g.add_argument("--robot-stride", type=float, default=1.0, help="Robot frames per policy step.")
    g.add_argument(
        "--human-stride",
        type=_stride,
        default="dtw",
        help="Human frames per policy step: a number, 'dtw' (default; same task progress per step "
        "as the robot, from the DTW path slope, like ImMimic's resampling) or 'fps' "
        "(same wall-clock time per step).",
    )

    g = p.add_argument_group("DTW mapping")
    g.add_argument("--mapping", default="action", help="'action', 'visual', or path to an existing mapping JSON.")
    g.add_argument("--dtw-top-k", type=int, default=None, help="Keep the k closest robot episodes per human episode.")
    g.add_argument("--dtw-gripper-weight", type=float, default=0.0)
    g.add_argument("--dtw-rotation-weight", type=float, default=0.0)
    g.add_argument("--dtw-camera", default="tabletop", help="Camera for --mapping visual.")

    g = p.add_argument_group("MixUp")
    g.add_argument("--no-mixup", action="store_true", help="Plain co-training (no DTW pairing / MixUp).")
    g.add_argument("--mixup-schedule", choices=("linear", "constant", "beta"), default="linear")
    g.add_argument("--mixup-start", type=float, default=1.0, help="Weight on the human sample at step 0.")
    g.add_argument("--mixup-end", type=float, default=0.0, help="Weight on the human sample after annealing.")
    g.add_argument("--mixup-anneal-steps", type=int, default=None, help="Default: all training steps.")
    g.add_argument("--mixup-beta", type=float, default=0.4, help="Beta(a, a) parameter for --mixup-schedule beta.")
    g.add_argument("--human-weight", type=float, default=1.0)
    g.add_argument("--stats-from", choices=("both", "robot"), default="both")

    g = p.add_argument_group("human retargeting")
    g.add_argument("--hand", choices=("auto", "left", "right"), default="auto")
    g.add_argument("--gripper-open-m", type=float, default=0.08)
    g.add_argument("--gripper-closed-m", type=float, default=0.045)
    g.add_argument(
        "--hand-rot-offset",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        help="Rotation vector (rad) from the hand frame to the Gen3 tool frame.",
    )

    g = p.add_argument_group("optimization")
    g.add_argument("--steps", type=int, default=100_000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--num-workers", type=int, default=4)
    g.add_argument("--seed", type=int, default=1000)
    g.add_argument("--log-freq", type=int, default=100)
    g.add_argument("--save-freq", type=int, default=10_000)
    g.add_argument("--crop-ratio", type=float, default=1.0, help="LeRobot random-crop ratio (1.0 = off).")
    g.add_argument("--validate-only", action="store_true", help="Build everything and run one batch, no training.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    human = None if args.human_dataset in (None, "none") else args.human_dataset
    output_dir = args.output_dir or str(
        Path("outputs/train") / f"immimic_{Path(args.robot_dataset).name}_{Path(human).name if human else 'robotonly'}"
    )
    cfg = ImMimicTrainConfig(
        robot_dataset=args.robot_dataset,
        human_dataset=human,
        output_dir=output_dir,
        device=args.device,
        cameras=args.cameras,
        image_shape=(args.resize_h, args.resize_w),
        n_obs_steps=args.n_obs_steps,
        horizon=args.horizon,
        n_action_steps=args.n_action_steps,
        robot_stride=args.robot_stride,
        human_stride=args.human_stride,
        mapping=args.mapping,
        dtw_top_k=args.dtw_top_k,
        dtw_gripper_weight=args.dtw_gripper_weight,
        dtw_rotation_weight=args.dtw_rotation_weight,
        dtw_camera=args.dtw_camera,
        mixup=not args.no_mixup,
        mixup_schedule=MixupSchedule(
            mode=args.mixup_schedule,
            start=args.mixup_start,
            end=args.mixup_end,
            anneal_steps=args.mixup_anneal_steps or args.steps,
            beta_a=args.mixup_beta,
        ),
        human_weight=args.human_weight,
        stats_from=args.stats_from,
        retarget=RetargetConfig(
            hand=args.hand,
            open_m=args.gripper_open_m,
            closed_m=args.gripper_closed_m,
            rotation_offset_rotvec=tuple(args.hand_rot_offset),
        ),
        robot_episodes=args.robot_episodes,
        human_episodes=args.human_episodes,
        steps=args.steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        policy_overrides={"crop_ratio": args.crop_ratio},
    )
    pretrained = train(cfg, validate_only=args.validate_only)
    if pretrained is not None:
        print(f"Done. Final checkpoint: {pretrained.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
