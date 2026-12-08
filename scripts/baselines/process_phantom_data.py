r"""process_phantom_data.py.

Phantom data editing: turn a human-demo LeRobot dataset under ``_data/`` into a Kinova Gen3 robot dataset under
``_phantom_data/``. The human arm is painted out of every frame, a Gen3 + Robotiq 2F-85 is rendered at the
retargeted hand pose from the calibrated camera, and the episode is written with the ``record_gen3.py`` /
``mj_gen3`` features (``observation.images.tabletop``, ``observation.state``, TWIST_TCP ``action``).

Needs the human-demo perception outputs: ``hand_pose/`` (``scripts/perception/track_human_demo.py --stages hand``)
and ``camera_pose/`` (AprilTag ``T_B_C``). ``segmentation/`` object masks are used when present.

Example::

    python scripts/imitation/process_phantom_data.py --dataset human_demo --overwrite

    # SAM3 arm masks (start ``sam3_server`` first) and depth-aligned hand keypoints
    python scripts/imitation/process_phantom_data.py --dataset human_demo --arm-mask sam3 --depth-align

Then train on the overlay camera::

    python scripts/imitation/train_diffusion.py --dataset _phantom_data/human_demo --cameras tabletop

See ``kinova_lfd/imitation/phantom/PHANTOM.md`` for the port details.

Written by Will Solow, 2026.
"""

import argparse
import logging
import sys
from pathlib import Path

from kinova_lfd.baselines.phantom import PhantomConfig, process_dataset
from kinova_lfd.imitation.dataset import resolve_local_dataset

OUTPUT_ROOT = Path("_phantom_data")


def build_parser() -> argparse.ArgumentParser:
    d = PhantomConfig()
    p = argparse.ArgumentParser(description="Phantom: convert a human-demo dataset into a Gen3 robot dataset.")
    p.add_argument("--dataset", required=True, help="Human-demo dataset name under _data/ or a LeRobot root path.")
    p.add_argument("--output-name", default=None, help="Output folder under _phantom_data/ (default: same name).")
    p.add_argument("--output-root", default=str(OUTPUT_ROOT), help="Root for processed datasets.")
    p.add_argument("--episodes", type=int, nargs="+", default=None, help="Episode indices (default: all).")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output dataset.")

    g = p.add_argument_group("hand / action")
    g.add_argument("--hand", choices=("auto", "left", "right"), default=d.hand)
    g.add_argument("--unconstrained-hand", action="store_true", help="Masquerade HandModel instead of Phantom's.")
    g.add_argument(
        "--orientation",
        choices=("hand", "topdown"),
        default=d.orientation,
        help="hand: copy the hand orientation (phantom); topdown: vertical approach, yaw from the hand.",
    )
    g.add_argument("--gap-fill", choices=("linear", "hold"), default=d.gap_fill)
    g.add_argument("--depth-align", action="store_true", help="Align HaMeR keypoints to the depth (phantom hand3d).")
    g.add_argument("--no-smooth", action="store_true", help="Skip GP / SLERP smoothing.")
    g.add_argument("--gripper-close-frac", type=float, default=d.gripper_close_frac)

    g = p.add_argument_group("arm removal")
    g.add_argument("--arm-mask", choices=("auto", "sam3", "depth"), default=d.arm_mask)
    g.add_argument("--sam3-url", default=d.sam3_url)
    g.add_argument("--arm-prompt", default=d.arm_prompt)
    g.add_argument("--mask-dilate-px", type=int, default=d.mask_dilate_px)
    g.add_argument("--inpaint", choices=("temporal", "telea"), default=d.inpaint)

    g = p.add_argument_group("robot overlay")
    g.add_argument("--no-depth-overlay", action="store_true", help="Ignore real depth when compositing the robot.")
    g.add_argument("--tracking-error-threshold", type=float, default=d.tracking_error_threshold_m)
    g.add_argument("--no-debug", action="store_true", help="Do not write masks / videos under <out>/phantom/.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    _, src_root = resolve_local_dataset(args.dataset)
    out_root = Path(args.output_root) / (args.output_name or src_root.name)
    cfg = PhantomConfig(
        hand=args.hand,
        constrained_hand=not args.unconstrained_hand,
        orientation=args.orientation,
        gap_fill=args.gap_fill,
        depth_align=args.depth_align,
        smooth=not args.no_smooth,
        gripper_close_frac=args.gripper_close_frac,
        arm_mask=args.arm_mask,
        sam3_url=args.sam3_url,
        arm_prompt=args.arm_prompt,
        mask_dilate_px=args.mask_dilate_px,
        inpaint=args.inpaint,
        depth_overlay=not args.no_depth_overlay,
        tracking_error_threshold_m=args.tracking_error_threshold,
        save_debug=not args.no_debug,
    )
    print(f"Phantom: {src_root} -> {out_root}")
    try:
        reports = process_dataset(src_root, out_root, cfg, episodes=args.episodes, overwrite=args.overwrite)
    except FileExistsError as exc:
        print(exc)
        return 1

    print("\nEpisodes:")
    for r in reports:
        if r.error:
            print(f"  {r.episode_index:4d}  SKIPPED: {r.error}")
            continue
        print(
            f"  {r.episode_index:4d}  {r.hand:5s} frames {r.output_frames:4d}/{r.source_frames:<4d} "
            f"(from {r.first_frame}, detected {r.detected_frames})  arm mask: {r.arm_mask_method}  "
            f"closed: {r.closed_frames}  "
            f"IK err mean/max: {r.ik_pos_err_mean * 1e3:.1f}/{r.ik_pos_err_max * 1e3:.1f} mm  "
            f"invalid: {len(r.invalid_frames)}  ({r.seconds:.0f}s)"
        )
    ok = sum(not r.error for r in reports)
    print(f"\nWrote {ok} episode(s) to {out_root.resolve()}")
    if cfg.save_debug:
        print(f"Debug videos / report: {(out_root / 'phantom').resolve()}")
    print(f"Train with:\n  python scripts/imitation/train_diffusion.py --dataset {out_root} --cameras tabletop")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
