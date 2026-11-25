"""track_human_demo.py.

Run perception on human demonstration episodes recorded with ``scripts/record/record_human_demo.py``:
object segmentation (SAM3, text prompts), 6D object pose (FoundationPose), and hand pose (HaMeR,
MANO). Pick any subset with ``--stages`` (default: all three). Outputs go next to each dataset's
``raw/`` folder::

    <dataset>/segmentation/episode_XXXXXX.npz        masks, boxes, scores per object
    <dataset>/6d_pose/camera_episode_XXXXXX.npz      T_C_O (camera frame), valid, registered, scores
    <dataset>/6d_pose/meta.json                      objects + object configs
    <dataset>/hand_pose/camera_episode_XXXXXX.npz    MANO params, keypoints (camera frame), boxes per hand
    <dataset>/hand_pose/meta.json                    hand config
    <dataset>/overlay/episode_XXXXXX_objects.mp4     object check video   (object stages)
    <dataset>/overlay/episode_XXXXXX_hands.mp4       hand check video     (hand stage: MANO mesh, skeleton, palm axes)
    <dataset>/overlay/episode_XXXXXX_combined.mp4    both overlays        (object + hand stages)

With ``--robot-frame``, the camera is located in the robot base frame from an AprilTag seen in the
first 30 frames of each episode, and robot-frame copies are written as well (same array names, with
``frame="robot"`` and ``T_B_C`` in the file)::

    <dataset>/camera_pose/episode_XXXXXX.json        T_B_C, T_C_tag, detection stats
    <dataset>/camera_pose/episode_XXXXXX.png         frame 0 with the tag and robot base axes drawn
    <dataset>/6d_pose/robot_episode_XXXXXX.npz       T_C_O holds T_B_O (robot base frame)
    <dataset>/hand_pose/robot_episode_XXXXXX.npz     MANO root + keypoints_3d in the robot base frame

``scripts/perception/convert_frame.py`` makes the robot-frame files from camera-frame results already
on disk, without running the models.

Start the model servers for the stages you run first (each keeps its weights on the GPU)::

    python -m kinova_lfd.data_collection.human_demo.perception.segmentation.sam3 --port 8001
    python -m kinova_lfd.data_collection.human_demo.perception.pose.foundationpose --port 8002
    python -m kinova_lfd.data_collection.human_demo.perception.hand.hamer --port 8003 --detector yolov8

Examples::

    # everything
    PYTHONPATH=lerobot/src:$PYTHONPATH python scripts/perception/track_human_demo.py
      --dataset _data/human_demo --episodes 0 1
    # hands only
    python scripts/perception/track_human_demo.py --dataset _data/human_demo --stages hand --no-overlay
    # everything, also in the robot base frame (AprilTag id 1, 36h11, 100 mm)
    python scripts/perception/track_human_demo.py --dataset _data/human_demo --robot-frame
    # object segmentation + hands (no 6D pose)
    python scripts/perception/track_human_demo.py --dataset _data/human_demo --stages segmentation hand

Written by Will Solow, 2026.
"""

import argparse
import sys

from kinova_lfd.data_collection.human_demo.perception import STAGES, PerceptionCfg, PerceptionPipeline
from kinova_lfd.data_collection.human_demo.perception.apriltag import AprilTagCfg
from kinova_lfd.data_collection.human_demo.perception.apriltag.estimator import DEFAULT_BASE_OFFSET
from kinova_lfd.data_collection.human_demo.perception.hand import HamerCfg
from kinova_lfd.data_collection.human_demo.perception.pipeline import OBJECT_STAGES
from kinova_lfd.data_collection.human_demo.perception.pose import FoundationPoseCfg
from kinova_lfd.data_collection.human_demo.perception.segmentation import Sam3Cfg
from kinova_lfd.data_collection.human_demo.perception.types import load_object_specs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track objects and hands in human demonstration datasets.")
    parser.add_argument("--dataset", type=str, nargs="+", required=True, help="Dataset root(s), e.g. _data/human_demo.")
    parser.add_argument("--episodes", type=int, nargs="*", default=None, help="Episode indices (default: all).")
    parser.add_argument("--stages", type=str, nargs="+", default=list(STAGES), choices=STAGES, help="Stages to run.")
    parser.add_argument(
        "--objects",
        type=str,
        default="objects.yaml",
        help="Objects YAML file (used by the segmentation / pose stages).",
    )
    parser.add_argument(
        "--overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write check videos to <dataset>/overlay/ per episode.",
    )
    add_apriltag_args(parser)
    hand_overlay = parser.add_argument_group("hand overlay")
    for name, what in (
        ("mesh", "the shaded MANO mesh"),
        ("skeleton", "the 21-joint skeleton"),
        ("palm-axes", "the palm 6D pose axes"),
    ):
        hand_overlay.add_argument(
            f"--hand-{name}", action=argparse.BooleanOptionalAction, default=True, help=f"Draw {what} of each hand."
        )
    hand_overlay.add_argument("--hand-palm-axis-len", type=float, default=0.05, help="Palm axis length (m).")
    return parser


def add_apriltag_args(parser: argparse.ArgumentParser, robot_frame_flag: bool = True) -> None:
    """AprilTag / robot-frame arguments (shared with ``convert_frame.py``)."""
    group = parser.add_argument_group("robot frame (AprilTag)")
    if robot_frame_flag:
        group.add_argument(
            "--robot-frame",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Also save pose / hand results in the robot base frame (robot_episode_XXXXXX.npz).",
        )
    group.add_argument("--tag-id", type=int, default=1, help="AprilTag id.")
    group.add_argument("--tag-family", type=str, default="tag36h11", help="AprilTag family.")
    group.add_argument("--tag-size", type=float, default=0.100, help="AprilTag black-square edge length (m).")
    group.add_argument(
        "--base-offset",
        type=float,
        nargs=7,
        default=list(DEFAULT_BASE_OFFSET),
        metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"),
        help="Tag pose in the robot base frame: x y z (m) qx qy qz qw.",
    )
    group.add_argument("--tag-frames", type=int, default=30, help="Estimate the camera pose from the first N frames.")


def apriltag_cfg_from_args(args: argparse.Namespace) -> AprilTagCfg:
    return AprilTagCfg(
        tag_id=args.tag_id,
        family=args.tag_family,
        tag_size_m=args.tag_size,
        base_offset=tuple(args.base_offset),
        num_frames=args.tag_frames,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stages = tuple(s for s in STAGES if s in args.stages)  # canonical order, no duplicates
    cfg = PerceptionCfg(
        stages=stages,
        objects=load_object_specs(args.objects) if any(s in stages for s in OBJECT_STAGES) else [],
        segmenter=Sam3Cfg(),
        pose=FoundationPoseCfg(),
        hand=HamerCfg(),
        save_overlay=args.overlay,
        hand_draw_mesh=args.hand_mesh,
        hand_draw_skeleton=args.hand_skeleton,
        hand_draw_palm_axes=args.hand_palm_axes,
        hand_palm_axis_len=args.hand_palm_axis_len,
        frame="robot" if args.robot_frame else "camera",
        apriltag=apriltag_cfg_from_args(args),
    )
    PerceptionPipeline(cfg).run(args.dataset, args.episodes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
