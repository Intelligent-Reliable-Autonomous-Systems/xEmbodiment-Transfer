"""convert_frame.py.

Write robot-base-frame copies of camera-frame perception results already on disk (made by
``track_human_demo.py``), without running any model or server. Per episode, the camera pose in the
robot base frame is estimated from an AprilTag in the first frames of the raw episode, then::

    <dataset>/camera_pose/episode_XXXXXX.json        T_B_C, T_C_tag, detection stats
    <dataset>/camera_pose/episode_XXXXXX.png         frame 0 with the tag and robot base axes drawn
    <dataset>/6d_pose/robot_episode_XXXXXX.npz       from 6d_pose/camera_episode_XXXXXX.npz
    <dataset>/hand_pose/robot_episode_XXXXXX.npz     from hand_pose/camera_episode_XXXXXX.npz

Robot-frame files keep the camera-frame array names (``T_C_O``, ``keypoints_3d``, ...) with
``frame="robot"`` and ``T_B_C`` stored alongside.

Examples::

    python scripts/perception/convert_frame.py --dataset _data/human_demo
    python scripts/perception/convert_frame.py --dataset _data/human_demo --episodes 0 1 --stages hand
      --tag-id 3 --tag-size 0.08

Written by Will Solow, 2026.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from track_human_demo import add_apriltag_args, apriltag_cfg_from_args

from kinova_lfd.data_collection.human_demo.perception.apriltag import (
    CONVERTIBLE,
    AprilTagEstimator,
    calibrate_episode,
    convert_episode,
)
from kinova_lfd.data_collection.human_demo.perception.episode_io import HAND_DIR, POSE_DIR, list_episodes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert camera-frame perception results to the robot base frame.")
    parser.add_argument("--dataset", type=str, nargs="+", required=True, help="Dataset root(s), e.g. _data/human_demo.")
    parser.add_argument("--episodes", type=int, nargs="*", default=None, help="Episode indices (default: all).")
    parser.add_argument(
        "--stages", type=str, nargs="+", default=list(CONVERTIBLE), choices=CONVERTIBLE, help="Results to convert."
    )
    add_apriltag_args(parser, robot_frame_flag=False)
    return parser


def update_meta(path: Path, cfg_dict: dict) -> None:
    """Record the robot-frame files and tag config in an existing ``meta.json``."""
    if not path.exists():
        return
    meta = json.loads(path.read_text())
    meta["files"] = {
        "camera_episode_XXXXXX.npz": "camera frame",
        "robot_episode_XXXXXX.npz": "robot base frame (T_B_C stored in the file)",
    }
    meta["apriltag"] = cfg_dict
    path.write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stages = tuple(s for s in CONVERTIBLE if s in args.stages)
    estimator = AprilTagEstimator(apriltag_cfg_from_args(args))
    failed = 0
    for root in map(Path, args.dataset):
        converted: set[str] = set()
        available = list_episodes(root)
        selected = available if args.episodes is None else [e for e in args.episodes if e in available]
        missing = [] if args.episodes is None else sorted(set(args.episodes) - set(available))
        if missing:
            print(f"[Convert] {root}: no raw folder for episodes {missing}; skipping them.")
        for ep in selected:
            print(f"[Convert] `{root}` Episode {ep} ...")
            try:
                print(f"  camera_pose: {calibrate_episode(estimator, root, ep)}")
            except RuntimeError as exc:
                print(f"  FAILED: {exc}")
                failed += 1
                continue
            written = convert_episode(estimator, root, ep, stages)
            converted.update(written)
            if not written:
                print(f"  nothing to convert (no camera-frame results for {list(stages)})")
            for stage, path in written.items():
                print(f"  robot frame ({stage}): {path}")
        cfg_dict = asdict(estimator.cfg)
        if "pose" in converted:
            update_meta(root / POSE_DIR / "meta.json", cfg_dict)
        if "hand" in converted:
            update_meta(root / HAND_DIR / "meta.json", cfg_dict)
    if failed:
        print(f"[Convert] {failed} episode(s) failed AprilTag calibration.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
