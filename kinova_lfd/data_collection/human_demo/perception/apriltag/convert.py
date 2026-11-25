"""Write robot-frame copies of an episode's camera-frame perception results.

Used by :class:`~kinova_lfd.data_collection.human_demo.perception.PerceptionPipeline` (``frame="robot"``)
after the model stages, and by ``scripts/perception/convert_frame.py`` on results already on disk::

    <root>/camera_pose/episode_XXXXXX.json        T_B_C, T_C_tag, tag config, detection stats
    <root>/camera_pose/episode_XXXXXX.png         frame 0 with the tag and robot base axes (check image)
    <root>/6d_pose/robot_episode_XXXXXX.npz       from 6d_pose/camera_episode_XXXXXX.npz
    <root>/hand_pose/robot_episode_XXXXXX.npz     from hand_pose/camera_episode_XXXXXX.npz

Written by Will Solow, 2026.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from kinova_lfd.data_collection.human_demo.perception.apriltag.estimator import AprilTagEstimator
from kinova_lfd.data_collection.human_demo.perception.episode_io import (
    RawEpisode,
    camera_pose_path,
    hand_path,
    pose_path,
    raw_episode_dir,
)
from kinova_lfd.data_collection.human_demo.perception.types import HandResult, PoseResult

CONVERTIBLE = ("pose", "hand")
"""Stages whose results have a robot-frame version."""


def calibrate_episode(estimator: AprilTagEstimator, root: Path, episode_index: int) -> dict[str, Any]:
    """Estimate ``T_B_C`` for one episode, save it (json + check image), and return a summary."""
    episode = RawEpisode(raw_episode_dir(root, episode_index))
    T_B_C = estimator.estimate_camera_pose(episode)
    assert estimator.T_C_tag is not None
    out = camera_pose_path(root, episode_index)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "T_B_C": T_B_C.tolist(),
                "T_C_tag": estimator.T_C_tag.tolist(),
                "apriltag": asdict(estimator.cfg),
                "stats": estimator.stats,
            },
            indent=2,
        )
    )
    estimator.draw_check_image(episode, out.with_suffix(".png"))
    return {"camera_pose": str(out), **estimator.stats}


def convert_episode(
    estimator: AprilTagEstimator,
    root: Path,
    episode_index: int,
    stages: tuple[str, ...] = CONVERTIBLE,
    T_B_C: np.ndarray | None = None,
) -> dict[str, str]:
    """Write the robot-frame file for each of ``stages`` whose camera-frame file exists.

    Uses ``T_B_C`` if given, else the estimator's last :meth:`~AprilTagEstimator.estimate_camera_pose`.
    Returns ``{stage: robot_path}`` for the files written.
    """
    written: dict[str, str] = {}
    if "pose" in stages:
        src = pose_path(root, episode_index, "camera")
        if src.exists():
            dst = pose_path(root, episode_index, "robot")
            estimator.transform_pose_result(PoseResult.load(src), T_B_C).save(dst)
            written["pose"] = str(dst)
    if "hand" in stages:
        src = hand_path(root, episode_index, "camera")
        if src.exists():
            dst = hand_path(root, episode_index, "robot")
            estimator.transform_hand_result(HandResult.load(src), T_B_C).save(dst)
            written["hand"] = str(dst)
    return written
