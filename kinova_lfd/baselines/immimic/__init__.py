"""ImMimic co-training (human + robot demos) on top of LeRobot's Diffusion Policy.

See ``ImMimic.md`` in this folder for the map of the original ImMimic-CoRL2025 code and the
port decisions.
"""

from .cotrain import MixupSchedule, compute_stats, cotrain_loss, make_policy_config
from .dataset import HumanPairedDataset, TrajectoryWindowDataset, WindowConfig
from .dtw import DTWResult, action_features, build_mapping, dtw
from .human_retarget import RetargetConfig, retarget_episode
from .train import ImMimicTrainConfig, prepare, save_checkpoint, train
from .trajectories import (
    POSE_DIM,
    POSE_NAMES,
    Trajectory,
    load_human_trajectories,
    load_robot_trajectories,
    pose_to_pos_quat_gripper,
    state_action_from_poses,
)

__all__ = [
    "POSE_DIM",
    "POSE_NAMES",
    "DTWResult",
    "HumanPairedDataset",
    "ImMimicTrainConfig",
    "MixupSchedule",
    "RetargetConfig",
    "Trajectory",
    "TrajectoryWindowDataset",
    "WindowConfig",
    "action_features",
    "build_mapping",
    "compute_stats",
    "cotrain_loss",
    "dtw",
    "load_human_trajectories",
    "load_robot_trajectories",
    "make_policy_config",
    "pose_to_pos_quat_gripper",
    "prepare",
    "retarget_episode",
    "save_checkpoint",
    "state_action_from_poses",
    "train",
]
