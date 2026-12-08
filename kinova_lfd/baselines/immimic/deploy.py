"""Run ImMimic checkpoints on the Gen3 (MuJoCo or Kortex) through the TCP-twist interface.

An ImMimic policy predicts absolute EE poses in the robot base frame (``[x, y, z, r6d(6), gripper]``,
see :mod:`.action_space`). The Gen3 backends are driven with ``ActionSpec.TWIST_TCP``: a twist in
the **tool frame** (Kortex sends ``CARTESIAN_REFERENCE_FRAME_TOOL``; the MuJoCo differential IK
rotates the twist by the tool orientation). :class:`PoseToTwist` closes the loop on the measured
tool pose every control step:

    e_p = p* - p,   e_R = rotvec(R* R^T)            (base frame)
    v = gain * e_p / dt,   w = gain * e_R / dt      (clipped to max speeds)
    twist = [R^T v, R^T w, gripper*]                (tool frame)

:func:`build_immimic_batch` builds the policy observation from a ``Gen3LfDRobot`` observation the
same way the training windows were built (state = current pose + last gripper command; images
resized with the same ``interpolate`` call as :mod:`.dataset`).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from kinova_lfd.baselines.immimic.action_space import EE_POSE_KEYS, POSE_DIM, make_pose, rot6d_to_matrix

IMMIMIC_CONFIG = "immimic_config.json"
_IMAGE_PREFIX = "observation.images."


def is_immimic_checkpoint(pretrained_dir: Path | str) -> bool:
    return (Path(pretrained_dir) / IMMIMIC_CONFIG).is_file()


@dataclass
class ImMimicSettings:
    """Rollout settings read from ``immimic_config.json``."""

    robot_dataset: str
    robot_fps: float
    policy_hz: float

    @property
    def dt(self) -> float:
        return 1.0 / self.policy_hz


def load_immimic_settings(pretrained_dir: Path | str) -> ImMimicSettings:
    meta = json.loads((Path(pretrained_dir) / IMMIMIC_CONFIG).read_text())
    if meta.get("action_space") != "ee_pose_rot6d_gripper":
        raise ValueError(f"Unsupported ImMimic action space {meta.get('action_space')!r} in {pretrained_dir}.")
    return ImMimicSettings(
        robot_dataset=str(meta["train_config"]["robot_dataset"]),
        robot_fps=float(meta["robot_fps"]),
        policy_hz=float(meta["policy_hz"]),
    )


def ee_pose_from_observation(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(position (3,), rotation matrix (3, 3))`` from ``ee.x .. ee.qw`` of a robot observation."""
    missing = [k for k in EE_POSE_KEYS if k not in obs]
    if missing:
        raise KeyError(f"Robot observation lacks {missing}; configure the robot with include_ee_pose=True.")
    pose = np.asarray([float(obs[k]) for k in EE_POSE_KEYS], dtype=np.float64)
    return pose[:3], Rotation.from_quat(pose[3:7]).as_matrix()


def build_immimic_batch(
    obs: dict[str, Any],
    gripper_cmd: float,
    image_keys: list[str],
    image_shape: tuple[int, int],
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Unnormalized single-frame policy batch (``(1, ...)`` tensors) for the preprocessor.

    ``gripper_cmd`` is the last gripper command sent to the robot (the training state uses the
    previous command, not the measured gripper joint).
    """
    pos, rot = ee_pose_from_observation(obs)
    state = make_pose(pos[None], rot[None], np.asarray([gripper_cmd]))[0]
    batch = {"observation.state": torch.from_numpy(state).float().unsqueeze(0).to(device)}
    for key in image_keys:
        name = key.removeprefix(_IMAGE_PREFIX)
        if name not in obs:
            raise KeyError(f"Robot observation has no {name!r} camera frame (policy input {key}).")
        img = torch.from_numpy(np.ascontiguousarray(obs[name])).to(device).permute(2, 0, 1).float() / 255.0
        batch[key] = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=image_shape, mode="bilinear", antialias=True
        )
    return batch


@dataclass
class PoseToTwistConfig:
    dt: float
    gain: float = 1.0  # fraction of the pose error closed per control step
    max_lin_speed: float = 0.15  # m/s
    max_ang_speed: float = 0.5  # rad/s
    track_orientation: bool = True  # False: position only (angular twist = 0)
    max_pos_error: float = 0.10  # m; larger errors -> hold (zero twist) and report
    min_z: float | None = 0.0  # clamp target height (base frame); None disables


class PoseToTwist:
    """Convert absolute target poses (``POSE_DIM`` vector) into tool-frame Gen3 twists."""

    def __init__(self, cfg: PoseToTwistConfig) -> None:
        if cfg.dt <= 0:
            raise ValueError(f"dt must be > 0, got {cfg.dt}")
        self.cfg = cfg
        self.last_pos_error = 0.0
        self.last_rot_error = 0.0

    def __call__(self, target: np.ndarray, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return ``(twist (7,), ok)``; ``ok`` is False when the error guard tripped (twist holds)."""
        cfg = self.cfg
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != POSE_DIM:
            raise ValueError(f"Expected a {POSE_DIM}-d pose action, got shape {target.shape}")
        p_star = target[:3].copy()
        if cfg.min_z is not None:
            p_star[2] = max(p_star[2], cfg.min_z)
        r_star = rot6d_to_matrix(target[3:9])
        gripper = float(target[9])  # rounding, if wanted, is done by RealtimeDiffusionController

        e_p = p_star - pos
        e_r = Rotation.from_matrix(r_star @ rot.T).as_rotvec()
        self.last_pos_error = float(np.linalg.norm(e_p))
        self.last_rot_error = float(np.linalg.norm(e_r))
        if self.last_pos_error > cfg.max_pos_error:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gripper]), False

        v = _clip_norm(cfg.gain * e_p / cfg.dt, cfg.max_lin_speed)
        w = _clip_norm(cfg.gain * e_r / cfg.dt, cfg.max_ang_speed) if cfg.track_orientation else np.zeros(3)
        # base -> tool frame
        return np.concatenate([rot.T @ v, rot.T @ w, [gripper]]), True


def _clip_norm(x: np.ndarray, limit: float) -> np.ndarray:
    n = float(np.linalg.norm(x))
    return x * (limit / n) if n > limit > 0 else x


class ImMimicPoseIO:
    """:class:`kinova_lfd.agents.lfd.lfd_adapter.PolicyIO` for ImMimic absolute-pose policies.

    Builds the 10-d state from the measured tool pose plus the last gripper command, and converts
    each predicted pose into a tool-frame twist with :class:`PoseToTwist`. When the error guard
    trips, ``stop_reason`` is set and the adapter hands control back to teleop.
    """

    def __init__(
        self,
        preprocessor,
        image_keys: list[str],
        image_shape: tuple[int, int],
        device: torch.device | str,
        converter: PoseToTwist,
    ) -> None:
        self.preprocessor = preprocessor
        self.image_keys = list(image_keys)
        self.image_shape = tuple(image_shape)
        self.device = device
        self.converter = converter
        self._gripper = 0.0
        self.stop_reason: str | None = None

    def reset(self, gripper: float) -> None:
        self._gripper = float(gripper)
        self.stop_reason = None

    def make_batch(self, obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        batch = build_immimic_batch(obs, self._gripper, self.image_keys, self.image_shape, self.device)
        return self.preprocessor(batch)

    def to_twist(self, action: Any, obs: dict[str, Any]) -> np.ndarray:
        target = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
        pos, rot = ee_pose_from_observation(obs)
        twist, ok = self.converter(target.reshape(-1), pos, rot)
        if not ok:
            self.stop_reason = (
                f"Target pose {self.converter.last_pos_error * 100:.1f} cm from the tool "
                f"(limit {self.converter.cfg.max_pos_error * 100:.0f} cm)"
            )
        self._gripper = float(twist[-1])
        return twist


def policy_image_shape(policy) -> tuple[int, int]:
    """``(H, W)`` the policy's cameras were trained at (all ImMimic cameras share one shape)."""
    shapes = {tuple(ft.shape[-2:]) for ft in policy.config.image_features.values()}
    if len(shapes) > 1:
        raise ValueError(f"ImMimic policy cameras have different shapes: {shapes}")
    return shapes.pop() if shapes else (0, 0)
