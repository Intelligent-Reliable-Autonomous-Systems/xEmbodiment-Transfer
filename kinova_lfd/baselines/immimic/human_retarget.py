"""Retarget HaMeR hand keypoints to the shared end-effector space (ImMimic step 2).

ImMimic does not release its retargeting code, so this is a simple parallel-gripper retarget of
the 21 HaMeR / OpenPose keypoints (0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring,
17-20 pinky), already undone for left-hand mirroring by the perception pipeline:

- position: midpoint of thumb tip (4) and index tip (8), the pinch / grasp point.
- orientation: approach axis ``z`` = wrist (0) -> middle MCP (9); closing axis ``y`` = palm normal
  (index MCP x pinky MCP, sign-corrected for the left hand); ``x = y cross z``. A fixed
  ``rotation_offset_rotvec`` maps this hand frame onto the Gen3 tool frame and must be calibrated
  for real use (identity by default).
- gripper: thumb-index tip distance mapped linearly from ``open_m`` (0) to ``closed_m`` (1).

Keypoints are read from ``hand_pose/robot_episode_XXXXXX.npz`` (robot base frame) when present,
otherwise from ``hand_pose/camera_episode_XXXXXX.npz`` transformed with ``T_B_C`` from
``camera_pose/episode_XXXXXX.json`` (both written by the human-demo perception pipeline).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17


@dataclass
class RetargetConfig:
    hand: str = "auto"  # "left", "right" or "auto" (hand detected in the most frames)
    open_m: float = 0.08  # thumb-index distance mapped to gripper 0 (open)
    closed_m: float = 0.045  # distance mapped to gripper 1 (closed); a 4 cm cube pinch is ~0.05 m
    rotation_offset_rotvec: tuple[float, float, float] = (0.0, 0.0, 0.0)  # hand frame -> tool frame
    smooth_window: int = 5  # moving-average window (frames) on position / gripper / rotation; 1 = off
    min_valid_frames: int = 10


@dataclass
class HandTrajectory:
    """Per-frame retargeted hand trajectory for one episode, trimmed to the detected span."""

    pos: np.ndarray  # (T, 3) robot base frame, meters
    rot: np.ndarray  # (T, 3, 3)
    gripper: np.ndarray  # (T,) in [0, 1]
    first_frame: int  # index in the original episode of pos[0]
    hand: str


def load_hand_keypoints_base(root: Path, episode_index: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return ``(keypoints_3d (2, T, 21, 3), detected (2, T), hand_sides)`` in the robot base frame."""
    root = Path(root)
    robot_file = root / "hand_pose" / f"robot_episode_{episode_index:06d}.npz"
    cam_file = root / "hand_pose" / f"camera_episode_{episode_index:06d}.npz"
    if robot_file.is_file():
        data = np.load(robot_file)
        return data["keypoints_3d"], data["detected"], [str(s) for s in data["hand_sides"]]
    if not cam_file.is_file():
        raise FileNotFoundError(f"No hand_pose npz for episode {episode_index} under {root / 'hand_pose'}")
    data = np.load(cam_file)
    t_b_c = _load_t_b_c(root, episode_index)
    kp = data["keypoints_3d"]
    kp_base = kp @ t_b_c[:3, :3].T + t_b_c[:3, 3]
    return kp_base, data["detected"], [str(s) for s in data["hand_sides"]]


def _load_t_b_c(root: Path, episode_index: int) -> np.ndarray:
    ep_file = root / "camera_pose" / f"episode_{episode_index:06d}.json"
    candidates = [ep_file, *sorted((root / "camera_pose").glob("episode_*.json"))]
    for path in candidates:
        if path.is_file():
            return np.asarray(json.loads(path.read_text())["T_B_C"], dtype=np.float64)
    raise FileNotFoundError(
        f"No camera_pose/episode_*.json under {root}; run the AprilTag calibration "
        "(scripts/perception/convert_robot_frame.py) so hands can be expressed in the robot base frame."
    )


def retarget_episode(root: Path, episode_index: int, cfg: RetargetConfig) -> HandTrajectory:
    kp_all, detected_all, sides = load_hand_keypoints_base(root, episode_index)
    if cfg.hand == "auto":
        side = sides[int(np.argmax(detected_all.sum(axis=1)))]
    else:
        side = cfg.hand
    h = sides.index(side)
    kp = np.asarray(kp_all[h], dtype=np.float64)
    valid = detected_all[h] & np.isfinite(kp).all(axis=(1, 2))
    if valid.sum() < cfg.min_valid_frames:
        raise ValueError(f"Episode {episode_index}: {side} hand detected in only {valid.sum()} frames.")

    idx = np.flatnonzero(valid)
    first, last = int(idx[0]), int(idx[-1])
    kp, valid = kp[first : last + 1], valid[first : last + 1]
    kp = _interp_invalid(kp.reshape(len(kp), -1), valid).reshape(kp.shape)

    pos = 0.5 * (kp[:, THUMB_TIP] + kp[:, INDEX_TIP])
    aperture = np.linalg.norm(kp[:, THUMB_TIP] - kp[:, INDEX_TIP], axis=-1)
    gripper = np.clip((cfg.open_m - aperture) / (cfg.open_m - cfg.closed_m), 0.0, 1.0)

    z = _unit(kp[:, MIDDLE_MCP] - kp[:, WRIST])
    normal = np.cross(kp[:, INDEX_MCP] - kp[:, WRIST], kp[:, PINKY_MCP] - kp[:, WRIST])
    if side == "left":
        normal = -normal
    y = _unit(normal - (normal * z).sum(-1, keepdims=True) * z)
    x = np.cross(y, z)
    rot = np.stack([x, y, z], axis=-1)

    if cfg.smooth_window > 1:
        pos = _moving_average(pos, cfg.smooth_window)
        gripper = _moving_average(gripper[:, None], cfg.smooth_window)[:, 0]
        rot = _smooth_rotations(rot, cfg.smooth_window)

    offset = Rotation.from_rotvec(np.asarray(cfg.rotation_offset_rotvec, dtype=np.float64)).as_matrix()
    rot = rot @ offset
    return HandTrajectory(pos=pos, rot=rot, gripper=gripper, first_frame=first, hand=side)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)


def _interp_invalid(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate rows of ``x`` where ``valid`` is False (endpoints are valid)."""
    if valid.all():
        return x
    t = np.arange(len(x))
    out = x.copy()
    for d in range(x.shape[1]):
        out[~valid, d] = np.interp(t[~valid], t[valid], x[valid, d])
    return out


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0 with edge padding (keeps length)."""
    pad = window // 2
    padded = np.pad(x, ((pad, window - 1 - pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, d], kernel, mode="valid") for d in range(x.shape[1])], axis=1)


def _smooth_rotations(rot: np.ndarray, window: int) -> np.ndarray:
    """Average the first two columns, then re-orthonormalize (adequate for small windows)."""
    from kinova_lfd.baselines.immimic.trajectories import matrix_to_rot6d, rot6d_to_matrix

    return rot6d_to_matrix(_moving_average(matrix_to_rot6d(rot), window))
