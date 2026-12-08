"""Synthetic robot dataset in the ``record_gen3.py`` layout, for ImMimic smoke tests.

No robot demos exist yet, so this writes a LeRobot dataset with exactly the features
``record_gen3.py`` records for ``mj_gen3`` (built through the same LeRobot feature pipeline):

- ``observation.state``: ``joint_1..7.pos``, ``gripper.pos``, ``ee.x, ee.y, ee.z, ee.qx, ee.qy, ee.qz, ee.qw``
- ``action``: tool-frame TCP twist ``tcp.vx .. tcp.wz`` + ``gripper.pos`` (TWIST_TCP)
- ``observation.images.wrist`` / ``observation.images.tabletop``: (480, 640, 3) video

EE trajectories are copies of a retargeted human trajectory, slowed down (teleop is slower than
human motion), offset and noised, with a top-down gripper orientation and a binary gripper. The
images are simple renders of the EE position; they only exist to exercise the vision pipeline.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kinova_lfd.baselines.immimic.trajectories import Trajectory

JOINT_HOME = np.array([0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57])


def _gen3_features(height: int, width: int) -> dict:
    from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
    from lerobot.processor import make_default_processors
    from lerobot.utils.feature_utils import combine_feature_dicts

    from kinova_lfd.envs.le_robot.base import ARM_JOINT_NAMES, EE_POSE_KEYS, GRIPPER_NAME, TWIST_TCP_KEYS

    obs_ft = {f"{n}.pos": float for n in (*ARM_JOINT_NAMES, GRIPPER_NAME)}
    obs_ft.update(dict.fromkeys(EE_POSE_KEYS, float))
    obs_ft.update({"wrist": (height, width, 3), "tabletop": (height, width, 3)})
    act_ft = dict.fromkeys(TWIST_TCP_KEYS, float)
    teleop_proc, _, obs_proc = make_default_processors()
    return combine_feature_dicts(
        aggregate_pipeline_dataset_features(teleop_proc, create_initial_features(action=act_ft), use_videos=True),
        aggregate_pipeline_dataset_features(obs_proc, create_initial_features(observation=obs_ft), use_videos=True),
    )


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    src = np.linspace(0, 1, len(x))
    dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, x[:, d]) for d in range(x.shape[1])], axis=1)


def _render(pos: np.ndarray, gripper: float, height: int, width: int, wrist: bool) -> np.ndarray:
    import cv2

    img = np.full((height, width, 3), (90, 110, 130) if wrist else (170, 160, 150), dtype=np.uint8)
    if wrist:
        cv2.circle(img, (width // 2, height // 2), int(40 + 120 * gripper), (230, 60, 160), -1)
    else:
        u = int(width * (0.5 + (pos[1] + 0.2) * 1.5))
        v = int(height * (0.2 + (pos[0] - 0.3) * 2.0))
        cv2.circle(img, (u, v), int(10 + 200 * max(pos[2], 0.0)), (40, 40, 200), -1)
    return img


def make_synthetic_robot_dataset(
    root: Path | str,
    human: Trajectory,
    *,
    num_episodes: int = 3,
    fps: int = 20,
    slowdown: tuple[float, float] = (1.3, 2.0),
    height: int = 480,
    width: int = 640,
    seed: int = 0,
    task: str = "Pick the pink block (synthetic)",
) -> Path:
    from lerobot.datasets import LeRobotDataset

    root = Path(root)
    rng = np.random.default_rng(seed)
    ds = LeRobotDataset.create(
        repo_id=f"local/{root.name}", fps=fps, features=_gen3_features(height, width), root=root, robot_type="mj_gen3"
    )
    human_pos = human.state[:, :3].astype(np.float64)
    human_grip = human.state[:, 9:10].astype(np.float64)
    for _ in range(num_episodes):
        n = int(len(human) * fps / human.fps * rng.uniform(*slowdown))
        pos = _resample(human_pos, n) + rng.normal(0, 0.01, 3) + rng.normal(0, 0.001, (n, 3))
        grip = (_resample(human_grip, n)[:, 0] > 0.5).astype(np.float64)
        yaw = rng.normal(0, 0.15) + np.cumsum(rng.normal(0, 0.002, n))
        rot = Rotation.from_euler("x", np.pi) * Rotation.from_euler("z", yaw[:, None])  # top-down tool
        quat = rot.as_quat()  # (x, y, z, w)
        nxt = np.minimum(np.arange(n) + 1, n - 1)
        # TWIST_TCP is a tool-frame twist (as recorded on both backends): rotate the base-frame
        # finite differences by the current tool orientation.
        lin = rot.inv().apply((pos[nxt] - pos) * fps)
        ang = rot.inv().apply((rot[nxt] * rot.inv()).as_rotvec() * fps)
        joints = JOINT_HOME + rng.normal(0, 0.05, (n, 7))
        grip_meas = np.concatenate([[grip[0]], grip[:-1]]) * 0.8
        for t in range(n):
            frame = {
                "observation.state": np.concatenate([joints[t], [grip_meas[t]], pos[t], quat[t]]).astype(np.float32),
                "action": np.concatenate([lin[t], ang[t], [grip[t]]]).astype(np.float32),
                "observation.images.wrist": _render(pos[t], grip[t], height, width, wrist=True),
                "observation.images.tabletop": _render(pos[t], grip[t], height, width, wrist=False),
                "task": task,
            }
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()
    return root
