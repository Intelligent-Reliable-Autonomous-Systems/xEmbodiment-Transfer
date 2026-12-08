"""Load robot and human LeRobot datasets into in-memory shared-space trajectories.

Each episode becomes a :class:`Trajectory` with ``state`` / ``action`` in the shared pose space of
:mod:`.action_space` and ``from_index``, the global LeRobot frame index of ``t = 0`` (used to fetch
camera frames from the LeRobot dataset).

Robot datasets are the ones written by ``scripts/record/record_gen3.py``: ``observation.state`` holds
``joint_*.pos``, ``gripper.pos`` and ``ee.x .. ee.qw``; ``action`` holds a TCP twist plus
``gripper.pos``. Human datasets are written by ``scripts/record/record_human_demo.py`` and processed
by ``scripts/perception/track_human_demo.py --stages hand``.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kinova_lfd.baselines.immimic.action_space import (
    EE_POSE_KEYS,
    GRIPPER_KEY,
    quat_xyzw_to_matrix,
    state_action_from_poses,
)
from kinova_lfd.baselines.immimic.human_retarget import RetargetConfig, retarget_episode


@dataclass
class Trajectory:
    domain: str  # "robot" or "human"
    episode_index: int
    from_index: int  # global LeRobot index of frame t = 0
    fps: float
    state: np.ndarray  # (T, POSE_DIM)
    action: np.ndarray  # (T, POSE_DIM)

    def __len__(self) -> int:
        return len(self.state)

    @property
    def pos(self) -> np.ndarray:
        return self.state[:, :3]


def _feature_names(meta, key: str) -> list[str]:
    names = meta.features.get(key, {}).get("names")
    if isinstance(names, dict):  # older LeRobot layouts: {"motors": [...]}
        names = next(iter(names.values()))
    return list(names or [])


def _episode_bounds(meta) -> list[tuple[int, int, int]]:
    """``[(episode_index, from_index, to_index), ...]`` from LeRobot v3 episode metadata."""
    eps = meta.episodes
    return [
        (int(eps[i]["episode_index"]), int(eps[i]["dataset_from_index"]), int(eps[i]["dataset_to_index"]))
        for i in range(len(eps))
    ]


def load_robot_trajectories(repo_id: str, root: Path | str, episodes: list[int] | None = None) -> list[Trajectory]:
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id=repo_id, root=root)
    state_names = _feature_names(ds.meta, "observation.state")
    action_names = _feature_names(ds.meta, "action")
    missing = [k for k in EE_POSE_KEYS if k not in state_names]
    if missing:
        raise ValueError(
            f"Robot dataset {root} observation.state lacks EE pose keys {missing}; record with "
            "include_ee_pose=True (the record_gen3.py default)."
        )
    ee_idx = [state_names.index(k) for k in EE_POSE_KEYS]
    hf = ds.hf_dataset.with_format("numpy")
    all_state = np.asarray(hf["observation.state"], dtype=np.float64)
    all_action = np.asarray(hf["action"], dtype=np.float64)

    if GRIPPER_KEY in action_names:  # commanded gripper (teleop / policy)
        all_grip = all_action[:, action_names.index(GRIPPER_KEY)]
    elif GRIPPER_KEY in state_names:  # fall back to the measured gripper
        all_grip = all_state[:, state_names.index(GRIPPER_KEY)]
    else:
        all_grip = np.zeros(len(all_state))

    trajs = []
    for ep, start, end in _episode_bounds(ds.meta):
        if episodes is not None and ep not in episodes:
            continue
        ee = all_state[start:end][:, ee_idx]
        state, action = state_action_from_poses(ee[:, :3], quat_xyzw_to_matrix(ee[:, 3:7]), all_grip[start:end])
        trajs.append(Trajectory("robot", ep, start, float(ds.fps), state, action))
    if not trajs:
        raise ValueError(f"No robot episodes loaded from {root} (episodes={episodes}).")
    return trajs


def load_human_trajectories(
    repo_id: str,
    root: Path | str,
    retarget: RetargetConfig | None = None,
    episodes: list[int] | None = None,
) -> list[Trajectory]:
    from lerobot.datasets import LeRobotDatasetMetadata

    retarget = retarget or RetargetConfig()
    meta = LeRobotDatasetMetadata(repo_id=repo_id, root=root)
    trajs = []
    for ep, start, end in _episode_bounds(meta):
        if episodes is not None and ep not in episodes:
            continue
        try:
            hand = retarget_episode(Path(root), ep, retarget)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[immimic] skipping human episode {ep}: {exc}")
            continue
        n = min(len(hand.pos), end - start - hand.first_frame)
        state, action = state_action_from_poses(hand.pos[:n], hand.rot[:n], hand.gripper[:n])
        trajs.append(Trajectory("human", ep, start + hand.first_frame, float(meta.fps), state, action))
    if not trajs:
        raise ValueError(f"No human episodes with hand poses under {root}; run track_human_demo.py --stages hand.")
    return trajs
