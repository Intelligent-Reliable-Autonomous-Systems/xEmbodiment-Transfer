"""Load robot and human LeRobot datasets into in-memory shared-space trajectories.

Each episode becomes a :class:`Trajectory` with ``state`` / ``action`` in the shared pose space of
:mod:`.trajectories` and ``from_index``, the global LeRobot frame index of ``t = 0`` (used to fetch
camera frames from the LeRobot dataset).

Robot datasets are the ones written by ``scripts/record/record_gen3.py``: ``observation.state`` holds
``joint_*.pos``, ``gripper.pos`` and ``ee.x .. ee.qw``; ``action`` holds a TCP twist plus
``gripper.pos``. Human datasets are written by ``scripts/record/record_human_demo.py`` and processed
by ``scripts/perception/track_human_demo.py --stages hand``.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from kinova_lfd.baselines.immimic.human_retarget import RetargetConfig, retarget_episode
from kinova_lfd.baselines.immimic.trajectories import (
    EE_POSE_KEYS,
    GRIPPER_KEY,
    quat_xyzw_to_matrix,
    state_action_from_poses,
)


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


@torch.no_grad()
def embed_trajectories(
    repo_id: str,
    root,
    trajs: list[Trajectory],
    camera_key: str,
    *,
    device: str = "cuda",
    image_size: tuple[int, int] = (224, 224),
    frame_stride: int = 1,
    batch_size: int = 64,
) -> dict[int, np.ndarray]:
    """Return ``{episode_index: (T, 512) embeddings}`` aligned with each trajectory's frames.

    With ``frame_stride > 1`` only every ``frame_stride``-th frame is embedded and the rest are
    filled with the nearest embedded frame (keeps DTW inputs aligned with trajectory length).
    """
    import torchvision
    from lerobot.datasets import LeRobotDataset

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    net = torchvision.models.resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    net = net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    ds = LeRobotDataset(repo_id=repo_id, root=root)
    if camera_key not in ds.meta.features:
        raise KeyError(f"{camera_key} not in dataset {root}; available: {list(ds.meta.camera_keys)}")

    out: dict[int, np.ndarray] = {}
    for traj in trajs:
        sel = np.arange(0, len(traj), frame_stride)
        feats = []
        for chunk in np.array_split(sel, max(1, int(np.ceil(len(sel) / batch_size)))):
            imgs = torch.stack([ds[int(traj.from_index + t)][camera_key] for t in chunk]).to(device)
            imgs = torch.nn.functional.interpolate(imgs.float(), size=image_size, mode="bilinear", antialias=True)
            feats.append(net((imgs - mean) / std).cpu().numpy())
        emb = np.concatenate(feats)
        nearest = np.clip(np.round(np.arange(len(traj)) / frame_stride).astype(int), 0, len(emb) - 1)
        out[traj.episode_index] = emb[nearest]
    return out


POSE_DIM = 10
POSE_NAMES = ("ee.x", "ee.y", "ee.z", "ee.r6d_0", "ee.r6d_1", "ee.r6d_2", "ee.r6d_3", "ee.r6d_4", "ee.r6d_5", "gripper")
EE_POSE_KEYS = ("ee.x", "ee.y", "ee.z", "ee.qx", "ee.qy", "ee.qz", "ee.qw")
GRIPPER_KEY = "gripper.pos"


def matrix_to_rot6d(mat: np.ndarray) -> np.ndarray:
    """``(..., 3, 3)`` rotation matrices to ``(..., 6)``: column 0 then column 1."""
    return np.concatenate([mat[..., :, 0], mat[..., :, 1]], axis=-1)


def rot6d_to_matrix(r6d: np.ndarray) -> np.ndarray:
    """``(..., 6)`` to ``(..., 3, 3)`` via Gram-Schmidt (inverse of :func:`matrix_to_rot6d`)."""
    a1, a2 = r6d[..., :3], r6d[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True).clip(1e-8)
    a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True).clip(1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    return Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(*quat.shape[:-1], 3, 3)


def matrix_to_quat_xyzw(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float64)
    return Rotation.from_matrix(mat.reshape(-1, 3, 3)).as_quat().reshape(*mat.shape[:-2], 4)


def make_pose(pos: np.ndarray, rot: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """Pack ``(T, 3)`` positions, ``(T, 3, 3)`` rotations and ``(T,)`` gripper into ``(T, POSE_DIM)``."""
    return np.concatenate([pos, matrix_to_rot6d(rot), np.asarray(gripper).reshape(-1, 1)], axis=-1).astype(np.float32)


def pose_to_pos_quat_gripper(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack ``(..., POSE_DIM)`` into position, (x, y, z, w) quaternion and gripper (for deployment)."""
    pose = np.asarray(pose, dtype=np.float64)
    return pose[..., :3], matrix_to_quat_xyzw(rot6d_to_matrix(pose[..., 3:9])), pose[..., 9]


def state_action_from_poses(pos: np.ndarray, rot: np.ndarray, gripper_cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(state, action)`` arrays of shape ``(T, POSE_DIM)`` from a per-frame trajectory.

    ``gripper_cmd[t]`` is the gripper command issued at frame ``t``.
    """
    pos = np.asarray(pos, dtype=np.float64)
    gripper_cmd = np.asarray(gripper_cmd, dtype=np.float64).reshape(-1)
    nxt = np.minimum(np.arange(len(pos)) + 1, len(pos) - 1)
    prev = np.maximum(np.arange(len(pos)) - 1, 0)
    state = make_pose(pos, rot, gripper_cmd[prev])
    action = make_pose(pos[nxt], rot[nxt], gripper_cmd)
    return state, action
