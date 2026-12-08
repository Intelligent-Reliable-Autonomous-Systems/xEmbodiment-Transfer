"""Windowed robot / human datasets for ImMimic co-training.

Samples follow the LeRobot diffusion convention (not robomimic's, see ``ImMimic.md`` section 4):
observations at ``t - (n_obs_steps - 1) * stride .. t`` and an action chunk of ``horizon`` steps
starting at the first observation. ``stride`` (frames per policy step, float, nearest rounding)
replaces ImMimic's ``interpolate`` temporal resampling and lets each domain play at a different
speed so human and robot chunks cover comparable motion.

Low-dim data comes from in-memory :class:`~.trajectories.Trajectory` objects; camera frames are
decoded from the LeRobot dataset with only the requested cameras enabled. Cameras a domain lacks
(e.g. ``wrist`` for human demos) are zero-filled.

:class:`HumanPairedDataset` also returns, for each human sample, a robot sample at the
DTW-matched frame of a randomly chosen mapped robot episode (drawn anew every time, inside the
DataLoader workers).
"""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from kinova_lfd.baselines.immimic.trajectories import Trajectory


@dataclass
class WindowConfig:
    n_obs_steps: int
    horizon: int
    stride: float
    image_keys: tuple[str, ...]  # policy camera keys, e.g. ("observation.images.tabletop",)
    image_shape: tuple[int, int]  # (H, W) every camera is resized to

    def offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """Integer frame offsets of the observations and actions relative to ``t``."""
        obs = np.round((np.arange(self.n_obs_steps) - (self.n_obs_steps - 1)) * self.stride).astype(int)
        act = obs[0] + np.round(np.arange(self.horizon) * self.stride).astype(int)
        return obs, act


class TrajectoryWindowDataset(Dataset):
    def __init__(self, repo_id: str, root, trajs: list[Trajectory], cfg: WindowConfig, domain: str):
        self.repo_id, self.root = repo_id, str(root)
        self.trajs, self.cfg, self.domain = trajs, cfg, domain
        self.index = [(i, t) for i, tr in enumerate(trajs) for t in range(len(tr))]
        self.episode_to_traj = {tr.episode_index: i for i, tr in enumerate(trajs)}
        self._obs_off, self._act_off = cfg.offsets()
        self._lerobot = None  # opened lazily (once per DataLoader worker)
        self._available: set[str] | None = None

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.window(*self.index[idx])

    def _dataset(self):
        if self._lerobot is None:
            from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

            from ...imitation.diffusion_config import filter_cameras_during_train

            meta = LeRobotDatasetMetadata(repo_id=self.repo_id, root=self.root)
            self._available = {k for k in self.cfg.image_keys if k in meta.camera_keys}
            # Decode only the cameras the policy uses (skips e.g. the wrist video for a tabletop policy).
            with filter_cameras_during_train(sorted(self._available)):
                self._lerobot = LeRobotDataset(repo_id=self.repo_id, root=self.root)
        return self._lerobot

    def available_image_keys(self) -> set[str]:
        self._dataset()
        assert self._available is not None
        return self._available

    def window(self, traj_i: int, t: int) -> dict[str, torch.Tensor]:
        tr = self.trajs[traj_i]
        last = len(tr) - 1
        obs_idx = np.clip(t + self._obs_off, 0, last)
        act_raw = t + self._act_off
        act_idx = np.clip(act_raw, 0, last)
        item = {
            "observation.state": torch.from_numpy(tr.state[obs_idx]).float(),
            "action": torch.from_numpy(tr.action[act_idx]).float(),
            "action_is_pad": torch.from_numpy((act_raw < 0) | (act_raw > last)),
        }
        if self.cfg.image_keys:
            ds = self._dataset()
            frames = [ds[int(tr.from_index + i)] if self._available else None for i in obs_idx]
            h, w = self.cfg.image_shape
            for key in self.cfg.image_keys:
                if key in self._available:
                    imgs = torch.stack([f[key] for f in frames]).float()
                    if imgs.max() > 1.5:  # uint8-valued frames
                        imgs = imgs / 255.0
                    item[key] = torch.nn.functional.interpolate(imgs, size=(h, w), mode="bilinear", antialias=True)
                else:
                    item[key] = torch.zeros(len(obs_idx), 3, h, w)
        return item


class HumanPairedDataset(Dataset):
    """Human windows plus (optionally) the DTW-paired robot window for MixUp."""

    def __init__(
        self,
        human: TrajectoryWindowDataset,
        robot: TrajectoryWindowDataset,
        mapping: dict[str, dict[str, dict[str, int]]] | None,
    ):
        self.human, self.robot, self.mapping = human, robot, mapping
        if mapping is not None:
            for tr in human.trajs:
                if str(tr.episode_index) not in mapping:
                    raise KeyError(f"Human episode {tr.episode_index} missing from the DTW mapping.")

    def __len__(self) -> int:
        return len(self.human)

    def __getitem__(self, idx: int) -> dict:
        traj_i, t = self.human.index[idx]
        out = {"human": self.human.window(traj_i, t)}
        if self.mapping is not None:
            ep = self.human.trajs[traj_i].episode_index
            cands = [
                (int(r_ep), int(rt))
                for r_ep, rt in self.mapping[str(ep)][str(t)].items()
                if int(r_ep) in self.robot.episode_to_traj
            ]
            if not cands:
                raise KeyError(f"No mapped robot episode for human episode {ep} frame {t}.")
            r_ep, rt = random.choice(cands)
            r_traj = self.robot.episode_to_traj[r_ep]
            out["pair"] = self.robot.window(r_traj, min(rt, len(self.robot.trajs[r_traj]) - 1))
        return out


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
