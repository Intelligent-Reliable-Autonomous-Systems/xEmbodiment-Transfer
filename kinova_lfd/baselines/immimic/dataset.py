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

import numpy as np
import torch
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
