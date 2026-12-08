"""Frozen image embeddings for visual-based DTW.

Uses an ImageNet ResNet18 (global-average-pooled, 512-d) on a camera both domains share
(``tabletop`` for this repo: human demos only record the tabletop RealSense). Frames are decoded
through ``LeRobotDataset`` so videos stay in their recorded format.
"""

import numpy as np
import torch

from kinova_lfd.baselines.immimic.trajectories import Trajectory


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
