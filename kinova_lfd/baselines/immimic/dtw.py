"""Dynamic time warping between human and robot trajectories (ImMimic step 3).

ImMimic ships only the consumer of the mapping (``SequenceDataset.get_item``); this module builds
the mapping in the same JSON layout::

    {"<human_episode>": {"<human_t>": {"<robot_episode>": robot_t, ...}, ...}, ...}

Two modes, as in the paper:

- ``action``: per-frame features are EE positions in the robot base frame (optionally plus the
  gripper and rotation, weighted); Euclidean cost.
- ``visual``: per-frame features are frozen image embeddings of a camera both domains share
  (see :mod:`.visual_features`); cosine cost.

For every human episode, DTW is run against every robot episode, and the ``top_k`` robot episodes
with the lowest path-normalized cost are kept. For a human frame matched to several robot frames,
the median robot frame is used.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def dtw(cost: np.ndarray) -> tuple[float, np.ndarray]:
    """Classic DTW on an ``(N, M)`` cost matrix.

    Rows are vectorized with the identity ``D[i, j] = C[j] + cummin_k<=j(tmp[k] - C[k])`` where
    ``tmp[k] = c[i, k] + min(D[i-1, k-1], D[i-1, k])`` and ``C`` is the row's inclusive cumsum
    shifted by one, so the horizontal recurrence needs no Python loop over ``j``.

    Returns ``(total cost, path)``, path an ``(L, 2)`` array of ``(i, j)`` from ``(0, 0)`` to
    ``(N-1, M-1)``.
    """
    n, m = cost.shape
    acc = np.empty((n, m))
    acc[0] = np.cumsum(cost[0])
    for i in range(1, n):
        c = cost[i]
        diag = np.concatenate(([np.inf], acc[i - 1, :-1]))
        tmp = c + np.minimum(diag, acc[i - 1])
        csum = np.concatenate(([0.0], np.cumsum(c)[:-1]))  # sum of c[0..j-1]
        acc[i] = np.minimum.accumulate(tmp - csum - c) + csum + c
    # backtrack
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = int(np.argmin((acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])))
            if k == 0:
                i, j = i - 1, j - 1
            elif k == 1:
                i -= 1
            else:
                j -= 1
        path.append((i, j))
    return float(acc[-1, -1]), np.asarray(path[::-1])


def euclidean_cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def cosine_cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-8)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True).clip(1e-8)
    return 1.0 - a @ b.T


def action_features(state: np.ndarray, gripper_weight: float = 0.0, rotation_weight: float = 0.0) -> np.ndarray:
    """Per-frame DTW features from a shared-space ``state`` array: position [+ rot6d] [+ gripper]."""
    feats = [state[:, :3]]
    if rotation_weight > 0:
        feats.append(rotation_weight * state[:, 3:9])
    if gripper_weight > 0:
        feats.append(gripper_weight * state[:, 9:10])
    return np.concatenate(feats, axis=-1)


def mapping_speed_ratio(mapping: dict[str, dict[str, dict[str, int]]]) -> float:
    """Median robot frames advanced per human frame along the mapped paths.

    ``robot_stride / ratio`` is the human stride at which a human chunk covers the same task
    progress as a robot chunk (ImMimic's speed matching).
    """
    slopes = []
    for per_t in mapping.values():
        ts = sorted(per_t, key=int)
        if len(ts) < 2:
            continue
        first, last = per_t[ts[0]], per_t[ts[-1]]
        for r_ep in first.keys() & last.keys():
            slopes.append((last[r_ep] - first[r_ep]) / (int(ts[-1]) - int(ts[0])))
    return float(np.median(slopes)) if slopes else 1.0


def path_to_frame_map(path: np.ndarray, n_human: int) -> np.ndarray:
    """Median matched robot frame for every human frame ``0 .. n_human-1``."""
    out = np.zeros(n_human, dtype=np.int64)
    for i in range(n_human):
        out[i] = int(np.median(path[path[:, 0] == i, 1]))
    return out


@dataclass
class DTWResult:
    mapping: dict[str, dict[str, dict[str, int]]]
    costs: dict[str, dict[str, float]]  # human_ep -> robot_ep -> normalized cost (all robot eps)

    @property
    def speed_ratio(self) -> float:
        return mapping_speed_ratio(self.mapping)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.mapping))
        path.with_name(path.stem + "_costs.json").write_text(
            json.dumps({"costs": self.costs, "speed_ratio": self.speed_ratio}, indent=2)
        )


def build_mapping(
    human_feats: dict[int, np.ndarray],
    robot_feats: dict[int, np.ndarray],
    *,
    metric: str = "euclidean",
    top_k: int | None = None,
) -> DTWResult:
    """DTW every human episode against every robot episode and keep the ``top_k`` best per human."""
    cost_fn = {"euclidean": euclidean_cost, "cosine": cosine_cost}[metric]
    mapping: dict[str, dict[str, dict[str, int]]] = {}
    costs: dict[str, dict[str, float]] = {}
    for h_ep, hf in human_feats.items():
        results = []
        for r_ep, rf in robot_feats.items():
            total, path = dtw(cost_fn(hf, rf))
            results.append((total / len(path), r_ep, path))
        results.sort(key=lambda r: r[0])
        costs[str(h_ep)] = {str(r_ep): float(c) for c, r_ep, _ in results}
        kept = results if top_k is None else results[:top_k]
        per_t: dict[str, dict[str, int]] = {str(t): {} for t in range(len(hf))}
        for _, r_ep, path in kept:
            frame_map = path_to_frame_map(path, len(hf))
            for t, rt in enumerate(frame_map):
                per_t[str(t)][str(r_ep)] = int(rt)
        mapping[str(h_ep)] = per_t
    return DTWResult(mapping=mapping, costs=costs)
