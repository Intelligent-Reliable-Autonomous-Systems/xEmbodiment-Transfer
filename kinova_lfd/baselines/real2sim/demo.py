"""Load and process a recorded human demonstration for real2sim RL training.

Mirrors the demo-processing steps of human2sim2robot (``human_demo/identify_start_idx.py``,
``sim_training/utils/cross_embodiment/utils.py::clip_T_list``, ``retarget_human_to_robot.py``) for the
dataset layout produced by ``kinova_lfd.data_collection.human_demo.perception``:

``<root>/objects.yaml``                         objects in the scene (mesh_path or box_size_m)
``<root>/6d_pose/robot_episode_XXXXXX.npz``     object poses in the robot base frame (key ``T_C_O``)
``<root>/6d_pose/camera_episode_XXXXXX.npz``    object poses in the camera frame (fallback)
``<root>/camera_pose/episode_XXXXXX.json``      ``T_B_C`` camera extrinsics
``<root>/hand_pose/{robot,camera}_episode_XXXXXX.npz``  HaMeR hand keypoints (optional)
``<root>/6d_pose/meta.json``                    per-object symmetry (optional)
``<root>/meta/info.json``                       dataset FPS

Notation: ``T_A_B`` is the pose of frame ``B`` expressed in frame ``A``. ``B`` is the robot base, ``C`` the
camera, ``O`` an object, ``G`` the grasp (``pinch_site``) pose and ``P`` the pre-manipulation pose.
All quaternions produced here are (w, x, y, z), matching mjlab.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from kinova_lfd.baselines.real2sim.scan import load_scene_scan

# OpenPose hand keypoint indices (HaMeR ``keypoints_3d``).
WRIST_KP, THUMB_TIP_KP, INDEX_TIP_KP = 0, 4, 8

MESH_SUFFIXES_NATIVE = (".obj", ".stl")
"""Mesh formats MuJoCo loads directly; anything else goes through trimesh."""


# ---------------------------------------------------------------------------------------------
# Small SE(3) helpers (numpy, wxyz quaternions)
# ---------------------------------------------------------------------------------------------


def mat_to_quat(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix ``(3, 3)`` -> unit quaternion (w, x, y, z)."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot, dtype=np.float64).reshape(9))
    return quat / np.linalg.norm(quat)


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) -> rotation matrix ``(3, 3)``."""
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat))
    return mat.reshape(3, 3)


def pose_to_T(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Position + quaternion (wxyz) -> homogeneous transform."""
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(quat)
    T[:3, 3] = pos
    return T


def T_to_pose(T: np.ndarray) -> np.ndarray:
    """Homogeneous transform -> ``[x, y, z, qw, qx, qy, qz]``."""
    return np.concatenate([T[:3, 3], mat_to_quat(T[:3, :3])])


def rot_z(angle: float) -> np.ndarray:
    """Rotation matrix about the z axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two wxyz quaternions."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        return out / np.linalg.norm(out)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / np.sin(theta)


# ---------------------------------------------------------------------------------------------
# Objects
# ---------------------------------------------------------------------------------------------


@dataclass
class SceneObject:
    """One object of ``objects.yaml`` resolved for simulation."""

    name: str
    mesh_path: Path | None
    """Resolved mesh file (meters, object frame = mesh frame), or ``None`` for a generated box."""
    box_size: np.ndarray | None
    """Full box edge lengths (m) when the object is a primitive box."""
    symmetry: str
    rgba: tuple[float, float, float, float]
    vertices: np.ndarray
    """``(V, 3)`` collision vertices in the object frame (used for table height / extents)."""

    @property
    def extents(self) -> np.ndarray:
        return self.vertices.max(axis=0) - self.vertices.min(axis=0)


def _resolve_path(path: str, dataset_root: Path) -> Path:
    candidates = [Path(path).expanduser()]
    if not candidates[0].is_absolute():
        candidates = [dataset_root / path, Path.cwd() / path, *_parents_join(dataset_root, path)]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"Mesh {path!r} not found (tried: {[str(c) for c in candidates]}).")


def _parents_join(root: Path, path: str) -> list[Path]:
    """Also try ``path`` relative to each parent of ``root`` (e.g. repo-root-relative mesh paths)."""
    return [parent / path for parent in root.resolve().parents]


def load_mesh_vertices(mesh_path: Path) -> np.ndarray:
    """Load mesh vertices ``(V, 3)``; native formats via MuJoCo, others via trimesh."""
    if mesh_path.suffix.lower() in MESH_SUFFIXES_NATIVE:
        spec = mujoco.MjSpec()
        spec.assets = {mesh_path.name: mesh_path.read_bytes()}
        mesh = spec.add_mesh(name="m", file=mesh_path.name)
        # Keep the vertices in the file's frame (MuJoCo otherwise re-centers meshes at their COM).
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m")
        model = spec.compile()
        verts = model.mesh_vert[model.mesh_vertadr[0] : model.mesh_vertadr[0] + model.mesh_vertnum[0]]
        # Undo the compiler's mesh re-centering so vertices are expressed in the original mesh frame.
        T = pose_to_T(model.geom_pos[0], model.geom_quat[0])
        return verts @ T[:3, :3].T + T[:3, 3]
    import trimesh  # Optional dependency, only for formats MuJoCo cannot read.

    return np.asarray(trimesh.load(str(mesh_path), force="mesh").vertices, dtype=np.float64)


def box_vertices(size: np.ndarray) -> np.ndarray:
    half = np.asarray(size, dtype=np.float64) / 2.0
    return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half


def load_objects_yaml(dataset_root: str | Path, symmetries: dict[str, str] | None = None) -> dict[str, SceneObject]:
    """Parse ``<dataset_root>/objects.yaml`` into :class:`SceneObject` entries keyed by name."""
    dataset_root = Path(dataset_root)
    path = dataset_root / "objects.yaml"
    with open(path) as f:
        entries = (yaml.safe_load(f) or {}).get("objects") or []
    if not entries:
        raise ValueError(f"{path}: expected a non-empty top-level 'objects:' list.")
    symmetries = symmetries or {}
    objects: dict[str, SceneObject] = {}
    for entry in entries:
        name = entry["name"]
        mesh_path = entry.get("mesh_path")
        box_size = entry.get("box_size_m")
        if (mesh_path is None) == (box_size is None):
            raise ValueError(f"Object {name!r}: set exactly one of mesh_path / box_size_m.")
        color = entry.get("color_rgb")
        rgba = (0.8, 0.4, 0.6, 1.0) if color is None else (*(np.asarray(color, dtype=float) / 255.0), 1.0)
        if mesh_path is not None:
            resolved = _resolve_path(mesh_path, dataset_root)
            verts = load_mesh_vertices(resolved)
            size = None
            default_sym = "none"
        else:
            size = np.broadcast_to(np.asarray(box_size, dtype=float), (3,)).copy()
            resolved = None
            verts = box_vertices(size)
            default_sym = "cube" if np.allclose(size, size[0]) else "box"
        symmetry = entry.get("symmetry") or symmetries.get(name) or default_sym
        objects[name] = SceneObject(
            name=name, mesh_path=resolved, box_size=size, symmetry=symmetry, rgba=tuple(rgba), vertices=verts
        )
    return objects


# ---------------------------------------------------------------------------------------------
# Trajectory processing
# ---------------------------------------------------------------------------------------------


def fill_invalid_poses(T_list: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate poses of invalid frames (linear position, slerp rotation); hold at the ends."""
    T_list = T_list.copy()
    valid = valid & np.isfinite(T_list).all(axis=(1, 2))
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        raise ValueError("No valid object poses in the demonstration.")
    if idx.size == len(T_list):
        return T_list
    frames = np.arange(len(T_list))
    for axis in range(3):
        T_list[:, axis, 3] = np.interp(frames, idx, T_list[idx, axis, 3])
    quats = {i: mat_to_quat(T_list[i, :3, :3]) for i in idx}
    for i in np.flatnonzero(~valid):
        nxt = idx[np.searchsorted(idx, i)] if i < idx[-1] else idx[-1]
        prv = idx[np.searchsorted(idx, i) - 1] if i > idx[0] else idx[0]
        alpha = 0.0 if nxt == prv else (i - prv) / (nxt - prv)
        T_list[i, :3, :3] = quat_to_mat(slerp(quats[prv], quats[nxt], alpha))
    T_list[:, 3, :] = [0.0, 0.0, 0.0, 1.0]
    return T_list


def symmetry_rotations(kind: str) -> np.ndarray:
    """Proper rotation symmetries ``(K, 3, 3)`` of an origin-centered object in its own frame.

    ``"cube"``: the 24 signed permutation matrices with det +1. ``"box"``: the 4 diagonal ±1 matrices with
    det +1 (180° about each axis). Anything else: identity only.
    """
    if kind == "cube":
        mats = []
        for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            for signs in np.ndindex(2, 2, 2):
                M = np.zeros((3, 3))
                for row, (col, s) in enumerate(zip(perm, signs)):
                    M[row, col] = 1.0 if s == 0 else -1.0
                if np.linalg.det(M) > 0:
                    mats.append(M)
        return np.stack(mats)
    if kind == "box":
        return np.stack([np.diag(d) for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]).astype(float)
    return np.eye(3)[None]


def unwrap_symmetric_rotations(T_list: np.ndarray, symmetries: np.ndarray) -> tuple[np.ndarray, int]:
    """Make the rotation sequence continuous under object symmetries.

    A pose estimator with a symmetric model may report any symmetric equivalent ``R @ S`` of the true
    rotation, and can switch between them mid-trajectory (a 90°/180° jump for a cube). Each frame is
    replaced by the equivalent closest to the previous (already unwrapped) frame.

    Returns the unwrapped poses and the number of frames that were re-labelled.
    """
    out = T_list.copy()
    changed = 0
    if len(symmetries) <= 1:
        return out, changed
    for i in range(1, len(out)):
        candidates = out[i, :3, :3] @ symmetries  # (K, 3, 3)
        # Largest trace(R_prev^T R_cand) = smallest relative rotation angle.
        traces = np.einsum("ij,kij->k", out[i - 1, :3, :3], candidates)
        best = int(np.argmax(traces))
        if not np.allclose(symmetries[best], np.eye(3)):
            changed += 1
        out[i, :3, :3] = candidates[best]
    return out, changed


def smooth_rotations(T_list: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average of the orientations (sign-aligned, renormalized quaternions).

    Valid for the small within-window spreads of a tracked object; ``window <= 1`` is a no-op.
    """
    if window <= 1:
        return T_list
    quats = np.stack([mat_to_quat(T[:3, :3]) for T in T_list])
    for i in range(1, len(quats)):  # Remove the q / -q double cover so neighbours can be averaged.
        if np.dot(quats[i], quats[i - 1]) < 0.0:
            quats[i] = -quats[i]
    pad = window // 2
    padded = np.pad(quats, ((pad, window - 1 - pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    smoothed = np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(4)], axis=1)
    out = T_list.copy()
    for i, q in enumerate(smoothed):
        out[i, :3, :3] = quat_to_mat(q / np.linalg.norm(q))
    return out


def smooth_positions(T_list: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average of the positions (rotations untouched). ``window <= 1`` is a no-op."""
    if window <= 1:
        return T_list
    out = T_list.copy()
    pad = window // 2
    for axis in range(3):
        padded = np.pad(T_list[:, axis, 3], (pad, window - 1 - pad), mode="edge")
        out[:, axis, 3] = np.convolve(padded, np.ones(window) / window, mode="valid")
    return out


def motion_speeds(positions: np.ndarray, window: int, dt: float) -> np.ndarray:
    """Windowed object speed (m/s), as in ``clip_T_list`` / ``identify_start_idx``."""
    window = int(np.clip(window, 1, len(positions) - 1))
    return np.linalg.norm(positions[window:] - positions[:-window], axis=-1) / (window * dt)


def find_motion_segment(
    positions: np.ndarray,
    dt: float,
    window_s: float = 0.25,
    consecutive_s: float = 0.2,
    min_speed: float = 0.02,
) -> tuple[int, int]:
    """Return ``(onset, last_moving)`` frame indices of the object motion.

    Threshold is ``max(median speed, min_speed)`` and motion must persist for ``consecutive_s``
    (human2sim2robot uses a 30-frame window, the median, and 10 consecutive frames).
    """
    window = max(1, int(round(window_s / dt)))
    speeds = motion_speeds(positions, window, dt)
    threshold = max(float(np.median(speeds)), min_speed)
    moving = speeds > threshold
    n_consec = max(1, int(round(consecutive_s / dt)))
    if len(moving) < n_consec:
        return 0, len(positions) - 1
    run = np.convolve(moving.astype(int), np.ones(n_consec, dtype=int), mode="valid") == n_consec
    idxs = np.flatnonzero(run)
    if idxs.size == 0:
        warnings.warn("No object motion detected in the demonstration; using the full trajectory.", stacklevel=2)
        return 0, len(positions) - 1
    onset = int(idxs[0])
    last = int(min(np.flatnonzero(moving)[-1] + window, len(positions) - 1))
    return onset, last


# ---------------------------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------------------------


@dataclass
class GraspInfo:
    """Gripper grasp / pre-manipulation poses inferred from the demonstration."""

    frame: int
    """Demo frame the grasp was inferred at."""
    T_B_G: np.ndarray
    """Grasp pose of the ``pinch_site`` in the robot base frame."""
    T_B_P: np.ndarray
    """Pre-manipulation pose (grasp raised by ``premanip_height``)."""
    T_O_P: np.ndarray
    """Pre-manipulation pose relative to the object (human2sim2robot ``relative_premanip_pose``)."""
    source: str
    """``"hand"`` or ``"object"``."""


class HumanDemo:
    """One episode of a human demonstration dataset, in the robot base frame."""

    def __init__(
        self,
        dataset_path: str | Path,
        episode_index: int = 0,
        smooth_window: int = 1,
        rotation_smooth_window: int = 1,
        unwrap_symmetry: bool = True,
    ) -> None:
        self.root = Path(dataset_path).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset {self.root} does not exist.")
        self.episode_index = int(episode_index)
        ep = f"episode_{self.episode_index:06d}"

        self.fps = self._read_fps()
        self.T_B_C = self._read_T_B_C(ep)

        pose_meta = self._read_json(self.root / "6d_pose" / "meta.json")
        symmetries = {o["name"]: o.get("symmetry") for o in (pose_meta or {}).get("objects", [])}
        self.objects = load_objects_yaml(self.root, symmetries)

        # Object poses, robot base frame: (K, T, 4, 4).
        robot_file = self.root / "6d_pose" / f"robot_{ep}.npz"
        camera_file = self.root / "6d_pose" / f"camera_{ep}.npz"
        if robot_file.exists():
            data = np.load(robot_file, allow_pickle=False)
            T_B_O = data["T_C_O"].astype(np.float64)  # Key name is shared with the camera file.
            if "T_B_C" in data.files:
                self.T_B_C = data["T_B_C"].astype(np.float64)
        elif camera_file.exists():
            if self.T_B_C is None:
                raise FileNotFoundError(f"{camera_file} needs camera_pose/{ep}.json to move poses to the robot frame.")
            data = np.load(camera_file, allow_pickle=False)
            T_B_O = self.T_B_C[None, None] @ data["T_C_O"].astype(np.float64)
        else:
            raise FileNotFoundError(f"No 6D pose file for {ep} in {self.root / '6d_pose'}.")
        self.intrinsic_k = data["intrinsic_k"].astype(np.float64) if "intrinsic_k" in data.files else None
        valid = data["valid"].astype(bool) if "valid" in data.files else np.ones(T_B_O.shape[:2], dtype=bool)
        if "timestamps" in data.files and len(data["timestamps"]) > 1:
            self.fps = float(1.0 / np.median(np.diff(data["timestamps"])))
        self.dt = 1.0 / self.fps

        names = [str(n) for n in data["object_names"]]
        missing = [n for n in names if n not in self.objects]
        if missing:
            warnings.warn(f"Tracked objects {missing} are not in objects.yaml and will be ignored.", stacklevel=2)
        self.object_poses: dict[str, np.ndarray] = {}
        self.symmetry_flips: dict[str, int] = {}
        for k, name in enumerate(names):
            if name not in self.objects:
                continue
            T = fill_invalid_poses(T_B_O[k], valid[k])
            flips = 0
            if unwrap_symmetry:
                T, flips = unwrap_symmetric_rotations(T, symmetry_rotations(self.objects[name].symmetry))
            self.symmetry_flips[name] = flips
            self.object_poses[name] = smooth_positions(smooth_rotations(T, rotation_smooth_window), smooth_window)
        if not self.object_poses:
            raise ValueError("None of the tracked objects has an entry in objects.yaml.")
        untracked = [n for n in self.objects if n not in self.object_poses]
        if untracked:
            warnings.warn(f"objects.yaml entries {untracked} have no pose in {ep}; they are left out.", stacklevel=2)
        self.num_frames = next(iter(self.object_poses.values())).shape[0]

        self.hand_keypoints, self.hand_detected = self._read_hands(ep)
        self.scene_scan = load_scene_scan(self.root)
        """Scanned scene (``<root>/scene/scene.json``) or ``None``; see ``scan.py``."""

    # -- file readers --------------------------------------------------------------------------

    @staticmethod
    def _read_json(path: Path) -> dict | None:
        if not path.exists():
            return None
        with open(path) as f:
            return json.load(f)

    def _read_fps(self) -> float:
        info = self._read_json(self.root / "meta" / "info.json")
        return float(info.get("fps", 30.0)) if info else 30.0

    def _read_T_B_C(self, ep: str) -> np.ndarray | None:
        calib = self._read_json(self.root / "camera_pose" / f"{ep}.json")
        return None if calib is None else np.asarray(calib["T_B_C"], dtype=np.float64)

    def _read_hands(self, ep: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return hand keypoints ``(H, T, 21, 3)`` in the robot base frame and ``detected (H, T)``."""
        robot_file = self.root / "hand_pose" / f"robot_{ep}.npz"
        camera_file = self.root / "hand_pose" / f"camera_{ep}.npz"
        if robot_file.exists():
            data = np.load(robot_file, allow_pickle=False)
            kps = data["keypoints_3d"].astype(np.float64)
        elif camera_file.exists() and self.T_B_C is not None:
            data = np.load(camera_file, allow_pickle=False)
            kps = data["keypoints_3d"].astype(np.float64) @ self.T_B_C[:3, :3].T + self.T_B_C[:3, 3]
        else:
            return None, None
        detected = data["detected"].astype(bool) & np.isfinite(kps).all(axis=(2, 3))
        return kps, detected

    # -- processing ---------------------------------------------------------------------------

    def select_task_object(self, name: str | None = None) -> str:
        """The object to track: ``name`` if given, else the one with the largest displacement."""
        if name is not None:
            if name not in self.object_poses:
                raise ValueError(f"Task object {name!r} not among tracked objects {list(self.object_poses)}.")
            return name
        disp = {
            n: float(np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=-1).max()) for n, T in self.object_poses.items()
        }
        return max(disp, key=disp.get)

    def reference_segment(
        self,
        task_object: str,
        start_offset_s: float = 0.5,
        end_offset_s: float = 0.5,
        trim_static_end: bool = False,
        window_s: float = 0.25,
        consecutive_s: float = 0.2,
        min_speed: float = 0.02,
    ) -> tuple[int, int, int]:
        """Return ``(start, onset, end)`` frames of the reference (``end`` exclusive)."""
        positions = self.object_poses[task_object][:, :3, 3]
        onset, last = find_motion_segment(positions, self.dt, window_s, consecutive_s, min_speed)
        start = max(0, onset - int(round(start_offset_s / self.dt)))
        end = self.num_frames
        if trim_static_end:
            end = min(self.num_frames, last + int(round(end_offset_s / self.dt)) + 1)
        return start, onset, end

    def table_height(self, frame: int) -> float:
        """Table surface height (base frame): the lowest object vertex at ``frame``."""
        lows = []
        for name, T in self.object_poses.items():
            verts = self.objects[name].vertices @ T[frame, :3, :3].T + T[frame, :3, 3]
            lows.append(verts[:, 2].min())
        return float(min(lows))

    def infer_grasp(
        self,
        task_object: str,
        onset: int,
        ref_closing_axis: np.ndarray,
        source: str = "hand",
        premanip_height: float = 0.06,
        grasp_z_offset: float = 0.0,
        snap_to_object_axes: bool = True,
        search_s: float = 0.4,
    ) -> GraspInfo:
        """Infer a top-down parallel-gripper grasp and the pre-manipulation pose above it.

        The gripper approaches straight down (``pinch_site`` +z = world -z) and closes along the axis
        between the human thumb and index tips (``source="hand"``), optionally snapped to the nearest
        horizontal object face axis. Without a usable hand the closing axis is the object's narrowest
        horizontal axis (``source="object"``). The sign of the closing axis is chosen closest to
        ``ref_closing_axis`` (the gripper's closing axis at its ready pose) to keep the wrist unwound.
        """
        T_obj = self.object_poses[task_object]
        frame = onset
        closing = None
        used = "object"
        if source == "hand" and self.hand_keypoints is not None:
            lo = max(0, onset - int(round(search_s / self.dt)))
            hi = min(self.num_frames, onset + int(round(search_s / self.dt)) + 1)
            best = (np.inf, None, None)
            for f in range(lo, hi):
                for h in range(self.hand_keypoints.shape[0]):
                    if not self.hand_detected[h, f]:
                        continue
                    kp = self.hand_keypoints[h, f]
                    pinch = 0.5 * (kp[THUMB_TIP_KP] + kp[INDEX_TIP_KP])
                    dist = np.linalg.norm(pinch - T_obj[f, :3, 3])
                    if dist < best[0]:
                        best = (dist, f, h)
            if best[1] is not None:
                frame, hand = best[1], best[2]
                kp = self.hand_keypoints[hand, frame]
                axis = kp[INDEX_TIP_KP] - kp[THUMB_TIP_KP]
                axis[2] = 0.0
                if np.linalg.norm(axis) > 1e-3:
                    closing = axis / np.linalg.norm(axis)
                    used = "hand"
            else:
                warnings.warn("No hand detection near the grasp; inferring the grasp from the object.", stacklevel=2)

        R_obj = T_obj[frame, :3, :3]
        horiz_axes = []
        for i in range(3):
            a = R_obj[:, i].copy()
            a[2] = 0.0
            if np.linalg.norm(a) > 0.7:  # Axis is mostly horizontal.
                horiz_axes.append((i, a / np.linalg.norm(a)))
        if closing is None:
            if not horiz_axes:
                closing = np.array(ref_closing_axis, dtype=float)
            else:
                extents = self.objects[task_object].extents
                closing = min(horiz_axes, key=lambda ia: extents[ia[0]])[1]
        elif snap_to_object_axes and horiz_axes:
            closing = max(horiz_axes, key=lambda ia: abs(np.dot(ia[1], closing)))[1]
        if np.dot(closing, ref_closing_axis) < 0.0:
            closing = -closing

        z_axis = np.array([0.0, 0.0, -1.0])
        x_axis = closing - np.dot(closing, z_axis) * z_axis
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        T_B_G = np.eye(4)
        T_B_G[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=1)
        T_B_G[:3, 3] = T_obj[frame, :3, 3] + np.array([0.0, 0.0, grasp_z_offset])
        T_B_P = T_B_G.copy()
        T_B_P[2, 3] += premanip_height
        T_O_P = np.linalg.inv(T_obj[frame]) @ T_B_P
        return GraspInfo(frame=frame, T_B_G=T_B_G, T_B_P=T_B_P, T_O_P=T_O_P, source=used)
