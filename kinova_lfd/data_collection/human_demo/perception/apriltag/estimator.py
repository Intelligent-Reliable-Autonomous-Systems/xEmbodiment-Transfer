"""Camera-to-robot-base calibration from an AprilTag, and camera -> robot frame conversion of results.

:class:`AprilTagEstimator` detects one AprilTag (``pupil_apriltags``) in the first frames of an
episode, averages the tag pose ``T_C_tag`` over those frames, and combines it with the known tag pose
in the robot base frame (``AprilTagCfg.base_offset`` = ``T_B_tag``) to get the camera pose in the base
frame::

    T_B_C = T_B_tag @ inv(T_C_tag)

The camera is fixed for the whole episode, so one estimate per episode is enough (a hand covering
the tag later in the episode does not matter). With ``T_B_C`` stored, :meth:`AprilTagEstimator.transform_pose_result`
and :meth:`AprilTagEstimator.transform_hand_result` rewrite camera-frame results in the robot base
frame. The array names stay the same (``T_C_O``, ``keypoints_3d``, ...); the result's ``frame`` field
says which frame they are in.

Tag frame convention (``pupil_apriltags``): origin at the tag center, x to the right, y down, z into
the tag (away from a camera looking at it). ``base_offset`` gives that frame in the robot base frame.

Written by Will Solow, 2026.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from kinova_lfd.data_collection.human_demo.perception.episode_io import RawEpisode
from kinova_lfd.data_collection.human_demo.perception.types import MODELS_DIR, HandResult, PoseResult

DEFAULT_MANO_DIR = MODELS_DIR / "hamer" / "data" / "mano"
DEFAULT_BASE_OFFSET = (0.14, -0.01, 0.0, 0.7071068, -0.7071068, 0.0, 0.0)
"""Tag lying flat on the table: tag x = -base y, tag y = -base x, tag z (into the tag) = -base z."""
_MIRROR = np.diag([-1.0, 1.0, 1.0])
"""HaMeR stores the left hand as a mirrored right MANO hand (x flipped)."""


@dataclass
class AprilTagCfg:
    """AprilTag used to locate the camera in the robot base frame."""

    tag_id: int = 1
    family: str = "tag36h11"
    tag_size_m: float = 0.100
    """Edge length of the tag's black square, meters."""
    base_offset: tuple[float, ...] = DEFAULT_BASE_OFFSET
    """Tag pose in the robot base frame, ``[x, y, z, qx, qy, qz, qw]`` (meters, quaternion xyzw)."""
    num_frames: int = 30
    """Use the first N frames of the episode (1 s at 30 Hz)."""
    min_detections: int = 5
    """Fail if the tag is found on fewer of those frames."""
    min_decision_margin: float = 20.0
    """Ignore weak detections (``pupil_apriltags`` decision margin)."""
    outlier_trans_m: float = 0.02
    """Drop detections whose tag position is further than this from the median."""
    outlier_rot_deg: float = 5.0
    """Drop detections whose tag rotation is further than this from the mean."""
    quad_decimate: float = 1.0
    """``pupil_apriltags`` detector setting (1.0 = full resolution, most accurate)."""
    nthreads: int = 4

    def __post_init__(self) -> None:
        self.base_offset = tuple(float(v) for v in self.base_offset)
        if len(self.base_offset) != 7:
            raise ValueError(f"base_offset must be [x, y, z, qx, qy, qz, qw], got {self.base_offset}.")


def pose7_to_matrix(pose: tuple[float, ...] | np.ndarray) -> np.ndarray:
    """``[x, y, z, qx, qy, qz, qw]`` -> ``(4, 4)`` transform (the quaternion is normalized)."""
    x, y, z, qx, qy, qz, qw = (float(v) for v in pose)
    q = np.array([qx, qy, qz, qw])
    n = np.linalg.norm(q)
    if n < 1e-9:
        raise ValueError(f"Zero quaternion in pose {pose}.")
    qx, qy, qz, qw = q / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    T[:3, 3] = (x, y, z)
    return T


def rotation_to_quat(R: np.ndarray) -> np.ndarray:
    """``(3, 3)`` rotation -> unit quaternion ``(qx, qy, qz, qw)``."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def average_rotations(Rs: np.ndarray) -> np.ndarray:
    """Mean of ``(K, 3, 3)`` rotations: principal eigenvector of the summed quaternion outer products."""
    qs = np.stack([rotation_to_quat(R) for R in Rs])
    _, vecs = np.linalg.eigh(qs.T @ qs)
    return pose7_to_matrix((0.0, 0.0, 0.0, *vecs[:, -1]))[:3, :3]


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle (degrees) of the relative rotation between ``Ra`` and ``Rb``."""
    cos = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def mano_root_joint(mano: Any, betas: np.ndarray) -> np.ndarray:
    """``(..., 3)`` MANO root joint (wrist) of a rest-pose right hand with shape ``betas`` ``(..., 10)``.

    ``global_orient`` rotates the hand about this point, so moving a MANO hand to another frame needs it.
    """
    v_template = mano.v_template.detach().cpu().numpy().astype(np.float64)  # (V, 3)
    shapedirs = mano.shapedirs.detach().cpu().numpy().astype(np.float64)  # (V, 3, B)
    j_reg = mano.J_regressor.detach().cpu().numpy().astype(np.float64)[0]  # (V,) root row
    j_template = j_reg @ v_template  # (3,)
    j_dirs = np.einsum("v,vcb->cb", j_reg, shapedirs[..., : betas.shape[-1]])  # (3, B)
    return j_template + betas @ j_dirs.T


class AprilTagEstimator:
    """Estimate ``T_B_C`` (camera pose in the robot base frame) from an AprilTag and apply it to results."""

    _mano_cache: dict[str, Any] = {}

    def __init__(self, cfg: AprilTagCfg, mano_dir: Path = DEFAULT_MANO_DIR) -> None:
        from pupil_apriltags import Detector

        self.cfg = cfg
        self.mano_dir = Path(mano_dir)
        self.detector = Detector(families=cfg.family, nthreads=cfg.nthreads, quad_decimate=cfg.quad_decimate)
        self.T_B_tag = pose7_to_matrix(cfg.base_offset)
        self.T_B_C: np.ndarray | None = None
        """Camera pose in the robot base frame from the last :meth:`estimate_camera_pose` call."""
        self.T_C_tag: np.ndarray | None = None
        """Averaged tag pose in the camera frame from the last :meth:`estimate_camera_pose` call."""
        self.stats: dict[str, Any] = {}

    # ------------------------------------------------------------------ detection / calibration

    def detect(self, rgb: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, Any] | None:
        """``(T_C_tag (4, 4), detection)`` of the configured tag in one RGB frame, or ``None``."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        camera_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        detections = self.detector.detect(
            gray, estimate_tag_pose=True, camera_params=camera_params, tag_size=self.cfg.tag_size_m
        )
        for det in detections:
            if det.tag_id == self.cfg.tag_id and det.decision_margin >= self.cfg.min_decision_margin:
                T = np.eye(4)
                T[:3, :3] = det.pose_R
                T[:3, 3] = np.asarray(det.pose_t).reshape(3)
                return T, det
        return None

    def estimate_camera_pose(self, episode: RawEpisode) -> np.ndarray:
        """Average the tag pose over the first ``cfg.num_frames`` frames and store / return ``T_B_C``."""
        K = episode.intrinsic_k
        frames = range(min(self.cfg.num_frames, len(episode)))
        poses, errors = [], []
        for i in frames:
            found = self.detect(episode.rgb(i), K)
            if found is not None:
                poses.append(found[0])
                errors.append(float(found[1].pose_err))
        if len(poses) < self.cfg.min_detections:
            raise RuntimeError(
                f"{episode.dir}: AprilTag {self.cfg.family} id {self.cfg.tag_id} found on {len(poses)} of the "
                f"first {len(frames)} frames (need {self.cfg.min_detections}). Check the tag is visible and the "
                "id / family / size are right."
            )
        Ts = np.stack(poses)

        # Robust average: median position + mean rotation, drop outliers, recompute.
        t_med = np.median(Ts[:, :3, 3], axis=0)
        R_mean = average_rotations(Ts[:, :3, :3])
        dt = np.linalg.norm(Ts[:, :3, 3] - t_med, axis=1)
        dr = np.array([rotation_angle_deg(R_mean, T[:3, :3]) for T in Ts])
        keep = (dt <= self.cfg.outlier_trans_m) & (dr <= self.cfg.outlier_rot_deg)
        if keep.sum() < self.cfg.min_detections:
            raise RuntimeError(
                f"{episode.dir}: only {int(keep.sum())} of {len(Ts)} AprilTag detections agree "
                f"(within {self.cfg.outlier_trans_m} m / {self.cfg.outlier_rot_deg} deg); the tag pose is unstable."
            )
        T_C_tag = np.eye(4)
        T_C_tag[:3, :3] = average_rotations(Ts[keep, :3, :3])
        T_C_tag[:3, 3] = Ts[keep, :3, 3].mean(axis=0)

        self.T_C_tag = T_C_tag
        self.T_B_C = self.T_B_tag @ np.linalg.inv(T_C_tag)
        kept = Ts[keep]
        self.stats = {
            "frames_searched": len(frames),
            "detections": len(Ts),
            "inliers": int(keep.sum()),
            "trans_std_mm": round(float(np.linalg.norm(kept[:, :3, 3].std(axis=0)) * 1000.0), 3),
            "rot_spread_deg": round(float(max(rotation_angle_deg(T_C_tag[:3, :3], T[:3, :3]) for T in kept)), 3),
            "mean_pose_err": float(np.mean(np.asarray(errors)[keep])),
            "tag_distance_m": round(float(np.linalg.norm(T_C_tag[:3, 3])), 4),
        }
        return self.T_B_C

    def _require_T_B_C(self, T_B_C: np.ndarray | None) -> np.ndarray:
        T = T_B_C if T_B_C is not None else self.T_B_C
        if T is None:
            raise RuntimeError("No camera pose: call estimate_camera_pose() first or pass T_B_C.")
        return np.asarray(T, dtype=np.float64)

    # ------------------------------------------------------------------ result transforms

    def transform_pose_result(self, result: PoseResult, T_B_C: np.ndarray | None = None) -> PoseResult:
        """Camera-frame :class:`PoseResult` -> robot-frame copy (``T_C_O`` then holds ``T_B_O``)."""
        if result.frame != "camera":
            raise ValueError(f"Expected a camera-frame PoseResult, got frame {result.frame!r}.")
        T = self._require_T_B_C(T_B_C)
        return replace(result, T_C_O=T @ result.T_C_O, frame="robot", T_B_C=T)  # NaN poses stay NaN

    def transform_hand_result(self, result: HandResult, T_B_C: np.ndarray | None = None) -> HandResult:
        """Camera-frame :class:`HandResult` -> robot-frame copy.

        ``keypoints_3d`` are moved as points. The MANO root is moved so the MANO mesh lands where the
        moved camera-frame mesh is: MANO rotates about its root joint ``j0`` (depends on ``betas``), and
        the left hand is a right hand mirrored by ``M = diag(-1, 1, 1)`` (``X = M (R w + j0) + t``)::

            R'     = Ms R_BC Ms R          (Ms = M for the left hand, I for the right)
            cam_t' = R_BC (Ms j0 + t) + t_BC - Ms j0

        ``hand_pose`` / ``betas`` (local) and the pixel-space ``keypoints_2d`` / ``boxes`` are unchanged.
        """
        if result.frame != "camera":
            raise ValueError(f"Expected a camera-frame HandResult, got frame {result.frame!r}.")
        T = self._require_T_B_C(T_B_C)
        R, t = T[:3, :3], T[:3, 3]

        keypoints_3d = result.keypoints_3d @ R.T + t
        global_orient = np.array(result.global_orient, dtype=np.float64, copy=True)
        cam_t = np.array(result.cam_t, dtype=np.float64, copy=True)
        j0 = mano_root_joint(self.mano_layer(), np.nan_to_num(result.betas.astype(np.float64)))  # (2, N, 3)
        for k, side in enumerate(result.hand_sides):
            Ms = _MIRROR if side == "left" else np.eye(3)
            j0s = j0[k] @ Ms.T
            global_orient[k] = (Ms @ R @ Ms) @ global_orient[k]
            cam_t[k] = (j0s + cam_t[k]) @ R.T + t - j0s
        # Undetected frames stay NaN (betas were zero-filled only to compute j0).
        cam_t[~result.detected] = np.nan
        return replace(
            result,
            keypoints_3d=keypoints_3d,
            global_orient=global_orient.astype(np.float32),
            cam_t=cam_t,
            frame="robot",
            T_B_C=T,
        )

    def mano_layer(self) -> Any:
        """Right-hand ``smplx.MANOLayer`` from ``mano_dir``, cached."""
        key = str(self.mano_dir.resolve())
        if key not in self._mano_cache:
            import smplx

            self._mano_cache[key] = smplx.MANOLayer(model_path=key, is_rhand=True, use_pca=False)
        return self._mano_cache[key]

    # ------------------------------------------------------------------ check image

    def draw_check_image(self, episode: RawEpisode, path: Path, axis_len: float = 0.1) -> None:
        """Save frame 0 with the averaged tag axes and the robot base axes drawn (x red, y green, z blue)."""
        if self.T_C_tag is None or self.T_B_C is None:
            raise RuntimeError("No camera pose: call estimate_camera_pose() first.")
        img = cv2.cvtColor(episode.rgb(0), cv2.COLOR_RGB2BGR)
        K = episode.intrinsic_k
        for T, label in ((self.T_C_tag, "tag"), (np.linalg.inv(self.T_B_C), "base")):
            pts = np.array([[0, 0, 0], [axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]], dtype=float)
            cam = pts @ T[:3, :3].T + T[:3, 3]
            if np.any(cam[:, 2] <= 1e-3):
                continue  # behind the camera
            uv = cam @ K.T
            uv = (uv[:, :2] / uv[:, 2:3]).round().astype(int)
            for j, color in ((1, (0, 0, 255)), (2, (0, 255, 0)), (3, (255, 0, 0))):
                cv2.line(img, tuple(uv[0]), tuple(uv[j]), color, 2, cv2.LINE_AA)
            cv2.putText(img, label, tuple(uv[0] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
