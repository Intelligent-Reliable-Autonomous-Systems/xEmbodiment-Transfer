"""Shared human/robot action and proprio space for ImMimic co-training.

Both embodiments are expressed as an absolute end-effector pose in the robot base frame plus a
gripper scalar (0 = open, 1 = closed)::

    [x, y, z, r6d_0 .. r6d_5, gripper]      (POSE_DIM = 10)

``r6d`` is the first two columns of the rotation matrix (Zhou et al. 2019), which, unlike
axis-angle (ImMimic's choice), is continuous. Axis-angle flips sign around a rotation of pi, which
is where a top-down Gen3 gripper sits.

Convention (same for both domains, see ``ImMimic.md`` section 10):

- ``state[t]  = [pose[t],   gripper_cmd[t-1]]``  (where the arm is, last gripper command)
- ``action[t] = [pose[t+1], gripper_cmd[t]]``    (where the arm goes next, current command)

The last action repeats the final pose so trajectories keep length ``T``.
"""

import numpy as np
from scipy.spatial.transform import Rotation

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
