"""CPU inverse kinematics for the Kinova Gen3 and the pre-manipulation reset bank.

Replaces human2sim2robot's retargeted ``absolute_premanipulation_pose`` and the per-reset cuRobo IK
(``_reset_object_and_robot_curobo``): at environment construction we solve IK once for the nominal
pre-manipulation pose and for a bank of randomly perturbed object poses. Resets then sample a bank
entry, so the arm always starts at the pre-manipulation pose relative to the (perturbed) object.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from kinova_lfd.baselines.real2sim.demo import T_to_pose, mat_to_quat, rot_z
from kinova_lfd.envs.base.mujoco.assets.kinova_gen3.gen3_constants import get_gen3_robot_cfg, get_gen3_spec

ARM_JOINT_NAMES = tuple(f"joint_{i}" for i in range(1, 8))


def _rotvec_from_matrix(rot: np.ndarray) -> np.ndarray:
    """Log map of a rotation matrix (axis * angle)."""
    quat = mat_to_quat(rot)
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


@dataclass
class IkResult:
    q: np.ndarray
    pos_err: float
    rot_err: float
    success: bool


class Gen3Ik:
    """Damped-least-squares IK on a standalone Gen3 model (robot base = world origin)."""

    def __init__(self, site_name: str = "pinch_site", soft_limit_factor: float = 0.9) -> None:
        self.model = get_gen3_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.site_id = self.model.site(site_name).id
        joints = [self.model.joint(n) for n in ARM_JOINT_NAMES]
        self.qpos_adr = np.array([j.qposadr[0] for j in joints])
        self.dof_adr = np.array([j.dofadr[0] for j in joints])
        lower, upper = [], []
        for j in joints:
            if self.model.jnt_limited[j.id]:
                lo, hi = self.model.jnt_range[j.id]
                mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * soft_limit_factor
                lower.append(mid - half)
                upper.append(mid + half)
            else:
                lower.append(-np.inf)
                upper.append(np.inf)
        self.lower, self.upper = np.array(lower), np.array(upper)
        init = get_gen3_robot_cfg().init_state.joint_pos
        self.home_q = np.array([init[n] for n in ARM_JOINT_NAMES])

    def fk(self, q: np.ndarray) -> np.ndarray:
        """``pinch_site`` pose (4x4) for arm configuration ``q``."""
        self.data.qpos[:] = 0.0
        self.data.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(self.model, self.data)
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self.site_id].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self.site_id]
        return T

    def site_axes(self, q: np.ndarray | None = None) -> np.ndarray:
        """Rotation matrix of the site at ``q`` (default: home pose)."""
        return self.fk(self.home_q if q is None else q)[:3, :3]

    def solve(
        self,
        T_target: np.ndarray,
        q_init: np.ndarray | None = None,
        max_iters: int = 300,
        damping: float = 0.05,
        max_step: float = 0.2,
        posture_gain: float = 0.02,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
    ) -> IkResult:
        """Solve for the arm configuration that places the site at ``T_target``."""
        q_ref = self.home_q if q_init is None else np.asarray(q_init, dtype=float)
        q = q_ref.copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        pos_err = rot_err = np.inf
        for _ in range(max_iters):
            self.data.qpos[:] = 0.0
            self.data.qpos[self.qpos_adr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            pos = self.data.site_xpos[self.site_id]
            rot = self.data.site_xmat[self.site_id].reshape(3, 3)
            e_pos = T_target[:3, 3] - pos
            e_rot = _rotvec_from_matrix(T_target[:3, :3] @ rot.T)
            pos_err, rot_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            if pos_err < pos_tol and rot_err < rot_tol:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, self.dof_adr], jacr[:, self.dof_adr]])
            err = np.concatenate([e_pos, e_rot])
            JJt = J @ J.T + (damping**2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            # Null-space pull toward the reference posture keeps solutions near the warm start.
            null = np.eye(len(q)) - J.T @ np.linalg.solve(JJt, J)
            dq += null @ (posture_gain * (q_ref - q))
            norm = np.linalg.norm(dq)
            if norm > max_step:
                dq *= max_step / norm
            q = np.clip(q + dq, self.lower, self.upper)
        return IkResult(q=q, pos_err=pos_err, rot_err=rot_err, success=pos_err < pos_tol and rot_err < rot_tol)


@dataclass
class ResetBank:
    """Pre-solved reset states: object pose ``[x, y, z, qw, qx, qy, qz]`` and arm joints, base frame."""

    object_poses: np.ndarray
    joint_pos: np.ndarray

    def __len__(self) -> int:
        return len(self.joint_pos)


def build_reset_bank(
    ik: Gen3Ik,
    T_B_O: np.ndarray,
    T_O_P: np.ndarray,
    q_nominal: np.ndarray,
    num_samples: int,
    noise_xy: float,
    noise_yaw_deg: float,
    seed: int | None = None,
) -> ResetBank:
    """Sample perturbed object poses and solve IK for the matching pre-manipulation pose.

    Entry 0 is always the unperturbed demo pose. Failed IK solves are dropped.
    """
    rng = np.random.default_rng(seed)
    poses, qs = [], []
    for i in range(max(1, num_samples)):
        if i == 0:
            dx = dy = dyaw = 0.0
        else:
            dx, dy = rng.uniform(-noise_xy, noise_xy, size=2)
            dyaw = np.deg2rad(rng.uniform(-noise_yaw_deg, noise_yaw_deg))
        T_obj = T_B_O.copy()
        T_obj[:3, :3] = rot_z(dyaw) @ T_B_O[:3, :3]
        T_obj[:3, 3] += [dx, dy, 0.0]
        result = ik.solve(T_obj @ T_O_P, q_init=q_nominal)
        if result.success:
            poses.append(T_to_pose(T_obj))
            qs.append(result.q)
        elif i == 0:
            raise RuntimeError(
                f"IK failed for the nominal pre-manipulation pose (pos err {result.pos_err:.4f} m, "
                f"rot err {result.rot_err:.4f} rad)."
            )
    return ResetBank(object_poses=np.asarray(poses), joint_pos=np.asarray(qs))
