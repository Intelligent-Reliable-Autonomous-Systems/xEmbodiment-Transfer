"""VR headset controller for Oculus."""

from dataclasses import dataclass
import time
from typing import override

import numpy as np
from scipy.spatial.transform import Rotation as R

from kinova_lfd.core.np_math import (
    base_to_tcp_twist,
    euler_xyz_from_quat,
)

from ..device_base import DeviceBase, DeviceCfg
from .quest_device import QuestDeviceMixin
from .quest_listener import (
    STALE_AFTER_S,
    QuestSource,
    as_pose_np,
    controller,
    controller_pose,
    hmd_pose,
)


@dataclass
class VRHeadsetCfg(DeviceCfg):
    """Configuration for the VR headset (controller-pose) teleop device."""

    gripper_term: bool = True
    pos_sensitivity: float = 0.15
    rot_sensitivity: float = 0.15
    source: QuestSource = "html"  # "html": server.py + Quest browser, "unity": Meta_for_teleoperation APK
    headset_ip: str = ""  # Quest's IP, used only when source="unity" (shown by the app's IP switch)
    port: int = 5555  # pose stream port (server.py --tcp-port, or the APK's publisher port)
    reference_frame: str = "base"  # unused: base-frame targets are always sent as a TCP twist
    motion_scale: float = 1.0  # robot metres per metre of hand motion (same on every axis)
    workspace_lo: tuple[float, float, float] = (0.35, -0.5, 0.03)  # TCP position limits, base frame (m)
    workspace_hi: tuple[float, float, float] = (0.6, 0.5, 0.75)


class VRHeadset(QuestDeviceMixin, DeviceBase):
    """Position teleoperation that follows the right Touch controller (relative "clutch" mapping).

    Pressing A engages: the controller position and the robot TCP position at that moment are
    recorded, and from then on the TCP target is::

        target = clip(tcp_at_engage + motion_scale * (hand - hand_at_engage), workspace)

    expressed in the operator's frame (+X = the direction you faced at start / last B press,
    +Y left, +Z up), which is mapped onto the robot base frame. Engaging never makes the arm
    jump, and you can extend your reach by pausing (A), moving your hand back, and resuming (A).

    Bindings (right controller):
        A               engage / pause (clutch)
        B               re-align "forward" to the direction you are facing now (and pause);
                        kept across episodes / reset() until B is pressed again
        Index trigger   hold to close the gripper (held state is kept while paused)

    The gripper command is 1 (closed) or 0 (open). Rotation is not teleoperated: the tool keeps
    its orientation. The left controller and the right-stick click are free for
    ``add_callback`` / ``press_count`` (``LeRobotDeviceTeleop`` uses X / Y / left-stick for
    recording controls).
    """

    reserved_buttons = ("a", "b")
    #: Needs the TCP pose every step (clutch anchor + PID), whatever ``reference_frame`` says.
    requires_tcp_pose = True

    def __init__(self, cfg: VRHeadsetCfg):
        super().__init__(cfg)
        self._motion_scale = cfg.motion_scale
        self._workspace_lo = np.asarray(cfg.workspace_lo, dtype=np.float64)
        self._workspace_hi = np.asarray(cfg.workspace_hi, dtype=np.float64)
        self._hand_pos: np.ndarray | None = None  # right controller, operator frame; None if not tracked
        self._clutch: tuple[np.ndarray, np.ndarray] | None = None  # (hand, tcp) positions at engage
        # Command buffers
        self._close_gripper = False
        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)
        self._tcp_xyz_des_b = None
        self._enable_teleop = False
        self._reference_pose_w = None

        # PID gains. Kp_pos = 4 -> ~0.25 s time constant (velocity is capped at pos_sensitivity
        # per axis, so errors above pos_sensitivity / Kp_pos ~ 4 cm move at full speed).
        self.Kp_pos = 4.0
        self.Ki_pos = 0.0
        self.Kd_pos = 0.1
        self.Kp_rot = 1.0
        self.Ki_rot = 0.0
        self.Kd_rot = 0.1
        # Low-pass cutoff for the derivative term: hand-tracking jitter and the 72 Hz stream
        # being sampled by a ~60 Hz loop make the raw d(error)/dt spiky.
        self.derivative_cutoff_hz = 10.0
        self._last_advance_time: float | None = None
        self._reset_pid()

        self._init_quest()

    def __str__(self) -> str:
        msg = f"VR Headset Controller (relative position): {self.__class__.__name__}\n"
        msg += "\t--------------------------------------------------\n"
        msg += "\tEngage / pause (clutch): RC - A\n"
        msg += "\tRe-align forward to where you face (pauses): RC - B\n"
        msg += "\tClose gripper (hold): RC - Index trigger\n"
        msg += f"\tMotion scale: {self._motion_scale:g} (robot m per hand m); rotation is not teleoperated\n"
        return msg + self._bindings_banner()

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def reset(self):
        """Pause, open the gripper and drop the clutch. The forward reference (B) is kept."""
        super().reset()  # gripper open, motion zero
        self._enable_teleop = False
        self._tcp_xyz_des_b = None
        self._drop_pending_presses()
        self._hand_pos = None
        self._clutch = None

        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)
        self._last_advance_time = None
        self._reset_pid()

    def _reset_pid(self) -> None:
        """Clear the PID memory (integrals, last errors, filtered derivatives)."""
        self.integral_pos = np.zeros(3)
        self.integral_rot = np.zeros(3)
        self.last_error_pos = np.zeros(3)
        self.last_error_rot = np.zeros(3)
        self._derivative_pos = np.zeros(3)
        self._derivative_rot = np.zeros(3)
        self._pid_primed = False  # no derivative until there is a previous error to difference

    @override
    def advance(self, tcp_pose_b: np.ndarray, dt: float | None = None) -> np.ndarray:
        """Return the current command.

        Args:
            tcp_pose_b: TCP pose ``[x, y, z, qx, qy, qz, qw]`` in the robot base frame.
            dt: Control period in seconds. When omitted (as all current callers do) it is
                measured from the wall clock between calls, clamped to [1 ms, 100 ms].

        Returns:
            np.ndarray: [vx, vy, vz, wx, wy, wz] TCP twist, plus the gripper command if enabled.

        """
        now = time.monotonic()
        if dt is None:
            last = self._last_advance_time
            dt = 1 / 60 if last is None else float(np.clip(now - last, 1e-3, 0.1))
        self._last_advance_time = now

        tcp_pose_b = as_pose_np(tcp_pose_b)
        self._read_latest()
        self._update_target(tcp_pose_b[:3])

        gripper = np.asarray([1.0 if self._close_gripper else 0.0])  # 0 = open, like keyboard / Xbox
        if self._tcp_xyz_des_b is None or not self._enable_teleop:
            # Paused: no motion, and the gripper holds the state it had when teleop was last
            # active (it starts open), so pausing never grabs or drops anything.
            # Resuming starts the PID fresh, so the target jump on A/B can't cause a derivative
            # kick and no integral wind-up carries over.
            self._reset_pid()
            command = np.zeros(6)
            return np.concatenate((command, gripper)) if self.gripper_term else command

        # Errors are target - current, both in the robot base frame.
        r, p, y = euler_xyz_from_quat(tcp_pose_b[None, 3:7])  # expects (N, 4)
        robot_xyz_b = np.concatenate((tcp_pose_b[0:3], r, p, y), axis=-1)
        error_pos = self._tcp_xyz_des_b[:3] - robot_xyz_b[:3]
        error_rot = self._tcp_xyz_des_b[3:6] - robot_xyz_b[3:6]

        # Update integral terms
        self.integral_pos += error_pos * dt
        self.integral_rot += error_rot * dt

        # Derivative terms: d(error)/dt, low-pass filtered (first-order, derivative_cutoff_hz).
        if self._pid_primed:
            alpha = dt / (dt + 1.0 / (2 * np.pi * self.derivative_cutoff_hz))
            self._derivative_pos += alpha * ((error_pos - self.last_error_pos) / dt - self._derivative_pos)
            self._derivative_rot += alpha * ((error_rot - self.last_error_rot) / dt - self._derivative_rot)
        self._pid_primed = True
        derivative_pos = self._derivative_pos
        derivative_rot = self._derivative_rot  # noqa: F841 - rotation is not teleoperated yet

        # PID control for translation -> base-frame linear velocity
        delta_pos = self.Kp_pos * error_pos + self.Ki_pos * self.integral_pos + self.Kd_pos * derivative_pos
        self._delta_pos = np.clip(delta_pos, -self.pos_sensitivity, self.pos_sensitivity)

        # Rotation is not teleoperated yet (the target orientation is a fixed placeholder), so the
        # angular velocity is zero and the tool keeps its current orientation.
        self._delta_rot = np.zeros(3)

        # The target is in the base frame but every consumer applies this as a TCP twist
        # (ActionSpec.TWIST_TCP), so always rotate into the current TCP frame, whatever
        # ``reference_frame`` says.
        tcp_lin_vel, _ = base_to_tcp_twist(self._delta_pos, np.zeros(3), tcp_pose_b[3:7])
        command = np.concatenate((tcp_lin_vel, np.zeros(3)))
        if self.gripper_term:
            command = np.concatenate((command, gripper))

        # Save last errors
        self.last_error_pos = error_pos
        self.last_error_rot = error_rot

        return command

    def _update_target(self, tcp_pos_b: np.ndarray) -> None:
        """Relative (clutch) mapping from the hand position to the TCP target."""
        if not self._enable_teleop:
            self._clutch = None
            self._tcp_xyz_des_b = None
            return
        if self._hand_pos is None:
            return  # hand lost / stream stale: hold the current target (None until first engaged)
        if self._clutch is None:  # just engaged: anchor hand and robot here
            self._clutch = (self._hand_pos.copy(), tcp_pos_b.copy())
        hand0, tcp0 = self._clutch
        target = tcp0 + self._motion_scale * (self._hand_pos - hand0)
        # Clip to the workspace, widened to include the engage point so that engaging outside
        # the workspace (e.g. at home) never jumps: you can move back in, but not further out.
        lo = np.minimum(self._workspace_lo, tcp0)
        hi = np.maximum(self._workspace_hi, tcp0)
        # The orientation part is a placeholder; rotation is not teleoperated.
        self._tcp_xyz_des_b = np.concatenate((np.clip(target, lo, hi), np.zeros(3)))

    def _read_latest(self) -> None:
        """Read the latest frame from the Quest pose stream (buttons, gripper, hand position)."""
        self._hand_pos = None
        a_presses, b_presses = self._take_presses("a"), self._take_presses("b")
        s = self._listener.read_latest(max_age=STALE_AFTER_S)
        head = hmd_pose(s) if s is not None else None
        if self._reference_pose_w is None and head is not None:
            self._reference_pose_w = head

        # B: re-align "forward" to where the operator faces now, and pause (wins over A).
        if b_presses:
            if head is not None:
                self._enable_teleop = False
                self._reference_pose_w = head
                print("[INFO] Re-aligned forward direction. VR teleoperation paused.")
            else:
                print("[WARN] B ignored: the headset is not tracked.")
        # A: engage / pause (clutch)
        elif a_presses % 2:
            if self._reference_pose_w is None:
                print("[WARN] A ignored: no headset pose received yet.")
            else:
                self._enable_teleop = not self._enable_teleop
                print(f"[INFO] VR teleoperation {'engaged' if self._enable_teleop else 'paused'}")

        if s is None or self._reference_pose_w is None:
            return  # stale stream: the target is held (see _update_target)
        rc = controller(s, "right")
        rc_pose = controller_pose(rc) if rc is not None else None
        if rc_pose is None:
            return
        self._hand_pos = hand_pos_in_operator_frame(self._reference_pose_w, rc_pose)

        if self._enable_teleop:  # frozen while paused (see advance)
            self._close_gripper = rc["grip_trigger"] > 0.9  # index (front) trigger
            self._gripper_value = float(self._close_gripper)


def get_quat_for_xy_plane(quat: np.ndarray) -> np.ndarray:
    """Pure-yaw (rotation about +Z) part of an xyzw quaternion."""
    qx, qy, qz, qw = quat
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return R.from_euler("z", yaw).as_quat()


def hand_pos_in_operator_frame(ref_head_pose: np.ndarray, c_pose: np.ndarray) -> np.ndarray:
    """Controller position rotated into the operator frame (yaw of the reference head pose).

    Both poses are ``[x, y, z, qx, qy, qz, qw]`` in robot_world (+X forward, +Y left, +Z up). Only
    differences of this position are used, so its origin does not matter; the rotation makes
    "forward" mean the direction the operator faced when the reference was taken.
    """
    return R.from_quat(get_quat_for_xy_plane(ref_head_pose[3:])).inv().apply(c_pose[:3])
