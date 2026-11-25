"""VR headset controller for Oculus."""

from dataclasses import dataclass
import time
from typing import override

import numpy as np
from scipy.spatial.transform import Rotation as R

from kinova_lfd.core.np_math import base_to_tcp_twist

from ..device_base import DeviceBase, DeviceCfg
from .quest_device import MODERATOR_BANNER, QuestDeviceMixin
from .quest_listener import (
    STALE_AFTER_S,
    QuestSource,
    as_pose_np,
    controller,
    controller_pose,
    hmd_pose,
)

# Right grip (side trigger) thresholds for the rotation gate. The hysteresis band keeps a
# half-squeezed grip from flickering the gate on and off.
GRIP_ON = 0.6
GRIP_OFF = 0.4
_DOWN_B = np.array([0.0, 0.0, -1.0])  # straight down in the base frame (tilt reference)


@dataclass
class VRHeadsetCfg(DeviceCfg):
    """Configuration for the VR headset (controller-pose) teleop device."""

    gripper_term: bool = True
    pos_sensitivity: float = 0.15  # linear speed cap (m/s), on the speed magnitude
    rot_sensitivity: float = 0.5  # angular speed cap (rad/s), on the speed magnitude
    source: QuestSource = "unity"  # "unity": Meta_for_teleoperation APK, "html": server.py + Quest browser
    # Quest's IP, used only when source="unity". The default works over USB after
    # `adb forward tcp:5555 tcp:5555`; for Wi-Fi use the IP shown by the app's IP switch.
    headset_ip: str = "127.0.0.1"
    port: int = 5555  # pose stream port (server.py --tcp-port, or the APK's publisher port)
    reference_frame: str = "base"  # unused: base-frame targets are always sent as a TCP twist
    motion_scale: float = 1.0  # robot metres per metre of hand motion (same on every axis)
    workspace_lo: tuple[float, float, float] = (0.35, -0.5, 0.03)  # TCP position limits, base frame (m)
    workspace_hi: tuple[float, float, float] = (0.6, 0.5, 0.75)
    rot_yaw_only: bool = True  # start in yaw-only rotation mode (right-stick click toggles full RPY)
    rot_deadband_deg: float = 2.0  # wrist rotation ignored (and subtracted) per grip squeeze
    # Max angle between the tool axis (TCP +Z) and straight down; None = no limit. Widened to
    # include the orientation at engage, like the workspace box.
    max_tilt_deg: float | None = None


class VRHeadset(QuestDeviceMixin, DeviceBase):
    """Pose teleoperation that follows the right Touch controller (relative "clutch" mapping).

    Position: pressing A engages; the controller position and the robot TCP position at that
    moment are recorded, and from then on the TCP target is::

        target = clip(tcp_at_engage + motion_scale * (hand - hand_at_engage), workspace)

    expressed in the operator's frame (+X = the direction you faced at start / last B press,
    +Y left, +Z up), which is mapped onto the robot base frame. Engaging never makes the arm
    jump, and you can extend your reach by pausing (A), moving your hand back, and resuming (A).

    Orientation: held at its value at engage. While the right grip is squeezed, the target
    orientation follows the controller's rotation since the squeeze (in the operator frame)::

        target_rot = deadband(proj(ctrl_rot * ctrl_rot_at_squeeze^-1)) * target_rot_at_squeeze

    where ``proj`` keeps only the yaw (about base +Z) in yaw-only mode. Releasing keeps the
    reached orientation, so you can ratchet past your wrist's range by squeezing again.

    Bindings (right controller):
        A               engage / pause (clutch)
        B               re-align "forward" to the direction you are facing now (and pause);
                        kept across episodes / reset() until B is pressed again
        Index trigger   hold to close the gripper (held state is kept while paused)
        Grip (side)     hold to rotate the gripper with your wrist
        Stick click     toggle yaw-only / full roll-pitch-yaw rotation

    Position and orientation are tracked by a P(D) loop whose output speed is capped by
    magnitude (``pos_sensitivity`` m/s, ``rot_sensitivity`` rad/s), so capping never changes
    the direction of motion or the rotation axis. The gripper command is 1 (closed) or 0 (open).
    The left controller is free for ``add_callback`` / ``press_count`` apart from the
    home / resume / stop / quit gestures (``LeRobotDeviceTeleop`` uses X / Y / left-stick for
    recording controls).
    """

    reserved_buttons = ("a", "b", "right_stick")
    #: Needs the TCP pose every step (clutch anchor + control loop), whatever ``reference_frame`` says.
    requires_tcp_pose = True

    def __init__(self, cfg: VRHeadsetCfg):
        super().__init__(cfg)
        self._motion_scale = cfg.motion_scale
        self._workspace_lo = np.asarray(cfg.workspace_lo, dtype=np.float64)
        self._workspace_hi = np.asarray(cfg.workspace_hi, dtype=np.float64)
        self._yaw_only = cfg.rot_yaw_only
        self._rot_deadband = np.deg2rad(cfg.rot_deadband_deg)
        self._max_tilt = None if cfg.max_tilt_deg is None else np.deg2rad(cfg.max_tilt_deg)

        # Latest right-controller pose in the operator frame; None if not tracked / stale.
        self._hand_pos: np.ndarray | None = None
        self._hand_rot: R | None = None
        self._rot_gate = False  # right grip squeezed (with hysteresis)
        # Anchors: (hand, tcp) positions at engage; (controller rot, target rot) at grip squeeze.
        self._clutch: tuple[np.ndarray, np.ndarray] | None = None
        self._rot_clutch: tuple[R, R] | None = None
        self._tilt_limit: float | None = None  # max_tilt widened to the tilt at engage
        # Targets in the base frame (None while paused).
        self._tcp_pos_des_b: np.ndarray | None = None
        self._tcp_rot_des_b: R | None = None
        # Command buffers
        self._close_gripper = False
        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)
        self._enable_teleop = False
        self._reference_pose_w = None

        # Position: PD. Kp_pos = 4 -> ~0.25 s time constant (speed is capped at pos_sensitivity,
        # so errors above pos_sensitivity / Kp_pos ~ 4 cm move at full speed).
        self.Kp_pos = 4.0
        self.Ki_pos = 0.0
        self.Kd_pos = 0.1
        # Orientation: P only (~0.33 s time constant). The P loop itself low-passes the target;
        # a D term would only differentiate controller-orientation jitter.
        self.Kp_rot = 3.0
        # Low-pass cutoff for the position derivative term: hand-tracking jitter and the 72 Hz
        # stream being sampled by a ~60 Hz loop make the raw d(error)/dt spiky.
        self.derivative_cutoff_hz = 10.0
        self._last_advance_time: float | None = None
        self._reset_pid()

        self._init_quest()

    def __str__(self) -> str:
        msg = f"VR Headset Controller (relative pose): {self.__class__.__name__}\n"
        msg += "\t--------------------------------------------------\n"
        msg += "\tEngage / pause (clutch): RC - A\n"
        msg += "\tRe-align forward to where you face (pauses): RC - B\n"
        msg += "\tClose gripper (hold): RC - Index trigger\n"
        msg += "\tRotate gripper with your wrist (hold): RC - Grip\n"
        msg += f"\tToggle yaw-only / full RPY: RC - Stick click (now: {self._rot_mode_name})\n"
        msg += f"\tMotion scale: {self._motion_scale:g} (robot m per hand m)\n"
        msg += MODERATOR_BANNER
        msg += "\t(Home pauses tracking; press A to re-engage from the home pose)\n"
        return msg + self._bindings_banner()

    @property
    def _rot_mode_name(self) -> str:
        return "yaw only" if self._yaw_only else "full RPY"

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def reset(self):
        """Pause, open the gripper and drop the clutches. The forward reference (B) and mode are kept."""
        super().reset()  # gripper open, motion zero
        self._enable_teleop = False
        self._drop_pending_presses()
        self._hand_pos = None
        self._hand_rot = None
        self._rot_gate = False
        self._clear_targets()

        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)
        self._last_advance_time = None
        self._reset_pid()

    def _clear_targets(self) -> None:
        self._clutch = None
        self._rot_clutch = None
        self._tilt_limit = None
        self._tcp_pos_des_b = None
        self._tcp_rot_des_b = None

    def _reset_pid(self) -> None:
        """Clear the position PID memory (integral, last error, filtered derivative)."""
        self.integral_pos = np.zeros(3)
        self.last_error_pos = np.zeros(3)
        self._derivative_pos = np.zeros(3)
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
        tcp_rot_b = R.from_quat(tcp_pose_b[3:7])
        self._read_latest()
        self._update_target(tcp_pose_b[:3], tcp_rot_b)

        gripper = np.asarray([1.0 if self._close_gripper else 0.0])  # 0 = open, like keyboard / Xbox
        if self._tcp_pos_des_b is None or not self._enable_teleop:
            # Paused: no motion, and the gripper holds the state it had when teleop was last
            # active (it starts open), so pausing never grabs or drops anything.
            # Resuming starts the PID fresh, so the target jump on A/B can't cause a derivative
            # kick and no integral wind-up carries over.
            self._reset_pid()
            command = np.zeros(6)
            return np.concatenate((command, gripper)) if self.gripper_term else command

        # Position: PD on the base-frame error, speed capped by magnitude.
        error_pos = self._tcp_pos_des_b - tcp_pose_b[:3]
        self.integral_pos += error_pos * dt
        if self._pid_primed:  # d(error)/dt, low-pass filtered (first-order, derivative_cutoff_hz)
            alpha = dt / (dt + 1.0 / (2 * np.pi * self.derivative_cutoff_hz))
            self._derivative_pos += alpha * ((error_pos - self.last_error_pos) / dt - self._derivative_pos)
        self._pid_primed = True
        self.last_error_pos = error_pos
        delta_pos = self.Kp_pos * error_pos + self.Ki_pos * self.integral_pos + self.Kd_pos * self._derivative_pos
        self._delta_pos = clip_norm(delta_pos, self.pos_sensitivity)

        # Orientation: P on the rotation-vector error (shortest path, no Euler wrap at +-pi),
        # base frame, speed capped by magnitude so the rotation axis is kept.
        error_rot = (self._tcp_rot_des_b * tcp_rot_b.inv()).as_rotvec()
        self._delta_rot = clip_norm(self.Kp_rot * error_rot, self.rot_sensitivity)

        # The targets are in the base frame but every consumer applies this as a TCP twist
        # (ActionSpec.TWIST_TCP), so always rotate into the current TCP frame, whatever
        # ``reference_frame`` says.
        tcp_lin_vel, tcp_ang_vel = base_to_tcp_twist(self._delta_pos, self._delta_rot, tcp_pose_b[3:7])
        command = np.concatenate((tcp_lin_vel, tcp_ang_vel))
        if self.gripper_term:
            command = np.concatenate((command, gripper))
        return command

    def _update_target(self, tcp_pos_b: np.ndarray, tcp_rot_b: R) -> None:
        """Relative (clutch) mapping from the controller pose to the TCP pose target."""
        if not self._enable_teleop:
            self._clear_targets()
            return
        if self._hand_pos is None:
            self._rot_clutch = None  # re-anchor the wrist when tracking returns
            return  # hand lost / stream stale: hold the current target (None until first engaged)
        if self._clutch is None:  # just engaged: anchor hand and robot here
            self._clutch = (self._hand_pos.copy(), tcp_pos_b.copy())
            self._tcp_rot_des_b = tcp_rot_b
            self._rot_clutch = None
            if self._max_tilt is not None:
                self._tilt_limit = max(self._max_tilt, tool_tilt(tcp_rot_b))

        # Position
        hand0, tcp0 = self._clutch
        target = tcp0 + self._motion_scale * (self._hand_pos - hand0)
        # Clip to the workspace, widened to include the engage point so that engaging outside
        # the workspace (e.g. at home) never jumps: you can move back in, but not further out.
        lo = np.minimum(self._workspace_lo, tcp0)
        hi = np.maximum(self._workspace_hi, tcp0)
        self._tcp_pos_des_b = np.clip(target, lo, hi)

        # Orientation: follows the wrist only while the grip is held; otherwise held.
        if not self._rot_gate or self._hand_rot is None:
            self._rot_clutch = None
            return
        if self._rot_clutch is None:  # just squeezed: anchor from the target (no creep on re-squeeze)
            self._rot_clutch = (self._hand_rot, self._tcp_rot_des_b)
        hand_rot0, target_rot0 = self._rot_clutch
        delta = self._hand_rot * hand_rot0.inv()  # wrist rotation since the squeeze, operator/base frame
        if self._yaw_only:
            delta = yaw_part(delta)
        delta = apply_deadband(delta, self._rot_deadband)
        target_rot = delta * target_rot0
        if self._tilt_limit is not None:
            target_rot = limit_tilt(target_rot, self._tilt_limit)
        self._tcp_rot_des_b = target_rot

    def _read_latest(self) -> None:
        """Read the latest frame from the Quest pose stream (buttons, gripper, controller pose)."""
        self._hand_pos = None
        self._hand_rot = None
        a_presses, b_presses = self._take_presses("a"), self._take_presses("b")
        if self._take_presses("right_stick") % 2:
            self._yaw_only = not self._yaw_only
            self._rot_clutch = None  # re-anchor so switching mode mid-squeeze never jumps
            print(f"[INFO] VR rotation mode: {self._rot_mode_name}")
        self._poll_moderator_buttons()
        s = self._listener.read_latest(max_age=STALE_AFTER_S)
        head = hmd_pose(s) if s is not None else None
        if self._reference_pose_w is None and head is not None:
            self._reference_pose_w = head

        # Home: pause, so the clutch is dropped and re-anchored at the home pose on the next A.
        # (Keeping it would drive the arm straight back to the pre-home pose on resume.)
        if self._home_flag:
            if self._enable_teleop:
                print("[INFO] Homing: VR teleoperation paused (press A to re-engage).")
            self._enable_teleop = False
        # B: re-align "forward" to where the operator faces now, and pause (wins over A).
        elif b_presses:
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

        rc = controller(s, "right") if s is not None else None
        rc_pose = controller_pose(rc) if rc is not None else None
        if rc_pose is None or self._reference_pose_w is None or not self._enable_teleop:
            self._rot_gate = False  # untracked / stale / paused: the target is held
            if rc_pose is None or self._reference_pose_w is None:
                return
        else:
            grip = float(rc["ctrl_trigger"])  # GRIP (side) trigger
            self._rot_gate = grip > (GRIP_OFF if self._rot_gate else GRIP_ON)

        to_operator = operator_yaw(self._reference_pose_w).inv()
        self._hand_pos = to_operator.apply(rc_pose[:3])
        self._hand_rot = to_operator * R.from_quat(rc_pose[3:7])

        if self._enable_teleop:  # frozen while paused (see advance)
            self._close_gripper = rc["grip_trigger"] > 0.9  # index (front) trigger
            self._gripper_value = float(self._close_gripper)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    """Scale ``v`` down to at most ``max_norm`` in length, keeping its direction."""
    n = float(np.linalg.norm(v))
    return v * (max_norm / n) if n > max_norm else v


def yaw_part(rot: R) -> R:
    """Twist of ``rot`` about +Z (swing-twist decomposition): its pure-yaw component."""
    _, _, qz, qw = rot.as_quat()
    n = np.hypot(qz, qw)
    if n < 1e-9:  # a 180 deg swing has no defined twist
        return R.identity()
    return R.from_quat([0.0, 0.0, qz / n, qw / n])


def apply_deadband(rot: R, deadband: float) -> R:
    """Drop rotations smaller than ``deadband`` (rad) and subtract it from larger ones (continuous)."""
    rotvec = rot.as_rotvec()
    angle = float(np.linalg.norm(rotvec))
    if angle <= deadband:
        return R.identity()
    return R.from_rotvec(rotvec * ((angle - deadband) / angle))


def tool_tilt(rot: R) -> float:
    """Angle (rad) between the tool axis (TCP +Z) and straight down."""
    return float(np.arccos(np.clip(rot.apply([0.0, 0.0, 1.0]) @ _DOWN_B, -1.0, 1.0)))


def limit_tilt(rot: R, max_tilt: float) -> R:
    """Tilt ``rot`` back towards straight down so the tool axis is within ``max_tilt`` (rad)."""
    tilt = tool_tilt(rot)
    if tilt <= max_tilt:
        return rot
    axis = np.cross(rot.apply([0.0, 0.0, 1.0]), _DOWN_B)
    n = float(np.linalg.norm(axis))
    if n < 1e-9:  # pointing straight up: no unique way back
        return rot
    return R.from_rotvec(axis / n * (tilt - max_tilt)) * rot


def operator_yaw(ref_head_pose: np.ndarray) -> R:
    """Rotation from the operator frame to robot_world: the yaw of the reference head pose."""
    qx, qy, qz, qw = ref_head_pose[3:7]
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return R.from_euler("z", yaw)


def hand_pos_in_operator_frame(ref_head_pose: np.ndarray, c_pose: np.ndarray) -> np.ndarray:
    """Controller position rotated into the operator frame (yaw of the reference head pose).

    Both poses are ``[x, y, z, qx, qy, qz, qw]`` in robot_world (+X forward, +Y left, +Z up). Only
    differences of this position are used, so its origin does not matter; the rotation makes
    "forward" mean the direction the operator faced when the reference was taken.
    """
    return operator_yaw(ref_head_pose).inv().apply(c_pose[:3])
