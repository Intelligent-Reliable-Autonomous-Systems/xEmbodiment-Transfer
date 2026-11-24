"""VR headset controller for Oculus."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

import numpy as np
from scipy.spatial.transform import Rotation as R

from kinova_lfd.core.np_math import (
    base_to_tcp_twist,
    euler_xyz_from_quat,
    euler_xyz_to_rotvec,
)

from ..device_base import DeviceBase, DeviceCfg
from .quest_listener import (
    STALE_AFTER_S,
    QuestListener,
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
    headset_offset: float = 0.5
    retargeters: None = None
    source: QuestSource = "html"  # "html": server.py + Quest browser, "unity": Meta_for_teleoperation APK
    headset_ip: str = ""  # Quest's IP, used only when source="unity" (shown by the app's IP switch)
    port: int = 5555  # pose stream port (server.py --tcp-port, or the APK's publisher port)
    reference_frame: str = "tcp"  # or base


class VRHeadset(DeviceBase):
    """A Headset controller using the relative positions of the controllers.

    Key bindings:
        ============================== ================= =================
        Description                    Key (+ve axis)    Key (-ve axis)
        ============================== ================= =================
        Toggle gripper (open/close)    RC - A
        Move along x-axis              RC - Joystick R   RC - Joystick L
        Move along y-axis              RC - Joystick Up  RC - Joystick Down
        Move along z-axis              RC - Gripper      RC - Trigger
        Rotate along x-axis            LC - Joystick R   LC - Joytick L
        Rotate along y-axis            LC - Joystick Up  LC - Joystick Down
        Rotate along z-axis            LC - Gripper      LC - Trigger
        ============================== ================= =================
    """

    def __init__(self, cfg: VRHeadsetCfg):
        super().__init__(cfg)
        self._headset_offset = cfg.headset_offset

        self._workspace_lim = np.asarray([[0.35, -0.5, 0.03, -1.57, -1.57, -1.57], [0.6, 0.5, 0.75, 1.57, 1.57, 1.57]])
        self._vr_range = np.asarray([[0.0, -0.4, 1.1, -1.57, -1.57, -1.57], [0.4, 0.4, 2.00, 1.57, 1.57, 1.57]])
        # Command buffers
        self._close_gripper = False
        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)
        self._tcp_xyz_des_b = None
        self._enable_teleop = False
        self._reference_pose_w = None
        self._a_clicked = False
        self._b_clicked = False

        # PID gains
        self.Kp_pos = 1.0
        self.Ki_pos = 0.0
        self.Kd_pos = 0.1
        self.Kp_rot = 1.0
        self.Ki_rot = 0.0
        self.Kd_rot = 0.1

        # PID integrals
        self.integral_pos = np.zeros(3)
        self.integral_rot = np.zeros(3)

        # Last errors for derivative
        self.last_error_pos = np.zeros(3)
        self.last_error_rot = np.zeros(3)

        self._additional_callbacks: dict[str, Callable] = {}
        self._listener = self._make_listener()

    def __del__(self):
        """Stop the VR joystick listener."""
        self.stop()

    def start(self) -> None:
        """(Re)start the pose-stream listener (see ``VR*Cfg.source``)."""
        if not self._listener.is_running:
            self._listener = self._make_listener()
        print(self)

    def _make_listener(self) -> QuestListener:
        return QuestListener.from_source(self.cfg.source, self.cfg.headset_ip, self.cfg.port)

    def stop(self) -> None:
        """Stop the pose-stream listener."""
        if hasattr(self, "_listener") and self._listener.is_running:
            self._listener.close()

    def __str__(self) -> str:
        msg = f"VR Joystick Controller for SE(3): {self.__class__.__name__}\n"
        msg += "\t--------------------------------------------------\n"
        msg += "\t Enable/Disable teloperation: RC - A button"
        msg += "\t Set new reference frame: RC - B button"
        msg += "\tToggle gripper (open/close): RC - Trigger\n"
        msg += "\n"
        msg += "\tTranslation Controls (Right Controller)\n"
        msg += "\tMove arm along x-axis: RC - Joystick Right / Left\n"
        msg += "\tMove arm along y-axis: RC - Joystick Up / Down\n"
        msg += "\tMove arm along z-axis: RC - Gripper / Trigger\n"
        msg += "\n"
        msg += "\tRotation Controls (Left Controller)\n"
        msg += "\tRotate arm along x-axis: LC - Joystick Right / Left\n"
        msg += "\tRotate arm along y-axis: LC - Joystick Up / Down\n"
        msg += "\tRotate arm along z-axis: LC - Gripper / Trigger\n"
        return msg

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def reset(self):
        super().reset()
        self._close_gripper = False
        self._reference_pose_w = None
        self._enable_teleop = False
        self._tcp_xyz_des_b = None
        self._a_clicked = False
        self._b_clicked = False

        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)
        # PID integrals
        self.integral_pos = np.zeros(3)
        self.integral_rot = np.zeros(3)

        # Last errors for derivative
        self.last_error_pos = np.zeros(3)
        self.last_error_rot = np.zeros(3)

    @override
    def advance(self, tcp_pose_b: np.ndarray, dt: float = 1 / 60) -> np.ndarray:
        """Return the current command as a tensor.

        Returns:
            np.ndarray: [x, y, z, rx, ry, rz] or [x, y, z, rx, ry, rz, gripper]

        """
        tcp_pose_b = as_pose_np(tcp_pose_b)
        self._read_latest()

        if self._tcp_xyz_des_b is None or not self._enable_teleop:
            command = np.zeros(6)
            if self.gripper_term:
                gripper_value = 1.0
                command = np.concatenate((command, np.asarray([gripper_value])), axis=0)

            return command
        r, p, y = euler_xyz_from_quat(tcp_pose_b[None, 3:7])  # expects (N, 4)
        robot_xyz_b = np.concatenate((tcp_pose_b[0:3], r, p, y), axis=-1)

        # Compute errors
        error_pos = robot_xyz_b[:3] - self._tcp_xyz_des_b[:3]
        error_rot = robot_xyz_b[3:6] - self._tcp_xyz_des_b[3:6]

        # Update integral terms
        self.integral_pos += error_pos * dt
        self.integral_rot += error_rot * dt

        # Compute derivative terms
        derivative_pos = (error_pos - self.last_error_pos) * dt
        derivative_rot = (error_rot - self.last_error_rot) * dt

        # PID control for translation
        delta_pos = self.Kp_pos * error_pos + self.Ki_pos * self.integral_pos + self.Kd_pos * derivative_pos
        self._delta_pos = np.clip(delta_pos, -self.pos_sensitivity, self.pos_sensitivity)
        self._delta_pos[1] = -self._delta_pos[1]

        # PID control for rotation (Euler -> rotation vector)
        delta_rot = self.Kp_rot * error_rot + self.Ki_rot * self.integral_rot + self.Kd_rot * derivative_rot
        self._delta_rot = np.clip(delta_rot, -self.rot_sensitivity, self.rot_sensitivity)
        rot_vec = euler_xyz_to_rotvec(self._delta_rot)
        # Combine translation + rotation for twist command
        if self.frame == "tcp":
            command = np.concatenate((self._delta_pos, rot_vec), axis=0)
        elif self.frame == "base":
            tcp_lin_vel, tcp_ang_vel = base_to_tcp_twist(self._delta_pos, self._delta_rot, tcp_pose_b[3:7])
            command = np.concatenate((tcp_lin_vel, tcp_ang_vel), axis=0)
        command = np.concatenate((self._delta_pos, rot_vec), axis=0)
        command[3:] = 0
        # Append gripper command if needed
        if self.gripper_term:
            gripper_value = 1.0 if self._close_gripper else -1.0
            command = np.concatenate((command, np.asarray([gripper_value])), axis=0)

        # Save last errors
        self.last_error_pos = error_pos
        self.last_error_rot = error_rot

        return command

    def _read_latest(self) -> None:
        """Read the latest frame from the Quest pose stream."""
        # On a stale stream or lost tracking the previous target is held, so the arm settles
        # where it was last commanded.
        s = self._listener.read_latest(max_age=STALE_AFTER_S)
        if s is None:
            return
        head = hmd_pose(s)
        if self._reference_pose_w is None:
            self._reference_pose_w = head
        rc = controller(s, "right")
        rc_pose = controller_pose(rc) if rc is not None else None
        if rc_pose is None or self._reference_pose_w is None:
            return
        right_elbow_pos = hand_pos_rel_head(self._reference_pose_w, rc_pose)

        # Enable/Disable teleoperation
        if rc["buttons"]["primary"]:
            if not self._a_clicked:
                old_teleop = self._enable_teleop
                self._enable_teleop = not self._enable_teleop
                if old_teleop != self._enable_teleop:
                    if self._enable_teleop:
                        print("[INFO] Enabling VR Teleoperation")
                    else:
                        print("[INFO] Disabling VR Teleoperation")
                self._a_clicked = True
        else:
            self._a_clicked = False

        # Set new reference frame
        if rc["buttons"]["secondary"] and head is not None:
            if not self._b_clicked:
                self._enable_teleop = False
                self._reference_pose_w = head
                print("[INFO] Set new reference frame. Disabling VR Teleoperation.")
                self._b_clicked = True
        else:
            self._b_clicked = False

        right_elbow_pos_b = np.asarray(right_elbow_pos)
        right_elbow_pos_b[1] = right_elbow_pos_b[1] - 0.2
        right_elbow_pos_b = (right_elbow_pos_b - self._vr_range[0, :3]) / (
            self._vr_range[1, :3] - self._vr_range[0, :3]
        )
        r, p, y = (
            np.array([0]),
            np.array([0]),
            np.array([0]),
        )
        rc_xyz_b = np.concatenate((right_elbow_pos_b.squeeze(), r, p, y), axis=-1)
        self._tcp_xyz_des_b = np.clip(rc_xyz_b, self._workspace_lim[0], self._workspace_lim[1])

        self._close_gripper = rc["grip_trigger"] > 0.9  # index (front) trigger

    def add_callback(self, key: Any, func: Callable) -> None:
        """Handle callback."""
        ...


def get_quat_for_xy_plane(quat: np.ndarray) -> np.ndarray:
    """Pure-yaw (rotation about +Z) part of an xyzw quaternion."""
    qx, qy, qz, qw = quat
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return R.from_euler("z", yaw).as_quat()


def hand_pos_rel_head(h_pose: np.ndarray, c_pose: np.ndarray, nominal_headset_height: float = 1.65) -> np.ndarray:
    """Controller position relative to the headset, in the headset's yaw frame.

    Both poses are ``[x, y, z, qx, qy, qz, qw]`` in robot_world (+X forward, +Y left, +Z up).
    X/Y are taken relative to the head, and Z is re-expressed as if the head were always at
    ``nominal_headset_height``, so you can sit or stand as long as your upper body keeps the
    same configuration. The result is then rotated by the inverse of the head's yaw.
    """
    pos = c_pose[:3] - np.array([h_pose[0], h_pose[1], 0.0])
    pos[2] = nominal_headset_height - (h_pose[2] - c_pose[2])
    return R.from_quat(get_quat_for_xy_plane(h_pose[3:])).inv().apply(pos)
