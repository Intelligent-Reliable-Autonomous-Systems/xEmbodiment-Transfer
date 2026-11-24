"""VR joystick controller for Oculus."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kinova_lfd.core.np_math import base_to_tcp_twist, euler_xyz_to_rotvec

from ..device_base import DeviceBase, DeviceCfg
from .quest_listener import STALE_AFTER_S, QuestListener, QuestSource, as_pose_np, controller


@dataclass
class VRJoystickCfg(DeviceCfg):
    """Configuration for VR Joystick."""

    gripper_term: bool = True
    pos_sensitivity: float = 0.15
    rot_sensitivity: float = 0.15
    retargeters: None = None
    source: QuestSource = "html"  # "html": server.py + Quest browser, "unity": Meta_for_teleoperation APK
    headset_ip: str = ""  # Quest's IP, used only when source="unity" (shown by the app's IP switch)
    port: int = 5555  # pose stream port (server.py --tcp-port, or the APK's publisher port)
    reference_frame: str = "base"  # or base


class VRJoystick(DeviceBase):
    """A Joystick controller for the Oculus VR headset.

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

    def __init__(self, cfg: VRJoystickCfg):
        super().__init__(cfg)
        self._a_clicked = False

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
        msg += "\tToggle gripper (open/close): RC - A\n"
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
        self._a_clicked = False

    def advance(self, tcp_pose_b: np.ndarray) -> np.ndarray:
        """Return the current command as a tensor.

        Args:
            tcp_pose_b: TCP pose of robot in robot base frame.

        Returns:
            np.ndarray: [x, y, z, rx, ry, rz] or [x, y, z, rx, ry, rz, gripper]

        """
        tcp_pose_b = as_pose_np(tcp_pose_b)
        self._read_latest()

        rot_vec = euler_xyz_to_rotvec(self._delta_rot)
        if self.frame == "tcp":
            command = np.concatenate((self._delta_pos, rot_vec), axis=0)
        elif self.frame == "base":
            tcp_lin_vel, tcp_ang_vel = base_to_tcp_twist(self._delta_pos, self._delta_rot, tcp_pose_b[3:7])
            command = np.concatenate((tcp_lin_vel, tcp_ang_vel), axis=0)
        if self.gripper_term:
            gripper_value = 1.0 if self._close_gripper else -1.0
            command = np.concatenate((command, np.asarray([gripper_value])), axis=0)
        return command

    def _read_latest(self) -> None:
        """Read the latest input from the VR Joystick."""
        # Stale stream or untracked controller -> zero motion, so the arm never keeps
        # moving on the last command after a WiFi drop.
        s = self._listener.read_latest(max_age=STALE_AFTER_S)
        rc = controller(s, "right") if s is not None else None
        lc = controller(s, "left") if s is not None else None
        delta_pos, delta_rot = np.zeros(3), np.zeros(3)

        # Schema naming: grip_trigger = index (front) trigger, ctrl_trigger = grip (side) trigger.
        if rc is not None:
            delta_pos[0] = -rc["thumbstick"][1]
            delta_pos[1] = -rc["thumbstick"][0]
            delta_pos[2] = rc["ctrl_trigger"]
            if rc["grip_trigger"] > 0.05:
                delta_pos[2] = -rc["grip_trigger"]
        if lc is not None:
            delta_rot[0] = -lc["thumbstick"][1]
            delta_rot[1] = -lc["thumbstick"][0]
            delta_rot[2] = lc["ctrl_trigger"]
            if lc["grip_trigger"] > 0.05:
                delta_rot[2] = -lc["grip_trigger"]
        self._delta_pos = delta_pos * self.pos_sensitivity
        self._delta_rot = delta_rot * self.rot_sensitivity

        # Toggle on the press edge only; the headset streams at 72-120 Hz.
        a_pressed = rc is not None and rc["buttons"]["primary"]
        if a_pressed and not self._a_clicked:
            self._close_gripper = not self._close_gripper
        self._a_clicked = a_pressed

    def add_callback(self, key: Any, func: Callable):
        pass
