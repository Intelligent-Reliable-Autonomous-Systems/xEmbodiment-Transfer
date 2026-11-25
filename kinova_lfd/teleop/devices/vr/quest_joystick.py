"""Joystick-style twist teleoperation with Meta Quest Touch controllers."""

from dataclasses import dataclass

import numpy as np
import torch

from ..device_base import DeviceBase, DeviceCfg
from .quest_device import MODERATOR_BANNER, QuestDeviceMixin
from .quest_listener import STALE_AFTER_S, QuestSource, controller

ROTATE_MODE_GRIP = 0.5  # left grip (ctrl_trigger) above this -> rotation mode


@dataclass
class VRJoystickCfg(DeviceCfg):
    """Configuration for the Quest joystick teleop device."""

    gripper_term: bool = True
    pos_sensitivity: float = 0.15  # m/s at full stick deflection
    rot_sensitivity: float = 0.15  # rad/s at full stick deflection
    deadzone: float = 0.1  # thumbstick deadzone (Quest sticks rest slightly off zero)
    source: QuestSource = "html"  # "html": server.py + Quest browser, "unity": Meta_for_teleoperation APK
    headset_ip: str = ""  # Quest's IP, used only when source="unity" (shown by the app's IP switch)
    port: int = 5555  # pose stream port (server.py --tcp-port, or the APK's publisher port)
    reference_frame: str = "base"  # frame the sticks command in: "base" or "tcp"


class VRJoystick(QuestDeviceMixin, DeviceBase):
    """Twist teleoperation from the Touch controllers' sticks, laid out like ``XboxController``.

    Bindings (signs match the Xbox controller; in the base frame +X is forward, +Y left, +Z up):
        ============================ ===========================================
        Move along x / y             Right stick up/down, left/right
        Move along z                 Left stick up/down
        Rotation mode (hold)         Left grip: while held, the sticks rotate
                                     instead of translate
          Roll (about x)             Right stick left/right
          Pitch (about y)            Right stick up/down
          Yaw (about z)              Left stick left/right
        Gripper (analog)             Right index trigger
        Gripper (toggle)             A
        ============================ ===========================================

    The gripper command is ``max(trigger, toggle)`` in [0, 1] (0 = open), like the Xbox RT/RB.
    X, Y, B, both stick clicks and the long presses are free for ``add_callback`` /
    ``press_count`` (``LeRobotDeviceTeleop`` uses X / Y / left-stick for recording controls).
    A stale stream or an untracked controller gives zero motion from that controller.
    """

    reserved_buttons = ("a",)

    def __init__(self, cfg: VRJoystickCfg):
        super().__init__(cfg)
        self.deadzone = cfg.deadzone
        self._init_quest()

    def __str__(self) -> str:
        msg = f"VR Joystick Controller for SE(3): {self.__class__.__name__}\n"
        msg += "\t--------------------------------------------------\n"
        msg += "\tMove arm along x / y: Right stick up-down / left-right\n"
        msg += "\tMove arm along z: Left stick up-down\n"
        msg += "\tRotation mode: hold Left grip, then\n"
        msg += "\t  Roll: Right stick left-right | Pitch: Right stick up-down | Yaw: Left stick left-right\n"
        msg += "\tGripper: Right index trigger (analog) or A (toggle)\n"
        msg += MODERATOR_BANNER
        return msg + self._bindings_banner()

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def reset(self):
        super().reset()  # zero motion, gripper open
        self._drop_pending_presses()

    def advance(self, tcp_pose_b: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Return ``[vx, vy, vz, wx, wy, wz]`` (TCP twist) plus the gripper command if enabled.

        Handled by ``DeviceBase.advance`` exactly as for the keyboard and Xbox controller.
        """
        self._read_latest()
        return super().advance(tcp_pose_b)

    def _stick(self, ctrl: dict | None) -> np.ndarray:
        if ctrl is None:
            return np.zeros(2)
        xy = np.asarray(ctrl["thumbstick"], dtype=np.float64)
        return np.where(np.abs(xy) < self.deadzone, 0.0, xy)

    def _read_latest(self) -> None:
        """Map the latest frame to motion and gripper commands."""
        # A: gripper toggle (counted on the listener thread, consumed here).
        if self._take_presses("a") % 2:
            self._close_gripper = not self._close_gripper
        self._poll_moderator_buttons()

        s = self._listener.read_latest(max_age=STALE_AFTER_S)
        rc = controller(s, "right") if s is not None else None
        lc = controller(s, "left") if s is not None else None
        rx, ry = self._stick(rc)  # schema: +x right, +y up/forward
        lx, ly = self._stick(lc)

        delta_pos, delta_rot = np.zeros(3), np.zeros(3)
        rotate = lc is not None and lc["ctrl_trigger"] > ROTATE_MODE_GRIP
        if rotate:
            delta_rot[0] = rx  # roll: right -> +   (Xbox D-pad right)
            delta_rot[1] = -ry  # pitch: up -> -    (Xbox D-pad up)
            delta_rot[2] = -lx  # yaw: right -> -   (Xbox LT + right stick right)
        else:
            delta_pos[0] = ry  # forward -> +x
            delta_pos[1] = -rx  # right -> -y
            delta_pos[2] = ly  # up -> +z
        # Scale whole arrays so a concurrent reader never sees unscaled values.
        self._delta_pos = delta_pos * self.pos_sensitivity
        self._delta_rot = delta_rot * self.rot_sensitivity

        trigger = float(rc["grip_trigger"]) if rc is not None else 0.0  # index (front) trigger
        self._gripper_value = max(trigger, float(self._close_gripper))
