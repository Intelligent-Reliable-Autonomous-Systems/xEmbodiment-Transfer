"""Shared teleop <-> policy handoff for viewer policies (diffusion, RL, ...).

:class:`PolicyTeleopAdapterBase` owns the mode machine (TELEOP / POLICY / STOP / QUIT), the
teleop-device button bindings, and the gripper handoff between teleop and the policy.
Subclasses only implement how the policy is reset and how it produces an action.

Written by Will Solow, 2026.
"""

import threading
from collections.abc import Callable
from enum import Enum, auto
from typing import Any

import numpy as np

from kinova_lfd.core.specs import ActionSpec
from kinova_lfd.envs.le_robot.base import to_numpy
from kinova_lfd.teleop.devices import DeviceBase
from kinova_lfd.teleop.factory import teleop_device_name


class Mode(Enum):
    """Who is commanding the robot."""

    TELEOP = auto()
    POLICY = auto()
    STOP = auto()
    QUIT = auto()


ACTION_TOGGLE = "toggle"
ACTION_STOP = "stop"
ACTION_RESUME = "resume"
ACTION_QUIT = "quit"

# Pending actions are resolved in this order when several arrive in one step.
_ACTION_PRIORITY = (ACTION_QUIT, ACTION_STOP, ACTION_RESUME, ACTION_TOGGLE)

# Teleop device name (see ``teleop_device_name``) -> action -> key / button.
BINDINGS: dict[str, dict[str, str]] = {
    "keyboard": {ACTION_TOGGLE: "G", ACTION_STOP: "X", ACTION_RESUME: "R", ACTION_QUIT: "Z"},
    "xbox": {ACTION_TOGGLE: "x", ACTION_STOP: "b", ACTION_RESUME: "start", ACTION_QUIT: "back"},
}


def action_descriptions(policy_name: str) -> dict[str, str]:
    """Human-readable meaning of each mode action, for banners and help text."""
    return {
        ACTION_TOGGLE: f"Start {policy_name} / interrupt policy",
        ACTION_STOP: "Stop robot",
        ACTION_RESUME: "Resume teleop",
        ACTION_QUIT: "Quit",
    }


class PolicyTeleopAdapterBase:
    """Viewer policy that switches between teleop and an autonomous policy.

    Mode keys / buttons come from :data:`BINDINGS` for the teleop device in use. Presses
    arrive on the device's input thread and are only latched there. All mode changes happen
    at the start of :meth:`__call__` on the control thread, so policy and teleop device
    state are never modified mid-step.

    Teleop and STOP send ``ActionSpec.TWIST_TCP``; the policy action spec is up to the subclass.
    Outside of POLICY the teleop device's gripper value is the gripper command. When the
    policy hands control back, its last gripper command (``self._policy_gripper``, in [0, 1])
    is copied into the device so the gripper does not snap open and drop the object.

    Subclasses implement:

    - :meth:`_policy_action` ``(observation) -> (action, ActionSpec)``; set ``self._policy_gripper``.
    - :meth:`_reset_policy`: cancel in-flight inference / clear controller state (start, leave, stop).
    - :meth:`_prepare_policy`: optional extra setup after the reset when the policy takes over.
    - :meth:`_policy_status`: optional extra text for the POLICY status line.
    """

    policy_name = "policy"
    """Used in log messages and the button help text."""
    log_tag = "TELEOP"
    """Prefix of log messages (``[INFO][<log_tag>]``)."""

    def __init__(self, env: Any, teleop: DeviceBase, max_policy_steps: int = 0) -> None:
        """Initialize the adapter.

        Args:
            env: The env the viewer steps (needs ``_robot_tool_pose_b`` for teleop).
            teleop: Teleop device (keyboard, Xbox, ...). Devices without an entry in
                :data:`BINDINGS` (e.g. VR) can move the arm but have no mode buttons.
            max_policy_steps: Hand back to teleop after this many policy steps (0 = no limit).

        """
        self.env = env
        self.teleop = teleop
        self.max_policy_steps = int(max_policy_steps)

        self.mode = Mode.TELEOP
        self._policy_steps = 0
        self._policy_gripper = 0.0
        self._pending: set[str] = set()
        self._pending_lock = threading.Lock()
        self._descriptions = action_descriptions(self.policy_name)

        device_name = teleop_device_name(teleop)
        self._bindings = BINDINGS.get(device_name, {})
        if not self._bindings:
            print(
                f"[WARN][{self.log_tag}] No {self.policy_name} bindings for teleop device {device_name!r}; "
                "mode buttons disabled."
            )
        for action, button in self._bindings.items():
            self.teleop.add_callback(button, self._make_latch(action))
        if self._bindings and hasattr(self.teleop, "button_bindings"):
            # Show this adapter's meaning of each button in the device's startup banner.
            self.teleop.button_bindings = {
                button: self._descriptions[action] for action, button in self._bindings.items()
            }

    # ------------------------------------------------------------------------------------------
    # Subclass hooks

    def _policy_action(self, observation: Any) -> tuple[np.ndarray, ActionSpec]:
        raise NotImplementedError

    def _reset_policy(self) -> None:
        """Cancel in-flight inference and clear controller state."""

    def _prepare_policy(self) -> None:
        """Extra setup when the policy takes over (after :meth:`_reset_policy`)."""

    def _policy_status(self) -> str:
        """Extra text appended to the POLICY status line."""
        return ""

    # ------------------------------------------------------------------------------------------
    # Viewer interface

    def start(self) -> None:
        """Start the teleop device listener."""
        self.teleop.reset()
        self.teleop.start()
        print(self._help_text())

    def stop(self) -> None:
        """Stop the teleop device listener and the policy."""
        self.teleop.stop()
        self._reset_policy()

    @property
    def should_quit(self) -> bool:
        """Whether the operator pressed quit."""
        return self.mode is Mode.QUIT

    @property
    def status_text(self) -> str:
        """Short mode description drawn on the camera previews."""
        if self.mode is Mode.POLICY:
            limit = f"/{self.max_policy_steps}" if self.max_policy_steps > 0 else ""
            extra = self._policy_status()
            return f"POLICY step {self._policy_steps}{limit}" + (f" ({extra})" if extra else "")
        return self.mode.name

    def hold_action(self) -> tuple[np.ndarray, ActionSpec]:
        """Action that holds the robot still (zero twist, gripper unchanged)."""
        return self._hold_action()

    def __call__(self, observation: Any) -> tuple[np.ndarray, ActionSpec]:
        """Resolve pending keys, then return the action for the current mode."""
        self._resolve_keys()

        if self.mode is Mode.POLICY:
            action = self._policy_action(observation)
            self._policy_steps += 1
            if self.mode is Mode.POLICY and self.max_policy_steps > 0 and self._policy_steps >= self.max_policy_steps:
                self._return_to_teleop(f"Reached {self.max_policy_steps} policy steps")
            return action
        if self.mode is Mode.TELEOP:
            return self._teleop_action()
        return self._hold_action()

    # ------------------------------------------------------------------------------------------
    # Mode machine

    def _teleop_action(self) -> tuple[np.ndarray, ActionSpec]:
        # MuJoCo envs return a (1, 7) device tensor; Kortex returns a (7,) numpy array.
        action = to_numpy(self.teleop.advance(self.env._robot_tool_pose_b)).astype(np.float64).reshape(-1)
        return action, ActionSpec.TWIST_TCP

    @property
    def _gripper(self) -> float:
        """Gripper command used outside of POLICY (owned by the teleop device)."""
        return float(self.teleop._gripper_value)

    def _hold_action(self) -> tuple[np.ndarray, ActionSpec]:
        gripper = self._policy_gripper if self.mode is Mode.POLICY else self._gripper
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gripper]), ActionSpec.TWIST_TCP

    def _button(self, action: str) -> str:
        """Key / button bound to ``action`` on the current device (for messages)."""
        return self._bindings.get(action, "<unbound>")

    def _make_latch(self, action: str) -> Callable[[], None]:
        def _latch() -> None:
            with self._pending_lock:
                self._pending.add(action)

        return _latch

    def _resolve_keys(self) -> None:
        """Consume latched button presses on the control thread."""
        with self._pending_lock:
            pending, self._pending = self._pending, set()
        if not pending:
            return
        handlers = {
            ACTION_QUIT: self._on_quit,
            ACTION_STOP: self._on_stop,
            ACTION_RESUME: self._on_resume,
            ACTION_TOGGLE: self._on_toggle,
        }
        for action in _ACTION_PRIORITY:
            if action in pending:
                handlers[action]()

    def _on_quit(self) -> None:
        if self.mode is Mode.POLICY:
            self._leave_policy()
        self._set_mode(Mode.QUIT, "Quitting")

    def _on_stop(self) -> None:
        if self.mode not in (Mode.TELEOP, Mode.POLICY):
            return
        if self.mode is Mode.POLICY:
            self._leave_policy()
        self._set_mode(Mode.STOP, f"Stopping the robot ({self._button(ACTION_RESUME)} to Resume)")

    def _on_resume(self) -> None:
        if self.mode is not Mode.STOP:
            return
        self._set_mode(Mode.TELEOP, "Resuming teleop")

    def _on_toggle(self) -> None:
        if self.mode is Mode.TELEOP:
            self._start_policy()
        elif self.mode is Mode.POLICY:
            self._return_to_teleop("Policy interrupted by operator")
        else:
            print(
                f"[INFO][{self.log_tag}] Ignoring {self._button(ACTION_TOGGLE)} while {self.mode.name}; "
                f"press {self._button(ACTION_RESUME)} first."
            )

    def _start_policy(self) -> None:
        self._reset_policy()
        self._policy_steps = 0
        self._policy_gripper = self._gripper
        self._prepare_policy()
        self._set_mode(Mode.POLICY, f"Starting {self.policy_name}")

    def _return_to_teleop(self, reason: str) -> None:
        self._leave_policy()
        self._set_mode(Mode.TELEOP, f"{reason}; returning control to teleop")

    def _leave_policy(self) -> None:
        """Stop the policy and hand its gripper state to the teleop device."""
        self._reset_policy()
        closed = self._policy_gripper >= 0.5
        self.teleop._close_gripper = closed
        self.teleop._gripper_value = 1.0 if closed else 0.0

    def _set_mode(self, mode: Mode, message: str) -> None:
        print(f"[INFO][{self.log_tag}] {message} ({self.mode.name} -> {mode.name})")
        self.mode = mode

    def _help_text(self) -> str:
        if not self._bindings:
            return f"{self.policy_name} teleop: no mode buttons bound for this device."
        lines = [f"\t{button}: {self._descriptions[action]}" for action, button in self._bindings.items()]
        return f"{self.policy_name} teleop controls:\n" + "\n".join(lines)
