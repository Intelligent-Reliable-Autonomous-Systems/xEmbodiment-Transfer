"""adapter.py.

Teleop <-> OpenVLA handoff on the real Gen3.

- :class:`VlaActionToTwist` turns one OpenVLA delta action (per step of its training dataset)
  into a base-frame twist: deltas / ``action_dt``, axis remap, speed limits, gripper flip.
  :func:`base_twist_to_tcp` then rotates it into the tool frame that ``TWIST_TCP`` commands use
  (Kortex ``CARTESIAN_REFERENCE_FRAME_TOOL``), with the TCP orientation of each control step.
- :class:`AsyncVlaWorker` queries the OpenVLA server on its own thread so the ~200 ms inference
  never blocks the control loop. The control thread hands it a fresh frame whenever it is idle.
- :class:`VlaTeleopAdapter` is the :class:`KortexViewer` policy: the mode machine and gripper
  handoff come from :class:`PolicyTeleopAdapterBase`.

Written by Will Solow, 2026.
"""

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from lerobot.robots import Robot

from kinova_lfd.agents.teleop_handoff import PolicyTeleopAdapterBase
from kinova_lfd.baselines.openvla.open_vla import OpenVlaClient
from kinova_lfd.core.np_math import base_to_tcp_twist
from kinova_lfd.core.specs import ActionSpec
from kinova_lfd.envs.le_robot.base import TWIST_TCP_KEYS
from kinova_lfd.teleop.devices import DeviceBase

_AXES = "xyz"


def parse_axis_map(spec: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``"x,y,z"``-style maps; entry ``i`` names the (signed) OpenVLA axis that drives robot axis ``i``.

    Returns ``(perm, signs)`` with ``robot[i] = signs[i] * vla[perm[i]]``. E.g. ``"-y,x,z"`` drives the
    robot's x with OpenVLA's -y and the robot's y with OpenVLA's x.
    """
    tokens = [t.strip().lower() for t in spec.split(",")]
    if len(tokens) != 3:
        raise ValueError(f"axis map {spec!r} needs 3 comma-separated entries, e.g. 'x,y,z' or '-y,x,z'.")
    perm, signs = [], []
    for token in tokens:
        sign = -1.0 if token.startswith("-") else 1.0
        axis = token.lstrip("+-")
        if axis not in _AXES:
            raise ValueError(f"axis map entry {token!r} must be one of x, y, z with an optional sign.")
        perm.append(_AXES.index(axis))
        signs.append(sign)
    if sorted(perm) != [0, 1, 2]:
        raise ValueError(f"axis map {spec!r} must use each of x, y, z exactly once.")
    return np.asarray(perm), np.asarray(signs)


@dataclass
class VlaActionToTwistCfg:
    """Settings of :class:`VlaActionToTwist`."""

    action_dt: float = 0.2
    """Seconds one OpenVLA action spans (period of its training dataset; Bridge is 5 Hz)."""
    action_scale: float = 1.0
    """Multiplier on the twist (after dividing by ``action_dt``)."""
    max_lin_speed: float = 0.15
    """Linear speed limit (m/s)."""
    max_ang_speed: float = 0.5
    """Angular speed limit (rad/s)."""
    axis_map: str = "x,y,z"
    """OpenVLA -> robot base-frame axis map (see :func:`parse_axis_map`); applied to translation and rotation."""
    invert_gripper: bool = True
    """OpenVLA uses 1 = open; the Gen3 gripper command uses 1 = closed."""
    round_gripper: bool = False
    """Round the gripper command to 0 / 1 at 0.5."""


class VlaActionToTwist:
    """OpenVLA ``[dx, dy, dz, droll, dpitch, dyaw, grip]`` -> base-frame ``[vx, vy, vz, wx, wy, wz, grip]``.

    OpenVLA (Bridge) deltas are in the robot base frame, and so is the returned twist; rotate it
    with :func:`base_twist_to_tcp` before sending it as ``TWIST_TCP``.
    """

    def __init__(self, cfg: VlaActionToTwistCfg) -> None:
        """Validate ``cfg`` and precompute the axis remap."""
        if cfg.action_dt <= 0:
            raise ValueError("action_dt must be positive.")
        self.cfg = cfg
        self.perm, self.signs = parse_axis_map(cfg.axis_map)
        matrix = np.zeros((3, 3))
        matrix[np.arange(3), self.perm] = self.signs
        # Angular velocity is a pseudovector: a reflection (det = -1) also flips its sign.
        self.rot_sign = float(np.sign(np.linalg.det(matrix)))

    def __call__(self, action: np.ndarray) -> np.ndarray:
        """Convert one 7-d OpenVLA action into a 7-d base-frame twist + gripper command."""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape[0] != 7:
            raise ValueError(f"OpenVLA action must be 7-d, got {action.shape[0]}.")
        scale = self.cfg.action_scale / self.cfg.action_dt
        lin = self.signs * action[:3][self.perm] * scale
        ang = self.rot_sign * self.signs * action[3:6][self.perm] * scale
        lin = _clip_norm(lin, self.cfg.max_lin_speed)
        ang = _clip_norm(ang, self.cfg.max_ang_speed)

        gripper = float(np.clip(action[6], 0.0, 1.0))
        if self.cfg.invert_gripper:
            gripper = 1.0 - gripper
        if self.cfg.round_gripper:
            gripper = float(gripper >= 0.5)
        return np.concatenate([lin, ang, [gripper]])


def base_twist_to_tcp(twist: np.ndarray, tcp_quat: np.ndarray) -> np.ndarray:
    """Rotate a base-frame ``[v, w, grip]`` command into the tool frame used by ``TWIST_TCP``.

    ``tcp_quat`` is the current TCP orientation in the base frame (x, y, z, w). The speed limits
    applied by :class:`VlaActionToTwist` are norms, so they carry over unchanged.
    """
    lin, ang = base_to_tcp_twist(twist[:3], twist[3:6], np.asarray(tcp_quat, dtype=np.float64))
    return np.concatenate([lin, ang, twist[6:]])


def _clip_norm(v: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v * (limit / norm) if limit > 0 and norm > limit else v


@dataclass
class VlaAction:
    """One server response."""

    seq: int
    action: np.ndarray
    latency_s: float


class AsyncVlaWorker:
    """Background thread that turns submitted frames into OpenVLA actions.

    The control thread checks :attr:`wants_frame` and calls :meth:`submit_frame`; the worker
    sends one request at a time and publishes the newest result in :attr:`latest`. Each
    :meth:`start` begins a new generation; results and errors from older generations (e.g. a
    request still in flight when the operator took control back) are discarded.
    """

    def __init__(self, client: OpenVlaClient, instruction: str) -> None:
        """Create an idle worker; :meth:`start` launches the thread."""
        self.client = client
        self.instruction = instruction
        self._cond = threading.Condition()
        self._generation = 0
        self._running = False
        self._busy = False
        self._frame: np.ndarray | None = None
        self.latest: VlaAction | None = None
        self.error: str | None = None
        self.num_inferences = 0

    @property
    def wants_frame(self) -> bool:
        """Whether the worker is running, idle, and has no frame queued."""
        with self._cond:
            return self._running and not self._busy and self._frame is None

    def submit_frame(self, frame: np.ndarray) -> None:
        """Queue an RGB frame for the next request (ignored when stopped)."""
        with self._cond:
            if not self._running:
                return
            self._frame = np.ascontiguousarray(frame)
            self._cond.notify_all()

    def start(self) -> None:
        """Start a new generation: clear results/errors and launch a worker thread."""
        with self._cond:
            self._generation += 1
            self._running = True
            self._busy = False
            self._frame = None
            self.latest = None
            self.error = None
            self.num_inferences = 0
            generation = self._generation
        threading.Thread(target=self._loop, args=(generation,), name="openvla-worker", daemon=True).start()

    def stop(self) -> None:
        """Stop the worker without waiting for an in-flight request (its result is dropped)."""
        with self._cond:
            self._generation += 1
            self._running = False
            self._busy = False
            self._frame = None
            self._cond.notify_all()

    def _alive(self, generation: int) -> bool:
        return self._running and generation == self._generation

    def _loop(self, generation: int) -> None:
        seq = 0
        while True:
            with self._cond:
                while self._alive(generation) and self._frame is None:
                    self._cond.wait(timeout=0.1)
                if not self._alive(generation):
                    return
                frame, self._frame = self._frame, None
                self._busy = True

            start = time.perf_counter()
            try:
                action = self.client.predict(frame, self.instruction)
            except Exception as exc:  # surfaced to the control thread
                with self._cond:
                    if self._alive(generation):
                        self.error = f"{type(exc).__name__}: {exc}"
                        self._busy = False
                return
            latency = time.perf_counter() - start

            with self._cond:
                if not self._alive(generation):
                    return
                seq += 1
                self.latest = VlaAction(seq=seq, action=action, latency_s=latency)
                self.num_inferences = seq
                self._busy = False


class VlaTeleopAdapter(PolicyTeleopAdapterBase):
    """Viewer policy that switches between teleop and OpenVLA.

    Each new OpenVLA action is executed as a constant base-frame twist for ``action_dt`` seconds
    (re-expressed in the tool frame every control step, as the TCP may rotate meanwhile); after
    that the arm holds still (zero twist, gripper kept) until the next action arrives. Control
    returns to teleop on a server error or when no action has arrived for ``max_action_age`` s.
    """

    policy_name = "OpenVLA"
    log_tag = "VLA-TELEOP"

    def __init__(
        self,
        robot: Robot,
        teleop: DeviceBase,
        client: OpenVlaClient,
        instruction: str,
        converter: VlaActionToTwist,
        camera: str = "tabletop",
        max_action_age: float = 5.0,
        max_policy_steps: int = 0,
    ) -> None:
        """Initialize the adapter.

        Args:
            robot: Connected LeRobot Gen3 robot configured with ``action_spec="TWIST_TCP"``.
            teleop: Teleop device (keyboard, Xbox, ...).
            client: Client of a running OpenVLA server.
            instruction: Natural language goal sent with every request.
            converter: OpenVLA action -> TCP twist conversion.
            camera: Robot observation key of the policy camera (``"tabletop"`` or ``"wrist"``).
            max_action_age: Hand back to teleop if no new action arrives for this long (s).
            max_policy_steps: Hand back to teleop after this many policy steps (0 = no limit).

        """
        action_keys = tuple(robot.action_features)
        if action_keys != TWIST_TCP_KEYS:
            raise ValueError(f"VlaTeleopAdapter needs a TWIST_TCP robot; got action keys {list(action_keys)}.")

        self.robot = robot
        self.instruction = instruction
        self.converter = converter
        self.camera = camera
        self.max_action_age = float(max_action_age)
        self.worker = AsyncVlaWorker(client, instruction)

        self._applied_seq = 0
        self._twist = np.zeros(7)
        self._apply_until = 0.0
        self._last_action_time = 0.0
        self._last_latency = 0.0
        super().__init__(robot.env, teleop, max_policy_steps=max_policy_steps)

    def _policy_status(self) -> str:
        latency = f" {self._last_latency * 1000:.0f} ms" if self.worker.num_inferences else ""
        return f"inferences {self.worker.num_inferences}{latency}"

    def _reset_policy(self) -> None:
        self.worker.stop()
        self._applied_seq = 0
        self._twist = np.zeros(7)
        self._apply_until = 0.0

    def _prepare_policy(self) -> None:
        print(f"[INFO][{self.log_tag}] Instruction: {self.instruction!r}")
        self._last_action_time = time.perf_counter()
        self.worker.start()

    def _policy_action(self, observation: Any) -> tuple[np.ndarray, ActionSpec]:
        del observation  # The policy reads the LeRobot robot observation.
        now = time.perf_counter()

        if self.worker.wants_frame:
            frame = self.robot.get_observation().get(self.camera)
            if frame is not None:
                self.worker.submit_frame(frame)

        if self.worker.error is not None:
            self._return_to_teleop(f"OpenVLA error ({self.worker.error})")
            return self._hold_action()

        latest = self.worker.latest
        if latest is not None and latest.seq != self._applied_seq:
            self._applied_seq = latest.seq
            self._twist = self.converter(latest.action)
            self._apply_until = now + self.converter.cfg.action_dt
            self._last_action_time = now
            self._last_latency = latest.latency_s
            self._policy_gripper = float(self._twist[-1])

        if now - self._last_action_time > self.max_action_age:
            self._return_to_teleop(f"No OpenVLA action for {self.max_action_age:g} s")
            return self._hold_action()

        if now < self._apply_until:
            return base_twist_to_tcp(self._twist, self.robot.env._robot_tool_pose_b[3:7]), ActionSpec.TWIST_TCP
        return self._hold_action()
