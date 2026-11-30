"""rl_adapter.py.

Teleop <-> RL policy handoff where the RL policy outputs joint position setpoints and the
robot is commanded with joint velocities from a PID loop.

- :class:`RealtimeRLController` (``kinova_lfd.rl.realtime``) runs the policy on its own
  thread at the training rate and publishes ``[q_target(7), gripper]`` setpoints.
- :class:`JointVelocityTracker` runs every control step and maps the latest setpoint to
  joint velocities (PID + setpoint-velocity feedforward).
- :class:`RLTeleopAdapter` is the :class:`KortexViewer` policy: it adds the mode machine,
  watchdog, and safety stops on top.

Written by Will Solow, 2026.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from kinova_lfd.agents.teleop_handoff import Mode, PolicyTeleopAdapterBase
from kinova_lfd.controllers import PIDController
from kinova_lfd.core.specs import ActionSpec
from kinova_lfd.rl.realtime import RealtimeRLController, Setpoint
from kinova_lfd.teleop.devices import DeviceBase

NUM_ARM_JOINTS = 7
GEN3_CONTINUOUS_JOINTS = (0, 2, 4, 6)
"""Gen3 7-DoF joints without position limits (joint_1, 3, 5, 7)."""


def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""
    return (np.asarray(x) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class JointVelocityTrackerCfg:
    """Gains and limits of :class:`JointVelocityTracker` (scalars or per-joint values)."""

    kp: float | Sequence[float] = 4.0
    """Proportional gain (1/s): rad/s of command per rad of error."""
    ki: float | Sequence[float] = 0.0
    """Integral gain (1/s^2)."""
    kd: float | Sequence[float] = 0.0
    """Damping on the measured joint velocity (unitless)."""
    kff: float = 1.0
    """Scale of the setpoint-velocity feedforward ``(q_target - q_target_prev) / policy_dt``."""
    i_limit: float = 0.2
    """Integrator clamp (rad*s)."""
    max_joint_vel: float | Sequence[float] = 0.5
    """Joint speed limit (rad/s). Clipped again to the robot's limits if given."""
    interpolate: bool = True
    """Ramp the target from the previous setpoint to the new one over one policy period,
    instead of stepping to it (like ``interpolate_joint_targets`` in the MuJoCo envs)."""


class JointVelocityTracker:
    """Map joint position setpoints to joint velocity commands.

    ``qd_cmd = kp * e + ki * integral(e) - kd * qd + kff * (q_target - q_target_prev) / policy_dt``

    with ``e = q_ref - q``. Errors on continuous joints are wrapped to [-pi, pi). The
    derivative acts on the measured velocity, so new setpoints do not cause kicks. The
    feedforward is only applied while the setpoint is fresh (within one policy period).
    """

    def __init__(
        self,
        cfg: JointVelocityTrackerCfg,
        policy_dt: float,
        num_joints: int = NUM_ARM_JOINTS,
        continuous_joints: Sequence[int] = GEN3_CONTINUOUS_JOINTS,
        robot_vel_limits: np.ndarray | None = None,
    ) -> None:
        """Initialize the tracker.

        Args:
            cfg: Gains and limits.
            policy_dt: Period between policy setpoints (s).
            num_joints: Number of tracked joints.
            continuous_joints: Indices of joints whose errors are wrapped to [-pi, pi).
            robot_vel_limits: Hardware joint speed limits (rad/s); the command never exceeds them.

        """
        self.cfg = cfg
        self.policy_dt = float(policy_dt)
        self.num_joints = int(num_joints)
        self._continuous = np.zeros(self.num_joints, dtype=bool)
        self._continuous[list(continuous_joints)] = True

        vel_limit = np.broadcast_to(np.asarray(cfg.max_joint_vel, dtype=np.float64), (self.num_joints,)).copy()
        if robot_vel_limits is not None:
            vel_limit = np.minimum(vel_limit, np.asarray(robot_vel_limits, dtype=np.float64)[: self.num_joints])
        self.vel_limit = vel_limit
        self.pid = PIDController(
            dim=self.num_joints,
            kp=np.asarray(cfg.kp, dtype=np.float64),
            ki=np.asarray(cfg.ki, dtype=np.float64),
            kd=np.asarray(cfg.kd, dtype=np.float64),
            i_limit=cfg.i_limit,
            out_limit=self.vel_limit,
        )
        self.last_error = np.zeros(self.num_joints)

    def reset(self) -> None:
        """Clear the PID state."""
        self.pid.reset()
        self.last_error[:] = 0.0

    def joint_error(self, target: np.ndarray, q: np.ndarray) -> np.ndarray:
        """``target - q``, wrapped on continuous joints."""
        diff = np.asarray(target, dtype=np.float64) - np.asarray(q, dtype=np.float64)
        return np.where(self._continuous, wrap_to_pi(diff), diff)

    def __call__(
        self,
        q_target: np.ndarray,
        q_target_prev: np.ndarray,
        setpoint_age: float,
        q: np.ndarray,
        qd: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Return the joint velocity command (rad/s).

        Args:
            q_target: Newest joint position setpoint (rad).
            q_target_prev: Previous setpoint (rad), for interpolation and feedforward.
            setpoint_age: Seconds since ``q_target`` was produced.
            q: Measured joint positions (rad).
            qd: Measured joint velocities (rad/s).
            dt: Control period (s).

        """
        step = self.joint_error(q_target, q_target_prev)
        fresh = setpoint_age < self.policy_dt
        if self.cfg.interpolate and fresh:
            alpha = float(np.clip((setpoint_age + dt) / self.policy_dt, 0.0, 1.0))
            q_ref = np.asarray(q_target_prev, dtype=np.float64) + alpha * step
        else:
            q_ref = np.asarray(q_target, dtype=np.float64)

        error = self.joint_error(q_ref, q)
        feedforward = self.cfg.kff * step / self.policy_dt if fresh else None
        self.last_error = error
        return self.pid(error, dt, measured_rate=np.asarray(qd, dtype=np.float64), feedforward=feedforward)


class RLTeleopAdapter(PolicyTeleopAdapterBase):
    """Viewer policy that switches between teleop and an RL joint-setpoint policy.

    The policy action is ``[q_target(7), gripper]``: absolute arm joint positions (rad) and a
    gripper command in ``gripper_range`` (``(-1, 1)`` for the MuJoCo RL tasks, mapped to the
    Kortex [0, 1]). The env's ``_get_observations()[obs_key]`` is fed to the policy unchanged.

    In POLICY the robot gets ``ActionSpec.JOINTS_VEL`` commands ``[qd(7), gripper]``. The
    policy hands back to teleop (safety stop) when:

    - the inference thread died or its newest setpoint is older than ``stale_after`` periods,
    - any joint is more than ``max_tracking_error`` rad from its setpoint.

    Setpoints are clamped to the env joint limits minus ``joint_limit_margin``.
    """

    policy_name = "RL policy"
    log_tag = "RL-TELEOP"

    def __init__(
        self,
        env: Any,
        teleop: DeviceBase,
        controller: RealtimeRLController,
        tracker: JointVelocityTracker,
        *,
        obs_key: str = "policy",
        max_policy_steps: int = 0,
        max_tracking_error: float = 0.5,
        stale_after: float = 3.0,
        joint_limit_margin: float = 0.05,
        gripper_range: tuple[float, float] = (-1.0, 1.0),
        gripper_deadband: float = 0.05,
        home_joint_pos: Sequence[float] | None = None,
        home_timeout: float = 30.0,
    ) -> None:
        """Initialize the adapter.

        Args:
            env: Kortex env (needs ``_joint_positions``, ``_joint_velocities``, ``_get_observations``,
                ``step_dt``; ``move_to_joint_pose`` if ``home_joint_pos`` is set).
            teleop: Teleop device (keyboard, Xbox, ...).
            controller: Background RL inference controller.
            tracker: Joint position setpoint -> joint velocity PID.
            obs_key: Key of the policy observation in ``env._get_observations()``.
            max_policy_steps: Hand back to teleop after this many control steps in POLICY (0 = no limit).
            max_tracking_error: Safety stop when any joint error exceeds this (rad).
            stale_after: Safety stop when the newest setpoint is older than this many policy periods.
            joint_limit_margin: Keep setpoints this far (rad) inside the env joint limits.
            gripper_range: ``(open, closed)`` values of the policy's gripper output.
            gripper_deadband: Ignore gripper changes smaller than this (in [0, 1] units), so the
                gripper is not re-commanded every control step.
            home_joint_pos: If set, move (blocking) to these arm joint positions before the policy starts.
            home_timeout: Timeout of the homing move (s).

        """
        self.controller = controller
        self.tracker = tracker
        self.obs_key = obs_key
        self.max_tracking_error = float(max_tracking_error)
        self.stale_after = float(stale_after)
        self.gripper_range = (float(gripper_range[0]), float(gripper_range[1]))
        self.gripper_deadband = float(gripper_deadband)
        self.home_joint_pos = None if home_joint_pos is None else np.asarray(home_joint_pos, dtype=np.float64)
        self.home_timeout = float(home_timeout)
        super().__init__(env, teleop, max_policy_steps=max_policy_steps)

        lower = np.asarray(getattr(env, "_robot_dof_lower_limits", np.full(NUM_ARM_JOINTS, -np.inf)), dtype=float)
        upper = np.asarray(getattr(env, "_robot_dof_upper_limits", np.full(NUM_ARM_JOINTS, np.inf)), dtype=float)
        self._q_lower = lower[:NUM_ARM_JOINTS] + joint_limit_margin
        self._q_upper = upper[:NUM_ARM_JOINTS] - joint_limit_margin

        self._last_setpoint: Setpoint | None = None
        self._last_age = 0.0

    # ------------------------------------------------------------------------------------------
    # PolicyTeleopAdapterBase hooks

    def _reset_policy(self) -> None:
        self.controller.reset()
        self.tracker.reset()
        self._last_setpoint = None

    def _prepare_policy(self) -> None:
        if self.home_joint_pos is not None:
            print(f"[INFO][{self.log_tag}] Moving to the policy start pose...")
            if not self.env.move_to_joint_pose(self.home_joint_pos, timeout=self.home_timeout):
                print(f"[WARN][{self.log_tag}] Start-pose move timed out; starting the policy from here.")
        # Blocking first inference so a setpoint exists before the first control step.
        self.controller.start(self._policy_obs(self.env._get_observations()))

    def _policy_status(self) -> str:
        if self._last_setpoint is None:
            return "waiting"
        err = float(np.max(np.abs(self.tracker.last_error)))
        return f"sp {self._last_setpoint.count} age {self._last_age * 1000:.0f}ms err {err:.3f}rad"

    def hold_action(self) -> tuple[np.ndarray, ActionSpec]:
        """Zero joint speeds in POLICY, otherwise the base zero twist."""
        if self.mode is Mode.POLICY:
            return np.array([0.0] * NUM_ARM_JOINTS + [self._policy_gripper]), ActionSpec.JOINTS_VEL
        return super().hold_action()

    def _policy_action(self, observation: Any) -> tuple[np.ndarray, ActionSpec]:
        if not self.controller.alive:
            reason = f"inference thread stopped ({self.controller.error!r})"
            return self._safety_stop(reason)

        self.controller.push_observation(self._policy_obs(observation))
        setpoint = self.controller.latest_setpoint()
        if setpoint is None:
            return self._safety_stop("no policy setpoint")
        age = time.perf_counter() - setpoint.stamp
        self._last_setpoint, self._last_age = setpoint, age
        if age > self.stale_after * self.controller.policy_dt:
            return self._safety_stop(f"setpoint is {age * 1000:.0f} ms old")

        q = np.asarray(self.env._joint_positions, dtype=np.float64)[:NUM_ARM_JOINTS]
        qd = np.asarray(self.env._joint_velocities, dtype=np.float64)[:NUM_ARM_JOINTS]
        q_target = self._clamp_joints(setpoint.action[:NUM_ARM_JOINTS])
        q_target_prev = self._clamp_joints(setpoint.prev_action[:NUM_ARM_JOINTS])

        error = self.tracker.joint_error(q_target, q)
        worst = int(np.argmax(np.abs(error)))
        if abs(error[worst]) > self.max_tracking_error:
            return self._safety_stop(
                f"joint_{worst + 1} is {error[worst]:+.3f} rad from its setpoint (limit {self.max_tracking_error})"
            )

        qd_cmd = self.tracker(q_target, q_target_prev, age, q, qd, dt=float(self.env.step_dt))
        self._update_gripper(setpoint.action[NUM_ARM_JOINTS])
        return np.concatenate((qd_cmd, [self._policy_gripper])), ActionSpec.JOINTS_VEL

    # ------------------------------------------------------------------------------------------
    # Helpers

    def _policy_obs(self, observation: Any) -> np.ndarray:
        obs = observation[self.obs_key] if isinstance(observation, dict) else observation
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def _clamp_joints(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64), self._q_lower, self._q_upper)

    def _update_gripper(self, raw: float) -> None:
        """Map the policy gripper output to [0, 1], with a deadband against command spam."""
        open_v, closed_v = self.gripper_range
        gripper = float(np.clip((float(raw) - open_v) / (closed_v - open_v), 0.0, 1.0))
        if abs(gripper - self._policy_gripper) >= self.gripper_deadband or gripper in (0.0, 1.0):
            self._policy_gripper = gripper

    def _safety_stop(self, reason: str) -> tuple[np.ndarray, ActionSpec]:
        hold = np.array([0.0] * NUM_ARM_JOINTS + [self._policy_gripper]), ActionSpec.JOINTS_VEL
        self._return_to_teleop(f"Safety stop: {reason}")
        return hold
