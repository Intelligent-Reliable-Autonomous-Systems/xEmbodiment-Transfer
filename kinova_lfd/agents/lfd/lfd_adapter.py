from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.processor import PolicyProcessorPipeline
from lerobot.robots import Robot

from kinova_lfd.agents.teleop_handoff import PolicyTeleopAdapterBase
from kinova_lfd.core.specs import ActionSpec
from kinova_lfd.envs.le_robot.base import TWIST_TCP_KEYS
from kinova_lfd.imitation.realtime import RealtimeDiffusionController
from kinova_lfd.teleop.devices import DeviceBase


class PolicyIO(Protocol):
    """Policy-specific glue between the LeRobot robot and the diffusion controller.

    ``make_batch`` turns a robot observation into a normalized policy batch; ``to_twist`` turns
    one controller action (robot units) into a 7-d ``TWIST_TCP`` command
    (``tcp.vx .. tcp.wz, gripper.pos``). ``reset(gripper)`` runs when the policy takes over,
    with the gripper command currently held by teleop.
    """

    def reset(self, gripper: float) -> None: ...

    def make_batch(self, obs: dict[str, Any]) -> dict[str, Any]: ...

    def to_twist(self, action: Any, obs: dict[str, Any]) -> np.ndarray: ...


class TwistPolicyIO:
    """Policies trained on ``record_gen3.py`` data: dataset-native features, TWIST_TCP actions."""

    def __init__(
        self, preprocessor: PolicyProcessorPipeline, ds_features: dict[str, Any], robot: Robot, device: Any
    ) -> None:
        policy_keys = tuple(ds_features["action"]["names"])
        if policy_keys != TWIST_TCP_KEYS:
            raise ValueError(f"TwistPolicyIO needs a TWIST_TCP policy; got action names {list(policy_keys)}.")
        self.preprocessor = preprocessor
        self.ds_features = ds_features
        self.robot = robot
        self.device = device

    def reset(self, gripper: float) -> None:
        del gripper

    def make_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        obs_frame = build_inference_frame(
            observation=obs, ds_features=self.ds_features, device=self.device, robot_type=self.robot.name
        )
        return self.preprocessor(obs_frame)

    def to_twist(self, action: Any, obs: dict[str, Any]) -> np.ndarray:
        del obs
        robot_action = make_robot_action(action, self.ds_features)
        return np.asarray([robot_action[key] for key in TWIST_TCP_KEYS], dtype=np.float64)


class DiffusionTeleopAdapter(PolicyTeleopAdapterBase):
    """Viewer policy that switches between teleop and a diffusion policy.

    The mode machine, button bindings and gripper handoff live in
    :class:`~kinova_lfd.agents.teleop_handoff.PolicyTeleopAdapterBase`.

    Only TCP twists are sent to the robot: teleop, stop, and the policy all return
    ``ActionSpec.TWIST_TCP``. The policy observation comes from the LeRobot robot
    (``robot.get_observation()``); ``io`` (:class:`PolicyIO`) builds the policy batch and
    turns each action into a twist: :class:`TwistPolicyIO` for twist-trained policies,
    ``ImMimicPoseIO`` for absolute-pose (ImMimic) policies.
    """

    policy_name = "diffusion policy"
    log_tag = "LFD-TELEOP"

    def __init__(
        self,
        robot: Robot,
        teleop: DeviceBase,
        controller: RealtimeDiffusionController,
        io: PolicyIO,
        max_policy_steps: int = 0,
        done_fn: Callable[[Any], bool] | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            robot: Connected LeRobot Gen3 robot (``MjGen3Robot`` / ``KortexTcpGen3Robot``)
                configured with ``action_spec="TWIST_TCP"``.
            teleop: Teleop device (keyboard, Xbox, ...). Devices without an entry in
                :data:`BINDINGS` (e.g. VR) can move the arm but have no mode buttons.
            controller: Realtime diffusion controller (with postprocessor) producing robot-unit actions.
            io: Observation / action glue for the policy type (:class:`PolicyIO`).
            max_policy_steps: Hand back to teleop after this many policy steps (0 = no limit).
            done_fn: Optional ``done_fn(env) -> bool``; hands back to teleop when it returns True.

        """
        action_keys = tuple(robot.action_features)
        if action_keys != TWIST_TCP_KEYS:
            raise ValueError(f"DiffusionTeleopAdapter needs a TWIST_TCP robot; got action keys {list(action_keys)}.")

        self.robot = robot
        self.controller = controller
        self.io = io
        self.done_fn = done_fn
        super().__init__(robot.env, teleop, max_policy_steps=max_policy_steps)

    def _policy_status(self) -> str:
        return f"replans {self.controller._replan_count}"

    def _reset_policy(self) -> None:
        # Fresh observation history; the first policy step runs a blocking warmup inference.
        self.controller.reset()

    def _prepare_policy(self) -> None:
        self.io.reset(self._policy_gripper)

    def _policy_action(self, observation: Any) -> tuple[np.ndarray, ActionSpec]:
        del observation  # The policy reads the LeRobot robot observation.
        obs = self.robot.get_observation()
        action = self.controller.step(self.io.make_batch(obs))
        twist = self.io.to_twist(action, obs)
        self._policy_gripper = float(twist[-1])

        stop_reason = getattr(self.io, "stop_reason", None)
        if stop_reason:
            self._return_to_teleop(f"Safety stop: {stop_reason}")
        elif self.done_fn is not None and self.done_fn(self.env):
            self._return_to_teleop("Policy task complete")

        return twist, ActionSpec.TWIST_TCP
