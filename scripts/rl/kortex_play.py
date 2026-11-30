r"""kortex_play.py.

Teleoperation (keyboard, Xbox, ...) of the real Gen3 with an on-demand RL policy rollout.

The RL policy outputs joint position setpoints ``[q_target(7), gripper]`` and runs on its own
thread at ``--policy-hz``. Every control step (``--control-hz``) a PID maps the newest setpoint
to joint velocities, which are sent with ``ActionSpec.JOINTS_VEL``. The env observation
(``env._get_observations()[--obs-key]``) is fed to the policy unchanged.
Press G (keyboard) / X (Xbox) to hand control to the policy, and again to take it back.

Run from the repository root::

    python -m scripts.rl.kortex_play --checkpoint _logs/rsl_rl/<experiment>/<run>/exported/agent.pt

Export the TorchScript policy first with ``scripts/rl/mj_play.py``.

Written by Will Solow, 2026.
"""

import argparse

import numpy as np

from kinova_lfd.agents.rl import JointVelocityTracker, RLTeleopAdapter
from kinova_lfd.agents.rl.util import add_rl_args, load_jit_policy, tracker_cfg_from_args
from kinova_lfd.envs.base.viewers import KortexViewer
from kinova_lfd.envs.factory import create_env
from kinova_lfd.rl.realtime import RealtimeRLController
from kinova_lfd.teleop.factory import add_teleop_device_arg, make_teleop_device

parser = argparse.ArgumentParser(description="Teleop + RL policy (joint setpoints -> PID joint velocity) on the Gen3.")
parser.add_argument("--robot_ip", type=str, default="192.168.1.10", help="Robot IP.")
parser.add_argument("--pos-sensitivity", type=float, default=0.15, help="Teleop linear speed (m/s).")
parser.add_argument(
    "--rot-sensitivity", type=float, default=float(np.deg2rad(10.0)), help="Teleop angular speed (rad/s)."
)
parser.add_argument("--wrist-camera", action=argparse.BooleanOptionalAction, default=True, help="Use the wrist camera.")
parser.add_argument(
    "--tabletop-camera", action=argparse.BooleanOptionalAction, default=False, help="Use the tabletop camera."
)

add_rl_args(parser)
add_teleop_device_arg(parser, default="xbox")
args_cli = parser.parse_args()


def main() -> None:
    """Run teleop with an on-demand RL policy on the Kortex Gen3."""
    if args_cli.control_hz < args_cli.policy_hz:
        print(
            f"[WARN][RL-TELEOP] --control-hz ({args_cli.control_hz:g}) is below --policy-hz ({args_cli.policy_hz:g}); "
            "the PID cannot track between setpoints."
        )

    policy, policy_path = load_jit_policy(args_cli.checkpoint, device=args_cli.device)

    env = create_env(
        "Kortex-TCP-Gen3-v0",
        {
            "robot_ip": args_cli.robot_ip,
            "dt": 1.0 / args_cli.control_hz,
            "use_wrist_camera": args_cli.wrist_camera,
            "use_tabletop_camera": args_cli.tabletop_camera,
        },
    )
    env.reset()

    controller = RealtimeRLController(policy, policy_hz=args_cli.policy_hz, device=args_cli.device)
    tracker = JointVelocityTracker(
        tracker_cfg_from_args(args_cli),
        policy_dt=controller.policy_dt,
        robot_vel_limits=getattr(env, "arm_joint_velocity_limits", None),
    )
    print(
        f"[INFO][RL-TELEOP] policy={policy_path}\n"
        f"[INFO][RL-TELEOP] policy_hz={args_cli.policy_hz:g} control_hz={1.0 / env.step_dt:g} "
        f"max_joint_vel={np.round(tracker.vel_limit, 3).tolist()} rad/s"
    )

    teleop = make_teleop_device(
        args_cli.teleop_device,
        pos_sensitivity=args_cli.pos_sensitivity,
        rot_sensitivity=args_cli.rot_sensitivity,
    )
    adapter = RLTeleopAdapter(
        env,
        teleop,
        controller,
        tracker,
        obs_key=args_cli.obs_key,
        max_policy_steps=args_cli.max_policy_steps,
        max_tracking_error=args_cli.max_tracking_error,
        stale_after=args_cli.stale_after,
        joint_limit_margin=args_cli.joint_limit_margin,
        home_joint_pos=args_cli.home_joint_pos,
    )
    try:
        KortexViewer(env, adapter, view_tabletop=args_cli.tabletop_camera, view_wrist=args_cli.wrist_camera).run()
    finally:
        controller.reset()


if __name__ == "__main__":
    main()
