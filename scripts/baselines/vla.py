r"""vla.py.

Teleoperation (keyboard, Xbox, ...) of the real Gen3 with an on-demand OpenVLA rollout.

OpenVLA runs in a separate, persistent server so the 7B weights stay on the GPU. Start it first::

    openvla_server --port 8004

Then, from the repository root::

    python -m scripts.baselines.vla --instruction "pick up the red cube"

Press G (keyboard) / X (Xbox) to hand control to OpenVLA, and again to take it back. The
instruction is fixed for the whole run.

Smoke test without moving the arm (reads live robot state + camera, queries OpenVLA, never sends a
command; frames and actions are saved under ``--dry-run-dir``)::

    python -m scripts.baselines.vla --instruction "pick up the pink cube" --dry-run --dry-run-steps 20

Written by Will Solow, 2026.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from lerobot.robots import Robot

from kinova_lfd.baselines.openvla.adapter import (
    VlaActionToTwist,
    VlaActionToTwistCfg,
    VlaTeleopAdapter,
    base_twist_to_tcp,
)
from kinova_lfd.baselines.openvla.open_vla import DEFAULT_PORT, DEFAULT_UNNORM_KEY, OpenVlaCfg, OpenVlaClient
from kinova_lfd.data_collection import make_robot, make_robot_config
from kinova_lfd.envs.base.viewers import KortexViewer
from kinova_lfd.envs.le_robot.base import EE_POSE_KEYS
from kinova_lfd.teleop.factory import add_teleop_device_arg, make_teleop_device

parser = argparse.ArgumentParser(description="Teleop + OpenVLA on the real Kortex Gen3.")
parser.add_argument("--instruction", type=str, required=True, help="Natural language goal, e.g. 'pick up the cube'.")
parser.add_argument("--robot_ip", type=str, default="192.168.1.10", help="Robot IP.")
parser.add_argument("--control-dt", type=float, default=1.0 / 20.0, help="Robot control period (s).")
parser.add_argument("--pos-sensitivity", type=float, default=0.15, help="Teleop linear speed (m/s).")
parser.add_argument(
    "--rot-sensitivity", type=float, default=float(np.deg2rad(10.0)), help="Teleop angular speed (rad/s)."
)

vla = parser.add_argument_group("OpenVLA")
vla.add_argument("--server-url", type=str, default=f"http://127.0.0.1:{DEFAULT_PORT}", help="OpenVLA server URL.")
vla.add_argument(
    "--unnorm-key", type=str, default=DEFAULT_UNNORM_KEY, help="Dataset statistics used to un-normalize actions."
)
vla.add_argument("--camera", type=str, choices=("tabletop", "wrist"), default="tabletop", help="Camera fed to OpenVLA.")
vla.add_argument("--image-size", type=int, default=224, help="Square size frames are resized to before sending.")
vla.add_argument("--timeout", type=float, default=30.0, help="Per-request timeout (s).")
vla.add_argument(
    "--max-action-age", type=float, default=5.0, help="Hand back to teleop if no new action arrives for this long (s)."
)
vla.add_argument(
    "--max-policy-steps",
    type=int,
    default=0,
    help="Hand control back to teleop after this many control steps (0 = no limit).",
)

conv = parser.add_argument_group("OpenVLA action -> TCP twist")
conv.add_argument(
    "--action-dt", type=float, default=0.2, help="Seconds one OpenVLA action spans (Bridge: 5 Hz -> 0.2)."
)
conv.add_argument("--action-scale", type=float, default=1.0, help="Multiplier on the commanded twist.")
conv.add_argument("--max-lin-speed", type=float, default=0.15, help="Linear speed limit (m/s).")
conv.add_argument("--max-ang-speed", type=float, default=0.5, help="Angular speed limit (rad/s).")
conv.add_argument(
    "--axis-map",
    type=str,
    default="x,y,z",
    help="Signed OpenVLA axis driving each robot base axis, e.g. 'x,y,z' (identity) or '-y,x,z'.",
)
conv.add_argument(
    "--round-gripper",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Round the gripper command to 0/1 at 0.5.",
)

dry = parser.add_argument_group("Dry run (no robot commands)")
dry.add_argument(
    "--dry-run",
    action="store_true",
    help="Query OpenVLA on live robot observations and print the actions without commanding the arm.",
)
dry.add_argument("--dry-run-steps", type=int, default=20, help="Number of OpenVLA queries in the dry run.")
dry.add_argument(
    "--dry-run-dir", type=Path, default=Path("_outputs/vla_dry_run"), help="Where dry-run frames and actions go."
)

add_teleop_device_arg(parser, default="xbox")
args_cli = parser.parse_args()


def wait_for_camera(robot: Robot, camera: str, timeout: float = 10.0) -> None:
    """Block until ``robot.get_observation()`` contains ``camera``."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if camera in robot.get_observation():
            return
        time.sleep(0.05)
    raise RuntimeError(f"No {camera} camera frame within {timeout:.1f}s; check the camera stream.")


def _fmt(v: np.ndarray, precision: int = 4) -> str:
    return np.array2string(np.asarray(v), precision=precision, suppress_small=True, floatmode="fixed")


def dry_run(robot: Robot, client: OpenVlaClient, converter: VlaActionToTwist, steps: int, out_dir: Path) -> None:
    """Query OpenVLA on live robot observations without ever commanding the arm.

    Each step refreshes the Kortex feedback (read-only ``RefreshFeedback``; ``env.step`` and
    ``robot.send_action`` are never called), reads the policy camera and TCP pose from
    ``robot.get_observation()``, queries the server synchronously and converts the action to the
    base-frame twist and the tool-frame ``TWIST_TCP`` command the real run would send. Frames, raw
    actions, twists and poses are saved to ``out_dir``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    camera = args_cli.camera
    raws, twists, tcp_cmds, poses, latencies = [], [], [], [], []
    print(f"[DRY-RUN] {steps} queries, NO commands are sent to the robot. Saving to {out_dir}/")
    print(f"[DRY-RUN] raw = OpenVLA [dx dy dz droll dpitch dyaw grip(1=open)] ({args_cli.unnorm_key} units)")
    print("[DRY-RUN] twist = base frame [vx vy vz (m/s) wx wy wz (rad/s) grip(1=closed)] after conversion + limits")
    print("[DRY-RUN] tcp   = the same twist in the tool frame, i.e. the TWIST_TCP command that would be sent")
    for i in range(steps):
        robot.env._update_robot_info()  # read-only feedback refresh
        obs = robot.get_observation()
        frame = obs.get(camera)
        if frame is None:
            print(f"[DRY-RUN] step {i}: no {camera} frame, skipping")
            time.sleep(0.1)
            continue
        if i == 0:
            print(f"[DRY-RUN] {camera} frame {frame.shape} {frame.dtype}, mean pixel {frame.mean():.1f}")
        pose = np.array([obs[k] for k in EE_POSE_KEYS])
        start = time.perf_counter()
        action = client.predict(frame, args_cli.instruction)
        latency = time.perf_counter() - start
        twist = converter(action)
        tcp_cmd = base_twist_to_tcp(twist, pose[3:7])
        cv2.imwrite(str(out_dir / f"frame_{i:03d}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        raws.append(action)
        twists.append(twist)
        tcp_cmds.append(tcp_cmd)
        poses.append(pose)
        latencies.append(latency)
        print(
            f"[DRY-RUN] {i:3d} {latency * 1000:5.0f} ms  tcp_xyz={_fmt(pose[:3], 3)}\n"
            f"           raw  ={_fmt(action)}\n"
            f"           twist={_fmt(twist)}\n"
            f"           tcp  ={_fmt(tcp_cmd)}"
        )

    if not raws:
        print("[DRY-RUN] No actions received.")
        return
    raw, twist, lat = np.asarray(raws), np.asarray(twists), np.asarray(latencies)
    np.savez(
        out_dir / "actions.npz",
        raw=raw,
        twist=twist,
        tcp_cmd=np.asarray(tcp_cmds),
        tcp_pose=np.asarray(poses),
        latency_s=lat,
        instruction=args_cli.instruction,
        unnorm_key=args_cli.unnorm_key,
    )
    lin_speed = np.linalg.norm(twist[:, :3], axis=1)
    ang_speed = np.linalg.norm(twist[:, 3:6], axis=1)
    print("\n[DRY-RUN] ---- summary ----")
    print(f"[DRY-RUN] actions received: {len(raw)}/{steps}, all finite: {bool(np.isfinite(raw).all())}")
    print(f"[DRY-RUN] latency ms: mean {lat.mean() * 1000:.0f}, max {lat.max() * 1000:.0f}")
    print(f"[DRY-RUN] raw mean {_fmt(raw.mean(0))}")
    print(f"[DRY-RUN] raw std  {_fmt(raw.std(0))}")
    print(f"[DRY-RUN] raw min  {_fmt(raw.min(0))}")
    print(f"[DRY-RUN] raw max  {_fmt(raw.max(0))}")
    print(
        f"[DRY-RUN] twist |v| m/s: mean {lin_speed.mean():.3f} max {lin_speed.max():.3f} "
        f"(limit {converter.cfg.max_lin_speed:g}, {np.mean(lin_speed >= converter.cfg.max_lin_speed - 1e-9):.0%} at limit)"
    )
    print(
        f"[DRY-RUN] twist |w| rad/s: mean {ang_speed.mean():.3f} max {ang_speed.max():.3f} "
        f"(limit {converter.cfg.max_ang_speed:g}, {np.mean(ang_speed >= converter.cfg.max_ang_speed - 1e-9):.0%} at limit)"
    )
    print(f"[DRY-RUN] gripper cmd (1=closed): {_fmt(twist[:, 6], 2)}")
    print(f"[DRY-RUN] Saved frames + actions.npz to {out_dir}/")


def main() -> None:
    """Run teleop with an on-demand OpenVLA policy on the Kortex Gen3."""
    client = OpenVlaClient(
        OpenVlaCfg(
            server_url=args_cli.server_url,
            timeout_s=args_cli.timeout,
            unnorm_key=args_cli.unnorm_key,
            image_size=args_cli.image_size,
        )
    )
    info = client.check_ready()  # fail fast before connecting to the robot
    converter = VlaActionToTwist(
        VlaActionToTwistCfg(
            action_dt=args_cli.action_dt,
            action_scale=args_cli.action_scale,
            max_lin_speed=args_cli.max_lin_speed,
            max_ang_speed=args_cli.max_ang_speed,
            axis_map=args_cli.axis_map,
            round_gripper=args_cli.round_gripper,
        )
    )

    use_wrist = args_cli.camera == "wrist"
    robot_cfg = make_robot_config(
        "kortex_tcp_gen3",
        robot_ip=args_cli.robot_ip,
        dt=args_cli.control_dt,
        action_spec="TWIST_TCP",
        use_wrist_camera=use_wrist,
        use_tabletop_camera=not use_wrist,
    )
    robot = make_robot(robot_cfg)
    robot.connect()
    wait_for_camera(robot, args_cli.camera)

    print(
        f"[INFO][VLA-TELEOP] server={args_cli.server_url} model={info.get('model_id')} "
        f"unnorm_key={args_cli.unnorm_key}\n"
        f"[INFO][VLA-TELEOP] instruction={args_cli.instruction!r} camera={args_cli.camera} "
        f"control_dt={robot.env.step_dt * 1000:g} ms action_dt={args_cli.action_dt * 1000:g} ms "
        f"axis_map={args_cli.axis_map}"
    )

    if args_cli.dry_run:
        try:
            dry_run(robot, client, converter, args_cli.dry_run_steps, args_cli.dry_run_dir)
        finally:
            robot.disconnect()
        return

    teleop = make_teleop_device(
        args_cli.teleop_device,
        pos_sensitivity=args_cli.pos_sensitivity,
        rot_sensitivity=args_cli.rot_sensitivity,
    )
    policy = VlaTeleopAdapter(
        robot,
        teleop,
        client=client,
        instruction=args_cli.instruction,
        converter=converter,
        camera=args_cli.camera,
        max_action_age=args_cli.max_action_age,
        max_policy_steps=args_cli.max_policy_steps,
    )
    try:
        KortexViewer(
            robot.env,
            policy,
            view_tabletop=not use_wrist,
            view_wrist=use_wrist,
        ).run()
    finally:
        policy.worker.stop()


if __name__ == "__main__":
    main()
