"""Shared helpers for teleop + RL-policy handoff scripts."""

import argparse
from pathlib import Path

import torch

from kinova_lfd.agents.rl.rl_adapter import JointVelocityTrackerCfg

EXPORTED_POLICY = Path("exported") / "agent.pt"
"""Where ``MjlabOnPolicyRunner.export_policy_to_jit`` writes the policy, relative to the run dir."""


def _floats(text: str) -> float | list[float]:
    """Parse ``"2.0"`` or ``"2,2,2,2,1,1,1"`` into a float or a per-joint list."""
    values = [float(v) for v in text.split(",") if v.strip()]
    return values[0] if len(values) == 1 else values


def add_rl_args(parser: argparse.ArgumentParser) -> None:
    """Add RL-policy and joint-velocity PID arguments to the argparser."""
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="TorchScript policy (exported/agent.pt), a run dir, or a model_<N>.pt next to exported/.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for the policy.")
    parser.add_argument("--policy-hz", type=float, default=50.0, help="Policy rate; match the training env step rate.")
    parser.add_argument(
        "--control-hz", type=float, default=100.0, help="Robot control (PID) rate; should exceed --policy-hz."
    )
    parser.add_argument("--obs-key", type=str, default="policy", help="Observation key fed to the policy.")

    pid = parser.add_argument_group("Joint velocity PID (scalar or comma-separated per-joint values)")
    defaults = JointVelocityTrackerCfg()
    pid.add_argument("--kp", type=_floats, default=defaults.kp, help="Proportional gain (1/s).")
    pid.add_argument("--ki", type=_floats, default=defaults.ki, help="Integral gain (1/s^2).")
    pid.add_argument("--kd", type=_floats, default=defaults.kd, help="Damping on measured joint velocity.")
    pid.add_argument("--kff", type=float, default=defaults.kff, help="Setpoint-velocity feedforward scale.")
    pid.add_argument("--i-limit", type=float, default=defaults.i_limit, help="Integrator clamp (rad*s).")
    pid.add_argument("--max-joint-vel", type=_floats, default=defaults.max_joint_vel, help="Joint speed limit (rad/s).")
    pid.add_argument(
        "--interpolate",
        action=argparse.BooleanOptionalAction,
        default=defaults.interpolate,
        help="Ramp between consecutive setpoints over one policy period.",
    )

    safety = parser.add_argument_group("Safety")
    safety.add_argument(
        "--max-tracking-error", type=float, default=0.5, help="Safety stop above this joint error (rad)."
    )
    safety.add_argument(
        "--stale-after", type=float, default=3.0, help="Safety stop when the setpoint is this many periods old."
    )
    safety.add_argument(
        "--joint-limit-margin", type=float, default=0.05, help="Keep setpoints this far inside joint limits (rad)."
    )
    parser.add_argument(
        "--max-policy-steps",
        type=int,
        default=0,
        help="Hand control back to teleop after this many control steps (0 = no limit).",
    )
    parser.add_argument(
        "--home-joint-pos",
        type=_floats,
        default=None,
        help="Comma-separated arm joint positions (rad) to move to before each policy run.",
    )


def tracker_cfg_from_args(args: argparse.Namespace) -> JointVelocityTrackerCfg:
    """Build the PID config from :func:`add_rl_args` arguments."""
    return JointVelocityTrackerCfg(
        kp=args.kp,
        ki=args.ki,
        kd=args.kd,
        kff=args.kff,
        i_limit=args.i_limit,
        max_joint_vel=args.max_joint_vel,
        interpolate=args.interpolate,
    )


def resolve_policy_path(checkpoint: str | Path) -> Path:
    """Find the exported TorchScript policy for a checkpoint path."""
    path = Path(checkpoint).expanduser().resolve()
    candidates = [path / EXPORTED_POLICY] if path.is_dir() else [path, path.parent / EXPORTED_POLICY]
    for candidate in candidates:
        if candidate.is_file() and _is_torchscript(candidate):
            return candidate
    raise FileNotFoundError(
        f"No TorchScript policy found for {checkpoint}. Run scripts/rl/mj_play.py on the checkpoint first; "
        f"it exports <run>/{EXPORTED_POLICY}."
    )


def _is_torchscript(path: Path) -> bool:
    try:
        torch.jit.load(str(path), map_location="cpu")
    except RuntimeError:
        return False
    return True


def load_jit_policy(checkpoint: str | Path, device: str = "cpu") -> tuple[torch.jit.ScriptModule, Path]:
    """Load the RSL-RL exported TorchScript policy (observation normalizer included)."""
    path = resolve_policy_path(checkpoint)
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    policy = torch.jit.load(str(path), map_location=device)
    policy.eval()
    return policy, path
