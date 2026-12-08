"""real2sim_mj_play.py.

Visualize a policy trained with ``real2sim_mj_train.py`` in the MuJoCo viewer. The scene, goal ghost and
reference trajectory are rebuilt from the same human-demo dataset episode.

Usage:
    python scripts/rl/real2sim_mj_play.py --dataset-path _data/human_demo --episode 0
    python scripts/rl/real2sim_mj_play.py --checkpoint-file _logs/rsl_rl/mj_real2sim/<run>/model_400.pt
    # evaluate under perturbations
    python scripts/rl/real2sim_mj_play.py --env.pushes.enabled True --env.domain-rand.enabled True

The env is rebuilt with the settings saved in ``<run>/params/env.yaml`` (``--use-run-env-cfg False`` uses the
current defaults); explicit ``--env.*`` flags override them.

Without ``--checkpoint-file`` the latest checkpoint of the latest run under
``<log-root>/<agent.experiment-name>`` is used (``--agent.load-run`` / ``--agent.load-checkpoint`` select
others). Pushes, physics randomization and the curriculum are off unless enabled on the command line.

Written by Will Solow and Jeff Jewett, 2026
"""

import dataclasses
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.utils.os import get_checkpoint_path

from kinova_lfd.baselines.real2sim import MjReal2SimEnv, MjReal2SimEnvCfg
from kinova_lfd.baselines.real2sim.cli import Real2SimRunConfig, parse_real2sim_cli
from kinova_lfd.baselines.real2sim.demo import HumanDemo
from kinova_lfd.core.specs import ActionSpec
from kinova_lfd.envs.base.viewers.mujoco_viewer import MjViewer
from kinova_lfd.rl.vecenv import RslRlVecEnvWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

RUN_CFG_SKIP = {"scene", "sim", "viewer", "device", "log_dir", "seed", "enable_cameras", "events"}
"""Env-config fields never taken from the training run (runtime / visualization settings)."""
LEGACY_FIELD_DEFAULTS: dict[str, Any] = {
    "rotation_smooth_window": 1,
    "unwrap_symmetry": False,
    "use_scene_scan": False,
}
"""Values that reproduce training for runs saved before these fields existed."""


class _RunCfgLoader(yaml.SafeLoader):
    """Safe loader for ``params/env.yaml``: mjlab's ``dump_yaml`` writes tuples as ``!!python/tuple`` and a few
    objects (under ``scene`` / ``viewer``, which are not reused) as ``!!python/name|object``. Tuples become
    tuples, every other Python tag becomes ``None``; nothing is imported or executed."""


_RunCfgLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node, deep=True))
)
_RunCfgLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


@dataclass
class PlayConfig(Real2SimRunConfig):
    """Visualize a trained real2sim RSL-RL policy."""

    checkpoint_file: str | None = None
    """Explicit checkpoint file. If unset, ``agent.load_run`` / ``agent.load_checkpoint`` select one."""
    viewer: str = "auto"
    """Mujoco viewer backend (``auto`` picks ``native`` when a display is available)."""
    export_policy: bool = True
    """Export the loaded policy as TorchScript to ``<run>/exported/agent.pt``."""
    use_run_env_cfg: bool = True
    """Reuse the demo / reward / termination settings saved in ``<run>/params/env.yaml`` so the policy sees
    the environment it was trained in. ``--env.*``, ``--dataset-path`` and ``--episode`` flags still win."""


class ViewerVecEnvWrapper(RslRlVecEnvWrapper):
    """RSL-RL wrapper whose ``step`` accepts the ``action_spec`` keyword that ``MjViewer`` passes.

    ``MjViewer._execute_step`` calls ``env.step(actions, action_spec=...)``; ``RslRlVecEnvWrapper.step`` only
    takes ``actions``. ``MjReal2SimEnv`` always interprets actions as relative arm joint targets + gripper,
    so the spec is dropped.
    """

    def step(self, actions: torch.Tensor, action_spec: ActionSpec | None = None) -> tuple:
        del action_spec
        return super().step(actions)


def _cli_env_fields() -> set[str]:
    """Env-config fields set explicitly on the command line (``--env.a-b`` -> ``a_b``, ``--env.x.y`` -> ``x.y``)."""
    fields = set()
    for arg in sys.argv[1:]:
        if arg.startswith("--env."):
            fields.add(arg[len("--env.") :].split("=")[0].replace("-", "_"))
        elif arg.split("=")[0] == "--dataset-path":
            fields.add("dataset_path")
        elif arg.split("=")[0] == "--episode":
            fields.add("episode_index")
    return fields


def apply_run_env_cfg(env_cfg: MjReal2SimEnvCfg, run_dir: Path) -> MjReal2SimEnvCfg:
    """Overlay ``<run_dir>/params/env.yaml`` onto ``env_cfg`` (except CLI-set and runtime fields)."""
    path = run_dir / "params" / "env.yaml"
    if not path.exists():
        print(f"[WARN] {path} not found; playing with the current env defaults.")
        return env_cfg
    with open(path) as f:
        saved = yaml.load(f, Loader=_RunCfgLoader) or {}
    cli = _cli_env_fields()
    updates: dict[str, Any] = {}
    for f in dataclasses.fields(env_cfg):
        name = f.name
        if name in RUN_CFG_SKIP or name in cli:
            continue
        if name not in saved:
            if name in LEGACY_FIELD_DEFAULTS:
                updates[name] = LEGACY_FIELD_DEFAULTS[name]
            continue
        value = saved[name]
        current = getattr(env_cfg, name)
        if dataclasses.is_dataclass(current):
            sub = {k: v for k, v in (value or {}).items() if f"{name}.{k}" not in cli and hasattr(current, k)}
            updates[name] = dataclasses.replace(current, **sub)
        elif name == "orientation_matters" and value is None:
            # Legacy auto mode: orientation was ignored for cube / box symmetric task objects.
            demo = HumanDemo(saved.get("dataset_path", env_cfg.dataset_path), saved.get("episode_index", 0))
            task = demo.select_task_object(saved.get("task_object"))
            updates[name] = demo.objects[task].symmetry not in ("cube", "box")
        else:
            updates[name] = value
    changed = {k: v for k, v in updates.items() if not dataclasses.is_dataclass(v) and getattr(env_cfg, k) != v}
    print(f"[INFO] Env config from {path} (differences from current defaults): {changed}")
    return dataclasses.replace(env_cfg, **updates)


def resolve_checkpoint(cfg: PlayConfig) -> Path:
    log_root_path = (Path(cfg.log_root) / cfg.agent.experiment_name).resolve()
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if cfg.checkpoint_file:
        return Path(cfg.checkpoint_file).resolve()
    return Path(get_checkpoint_path(log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint))


def build_env_and_policy(cfg: PlayConfig) -> tuple[ViewerVecEnvWrapper, Any, Path]:
    """Create the env (training settings + CLI overrides) and load the policy from the selected checkpoint."""
    agent_cfg = cfg.agent
    resume_path = resolve_checkpoint(cfg)
    env_cfg = apply_run_env_cfg(cfg.env, resume_path.parent) if cfg.use_run_env_cfg else cfg.env
    env_cfg.dataset_path = str(Path(env_cfg.dataset_path).expanduser().resolve())
    env_cfg.seed = agent_cfg.seed
    env_cfg.log_dir = str(resume_path.parent)

    env = ViewerVecEnvWrapper(MjReal2SimEnv(cfg=env_cfg), clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    if agent_cfg.class_name != "OnPolicyRunner":
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), log_dir=None, device=env_cfg.device)
    runner.load(str(resume_path), map_location=env_cfg.device)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    if cfg.export_policy:
        runner.export_policy_to_jit(str(resume_path.parent / "exported"), filename="agent.pt")
    return env, policy, resume_path


def main() -> None:
    """Play a trained real2sim policy."""
    cfg = parse_real2sim_cli(
        PlayConfig,
        description="Visualize a trained real2sim RSL-RL policy.",
        env_overrides={"enable_cameras": True},
    )
    env, policy, _ = build_env_and_policy(cfg)

    if cfg.viewer == "auto":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        resolved_viewer = "native" if has_display else "viser"
    else:
        resolved_viewer = cfg.viewer

    if resolved_viewer == "native":
        MjViewer(env, policy).run()
    else:
        raise RuntimeError(
            f"Unsupported viewer backend: {resolved_viewer!r} (only 'native' is available; it needs a display)."
        )

    env.close()


if __name__ == "__main__":
    main()
