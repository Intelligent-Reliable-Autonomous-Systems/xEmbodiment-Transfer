"""real2sim_mj_train.py.

Train an RL agent in MuJoCo Warp to reproduce the object trajectory of a recorded human demonstration
(``kinova_lfd.envs.real2sim.MjReal2SimEnv``). Same functionality as ``mj_train.py``, but the task is
fixed and the scene / reference trajectory come from a human-demo dataset episode.

Usage:
    python scripts/rl/real2sim_mj_train.py --dataset-path _data/human_demo --episode 0 \
        --env.scene.num-envs 4096 --agent.max-iterations 2000

Any ``MjReal2SimEnvCfg`` field can be overridden with ``--env.<field>`` (e.g. ``--env.premanip-source object``).
Robustness features: ``--env.pushes.enabled True --env.domain-rand.enabled True --env.curriculum.enabled True``.

Written by Will Solow and Jeff Jewett, 2026
"""

import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from kinova_lfd.envs.real2sim import MjReal2SimEnv
from kinova_lfd.envs.real2sim.cli import Real2SimRunConfig, parse_real2sim_cli
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.utils.os import dump_yaml, get_checkpoint_path

from kinova_lfd.rl.vecenv import RslRlVecEnvWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@dataclass
class TrainConfig(Real2SimRunConfig):
    """Train an RL agent with RSL-RL on a human demonstration."""


def main() -> None:
    """Train with RSL-RL agent."""
    cfg = parse_real2sim_cli(TrainConfig, description="Train an RL agent with RSL-RL on a human demonstration.")
    env_cfg, agent_cfg = cfg.env, cfg.agent
    env_cfg.dataset_path = str(Path(env_cfg.dataset_path).expanduser().resolve())

    # A seed of -1 samples a random seed; the env always uses the agent seed.
    if agent_cfg.seed == -1:
        agent_cfg.seed = random.randint(0, 10000)
    env_cfg.seed = agent_cfg.seed

    # Specify directory for logging experiments
    log_root_path = (Path(cfg.log_root) / agent_cfg.experiment_name).resolve()
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"[INFO] Exact experiment name requested from command line: {run_dir}")
    if agent_cfg.run_name:
        run_dir += f"_{agent_cfg.run_name}"
    log_dir = log_root_path / run_dir
    env_cfg.log_dir = str(log_dir)

    # Resolve the resume path before the new run directory exists (it would otherwise be picked as latest).
    resume_path = (
        get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint) if agent_cfg.resume else None
    )

    # Dump the configuration into log-directory (before the env adds its runtime scene entities).
    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent_cfg))

    env = RslRlVecEnvWrapper(MjReal2SimEnv(cfg=env_cfg), clip_actions=agent_cfg.clip_actions)

    if agent_cfg.class_name != "OnPolicyRunner":
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), log_dir=str(log_dir), device=env_cfg.device)

    if resume_path is not None:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(str(resume_path))

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    env.close()


if __name__ == "__main__":
    main()
