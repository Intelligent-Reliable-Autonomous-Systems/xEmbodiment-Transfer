"""Command-line parsing shared by ``scripts/rl/real2sim_mj_train.py`` and ``real2sim_mj_play.py``.

Like ``kinova_lfd.rl.cli.parse_cli`` but without a task positional (the task is always
:class:`MjReal2SimEnv`) and with top-level ``--dataset-path`` / ``--episode`` shortcuts.
"""

from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass
from typing import Any, TypeVar

import mjlab
import tyro

from kinova_lfd.baselines.real2sim.mj_real2sim import MjReal2SimEnvCfg
from kinova_lfd.rl.cli import RunConfig
from kinova_lfd.rl.config import load_agent_cfg

DEFAULT_EXPERIMENT_NAME = "mj_real2sim"


@dataclass
class Real2SimRunConfig(RunConfig[MjReal2SimEnvCfg]):
    """Fields shared by the real2sim RL scripts."""

    dataset_path: str | None = None
    """Human-demo dataset root (overrides ``env.dataset_path``)."""
    episode: int | None = None
    """Episode used for the scene and reference trajectory (overrides ``env.episode_index``)."""


RunCfgT = TypeVar("RunCfgT", bound=Real2SimRunConfig)


@dataclass
class _AgentSelection:
    agent_entry_point: str = "default"
    """Agent config as ``module:attribute`` (a config object or a factory), or ``default``."""


def parse_real2sim_cli(
    config_cls: type[RunCfgT], description: str, env_overrides: dict[str, Any] | None = None
) -> RunCfgT:
    """Two-pass parse: agent entry point first, then the full ``config_cls`` CLI."""
    selection, remaining_args = tyro.cli(
        _AgentSelection, add_help=False, return_unknown_args=True, description=description, config=mjlab.TYRO_FLAGS
    )
    agent_cfg = load_agent_cfg(selection.agent_entry_point)
    if selection.agent_entry_point == "default":
        agent_cfg.experiment_name = DEFAULT_EXPERIMENT_NAME
    env_cfg = MjReal2SimEnvCfg()
    if env_overrides:
        env_cfg = dataclasses.replace(env_cfg, **env_overrides)
    cfg = tyro.cli(
        config_cls,
        args=remaining_args,
        default=config_cls(env=env_cfg, agent=agent_cfg),
        prog=sys.argv[0],
        description=description,
        config=mjlab.TYRO_FLAGS,
    )
    if cfg.dataset_path is not None:
        cfg.env.dataset_path = cfg.dataset_path
    if cfg.episode is not None:
        cfg.env.episode_index = cfg.episode
    return cfg
