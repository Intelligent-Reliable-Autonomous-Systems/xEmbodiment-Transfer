"""Robustness features for the real2sim env: object pushes, physics randomization and a curriculum.

Ported from human2sim2robot ``CrossEmbodiment``:

* pushes      ← ``add_random_forces_to_force_tensor`` (``randomForces.forceProb/forceScale``)
* physics DR  ← ``randomization_params/RandomizationParams_*.yaml`` (mass, friction, dof properties, noise)
* curriculum  ← ``utils/cross_embodiment/curriculum.py`` (success-gated difficulty updates)

All features are off by default and enabled through the nested config dataclasses below, e.g.
``--env.pushes.enabled True --env.domain-rand.enabled True --env.curriculum.enabled True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.entity import Entity

    from kinova_lfd.baselines.real2sim.mj_real2sim import MjReal2SimEnv


# ==================================================================================================
# Configs
# ==================================================================================================


@dataclass
class PushCfg:
    """Random external pushes on the task object (one env step long)."""

    enabled: bool = False
    force_prob: float = 0.05
    """Per-env, per-step probability of a force push (upstream 0.05)."""
    force_scale: float = 20.0
    """Force magnitude as acceleration (m/s^2); force = scale x object mass (upstream 50 per 1/60 s step)."""
    torque_prob: float = 0.0
    """Per-env, per-step probability of a torque push (upstream 0.0)."""
    torque_scale: float = 20.0
    """Torque magnitude as angular acceleration (rad/s^2); torque = scale x mean principal inertia."""


@dataclass
class DomainRandCfg:
    """Physics randomization, resampled per environment at every reset. Ranges are multiplicative."""

    enabled: bool = False
    object_mass_scale: list[float] = field(default_factory=lambda: [0.7, 1.3])
    """Object mass (inertia scaled with it)."""
    object_friction_scale: list[float] = field(default_factory=lambda: [0.7, 1.3])
    table_friction_scale: list[float] = field(default_factory=lambda: [0.7, 1.3])
    robot_friction_scale: list[float] = field(default_factory=lambda: [0.7, 1.3])
    """Friction of every robot geom (fingers / pads included)."""
    actuator_gain_scale: list[float] = field(default_factory=lambda: [0.8, 1.2])
    """Arm position-actuator stiffness and damping (kp, kv)."""
    joint_damping_scale: list[float] = field(default_factory=lambda: [0.7, 1.3])
    action_noise_std: float = 0.01
    """Gaussian noise added to the policy action (upstream ``actions`` noise)."""
    joint_pos_noise_std: float = 0.005
    """Gaussian noise (rad) on observed arm joint positions."""
    joint_vel_noise_std: float = 0.02
    """Gaussian noise (rad/s) on observed arm joint velocities."""


@dataclass
class CurriculumCfg:
    """Success-gated difficulty level in ``[0, 1]`` that scales the randomization magnitudes.

    Success is the fraction of finished episodes that completed the reference trajectory (exponential
    moving average). Every ``check_every`` env steps, once ``min_steps_between_updates`` steps have passed
    since the last level change, a check passes if the success EMA is at least ``success_threshold``;
    after ``consecutive_checks_required`` passing checks the level rises by ``level_step``.
    """

    enabled: bool = False
    min_scale: float = 0.0
    """Randomization scale at level 0 (the scale is ``min_scale + (1 - min_scale) * level``)."""
    level_step: float = 0.1
    success_threshold: float = 0.7
    min_steps_between_updates: int = 1000
    check_every: int = 50
    consecutive_checks_required: int = 5
    success_ema: float = 0.02
    """EMA rate per finished episode for the success metric."""
    allow_decrease: bool = False
    failure_threshold: float = 0.3
    """With ``allow_decrease``, the level drops one step when the success EMA falls below this."""
    scale_pushes: bool = True
    scale_domain_rand: bool = True
    scale_obs_noise: bool = True
    scale_reset_noise: bool = True


# ==================================================================================================
# Curriculum
# ==================================================================================================


class Real2SimCurriculum:
    """Success-gated difficulty level (see :class:`CurriculumCfg`)."""

    def __init__(self, cfg: CurriculumCfg) -> None:
        self.cfg = cfg
        self.level = 0.0 if cfg.enabled else 1.0
        self.success = 0.0
        self.num_updates = 0
        self._steps_since_update = 0
        self._consecutive = 0

    def scale(self, flag: bool) -> float:
        """Multiplier for a randomization magnitude controlled by ``flag``."""
        if not self.cfg.enabled or not flag:
            return 1.0
        return self.cfg.min_scale + (1.0 - self.cfg.min_scale) * self.level

    def record_episodes(self, completed: torch.Tensor) -> None:
        """Fold finished episodes (bool tensor, one entry per episode) into the success EMA."""
        if completed.numel() == 0:
            return
        alpha = 1.0 - (1.0 - self.cfg.success_ema) ** completed.numel()
        self.success += alpha * (float(completed.float().mean()) - self.success)

    def step(self) -> None:
        """Advance one env step and update the level if the gating conditions hold."""
        if not self.cfg.enabled:
            return
        self._steps_since_update += 1
        if self._steps_since_update % self.cfg.check_every != 0:
            return
        if self.cfg.allow_decrease and self.success < self.cfg.failure_threshold and self.level > 0.0:
            self._set_level(self.level - self.cfg.level_step)
            return
        ready = self._steps_since_update >= self.cfg.min_steps_between_updates
        if ready and self.success >= self.cfg.success_threshold and self.level < 1.0:
            self._consecutive += 1
        else:
            self._consecutive = 0
        if self._consecutive >= self.cfg.consecutive_checks_required:
            self._set_level(self.level + self.cfg.level_step)

    def _set_level(self, level: float) -> None:
        self.level = min(max(level, 0.0), 1.0)
        self.num_updates += 1
        self._steps_since_update = 0
        self._consecutive = 0

    def log(self) -> dict[str, float]:
        return {"Curriculum/level": self.level, "Curriculum/success_ema": self.success}


def scaled_range(bounds: list[float], scale: float) -> tuple[float, float]:
    """Shrink a multiplicative range ``[lo, hi]`` toward 1 by ``scale``."""
    lo, hi = bounds
    return 1.0 - scale * (1.0 - lo), 1.0 + scale * (hi - 1.0)


def _uniform(n: int, bounds: tuple[float, float], device: str) -> torch.Tensor:
    lo, hi = bounds
    return lo + (hi - lo) * torch.rand(n, device=device)


# ==================================================================================================
# Physics randomization
# ==================================================================================================


class PhysicsRandomizer:
    """Per-environment scaling of MuJoCo model fields (mass, inertia, friction, actuator gains, damping)."""

    FIELDS = ("geom_friction", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "dof_damping")

    def __init__(self, env: MjReal2SimEnv, cfg: DomainRandCfg) -> None:
        self.env = env
        self.cfg = cfg
        sim = env.sim
        sim.expand_model_fields(self.FIELDS)
        dev = env.device
        mj_model = sim.mj_model

        def ids(x) -> torch.Tensor:
            return torch.as_tensor(x, device=dev, dtype=torch.long).reshape(-1)

        self.object_bodies = ids(torch.cat([e.indexing.body_ids.reshape(-1).cpu() for e in env._objects.values()]))
        self.object_geoms = ids(torch.cat([e.indexing.geom_ids.reshape(-1).cpu() for e in env._objects.values()]))
        table = env.scene.entities.get("table")
        self.table_geoms = ids(table.indexing.geom_ids.cpu()) if table is not None else ids([])
        self.robot_geoms = ids(env.robot.indexing.geom_ids.cpu())
        arm_names = {f"joint_{i}" for i in range(1, 8)}
        self.arm_actuators = ids(
            [i for i in range(mj_model.nu) if mj_model.actuator(i).name.split("/")[-1] in arm_names]
        )
        arm_joint_global = env.robot.indexing.joint_ids[env._arm_joint_ids].cpu().numpy()
        self.arm_dofs = ids(mj_model.jnt_dofadr[arm_joint_global])

        self.default = {f: sim.get_default_field(f) for f in self.FIELDS}

    def randomize(self, env_ids: torch.Tensor, scale: float) -> None:
        cfg, n, dev = self.cfg, len(env_ids), self.env.device
        model = self.env.sim.model
        env_ids = env_ids.to(dev, dtype=torch.long)

        def write(field: str, entity_ids: torch.Tensor, sample: torch.Tensor, axes: slice | int = slice(None)) -> None:
            if entity_ids.numel() == 0:
                return
            env_grid, ent_grid = torch.meshgrid(env_ids, entity_ids, indexing="ij")
            base = self.default[field][entity_ids]  # (E, ...) nominal values
            values = getattr(model, field)[env_grid, ent_grid].clone()
            nominal = base.unsqueeze(0).expand_as(values)[..., axes]
            factor = sample.view(n, *([1] * (nominal.dim() - 1)))
            values[..., axes] = nominal * factor
            getattr(model, field)[env_grid, ent_grid] = values

        mass = _uniform(n, scaled_range(cfg.object_mass_scale, scale), dev)
        write("body_mass", self.object_bodies, mass)
        write("body_inertia", self.object_bodies, mass)
        write("geom_friction", self.object_geoms, _uniform(n, scaled_range(cfg.object_friction_scale, scale), dev), 0)
        write("geom_friction", self.table_geoms, _uniform(n, scaled_range(cfg.table_friction_scale, scale), dev), 0)
        write("geom_friction", self.robot_geoms, _uniform(n, scaled_range(cfg.robot_friction_scale, scale), dev), 0)
        gain = _uniform(n, scaled_range(cfg.actuator_gain_scale, scale), dev)
        write("actuator_gainprm", self.arm_actuators, gain, 0)  # kp
        write("actuator_biasprm", self.arm_actuators, gain, slice(1, 3))  # -kp, -kv
        write("dof_damping", self.arm_dofs, _uniform(n, scaled_range(cfg.joint_damping_scale, scale), dev))

    def object_mass(self, entity: Entity) -> torch.Tensor:
        """Current (possibly randomized) mass of ``entity``'s root body per env, shape ``(N,)``."""
        body = entity.indexing.body_ids.reshape(-1)[0]
        return self.env.sim.model.body_mass[:, body]


# ==================================================================================================
# Pushes
# ==================================================================================================


class ObjectPusher:
    """Upstream random forces/torques on the task object, re-sampled every env step."""

    def __init__(self, env: MjReal2SimEnv, cfg: PushCfg) -> None:
        self.env = env
        self.cfg = cfg
        entity = env._task_entity
        body = int(entity.indexing.body_ids.reshape(-1)[0])
        self.nominal_mass = float(env.sim.mj_model.body_mass[body])
        self.nominal_inertia = float(env.sim.mj_model.body_inertia[body].mean())
        self.force = torch.zeros(env.num_envs, 3, device=env.device)
        self.torque = torch.zeros(env.num_envs, 3, device=env.device)
        self.num_pushes = torch.zeros((), device=env.device)
        """Running count of force pushes (device tensor, avoids a host sync per step)."""

    def _sample(self, prob: float, magnitude: torch.Tensor | float) -> torch.Tensor:
        n, dev = self.env.num_envs, self.env.device
        active = (torch.rand(n, 1, device=dev) < prob).float()
        direction = torch.nn.functional.normalize(torch.rand(n, 3, device=dev) * 2 - 1, dim=-1)
        if isinstance(magnitude, torch.Tensor):
            magnitude = magnitude.unsqueeze(-1)
        return active * direction * magnitude

    def apply(self, scale: float, mass: torch.Tensor | None = None) -> None:
        """Sample and write this step's wrench (zero for envs that are not pushed)."""
        cfg = self.cfg
        mass = self.nominal_mass if mass is None else mass
        inertia_ratio = 1.0 if not isinstance(mass, torch.Tensor) else mass / self.nominal_mass
        self.force = self._sample(cfg.force_prob * scale, cfg.force_scale * scale * mass)
        self.torque = self._sample(
            cfg.torque_prob * scale, cfg.torque_scale * scale * self.nominal_inertia * inertia_ratio
        )
        self.num_pushes += (self.force.abs().sum(-1) > 0).sum()
        self.env._task_entity.write_external_wrench_to_sim(self.force.unsqueeze(1), self.torque.unsqueeze(1))
