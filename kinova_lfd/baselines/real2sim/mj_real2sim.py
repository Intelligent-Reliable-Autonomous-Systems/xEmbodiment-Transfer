"""MuJoCo real2sim environment: learn to reproduce a human demonstration's object trajectory.

A MuJoCo port of human2sim2robot's ``CrossEmbodiment`` task in ``FORCE_REFERENCE_TRAJECTORY_TRACKING``
mode (see ``CONTEXT.md`` / ``PLAN.md`` in this folder):

* the scene (table, objects, optional camera) is rebuilt from a recorded human-demo episode,
* the arm starts at a pre-manipulation pose inferred from the demo (hand keypoints → top-down grasp),
* a goal "ghost" replays the demonstrated object trajectory (time-warped per episode) and the reward is
  the object-to-goal tracking error.

Usage::

    from kinova_lfd.envs.real2sim import MjReal2SimEnv, MjReal2SimEnvCfg
    env = MjReal2SimEnv(MjReal2SimEnvCfg(dataset_path="_data/human_demo", episode_index=0))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal

import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.scene import Scene
from mjlab.sim import MujocoCfg
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.utils.logging import print_info
from prettytable import PrettyTable

from kinova_lfd.baselines.real2sim.demo import HumanDemo, T_to_pose
from kinova_lfd.baselines.real2sim.ik import Gen3Ik, build_reset_bank
from kinova_lfd.baselines.real2sim.randomization import (
    CurriculumCfg,
    DomainRandCfg,
    ObjectPusher,
    PhysicsRandomizer,
    PushCfg,
    Real2SimCurriculum,
)
from kinova_lfd.baselines.real2sim.scene import (
    camera_cfg_from_extrinsics,
    ghost_spec,
    object_spec,
    obstacles_spec,
    scene_mesh_spec,
    table_spec,
)
from kinova_lfd.core.mj_tensor_math import (
    combine_frame_transforms,
    convert_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
    quat_unique,
    subtract_frame_transforms,
)
from kinova_lfd.core.specs import ActionSpec
from kinova_lfd.envs.base.mujoco.assets.kinova_gen3.gen3_constants import get_gen3_robot_cfg
from kinova_lfd.envs.tasks.mj_gen3 import MjGen3Env, MjGen3EnvCfg, validate_scene_entities

RESERVED_ENTITY_NAMES = ("robot", "goal", "table", "scene_obstacles", "scene_scan")
GRIPPER_OPEN_POS = 0.8
"""Driver joint position of a fully closed Robotiq 2F-85 (used to normalize the gripper observation)."""


@dataclass(kw_only=True)
class MjReal2SimEnvCfg(MjGen3EnvCfg):
    """Configuration for :class:`MjReal2SimEnv`."""

    # -- Human demonstration ------------------------------------------------------------------
    dataset_path: str = "_data/human_demo"
    """Root of the human-demo dataset (``objects.yaml``, ``6d_pose/``, ``hand_pose/``, ``camera_pose/``)."""
    episode_index: int = 0
    """Episode of the dataset used for scene reconstruction and as the reference trajectory."""
    task_object: str | None = None
    """Object whose trajectory is tracked. ``None`` picks the object with the largest displacement."""
    start_offset_s: float = 0.5
    """Reference starts this long before the detected motion onset (time to reach and grasp)."""
    trim_static_end: bool = False
    """Cut the static tail of the demo (human2sim2robot keeps it: ``END_EARLY=False``)."""
    end_offset_s: float = 0.5
    """Static time kept after the last motion when ``trim_static_end`` is set."""
    onset_window_s: float = 0.25
    onset_consecutive_s: float = 0.2
    onset_min_speed: float = 0.02
    """Motion-onset detection: speed window, required moving duration and minimum speed threshold."""
    smooth_window: int = 1
    """Moving-average window (frames) applied to demo object positions; 1 disables smoothing."""
    rotation_smooth_window: int = 5
    """Moving-average window (frames) for demo object orientations (sign-aligned quaternions); 1 disables.
    human2sim2robot does not smooth; the static demo cube jitters 0.5-3 deg/frame, i.e. 2-5 mm of noise on
    the orientation keypoints."""
    unwrap_symmetry: bool = True
    """Make the demo orientation continuous under the object's symmetry (``cube``/``box`` in objects.yaml),
    removing 90/180 deg relabelling jumps of a symmetric pose estimator."""

    # -- Base env overrides ---------------------------------------------------------------------
    enable_cameras: bool = False
    decimation: int = 2
    episode_length_s: float = 0.0
    """Episode length; ``<= 0`` sets it to the slowest warped reference duration plus 1 s."""
    observation_space: int = 60
    action_space: int = 8
    sim: SimulationCfg = field(
        default_factory=lambda: SimulationCfg(
            nconmax=80,
            njmax=800,
            mujoco=MujocoCfg(timestep=0.01, iterations=10, ls_iterations=20, impratio=10, cone="elliptic"),
        )
    )

    # -- Scene ------------------------------------------------------------------------------------
    add_table: bool = True
    table_height: float | None = None
    """Table top height in the robot base frame; ``None`` infers it from the objects' resting poses."""
    table_x_range: list[float] = field(default_factory=lambda: [0.15, 1.0])
    table_y_range: list[float] = field(default_factory=lambda: [-0.6, 0.6])
    table_thickness: float = 0.05
    table_friction: float = 0.5
    object_mass: float = 0.05
    object_friction: float = 1.0
    object_init_z_offset: float = 0.001
    """Lift objects slightly at reset to avoid table penetration (human2sim2robot uses 1 cm)."""
    match_demo_camera: bool = True
    """When cameras are enabled, place the tabletop camera at the demo's calibrated ``T_B_C``."""
    use_scene_scan: bool = True
    """Use ``<dataset>/scene/scene.json`` (``scripts/perception/scan_scene.py``) for the table height/extent."""
    add_scene_obstacles: bool = True
    """Add the static obstacle boxes found in the scene scan."""
    add_scene_mesh: bool = False
    """Add the scanned scene surface as a visual-only mesh."""
    align_demo_to_table: bool = True
    """Shift the demo trajectory vertically so the resting object sits on the table top when the table height
    comes from the scan or ``table_height`` (removes floating / penetration from calibration offsets)."""

    # -- Pre-manipulation pose ------------------------------------------------------------------
    premanip_source: Literal["hand", "object"] = "hand"
    """Infer the grasp closing axis from the human hand keypoints or from the object geometry."""
    premanip_height: float = 0.06
    """The pre-manipulation pose is the inferred grasp raised by this height (m)."""
    grasp_z_offset: float = 0.0
    snap_grasp_to_object_axes: bool = True

    # -- Reset distribution -----------------------------------------------------------------------
    num_reset_samples: int = 256
    """Size of the bank of (perturbed object pose, IK pre-manipulation joints) reset states."""
    reset_object_noise_xy: float = 0.02
    reset_object_noise_yaw_deg: float = 10.0
    reset_joint_noise_deg: float = 1.0

    # -- Reference trajectory warping (per episode) -------------------------------------------------
    ref_speed_range: list[float] = field(default_factory=lambda: [0.5, 1.0])
    ref_offset_xy: float = 0.02
    ref_offset_yaw_deg: float = 1.0
    stop_ref_distance: float = 0.1
    """The reference only advances while the object is within this distance of the goal."""

    # -- Observation noise on the object pose -------------------------------------------------------
    obs_pos_noise: float = 0.005
    obs_rot_noise_deg: float = 5.0
    obs_corr_pos_noise: float = 0.005
    obs_corr_rot_noise_deg: float = 5.0
    obs_pose_injection_prob: float = 0.0

    # -- Reward ------------------------------------------------------------------------------------
    tracking_scale: float = 10.0
    """Tracking reward is ``exp(-tracking_scale * object_goal_distance)``."""
    keypoint_length: float = 0.1
    orientation_matters: bool = True
    """Use orientation keypoints in the object-goal distance (also for symmetric objects such as the cube; the
    reference is symmetry-unwrapped and the sim object starts in the reference orientation)."""
    tcp_object_close_threshold: float = 0.15
    """Tracking reward is only given while the gripper is this close to the object."""
    far_tracking_scale: float = 0.1
    """Tracking reward multiplier while the object is farther than ``stop_ref_distance`` from the goal."""
    tracking_reward_weight: float = 1.0
    reach_reward_weight: float = 0.0
    """Weight of the episode-best TCP-object distance improvement (human2sim2robot weight 0 in tracking mode)."""
    action_rate_reward_weight: float = -1e-4
    joint_vel_reward_weight: float = -1e-4

    # -- Termination -----------------------------------------------------------------------------
    early_reset_tcp_object_distance: float = 0.3
    early_reset_object_goal_distance: float = 0.3
    fall_height: float = 0.1
    """Terminate when the object falls this far below the table top."""

    # -- Action ------------------------------------------------------------------------------------
    action_scale: float = 0.05
    """Arm actions are relative joint-target increments: ``target += action_scale * clip(a, -1, 1)`` (rad)."""
    max_target_deviation: float = 0.3
    """Arm targets are kept within this distance (rad) of the measured joint positions."""

    # -- Robustness (see randomization.py; all disabled by default) ---------------------------------
    pushes: PushCfg = field(default_factory=PushCfg)
    """Random pushes on the task object (``--env.pushes.enabled True``)."""
    domain_rand: DomainRandCfg = field(default_factory=DomainRandCfg)
    """Physics randomization + action / joint noise (``--env.domain-rand.enabled True``)."""
    curriculum: CurriculumCfg = field(default_factory=CurriculumCfg)
    """Success-gated scaling of pushes, randomization and noise (``--env.curriculum.enabled True``)."""


class MjReal2SimEnv(MjGen3Env):
    """Track a human demonstration's object trajectory with the Kinova Gen3 (see module docstring).

    Observation (60, robot base frame, quaternions xyzw): arm q (7), gripper (1), arm qd (7),
    gripper vel (1), TCP pos (3) + quat (4), noisy object pos (3) + quat (4), goal pos (3) + quat (4),
    previous and second previous noisy object pose (14), previous action (8), reference phase (1).

    Action (8): relative arm joint-target increments (7) and the gripper command in ``[-1, 1]``
    (-1 open, +1 closed).
    """

    cfg: MjReal2SimEnvCfg

    def __init__(self, cfg: MjReal2SimEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # The scene (built inside super().__init__) needs the processed demonstration.
        self._load_demo(cfg)
        super().__init__(cfg, render_mode, **kwargs)
        self._init_buffers()

    # ==============================================================================================
    # Demonstration → scene / reference / reset bank
    # ==============================================================================================

    def _load_demo(self, cfg: MjReal2SimEnvCfg) -> None:
        demo = HumanDemo(
            cfg.dataset_path,
            cfg.episode_index,
            smooth_window=cfg.smooth_window,
            rotation_smooth_window=cfg.rotation_smooth_window,
            unwrap_symmetry=cfg.unwrap_symmetry,
        )
        task = demo.select_task_object(cfg.task_object)
        start, onset, end = demo.reference_segment(
            task,
            start_offset_s=cfg.start_offset_s,
            end_offset_s=cfg.end_offset_s,
            trim_static_end=cfg.trim_static_end,
            window_s=cfg.onset_window_s,
            consecutive_s=cfg.onset_consecutive_s,
            min_speed=cfg.onset_min_speed,
        )
        for name in demo.object_poses:
            if name in RESERVED_ENTITY_NAMES:
                raise ValueError(f"Object name {name!r} clashes with a scene entity name {RESERVED_ENTITY_NAMES}.")

        # Table: explicit height > scanned scene > lowest resting object vertex in the demo.
        scan = demo.scene_scan if cfg.use_scene_scan else None
        demo_table = demo.table_height(start)
        self.table_x_range, self.table_y_range = list(cfg.table_x_range), list(cfg.table_y_range)
        table_source = "demo objects"
        self.table_top = demo_table
        if scan is not None and scan.table is not None:
            self.table_top = scan.table.height
            self.table_x_range, self.table_y_range = list(scan.table.x_range), list(scan.table.y_range)
            table_source = f"scene scan ({scan.source})"
        if cfg.table_height is not None:
            self.table_top, table_source = cfg.table_height, "config"
        self.demo_z_shift = (self.table_top - demo_table) if cfg.align_demo_to_table else 0.0
        if self.demo_z_shift != 0.0:
            for T in demo.object_poses.values():
                T[:, 2, 3] += self.demo_z_shift
        self.scene_scan = scan

        ik = Gen3Ik()
        grasp = demo.infer_grasp(
            task,
            onset,
            ref_closing_axis=ik.site_axes()[:, 0],
            source=cfg.premanip_source,
            premanip_height=cfg.premanip_height,
            grasp_z_offset=cfg.grasp_z_offset,
            snap_to_object_axes=cfg.snap_grasp_to_object_axes,
        )
        nominal = ik.solve(grasp.T_B_P, q_init=ik.home_q)
        if not nominal.success:
            raise RuntimeError(
                f"Pre-manipulation pose is unreachable (IK pos err {nominal.pos_err:.4f} m, "
                f"rot err {nominal.rot_err:.4f} rad). Try premanip_source='object' or a different premanip_height."
            )

        def lifted(T: np.ndarray) -> np.ndarray:
            T = T.copy()
            T[2, 3] += cfg.object_init_z_offset
            return T

        init_T_B_O = lifted(demo.object_poses[task][start])
        bank = build_reset_bank(
            ik,
            init_T_B_O,
            grasp.T_O_P,
            nominal.q,
            num_samples=cfg.num_reset_samples,
            noise_xy=cfg.reset_object_noise_xy,
            noise_yaw_deg=cfg.reset_object_noise_yaw_deg,
            seed=cfg.seed,
        )

        self.demo = demo
        self.task_object = task
        self.grasp = grasp
        self.premanip_joint_pos = nominal.q
        self._ref_frames = (start, onset, end)
        self._ref_poses_np = np.stack([T_to_pose(T) for T in demo.object_poses[task][start:end]])
        self._ref_dt = demo.dt
        self._bank_np = bank
        self._distractor_poses_np = {
            name: T_to_pose(lifted(T[start])) for name, T in demo.object_poses.items() if name != task
        }
        symmetry = demo.objects[task].symmetry
        self.orientation_matters = cfg.orientation_matters
        self._bank_noise_level = self._normalized_bank_noise(bank, cfg)
        ref_duration = (end - start) * demo.dt
        if cfg.episode_length_s <= 0.0:
            cfg.episode_length_s = ref_duration / max(min(cfg.ref_speed_range), 1e-3) + 1.0

        table = PrettyTable()
        table.title = "Real2Sim demonstration"
        table.field_names = ["Property", "Value"]
        table.align = "l"
        table.add_row(["Dataset / episode", f"{demo.root} / {demo.episode_index}"])
        table.add_row(["Scene objects", ", ".join(demo.object_poses)])
        table.add_row(["Task object (symmetry)", f"{task} ({symmetry})"])
        table.add_row(["Orientation in reward", self.orientation_matters])
        table.add_row(["Reference frames [start, onset, end)", f"[{start}, {onset}, {end}) @ {demo.fps:.1f} fps"])
        table.add_row(["Reference duration (s)", f"{ref_duration:.2f}"])
        table.add_row(["Episode length (s)", f"{cfg.episode_length_s:.2f}"])
        table.add_row(["Symmetry flips unwrapped", demo.symmetry_flips.get(task, 0)])
        table.add_row(["Table top z (m) / source", f"{self.table_top:.4f} / {table_source}"])
        table.add_row(["Demo z shift to table (m)", f"{self.demo_z_shift:+.4f}"])
        if scan is not None:
            table.add_row(["Scan obstacles", len(scan.obstacles)])
        table.add_row(["Grasp source / frame", f"{grasp.source} / {grasp.frame}"])
        table.add_row(["Pre-manip pos (m)", np.array2string(grasp.T_B_P[:3, 3], precision=3)])
        table.add_row(["Pre-manip joints (rad)", np.array2string(nominal.q, precision=3)])
        table.add_row(["Reset bank size", f"{len(bank)} / {cfg.num_reset_samples}"])
        print_info(table.get_string())

    # ==============================================================================================
    # Scene
    # ==============================================================================================

    def _setup_scene(self) -> None:
        cfg = self.cfg
        entities: dict[str, EntityCfg] = {"robot": get_gen3_robot_cfg()}
        for name in self.demo.object_poses:
            entities[name] = EntityCfg(
                spec_fn=partial(object_spec, self.demo.objects[name], cfg.object_mass, cfg.object_friction)
            )
        entities["goal"] = EntityCfg(spec_fn=partial(ghost_spec, self.demo.objects[self.task_object], "goal"))
        if cfg.add_table:
            entities["table"] = EntityCfg(
                spec_fn=partial(
                    table_spec,
                    self.table_top,
                    tuple(self.table_x_range),
                    tuple(self.table_y_range),
                    cfg.table_thickness,
                    cfg.table_friction,
                )
            )
        if self.scene_scan is not None and cfg.add_scene_obstacles and self.scene_scan.obstacles:
            entities["scene_obstacles"] = EntityCfg(spec_fn=partial(obstacles_spec, self.scene_scan.obstacles))
        if self.scene_scan is not None and cfg.add_scene_mesh and self.scene_scan.mesh_path is not None:
            entities["scene_scan"] = EntityCfg(spec_fn=partial(scene_mesh_spec, self.scene_scan.mesh_path))
        cfg.scene.entities = entities
        validate_scene_entities(cfg.scene, type(self).__name__)

        if not cfg.enable_cameras:
            cfg.scene.sensors = ()
        elif cfg.match_demo_camera and self.demo.T_B_C is not None:
            demo_cam = camera_cfg_from_extrinsics(self.demo.T_B_C, self.demo.intrinsic_k)
            cfg.scene.sensors = tuple(
                replace(demo_cam, name=s.name) if s.name == "tabletop_camera" else s for s in cfg.scene.sensors
            )

        self.scene = Scene(cfg.scene, device=cfg.device)
        self.sim = Simulation(num_envs=self.scene.num_envs, cfg=cfg.sim, model=self.scene.compile(), device=cfg.device)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)

        self._robot = self.scene.entities["robot"]
        self._objects = {name: self.scene.entities[name] for name in self.demo.object_poses}
        self._task_entity = self._objects[self.task_object]
        self._goal_entity = self.scene.entities["goal"]
        if cfg.enable_cameras:
            self._tabletop_camera = self.scene.sensors["tabletop_camera"]
            self._wrist_camera = self.scene.sensors["wrist_camera"]

    def _init_buffers(self) -> None:
        n, dev = self.num_envs, self.device

        def t(x) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)

        # Reference trajectory in the robot base frame.
        self.ref_pos_b = t(self._ref_poses_np[:, 0:3])
        self.ref_quat_b = t(self._ref_poses_np[:, 3:7])
        self.ref_len = self.ref_pos_b.shape[0]
        self.ref_idx = torch.zeros(n, device=dev)
        self.ref_speed = torch.ones(n, device=dev)
        self.ref_offset = torch.zeros(n, 3, device=dev)  # x, y, yaw

        # Reset bank (sorted by perturbation size so the curriculum can restrict it) and static distractors.
        order = np.argsort(self._bank_noise_level, kind="stable")
        self.bank_object_pose_b = t(self._bank_np.object_poses[order])
        self.bank_joint_pos = t(self._bank_np.joint_pos[order])
        self.bank_noise_level = t(self._bank_noise_level[order])
        self.distractor_pose_b = {name: t(pose) for name, pose in self._distractor_poses_np.items()}

        # Keypoints (rotation-invariant → plain position distance).
        L = self.cfg.keypoint_length
        offsets = [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]] if self.orientation_matters else [[0.0] * 3]
        self.keypoint_offsets = t(offsets)

        # Gripper.
        self.gripper_joint_idx = self.robot.find_joints("right_driver_joint")[0][0]
        left_idx = self.robot.find_joints("left_driver_joint")[0][0]
        self._gripper_joint_ids = torch.as_tensor([self.gripper_joint_idx, left_idx], device=dev, dtype=torch.long)

        # Poses (wxyz internally) and distances.
        self.object_pose_b = torch.zeros(n, 7, device=dev)
        self.goal_pose_b = torch.zeros(n, 7, device=dev)
        self.tcp_pose_b = torch.zeros(n, 7, device=dev)
        self.object_goal_dist = torch.zeros(n, device=dev)
        self.tcp_object_dist = torch.zeros(n, device=dev)
        self.best_tcp_object_dist = torch.zeros(n, device=dev)

        # Noisy object observations and their history.
        self.obs_object_pose = torch.zeros(n, 7, device=dev)
        self.prev_obs_object_pose = torch.zeros(n, 7, device=dev)
        self.prev_prev_obs_object_pose = torch.zeros(n, 7, device=dev)
        self.corr_pos_noise = torch.zeros(n, 3, device=dev)
        self.corr_rot_noise = torch.zeros(n, 3, device=dev)
        self._needs_post_reset_init = torch.ones(n, dtype=torch.bool, device=dev)
        self._obs_cache: dict[str, torch.Tensor] | None = None
        self._obs_cache_step = -1

        self.prev_actions = torch.zeros(n, self.cfg.action_space, device=dev)
        self.reward_terms = ("tracking", "reach", "action_rate", "joint_vel")
        self.episode_sums = {
            k: torch.zeros(n, device=dev) for k in (*self.reward_terms, "total", "tracking_error", "orientation_error")
        }
        self.ref_completed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.object_goal_angle = torch.zeros(n, device=dev)

        # Robustness features.
        self.curriculum_manager = Real2SimCurriculum(self.cfg.curriculum)
        self.randomizer = PhysicsRandomizer(self, self.cfg.domain_rand) if self.cfg.domain_rand.enabled else None
        self.pusher = ObjectPusher(self, self.cfg.pushes) if self.cfg.pushes.enabled else None

    @staticmethod
    def _normalized_bank_noise(bank, cfg: MjReal2SimEnvCfg) -> np.ndarray:
        """Per-entry perturbation size in ``[0, 1]`` relative to the configured reset noise."""
        poses = bank.object_poses
        dxy = np.abs(poses[:, 0:2] - poses[0, 0:2]).max(axis=1) / max(cfg.reset_object_noise_xy, 1e-9)
        dots = np.clip(np.abs(poses[:, 3:7] @ poses[0, 3:7]), 0.0, 1.0)
        angle = 2.0 * np.degrees(np.arccos(dots)) / max(cfg.reset_object_noise_yaw_deg, 1e-9)
        return np.clip(np.maximum(dxy, angle), 0.0, 1.0)

    # ==============================================================================================
    # Step
    # ==============================================================================================

    def _pre_physics_step(self, actions: torch.Tensor, action_spec: ActionSpec = None) -> None:
        del action_spec
        self.actions = actions.clone().clamp(-1.0, 1.0)
        applied = self.actions
        cur = self.curriculum_manager
        if self.randomizer is not None and self.cfg.domain_rand.action_noise_std > 0.0:
            std = self.cfg.domain_rand.action_noise_std * cur.scale(self.cfg.curriculum.scale_domain_rand)
            applied = (applied + std * torch.randn_like(applied)).clamp(-1.0, 1.0)
        if self.pusher is not None:
            mass = self.randomizer.object_mass(self._task_entity) if self.randomizer is not None else None
            self.pusher.apply(cur.scale(self.cfg.curriculum.scale_pushes), mass)
        joint_pos = self.robot.data.joint_pos[:, self._arm_joint_ids]
        arm_targets = self.robot_dof_targets[:, :-1] + self.cfg.action_scale * applied[:, :-1]
        arm_targets = torch.clamp(
            arm_targets, joint_pos - self.cfg.max_target_deviation, joint_pos + self.cfg.max_target_deviation
        )
        arm_targets = torch.clamp(arm_targets, self.robot_dof_lower_limits[:-1], self.robot_dof_upper_limits[:-1])
        gripper_target = ((applied[:, -1:] + 1.0) * 0.5) * 255.0
        self.robot_dof_targets = torch.cat((arm_targets, gripper_target), dim=-1)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self.robot_dof_targets[:, :-1], joint_ids=self._arm_joint_ids)
        self.robot.set_tendon_len_target(self.robot_dof_targets[:, -1:], tendon_ids=self._gripper_tendon_ids)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        cfg = self.cfg
        fell = self.object_pose_b[:, 2] < self.table_top - cfg.fall_height
        tcp_far = self.tcp_object_dist > cfg.early_reset_tcp_object_distance
        goal_far = self.object_goal_dist > cfg.early_reset_object_goal_distance
        invalid = torch.isnan(self.robot.data.body_link_pose_w).any(dim=(1, 2)) | torch.isnan(self.object_pose_b).any(
            dim=1
        )
        terminated = fell | tcp_far | goal_far | invalid
        self.ref_completed = self.ref_idx >= self.ref_len - 1
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out | self.ref_completed

    def _get_rewards(self) -> torch.Tensor:
        cfg = self.cfg
        terms = compute_tracking_rewards(
            object_goal_dist=self.object_goal_dist,
            tcp_object_dist=self.tcp_object_dist,
            best_tcp_object_dist=self.best_tcp_object_dist,
            actions=self.actions,
            prev_actions=self.prev_actions,
            joint_vel=self.robot.data.joint_vel[:, self._arm_joint_ids],
            tracking_scale=cfg.tracking_scale,
            tcp_object_close_threshold=cfg.tcp_object_close_threshold,
            stop_ref_distance=cfg.stop_ref_distance,
            far_tracking_scale=cfg.far_tracking_scale,
        )
        weights = {
            "tracking": cfg.tracking_reward_weight,
            "reach": cfg.reach_reward_weight,
            "action_rate": cfg.action_rate_reward_weight,
            "joint_vel": cfg.joint_vel_reward_weight,
        }
        reward = torch.zeros(self.num_envs, device=self.device)
        for name in self.reward_terms:
            weighted = torch.nan_to_num(weights[name] * terms[name], nan=0.0)
            self.episode_sums[name] += weighted
            reward += weighted
        self.episode_sums["total"] += reward
        self.episode_sums["tracking_error"] += self.object_goal_dist
        self.episode_sums["orientation_error"] += self.object_goal_angle
        self.curriculum_manager.step()

        # Episode-best TCP-object distance and the reference clock (paused while tracking is poor).
        self.best_tcp_object_dist = torch.minimum(self.best_tcp_object_dist, self.tcp_object_dist)
        advance = self.object_goal_dist <= cfg.stop_ref_distance
        self.ref_idx += advance.float() * self.ref_speed * (self.step_dt / self._ref_dt)
        self.prev_actions[:] = self.actions
        return reward

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        log = self._episode_log(env_ids)
        cur, ccfg = self.curriculum_manager, self.cfg.curriculum
        if self.common_step_counter > 0:  # The construction-time reset has no finished episodes.
            cur.record_episodes(self.ref_completed[env_ids])
        log.update(cur.log())
        if self.pusher is not None:
            log["Metrics/num_pushes"] = self.pusher.num_pushes.clone()
        # Skip MjGen3Env._reset_idx (it places its own hard-coded block); reset sim/scene/buffers only.
        super(MjGen3Env, self)._reset_idx(env_ids)
        self.extras["log"].update(log)
        cfg, n, dev = self.cfg, len(env_ids), self.device

        if self.randomizer is not None:
            self.randomizer.randomize(env_ids, cur.scale(ccfg.scale_domain_rand))

        # Robot at a pre-manipulation configuration matching a perturbed object pose (reset bank). The bank is
        # sorted by perturbation size; the curriculum limits sampling to entries within the current scale.
        reset_scale = cur.scale(ccfg.scale_reset_noise)
        num_allowed = torch.clamp((self.bank_noise_level <= reset_scale + 1e-6).sum(), min=1)
        sample = (torch.rand(n, device=dev) * num_allowed).long().clamp(max=self.bank_joint_pos.shape[0] - 1)
        joint_noise = math.radians(cfg.reset_joint_noise_deg) * reset_scale
        joint_pos = self.bank_joint_pos[sample] + (torch.rand(n, 7, device=dev) * 2 - 1) * joint_noise
        joint_pos = torch.clamp(joint_pos, self.robot_dof_lower_limits[:-1], self.robot_dof_upper_limits[:-1])
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids, joint_ids=self._arm_joint_ids)
        self.robot.write_joint_position_to_sim(joint_pos, env_ids=env_ids, joint_ids=self._arm_joint_ids)
        self.robot.write_joint_position_to_sim(
            torch.zeros(n, 2, device=dev), env_ids=env_ids, joint_ids=self._gripper_joint_ids
        )
        joint_vel = torch.zeros(n, self.robot.num_joints, device=dev)
        self.robot.set_joint_velocity_target(joint_vel, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(joint_vel, env_ids=env_ids)
        self.robot_dof_targets[env_ids] = torch.cat((joint_pos, torch.zeros(n, 1, device=dev)), dim=-1)
        if hasattr(self, "_diff_ik"):
            self._diff_ik.reset()

        # Objects: task object from the bank, distractors at their demo pose.
        self._write_object_pose(self._task_entity, self.bank_object_pose_b[sample], env_ids)
        for name, pose_b in self.distractor_pose_b.items():
            self._write_object_pose(self._objects[name], pose_b.expand(n, 7), env_ids)

        # Per-episode reference warping (human2sim2robot: speed 0.5-1.0, ±2 cm, ±1° yaw).
        lo, hi = cfg.ref_speed_range
        self.ref_idx[env_ids] = 0.0
        self.ref_speed[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
        bounds = torch.tensor([cfg.ref_offset_xy, cfg.ref_offset_xy, math.radians(cfg.ref_offset_yaw_deg)], device=dev)
        self.ref_offset[env_ids] = (torch.rand(n, 3, device=dev) * 2 - 1) * bounds
        self.ref_completed[env_ids] = False

        # Correlated (per-episode) observation noise.
        obs_scale = cur.scale(ccfg.scale_obs_noise)
        self.corr_pos_noise[env_ids] = (torch.rand(n, 3, device=dev) * 2 - 1) * cfg.obs_corr_pos_noise * obs_scale
        self.corr_rot_noise[env_ids] = (
            (torch.rand(n, 3, device=dev) * 2 - 1) * math.radians(cfg.obs_corr_rot_noise_deg) * obs_scale
        )

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        for buf in self.episode_sums.values():
            buf[env_ids] = 0.0
        # Distances and observation history need forward kinematics; finish in _get_observations.
        self._needs_post_reset_init[env_ids] = True
        self._update_goal(env_ids)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        # The RSL-RL wrapper may query observations again without stepping; keep history consistent.
        if self._obs_cache is not None and self._obs_cache_step == self.common_step_counter:
            if not self._needs_post_reset_init.any():
                return self._obs_cache

        self._compute_intermediate_values()
        self._update_goal()
        self.obs_object_pose = self._sample_observed_object_pose()

        pending = self._needs_post_reset_init
        if pending.any():
            self.best_tcp_object_dist = torch.where(pending, self.tcp_object_dist, self.best_tcp_object_dist)
            self.prev_obs_object_pose[pending] = self.obs_object_pose[pending]
            self.prev_prev_obs_object_pose[pending] = self.obs_object_pose[pending]
            self._needs_post_reset_init[:] = False

        arm_ids = self._arm_joint_ids
        g = self.gripper_joint_idx
        arm_q = self.robot.data.joint_pos[:, arm_ids]
        arm_qd = self.robot.data.joint_vel[:, arm_ids]
        if self.randomizer is not None:
            dr = self.cfg.domain_rand
            s = self.curriculum_manager.scale(self.cfg.curriculum.scale_domain_rand)
            arm_q = arm_q + dr.joint_pos_noise_std * s * torch.randn_like(arm_q)
            arm_qd = arm_qd + dr.joint_vel_noise_std * s * torch.randn_like(arm_qd)
        obs = torch.cat(
            (
                arm_q,
                self.robot.data.joint_pos[:, g : g + 1] / GRIPPER_OPEN_POS,
                arm_qd,
                self.robot.data.joint_vel[:, g : g + 1],
                _pose_xyzw(self.tcp_pose_b),
                _pose_xyzw(self.obs_object_pose),
                _pose_xyzw(self.goal_pose_b),
                _pose_xyzw(self.prev_obs_object_pose),
                _pose_xyzw(self.prev_prev_obs_object_pose),
                self.prev_actions,
                (self.ref_idx / max(self.ref_len - 1, 1)).unsqueeze(-1),
            ),
            dim=-1,
        )
        self.prev_prev_obs_object_pose = self.prev_obs_object_pose.clone()
        self.prev_obs_object_pose = self.obs_object_pose.clone()

        self._obs_cache = {"policy": torch.clamp(torch.nan_to_num(obs, nan=0.0), -10.0, 10.0)}
        self._obs_cache_step = self.common_step_counter
        return self._obs_cache

    # ==============================================================================================
    # Helpers
    # ==============================================================================================

    def _write_object_pose(self, entity, pose_b: torch.Tensor, env_ids: torch.Tensor) -> None:
        root_pos = self.robot.data.root_link_pos_w[env_ids]
        root_quat = self.robot.data.root_link_quat_w[env_ids]
        pos_w, quat_w = combine_frame_transforms(root_pos, root_quat, pose_b[:, 0:3], pose_b[:, 3:7])
        entity.write_root_link_pose_to_sim(torch.cat((pos_w, quat_w), dim=-1), env_ids)
        entity.write_root_link_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids)

    def _update_goal(self, env_ids: torch.Tensor | None = None) -> None:
        """Interpolate the warped reference at ``ref_idx`` and move the goal ghost there."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        idx = self.ref_idx[env_ids].clamp(0.0, self.ref_len - 1)
        i0 = idx.floor().long()
        i1 = torch.clamp(i0 + 1, max=self.ref_len - 1)
        alpha = (idx - i0.float()).unsqueeze(-1)
        pos = torch.lerp(self.ref_pos_b[i0], self.ref_pos_b[i1], alpha)
        q0, q1 = self.ref_quat_b[i0], self.ref_quat_b[i1]
        q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
        quat = torch.nn.functional.normalize(torch.lerp(q0, q1, alpha), dim=-1)

        offset = self.ref_offset[env_ids]
        pos = pos + torch.cat((offset[:, 0:2], torch.zeros_like(offset[:, 0:1])), dim=-1)
        zeros = torch.zeros_like(offset[:, 2])
        # Yaw about the world z axis (human2sim2robot right-multiplies, which assumes z-up objects).
        quat = quat_mul(quat_from_euler_xyz(zeros, zeros, offset[:, 2]), quat)
        self.goal_pose_b[env_ids] = torch.cat((pos, quat), dim=-1)

        root_pos = self.robot.data.root_link_pos_w[env_ids]
        root_quat = self.robot.data.root_link_quat_w[env_ids]
        pos_w, quat_w = combine_frame_transforms(root_pos, root_quat, pos, quat)
        self._goal_entity.write_mocap_pose_to_sim(torch.cat((pos_w, quat_w), dim=-1), env_ids)

    def _compute_intermediate_values(self, env_ids: torch.Tensor | None = None) -> None:
        del env_ids  # Cheap enough to always refresh every environment.
        root_pos = self.robot.data.root_link_pos_w
        root_quat = self.robot.data.root_link_quat_w
        obj_w = self._task_entity.data.root_link_pose_w
        obj_pos, obj_quat = subtract_frame_transforms(root_pos, root_quat, obj_w[:, 0:3], obj_w[:, 3:7])
        self.object_pose_b = torch.cat((obj_pos, obj_quat), dim=-1)
        tcp_w = self.robot.data.site_pose_w[:, self.tool_site_idx]
        tcp_pos, tcp_quat = subtract_frame_transforms(root_pos, root_quat, tcp_w[:, 0:3], tcp_w[:, 3:7])
        self.tcp_pose_b = torch.cat((tcp_pos, tcp_quat), dim=-1)
        self.tcp_object_dist = torch.norm(tcp_pos - obj_pos, dim=-1)
        self.object_goal_dist = self._keypoint_distance(self.object_pose_b, self.goal_pose_b)
        dot = (self.object_pose_b[:, 3:7] * self.goal_pose_b[:, 3:7]).sum(-1).abs().clamp(max=1.0)
        self.object_goal_angle = 2.0 * torch.acos(dot)

    def _keypoint_distance(self, pose_a: torch.Tensor, pose_b: torch.Tensor) -> torch.Tensor:
        """Mean keypoint distance (human2sim2robot ``object_goal_distance``)."""
        k = self.keypoint_offsets.shape[0]
        offsets = self.keypoint_offsets.unsqueeze(0).expand(pose_a.shape[0], k, 3)
        kp_a = pose_a[:, None, 0:3] + quat_apply(pose_a[:, None, 3:7].expand(-1, k, 4), offsets)
        kp_b = pose_b[:, None, 0:3] + quat_apply(pose_b[:, None, 3:7].expand(-1, k, 4), offsets)
        return torch.norm(kp_a - kp_b, dim=-1).mean(dim=-1)

    def _sample_observed_object_pose(self) -> torch.Tensor:
        """Object pose with uncorrelated, correlated and injected noise (``_sample_observed_object_pose``)."""
        cfg, n, dev = self.cfg, self.num_envs, self.device
        s = self.curriculum_manager.scale(cfg.curriculum.scale_obs_noise)
        pos = self.object_pose_b[:, 0:3] + (torch.rand(n, 3, device=dev) * 2 - 1) * cfg.obs_pos_noise * s
        rpy = (torch.rand(n, 3, device=dev) * 2 - 1) * math.radians(cfg.obs_rot_noise_deg) * s
        pos = pos + self.corr_pos_noise
        rpy = rpy + self.corr_rot_noise
        if cfg.obs_pose_injection_prob > 0.0:
            inject = (torch.rand(n, 1, device=dev) < cfg.obs_pose_injection_prob * s).float()
            pos = pos + inject * (torch.rand(n, 3, device=dev) - 0.5)
            rpy = rpy + inject * (torch.rand(n, 3, device=dev) * 2 - 1) * (math.pi / 2)
        quat = quat_mul(self.object_pose_b[:, 3:7], quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2]))
        return torch.cat((pos, quat), dim=-1)

    def _episode_log(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        steps = self.episode_length_buf[env_ids].float().clamp(min=1.0)
        log = {f"Episode_Reward/{k}": self.episode_sums[k][env_ids].mean() for k in (*self.reward_terms, "total")}
        log["Metrics/mean_tracking_error"] = (self.episode_sums["tracking_error"][env_ids] / steps).mean()
        log["Metrics/mean_orientation_error_deg"] = torch.rad2deg(
            (self.episode_sums["orientation_error"][env_ids] / steps).mean()
        )
        log["Metrics/reference_progress"] = (self.ref_idx[env_ids] / max(self.ref_len - 1, 1)).clamp(max=1.0).mean()
        log["Metrics/reference_completed"] = self.ref_completed[env_ids].float().mean()
        return log


def _pose_xyzw(pose_wxyz: torch.Tensor) -> torch.Tensor:
    """``[pos, quat_wxyz]`` -> ``[pos, quat_xyzw]`` with a unique (w >= 0) quaternion."""
    return torch.cat((pose_wxyz[:, 0:3], convert_quat(quat_unique(pose_wxyz[:, 3:7]), to="xyzw")), dim=-1)


@torch.jit.script
def compute_tracking_rewards(
    object_goal_dist: torch.Tensor,
    tcp_object_dist: torch.Tensor,
    best_tcp_object_dist: torch.Tensor,
    actions: torch.Tensor,
    prev_actions: torch.Tensor,
    joint_vel: torch.Tensor,
    tracking_scale: float,
    tcp_object_close_threshold: float,
    stop_ref_distance: float,
    far_tracking_scale: float,
) -> dict[str, torch.Tensor]:
    """Unweighted reward terms (human2sim2robot ``compute_reward_jit`` in trajectory-tracking mode)."""
    tracking = torch.exp(-tracking_scale * object_goal_dist)
    tracking = torch.where(tcp_object_dist < tcp_object_close_threshold, tracking, torch.zeros_like(tracking))
    tracking = torch.where(object_goal_dist > stop_ref_distance, far_tracking_scale * tracking, tracking)
    reach = torch.clamp(best_tcp_object_dist - tcp_object_dist, min=0.0)
    action_rate = torch.sum(torch.square(actions - prev_actions), dim=-1)
    joint_vel_sq = torch.sum(torch.square(joint_vel), dim=-1)
    return {"tracking": tracking, "reach": reach, "action_rate": action_rate, "joint_vel": joint_vel_sq}
