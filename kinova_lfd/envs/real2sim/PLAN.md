# Plan: `MjReal2SimEnv` — RL from one human demonstration (MuJoCo)

See `CONTEXT.md` for the upstream behaviour this ports.

## Goal
Given a human-demo dataset root + episode index, build a tabletop MuJoCo scene (Gen3 + table + demo
objects), start the arm at a pre-manipulation pose inferred from the demo, and reward the policy for
making the task object track the demonstrated object trajectory (human2sim2robot
`FORCE_REFERENCE_TRAJECTORY_TRACKING` mode).

## Files (all new code in `kinova_lfd/envs/real2sim/`, plus the training script)

| file | contents |
|---|---|
| `demo.py` | `load_objects_yaml`, `HumanDemo` (loads poses/hands/camera/fps from the dataset), reference clipping (motion onset), invalid-frame interpolation, table-height inference, pre-grasp pose `T_O_P` from the hand (fallback: object) |
| `ik.py` | CPU MuJoCo damped-least-squares IK on `pinch_site` using a standalone Gen3 model; `build_reset_bank` (object-pose noise samples + IK joint configs) |
| `scene.py` | MjSpec builders: demo object (mesh/box, freejoint), goal ghost (mocap, no collision), table (box); tabletop camera cfg from `T_B_C` + intrinsics |
| `mj_real2sim.py` | `MjReal2SimEnvCfg(MjGen3EnvCfg)`, `MjReal2SimEnv(MjGen3Env)`, jit reward |
| `__init__.py` | exports |
| `scripts/rl/real2sim_mj_train.py` | same as `mj_train.py`, but no task positional; `--dataset-path`, `--episode` (copied into `env.dataset_path` / `env.episode_index`), builds `MjReal2SimEnv` directly (factory untouched) |
| `_data/human_demo/meshes/pink_cube.obj` + `objects.yaml` `mesh_path` | simple 4.1 cm cube mesh |

## Config additions (`MjReal2SimEnvCfg`)
* **Demo**: `dataset_path`, `episode_index`, `task_object` (None → the object that moves most),
  `start_offset_s` (time before motion onset to start the reference, default 0.5),
  `onset_window_s`, `onset_min_speed`, `trim_static_end`.
* **Scene**: `add_table`, `table_height` (None → inferred), `table_x_range`, `table_y_range`,
  `object_mass`, `object_friction`, `match_demo_camera`.
* **Pre-manipulation**: `premanip_source` (`"hand"|"object"`), `premanip_height` (pre-grasp lift above
  the grasp, default 0.06 m), `grasp_z_offset`.
* **Reset**: `reset_object_noise_xy`, `reset_object_noise_yaw_deg`, `reset_joint_noise_deg`,
  `num_reset_samples` (IK bank size).
* **Reference warping**: `ref_speed_range=(0.5,1.0)`, `ref_offset_xy=0.02`, `ref_offset_yaw_deg=1`,
  `stop_ref_distance=0.1`.
* **Obs noise**: uncorrelated/correlated pos+rot, injection prob.
* **Reward**: `tracking_scale=10`, `keypoint_length`, `orientation_matters` (None → False for
  `cube`/`box` symmetry), `tcp_object_close_threshold`, weights for tracking / reach-improvement /
  action-rate / joint-vel.
* **Termination**: `early_reset_tcp_object_distance`, `early_reset_object_goal_distance`, fall height.
* **Action**: `action_scale` (rad per step for relative arm targets), `max_target_deviation`.
* `episode_length_s <= 0` → auto = reference duration / min speed + 1 s.

## Env behaviour
1. `__init__`: load + process the demo **before** `super().__init__` (scene needs meshes/table height);
   compute `T_O_P`, solve IK for the nominal premanip config and the reset bank (CPU, once).
2. `_setup_scene`: entities `robot`, every demo object that has a pose (static distractors at their
   first demo pose), `goal` ghost for the task object, `table`. Optional camera at demo extrinsics.
3. `_pre_physics_step`: arm target = prev target + `action_scale·clip(a)`, clamped to limits and to
   `±max_target_deviation` of the current joint position; gripper `[-1,1] → [0,255]`.
4. `_get_dones`: refresh intermediates (object/TCP/goal in base frame, distances);
   terminated = object fell | TCP–object too far | object–goal too far | NaN;
   truncated = time-out | reference finished.
5. `_get_rewards`: tracking reward (exp(-k·d) gated by TCP–object closeness, ×0.1 when d > stop
   threshold) + optional reach-improvement + regularizers; accumulate per-term episode sums; then
   advance each env's reference index unless d > `stop_ref_distance`.
6. `_reset_idx`: log episode sums into `extras["log"]`; sample a reset-bank entry per env (object pose
   + IK joint config), add joint noise, open gripper; sample speed/offset warp + correlated obs noise;
   reset reference index, prev obs, accumulators; place distractors.
7. `_get_observations` (60-d, base frame, quats xyzw): arm q (7), gripper pos (1), arm qd (7), gripper
   vel (1), TCP pos (3) + quat (4), noisy object pos+quat (7), goal pos+quat (7), prev and prev-prev
   noisy object pose (14), prev actions (8), reference phase (1). Also writes the ghost mocap pose.

## Verification
* Unit-ish: load demo, print onset/clip indices, table height, `T_O_P`, IK residual.
* Smoke test: construct env with a few envs on GPU, step with zero/random actions, check shapes, no NaNs,
  reward range, resets.
* Short training run (`--agent.max-iterations` small) via `scripts/rl/real2sim_mj_train.py`.

## Out of scope for now (noted for later)
Photorealistic scene mesh / ICP, domain randomization & curriculum (can be added with mjlab `events`),
random object forces, asymmetric critic, play script, factory registration.

## Implementation status (2026-11-27)
Implemented as planned. Verified: demo processing on `_data/human_demo` ep 0 (reference frames
[12, 27, 104), table top −2.7 mm, hand-based grasp at frame 32, IK residual 0.2 mm, 256/256 reset-bank
solves), env smoke tests (16/64 envs, zero and random actions, finite 60-d obs, resets + episode logs,
ghost follows the goal), and `scripts/rl/real2sim_mj_train.py` runs end to end.

Deviations from human2sim2robot worth knowing:
* Goal yaw offset is applied about the **world** z axis (upstream right-multiplies, which assumes z-up
  objects; the demo cube's frame is not z-up).
* Reference goal is interpolated between frames (upstream uses the floored index).
* Reference completion is reported as a *truncation*; with `is_finite_horizon=True` the RSL-RL wrapper
  treats it as terminal anyway, like upstream's reset.
* Observation-noise defaults are smaller than upstream (0.5 cm / 5° vs 2 cm / 15°) and reset object noise
  is ±2 cm / ±10° yaw (upstream ±10 cm / ±20°), since the arm starts from a pre-solved grasp pose.
* The pre-manipulation pose is a top-down parallel-gripper grasp, not a retargeted dexterous hand pose.

---

# Phase 2 plan: play script, orientation, robustness features, scene scanning

## Findings that shaped the plan
* **Orientation smoothing upstream**: human2sim2robot does *not* smooth the object reference. The sim reads raw
  FoundationPose `ob_in_cam` poses (`read_in_T_list` → `clip_T_list`, floor indexing). Slerp only appears
  in `retarget_human_to_robot.py` when resampling the retargeted robot trajectory.
* **Is it needed here?** Episode 0 has no symmetry flips (max frame-to-frame rotation 6.7°), but the static
  cube jitters 0.5–3°/frame. With orientation keypoints (L = 0.1 m) that is 2–5 mm of goal noise, small but
  non-zero. FoundationPose with `symmetry: cube` can re-register to a symmetric equivalent (a 90°/180°
  jump) in other demos, which would make an orientation-aware reward unattainable. → add (a) symmetry
  unwrapping (pick the symmetric equivalent closest to the previous frame) and (b) a light sign-aligned
  quaternion moving average (default 5 frames). Both are config flags.
* **Random forces upstream**: per step, with prob `forceProb` (0.05), force = unit random direction ×
  `forceScale` (50) × object mass; torques likewise × inertia; applied for one step.
* **DR upstream** (`RandomizationParams_medium`): object/table mass, scale, friction ×[0.7, 1.3], restitution,
  robot dof damping/stiffness/effort/friction/armature ×[0.7, 1.3], obs/action noise.
* **Curriculum upstream** (`curriculum.py`): success-gated; after the success metric exceeds a threshold for
  N consecutive checks (with a minimum step gap), step through a list of variable updates
  (friction ↓, mass/inertia ↑, force/torque prob & scale ↑, obs noise ↑).
* **real_to_sim upstream**: external LiDAR scan mesh (3D Scanner App) → ICP of the robot-base mesh into the
  scan (`icp_registration/run.py`, open3d) → transform the scan into the robot frame (`process_scene.py`).
  Object meshes are centered / re-oriented z-up (`process_obj.py`). Our rig already has an AprilTag
  `T_B_C`, so RealSense depth can go straight to the robot frame without ICP.

## Deliverables
1. `scripts/rl/real2sim_mj_play.py` — same as `mj_play.py`, with `--dataset-path/--episode`, builds
   `MjReal2SimEnv`, loads a checkpoint, exports the JIT policy, opens `MjViewer`. Defaults to few envs,
   cameras on, and DR/pushes off unless requested.
2. **Orientation** (`demo.py`, env cfg): `orientation_matters=True` default (orientation keypoints even for
   the cube); `unwrap_symmetry=True`, `rotation_smooth_window=5`. Log an orientation-error metric.
3. **`randomization.py`** with three nested env-config dataclasses (all off by default):
   * `PushCfg` — upstream random forces/torques on the task object (mass/inertia-scaled), via
     `write_external_wrench_to_sim`.
   * `DomainRandCfg` — per-reset scaling of object mass+inertia, object/table/robot friction, arm actuator
     gains (kp, kv), arm joint damping (per-world model fields via `sim.expand_model_fields`), plus
     Gaussian action noise and joint-observation noise.
   * `CurriculumCfg` — upstream-style success-gated difficulty level ∈ [0, 1] (success = fraction of
     episodes that complete the reference). The level scales push probability/magnitude, DR range widths,
     object observation noise and reset noise between `min_scale` and 1.
4. **Scene scanning** (`scan.py` helpers + `scripts/perception/scan_scene.py`), writing
   `<dataset>/scene/` = `scene.json` (table plane height/extent, obstacle boxes, provenance, `T_B_C`),
   `scene_points.ply` (robot frame) and `scene_mesh.obj` (robot frame):
   * `capture` — record N RealSense RGB-D frames into `<dataset>/scene/raw/` (RawEpisode layout).
   * `depth` — fuse the raw scan frames (median depth), locate the camera (existing
     `camera_pose/episode_*.json` or AprilTag on the scan frames), back-project to the robot frame, crop the
     workspace, remove the robot and demo objects, RANSAC table plane, DBSCAN obstacles → boxes, mesh the
     organized depth image.
   * `mesh` — upstream route: external scan mesh + ICP of the Gen3 base mesh (with initial guess / crop box),
     then the same table/obstacle extraction.
   * `object` — upstream `process_obj.py`: center, re-orient, scale an object mesh into
     `<dataset>/meshes/` and set its `mesh_path` in `objects.yaml`.
   * Env: `use_scene_scan` (table height/extent from `scene.json`), `add_scene_obstacles` (static boxes),
     `add_scene_mesh` (visual-only scan mesh).

## Phase 2 status (2026-11-27)
Implemented as planned. New files: `randomization.py`, `scan.py`, `cli.py`, `scripts/rl/real2sim_mj_play.py`,
`scripts/perception/scan_scene.py`. Changed: `demo.py`, `scene.py`, `mj_real2sim.py`, `real2sim_mj_train.py`.

Verified (CPU, because a training run occupied the GPU):
* Orientation: `orientation_matters=True` default; no symmetry flips in ep 0. Orientation error right after
  reset is 1–9° (the ±10° reset yaw noise) and stays put with zero actions; logged as
  `Metrics/mean_orientation_error_deg`.
* DR writes per-world values (mass, inertia, friction, kp/kv, damping) as expected; pushes fire; the curriculum
  level rises when its gate is met; the curriculum restricts the reset bank via the noise-sorted entries.
* Play script loads a checkpoint and exports TorchScript; the native viewer itself was not exercised headless.
* Scan, depth route on ep 0's frames + calibration: table top −1.6 mm (demo-inferred −2.7 mm); finds a
  second robot arm standing next to the table as an obstacle. The default 90th-percentile depth fusion
  removes the demonstrator's hand. The demonstrator's body at the far table edge (x ≈ 0.68) is in every
  frame, so a demo-episode scan needs `--crop-hi 0.64 0.9 0.8` (a dedicated `capture` scan avoids this).
* Scan, mesh route on a synthetic scan with a known transform: ICP error 0.1 mm / 0.9°; table and box
  recovered exactly. Upstream single-threshold ICP slid 41 mm along the (cylindrical) base axis, hence the
  multi-start coarse-to-fine registration. Note `base_link.stl` is already in meters.
* Env loads the scan: table from `scene.json`, demo shifted +1.4 mm onto it, obstacle boxes and the visual
  scan mesh added.

Not verified: GPU training with the new defaults (orientation reward on). Earlier checkpoints still load in
the play script because the observation layout is unchanged, but they were trained without the orientation
term.
