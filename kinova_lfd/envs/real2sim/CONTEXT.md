# human2sim2robot → kinova_lfd real2sim: context notes

Reference notes gathered from `human2sim2robot/` (upstream package, untracked in this repo) and from
`kinova_lfd`, used to design `kinova_lfd/envs/real2sim/`. File references are relative to the repo root.

---

## 1. Upstream pipeline overview (human2sim2robot)

```
real_to_sim/          scan scene + object  ->  object mesh/URDF (z-up, centered), scene mesh, T_R_C
human_demo/           RGB-D video -> SAM2 masks -> FoundationPose object poses (T_C_O per frame)
                      -> HaMeR hand poses -> retarget_human_to_robot.py (IK) -> retargeted_robot.npz
sim_training/         IsaacGym env `CrossEmbodiment` (tasks/cross_embodiment/env.py, ~6.4k lines)
                      trains PPO to make the object track the demo object trajectory
```

### 1.1 real_to_sim (scene reconstruction)
* `process_obj.py`: loads object mesh (trimesh), optionally centers origin on the centroid and rotates
  so the object is **z-up**, writes `.obj` + `.urdf`. Convention: object frame at mesh center, meters.
* `icp_registration/run.py`: ICP of a robot-base mesh into a scanned scene mesh to find
  scene↔robot transform (used only for photorealistic rendering of the scene; we skip this).
* Camera extrinsics `T_R_C` (camera in robot base frame) from an AprilTag calibration.
  Transform notation `T_A_B` = pose of frame B expressed in frame A.

### 1.2 human_demo (demo processing)
* `ob_in_cam/*.txt`: per-frame `T_C_O` 4x4 (object in camera optical frame), 30 FPS
  (`REFERENCE_MOTION_DT = 1/30`).
* `identify_start_idx.py`: object speed over a sliding window (`window=30` frames), threshold = median
  speed (fallback 0.01 m/s if < 0.001), `start_idx = first_moving_idx - t_offset/dt` (`t_offset=1 s`).
* `retarget_human_to_robot.py` (hand → robot IK, pybullet):
  - palm frame from hand keypoints (`compute_r_R_P`: Z = wrist→middle MCP, Y ≈ ring→index, X = Y×Z),
  - arm IK to place the palm, fingertip IK for the hand,
  - outputs `retargeted_robot.npz` with `qs`, `ts`, `idxs`, `object_poses`, `interpolated_*`,
    and **`relative_premanip_poses` = `T_O_P`** (palm pose in the object frame) for every frame.
  - The sim only uses the first entries: `qs[0]` = *absolute pre-manipulation joint config*,
    `T_O_Ps[0]` = *relative pre-manipulation pose*, `idxs[0]` = demo start index.

### 1.3 sim_training (the RL environment) — `tasks/cross_embodiment/env.py`
Config: `cfg/task/CrossEmbodiment.yaml` (+ typed mirror `tasks/cross_embodiment/config.py`).
Key inputs: `object_urdf_path`, `retargeted_robot_file`, `object_poses_dir`.

**Scene (`_create_envs`)**: robot (KUKA iiwa + Allegro), table (box, pose from `table_constants.py`),
object (from URDF), *goal object* (same mesh, no collision, visual "ghost" moved every step), optional
extra static props. Physics dt = 1/60, `controlFrequencyInv` = 1, episode 8 s.

**Reference motion (`_load_reference_motion`)**:
* `read_in_T_list(object_poses_dir)` → `(N,4,4)` `T_C_O`.
* `START_IDX_MODE="CLIP"` → `clip_T_list` (utils/cross_embodiment/utils.py): speeds with `WINDOW=30`,
  threshold = 50th percentile, first index with **10 consecutive moving frames** = start; end = N.
* Converted to robot frame with `T_R_O = T_R_C @ T_C_O` (`_T_C_Os_to_T_R_Os`).

**Per-env trajectory warping (sampled at every reset)**:
* `reference_motion_speed_factor ~ U(0.5, 1.0)`
* goal offset `x, y ~ U(±0.02 m)`, yaw `~ U(±1°)` (yaw right-multiplied onto the goal quaternion).
* `reference_motion_float_idx += speed_factor * control_dt / REFERENCE_MOTION_DT` each step,
  **only while object–goal distance < `STOP_REFERENCE_MOTION_OBJECT_GOAL_DISTANCE_THRESHOLD=0.2`**
  (the reference "waits" for the policy).
* Goal pose each pre-physics step = `reference_T[floor(idx)]` (+ offsets) written to the ghost actor.

**Reset (`reset_idx`)**:
* Object: `init_object_pose` = first reference pose (+1 cm z to avoid table penetration), plus reset noise
  (`reset_object_sample_noise_{x,y,z,roll,pitch,yaw}`; yaml: 0.1, 0.1, 0.01 m, 0, 0, 20°).
* Robot: without cuRobo → `absolute_premanipulation_pose + U(±2°)` joint noise.
  With cuRobo (`_reset_object_and_robot_curobo`) → `T_R_P = T_R_O(sampled) @ T_O_P`, batched IK to the
  pre-manipulation pose, hand joints copied from the absolute premanip config, then joint noise.
* Fabric state, prev actions, reward accumulators, episode-best distances, observation noise
  (correlated part sampled once per episode) are all reset.

**Observations (`compute_observations`)**: q, qd, fingertip positions, palm pos + palm x/y/z axis points,
*noisy observed* object pos/quat, goal pos/quat, prev and prev-prev observed object pos/quat,
fabric q/qd. Asymmetric critic state adds object keypoints, goal keypoints, object vel/angvel,
t, dof forces, contact forces.

**Observation noise (`_sample_observed_object_pose`)**: uncorrelated (every step) pos ±0.02 m, rpy ±15°;
correlated (per episode) pos ±0.02 m, rpy ±15°; random pose injection with prob 0.1 (±0.5 m, ±90°).

**Distances**:
* `object_goal_distance` = mean over 3 keypoints of ‖kp_obj − kp_goal‖, keypoint offsets
  `[[L,0,0],[0,L,0],[0,0,L]]`, `L=0.2`; yaw-invariant (`[[0,0,0],[0,0,0],[0,0,L]]`) for plates/cups;
  fully rotation-invariant (all zeros → pure position distance) when `OBJECT_ORIENTATION_MATTERS=False`.
* `fingertips_object_distance` = mean fingertip-to-object-center distance;
  `is_fingertips_object_close` = `< 0.3 m`.

**Reward (`compute_reward_jit`) with `FORCE_REFERENCE_TRAJECTORY_TRACKING=True`** — weights:
| term | weight |
|---|---|
| Object Tracking Reward = `exp(-10 · object_goal_distance)` if fingertips close else 0; ×0.1 when object–goal > stop threshold (0.2) | **1.0** |
| Action Smoothing Penalty = ‖a_t − a_{t−1}‖² | `action_smoothing_penalty_weight` (0) |
| Fingertips–Object (improvement over episode-best), Object–Goal (improvement), Success, Consecutive Success, Index-goal, Hand tracking | 0 |

**Reset conditions (`compute_reset_jit`)**: `progress ≥ max_episode_length`; object fell off table
(`z − table_z < −0.1`); reference motion done (`idx ≥ len(reference)`); object–goal > 100 (disabled);
**fingertips–object > 0.3 m** (`EARLY_RESET_BASED_ON_FINGERTIPS_OBJECT_DISTANCE=True`).

**Other features**: random object forces (prob 0.05, scale 50), domain randomization (mass/friction/
inertia), curriculum over noise/friction, video capture, wandb logging, fabric action space
(6D palm + 5D hand PCA, with collision avoidance). Not needed for a first MuJoCo port.

---

## 2. kinova_lfd side

### 2.1 Env stack
* `kinova_lfd/envs/base/mujoco/mj_env.py` — `MjDirectRlEnvCfg` / `MjDirectRlEnv` (direct-style mjlab env).
  Step order: `_pre_physics_step` → decimation×(`_apply_action`, sim step) → `_get_dones` →
  `_get_rewards` → `_reset_idx(reset ids)` → `sim.forward()` → `_get_observations`.
  Base `_reset_idx` resets sim/scene and sets `extras["log"] = {}`.
  Quaternions: mjlab internal **wxyz**; anything leaving the env is **xyzw**.
* `kinova_lfd/envs/tasks/mj_gen3.py` — `MjGen3EnvCfg` / `MjGen3Env(MjDirectRlEnv)`: Kinova Gen3 + Robotiq
  2F-85; `joint_ids=[0..6, 0]` (7 arm joints + gripper tendon 0), joint limits, `tcp_offset`,
  `tool_site_name="pinch_site"`, default scene with plane terrain + tabletop & wrist cameras.
* `kinova_lfd/envs/tasks/mj_gen3_lift_cube.py` — example task: builds scene entities in `_setup_scene`,
  `actions[:, :7]` = absolute arm joint targets, `actions[:, -1] ∈ [-1,1]` → tendon target `[0,255]`;
  `_reset_idx` calls `super(MjGen3Env, self)._reset_idx` to bypass the base reset;
  sim timestep 0.01, decimation 2 (50 Hz control).
* Gen3 MuJoCo facts (probed): `pinch_site` +z axis = approach direction (points down at the ready pose),
  fingers close along `pinch_site` **x**; pads ≈ 2.7 cm behind the site along z. Arm joints 2/4/6 limited
  (±2.24, ±2.57, ±2.09 rad), others continuous.
* mjlab: fixed-base entities (no freejoint) are auto-wrapped as **mocap** bodies →
  `entity.write_mocap_pose_to_sim([x,y,z,qw,qx,qy,qz])` — used for the goal ghost and table.
  Camera sensors: `CameraSensorCfg(pos, quat(wxyz), fovy, …)`, MuJoCo cameras look along −z, y up.

### 2.2 Training
* `scripts/rl/mj_train.py` → `kinova_lfd.rl.cli.parse_cli` (two-pass tyro: positional task from
  `envs/factory.MJ_TASKS`, then `RunConfig(env, agent, log_root)`), `RslRlVecEnvWrapper`, mjlab
  `MjlabOnPolicyRunner`. Default PPO cfg in `kinova_lfd/rl/config.py`.
* The factory is *not* to be modified, so the real2sim training script builds its own CLI/env.

### 2.3 Human demo dataset (`_data/human_demo`, LeRobot v3 layout + perception outputs)
* `objects.yaml` — objects: `name`, `prompt`, exactly one of `mesh_path` / `box_size_m`, `symmetry`,
  `color_rgb` (validated by `perception/types.py`).
* `6d_pose/robot_episode_XXXXXX.npz` — `frame="robot"`, `T_B_C`, `object_names (K,)`,
  `T_C_O (K,T,4,4)` (**already in the robot base frame** despite the key name; equals `T_B_C @ camera T_C_O`),
  `valid (K,T)`, `scores`, `timestamps (T,)`, `frame_index`, `intrinsic_k`.
  `6d_pose/camera_episode_XXXXXX.npz` — same in camera frame; `6d_pose/meta.json` has per-object
  `symmetry` (pink_cube: `cube`).
* `hand_pose/camera_episode_XXXXXX.npz` — `hand_sides ["left","right"]`, `detected (2,T)`,
  `keypoints_3d (2,T,21,3)` (OpenPose order, camera frame, `cam_t` already added: 4 = thumb tip,
  8 = index tip, 0 = wrist). Robot-frame variant `robot_episode_*.npz` may exist.
* `camera_pose/episode_XXXXXX.json` — `T_B_C`, AprilTag stats. Intrinsics fx=fy≈615.6, 640×480.
* `meta/info.json` — `fps: 30`.
* Episode 0: 104 frames (3.43 s), single tracked object `pink_cube` (4.1 cm cube): rests at
  ≈(0.378, 0.025, 0.018), is lifted to z≈0.05 and placed at ≈(0.37, −0.263, 0.019). Motion
  ≈ frames 36–75. Right hand detected in 95/104 frames. Table surface ≈ z=0 in the base frame.

---

## 3. Mapping decisions (human2sim2robot → kinova_lfd)

| human2sim2robot | kinova_lfd real2sim |
|---|---|
| IsaacGym `VecTask` | `MjGen3Env` → `MjDirectRlEnv` (mjlab / MuJoCo-Warp) |
| object URDF | `objects.yaml` `mesh_path` (obj/stl via MuJoCo; others via trimesh) or `box_size_m` |
| `object_poses_dir` (T_C_O txt) + `T_R_C` constant | `6d_pose/robot_episode_*.npz` (already T_B_O) |
| `retargeted_robot.npz` (qs[0], T_O_P[0]) | computed at env init: parallel-gripper pre-grasp from hand keypoints (or object fallback) → `T_O_P`; MuJoCo CPU IK → premanip joint config |
| cuRobo per-reset IK | bank of pre-solved (object-noise, IK joint config) pairs sampled at reset |
| goal object actor | mocap "ghost" entity (no collision, translucent) |
| table from constants | box whose top is inferred from the demo object's resting height |
| fabric palm/hand action space | relative arm joint targets (+ absolute gripper command) |
| tracking reward + early resets | same formulas (exp(-k·d), gating on TCP–object distance, ×0.1 when far, reference pausing) |
| `REFERENCE_MOTION_DT = 1/30` | demo FPS from `meta/info.json` / timestamps |
| real camera `T_R_C` | optional: tabletop camera placed at demo `T_B_C` with fovy from intrinsics |
