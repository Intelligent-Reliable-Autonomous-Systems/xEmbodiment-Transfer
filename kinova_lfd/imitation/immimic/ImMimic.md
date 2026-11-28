# ImMimic reference map

Reference notes on `ImMimic-CoRL2025/` (Liu, Shin et al., CoRL 2025, arXiv 2509.10952), written while
porting it into `kinova_lfd/imitation/immimic/`. Paths below are relative to
`ImMimic-CoRL2025/robomimic/robomimic/` unless they start with `ImMimic-CoRL2025/`.

ImMimic is a fork of robomimic. Almost all of robomimic (BC, BCQ, CQL, IQL, IRIS, HBC, GL, TD3-BC, the
robosuite / gym / iGibson envs, the hyperparameter scan tools) is untouched upstream code and **not
relevant**. The ImMimic-specific code is small and lives in six places, listed in section 2.

---

## 1. Method in one paragraph

Co-train a diffusion policy on a few teleoperated robot demos plus many human videos. Human hand motion is
retargeted into the robot's action space (absolute EE pose + gripper / hand DoF), so both domains share
one action head. Each human timestep is paired with robot timesteps via **DTW** (on action trajectories,
or on visual features). During training each human sample is **MixUp-interpolated** with its DTW-paired
robot sample, both in the **latent observation space** (encoder output) and in **action space**, which
builds intermediate domains between human and robot. The interpolation weight is annealed so training
moves from pure human toward pure robot.

Pipeline (README): 1) collect robot demos, 2) retarget human hands to robot actions, 3) DTW-map human ↔
robot, 4) MixUp in latent + action space, 5) co-train the diffusion policy.

**Not released** in the repo: hand retargeting (step 2) and the DTW mapping script (README: "to be
updated"). Only the *consumer* of the mapping JSON is present. Both had to be written from scratch for
this port (see `dtw.py`, `human_retarget.py`).

---

## 2. Where the ImMimic-specific code is

| File | What is ImMimic-specific |
|---|---|
| `config/base_config.py` L140-246 | New `train.*` keys: `data_human`, `action_stats`, `interpolate{enabled,horizon,mode}`, `interpolate_human{...}`, `cotraining`, `num_human_demo`, `num_robot_demo`, `mapping`, `mixup` |
| `config/diffusion_policy_config.py` | `algo.horizon.observation_horizon_stride_human` (defined, never used) |
| `utils/dataset.py` `SequenceDataset` | temporal resampling (`interpolate`), `num_demo` cap, mapping JSON load, `pair_index` emission, `get_batch`, `get_index`, `get_demo_id` |
| `utils/train_utils.py` `dataset_factory` (L198-277), `run_epoch` (L653-792) | human-dataset kwargs override; co-training loop with robot step + human (MixUp) step |
| `algo/diffusion_policy.py` `DiffusionPolicyUNet.train_on_batch` | latent + action MixUp with `self.alpha` |
| `scripts/train.py` L84-93, L185-305, L540, L645 | load human dataset, shared action stats, two DataLoaders, `alpha` schedule |
| `datasets/utils/compute_action_stats.py` | standalone action normalization stats → JSON |
| `scripts/run_trained_policy.py` | real-robot (GELLO / Panda) rollout with temporal ensembling |
| `exps/configs/umi_pick_place_100_5.json` | the only shipped experiment config (100 human, 5 robot demos) |

---

## 3. Data format (HDF5, robomimic style)

```
data/demo_<i>/
    action_absolute   (T, 6 + hand_dof)   [0:3] eef pos, [3:6] eef axis-angle, [6:] hand DoF
    obs/agentview_image   (T, 180, 320, 3) uint8
    obs/wrist_image       (T, 180, 320, 3) uint8   (OPTIONAL for human data, see below)
    obs/eef_pose_w_gripper (T, 7 + hand_dof)  pos, quat (w,x,y,z), hand DoF
    attrs: num_samples
mask/train, mask/valid   demo key lists
```

- Human and robot files have the **same schema**. Human `action_absolute` is the retargeted hand pose.
- Hand DoF: Ability 6, Allegro 16, Fin Ray 1, Robotiq 1.
- Missing `wrist_image` is tolerated (special-cased by key name in `load_dataset_in_memory`,
  `get_dataset_for_ep`, `get_sequence_from_demo`), i.e. human data can be agent-view only. Note this
  only works because the key is skipped; the obs encoder would then see a missing key, so in practice the
  shipped config feeds both cameras for both domains.
- Low-dim obs = `eef_pose_w_gripper` only. **No joint positions** (humans have none). Proprio shared
  across embodiments is EE pose + gripper.

### Mapping JSON (`train.mapping`)

```json
{ "<human_demo_num>": { "<human_t>": { "<robot_demo_num>": <robot_t>, ... }, ... }, ... }
```

Consumed in `SequenceDataset.get_item` (dataset.py L635-642):

```python
meta["pair_index"] = random.choice([(int(k), v) for k, v in mapping[demo_num][str(t)].items()
                                    if int(k) < self.num_robot_demo_for_mixup])
```

So for every human timestep there is one matched robot timestep **per robot demo** (or per top-k robot
demo); a random robot demo is picked each time the sample is drawn. Keys are demo *numbers* (no `demo_`
prefix) as strings.

---

## 4. Dataset mechanics (`utils/dataset.py`)

- `load_demo_info`: sorts demos numerically, keeps `demo_i` with `i < num_demo` (`num_robot_demo` for
  robot, `num_human_demo` for human). One sample per timestep (with padding).
- **`interpolate` is mandatory**: `get_item` raises `NotImplementedError` if `interpolate=False`. It is
  **temporal resampling for speed matching**, not MixUp:
  - read a raw window of `interpolate_horizon` steps starting at `t` (end-padded by repeating the last
    frame), normalize actions, then pick `seq_length` indices with
    `np.round(np.linspace(0, H_raw-1, seq_length))` ("nearest").
  - observations are resampled with the **same indices**, then the algo keeps the first `To`.
  - Shipped config: robot `H_raw=155 → 32` (stride ~4.9), human `H_raw=32 → 32` (stride 1). Robot teleop
    is ~5x slower than human motion, so robot windows are sped up to match.
  - Consequence: with `To=2`, obs frames are `t` and `t+~5` (the second obs is *after* `t`), and actions
    start at `t`. Inference uses `naction[To-1 : To-1+Ta]`. This differs from the LeRobot convention
    (obs at `t-(To-1)..t`, action chunk starting at `t-(To-1)`), which the port follows instead.
- `mode="linear"` is stubbed out (`NotImplementedError`); only `nearest` works.
- `hdf5_cache_mode="all"` precomputes every `get_item` (getitem cache). `pair_index` is drawn inside
  `get_item`, so with the cache it is **frozen per sample** (same robot pair every epoch). Probably
  unintended.
- `get_batch(index_list)`: turns a batch of `pair_index` `(robot_demo_num, robot_t)` into robot samples
  via `get_index` and collates them. Runs **in the main process** (not in DataLoader workers).
- `action_stats_json_path` hard-codes the key `"action_absolute"`.

## 5. Normalization (`datasets/utils/compute_action_stats.py`)

- min-max to `[-0.999999, 0.999999]`, per dim; dims with range < 1e-6 are left un-scaled.
  `x_norm = (x - offset) / scale` with `scale = range / (out_max - out_min)`, `offset = min - scale*out_min`.
- README computes stats from the **robot** file only (`umi_pick_place_0_5.hdf5`) and the same stats are
  set on the human dataset (`train.py` L206-216). Human actions outside the robot range end up outside
  `[-1, 1]`; DDIM `clip_sample=True` then clips at sampling time only.
- Bug: the `gaussian` branch swaps `scale`/`offset` (stores mean as scale, std as offset). Unused.
- Images: `/255` only, no mean/std (`obs_utils.process_frame`).

## 6. Model and MixUp (`algo/diffusion_policy.py`)

- Standard Chi et al. diffusion policy: robomimic `ObservationGroupEncoder` (ResNet18 + spatial softmax,
  `VisualCore`, 64-d features, 32 keypoints; BatchNorm → GroupNorm), `ConditionalUnet1D`
  (`down_dims [256,512,1024]`, FiLM), DDIM 100 train / 10 inference steps, epsilon prediction.
  Encoder shared across both domains and both cameras' features concatenated.
- `train_on_batch(batch, epoch, pair_batch=None)` — **the core of ImMimic**:

  ```python
  obs_features      = time_distributed(batch_obs, obs_encoder)        # human  [B, To, D]
  pair_obs_features = time_distributed(pair_obs,  obs_encoder)        # robot  [B, To, D]
  obs_cond = (alpha * obs_features + (1 - alpha) * pair_obs_features).flatten(1)   # latent MixUp
  if not validate:
      with no_grad: actions = alpha * human_actions + (1 - alpha) * robot_actions  # action MixUp
  loss = mse(noise_pred(noisy(actions), t, obs_cond), noise)
  ```

  - gradients flow through **both** encoder passes (human and robot obs).
  - mixing is on **normalized** actions (normalization happens in the dataset).
  - one scalar `alpha` for the whole batch, no per-sample Beta sampling in the code.
- `self.alpha = 1.0` by default; overwritten every epoch in `scripts/train.py`:
  `model.alpha = max(0, 1 - epoch / 300)` → linear anneal from pure human (1.0) to pure robot pair (0.0)
  over 300 epochs (config trains 301 epochs, so the last epoch is fully robot-paired).

## 7. Training loop (`utils/train_utils.run_epoch`)

Per iteration (iterates the **robot** loader for one full pass; `epoch_every_n_steps` is ignored):

1. robot batch → `train_on_batch` → optimizer step (pure robot loss).
2. human batch (loader re-created when exhausted) → if `mixup`, fetch robot pair batch with
   `robot_dataset.get_batch(human_batch["pair_index"])` → `train_on_batch(human, pair_batch=robot_pair)`
   → **second** optimizer step.

So the effective loss is `L_robot + L_mix(human, robot_pair, alpha)`, applied as two separate steps with
equal weight. Logs are prefixed `Main_` / `Human_`. Both loaders use `num_data_workers // 2`.
Validation is unsupported (`raise Exception`). Rollout disabled.

## 8. Shipped config (`umi_pick_place_100_5.json`)

`seq_length 32`, `To 2`, `Ta 32`, `Tp 32`, batch 128, 301 epochs, lr 1e-4 AdamW linear schedule, EMA off,
DDIM on, `interpolate.horizon 155` (robot), `interpolate_human.horizon 32`, `num_human_demo 100`,
`num_robot_demo 5`, `cotraining true`, `mixup true`, obs `eef_pose_w_gripper` + `agentview_image` +
`wrist_image`, action `action_absolute` min-max.

## 9. Rollout (`scripts/run_trained_policy.py`)

Images resized to 320x180 and `/255`; `eef_pose_w_gripper` = eef pose + gripper; unnormalize with a
pickled stats file; temporal ensembling over overlapping chunks; output axis-angle converted back to quat
for the controller (GELLO / Panda). Not reusable here (different robot stack).

---

## 10. How this maps onto `kinova_lfd` (port decisions)

| ImMimic | kinova_lfd port (`kinova_lfd/imitation/immimic/`) |
|---|---|
| robomimic HDF5 | LeRobot v3 datasets (robot from `record_gen3.py`, human from `record_human_demo.py` + perception) |
| `action_absolute` = pos + axis-angle + hand DoF | `action_space.py`: next-frame EE pos + **rot6d** + gripper (10-d). Axis-angle is discontinuous near π, which is exactly where a top-down Gen3 gripper sits |
| `eef_pose_w_gripper` obs | `observation.state` = current EE pos + rot6d + gripper (10-d). Joint positions dropped (no human equivalent) |
| robot actions | recorded `action` is a TCP twist (`tcp.vx..wz`); the shared action is derived from `observation.state` (`ee.x..qw`) of the next frame, gripper from the commanded `gripper.pos` |
| human retargeting (unreleased) | `human_retarget.py`: HaMeR 21 keypoints (robot base frame via `T_B_C`) → grasp point, hand frame, thumb-index aperture → gripper |
| DTW mapping (unreleased) | `dtw.py`: vectorized DTW, action-based (EE position, optional rotation) or visual-based (ResNet18 features of the shared camera); top-k robot demos per human demo; ImMimic JSON format |
| `interpolate` (nearest temporal resample) | per-domain frame stride (float, nearest rounding) in `dataset.py`, in LeRobot window convention. Human stride defaults to `dtw` = `robot_stride / (robot frames per human frame along the DTW paths)`, i.e. same task progress per policy step (ImMimic's speed matching); `fps` = same wall-clock time |
| robomimic `DiffusionPolicyUNet` | LeRobot `DiffusionPolicy`; `cotrain.py` reuses `DiffusionModel._prepare_global_conditioning` + `unet` + `noise_scheduler` to mix latent conditioning |
| two optimizer steps per iteration | one step on `L_robot + w_h * L_mix` (same gradient direction in expectation, half the optimizer calls) |
| alpha = max(0, 1 - epoch/300) | `MixupSchedule`: `linear` over `--mixup-anneal-steps` (default), `constant`, or `beta` (per-sample λ ~ Beta(a, a)) |
| pair drawn in main process | robot pair drawn inside the human dataset's `__getitem__` (in workers), resampled every draw |
| stats from robot only | `--stats-from both` (default) or `robot` |
| images /255 | LeRobot MEAN_STD with ImageNet stats (pretrained ResNet18 backbone) |
| wrist cam optional for human | supported: missing cameras are zero-filled; `--cameras tabletop` (default) is the safe choice since human demos only have tabletop |

---

## 11. Port layout and usage

```
kinova_lfd/imitation/immimic/
    action_space.py     shared 10-d pose space, rot6d helpers, state/action construction
    human_retarget.py   HaMeR keypoints (robot base frame) -> EE pose + gripper
    trajectories.py     robot / human LeRobot datasets -> in-memory Trajectory per episode
    dtw.py              vectorized DTW, mapping builder (ImMimic JSON), speed ratio
    visual_features.py  frozen ResNet18 embeddings for visual DTW
    dataset.py          TrajectoryWindowDataset (per-domain stride), HumanPairedDataset (+ DTW robot pair)
    cotrain.py          DiffusionConfig builder, stats, MixupSchedule, latent/action MixUp loss
    train.py            ImMimicTrainConfig, prepare(), train loop, checkpointing
    synthetic.py        dummy robot dataset in the record_gen3.py layout (smoke tests)
scripts/imitation/immimic_train_diffusion.py        CLI (mirrors train_diffusion.py)
scripts/imitation/immimic_make_dummy_robot_dataset.py
```

Smoke test (verified 2026-11-27 with `_data/human_demo`, 1 episode):

```bash
python scripts/imitation/immimic_make_dummy_robot_dataset.py --human-dataset human_demo   # -> _data/immimic_dummy_robot
python scripts/imitation/immimic_train_diffusion.py --robot-dataset immimic_dummy_robot \
    --human-dataset human_demo --validate-only --num-workers 0
python scripts/imitation/immimic_train_diffusion.py --robot-dataset immimic_dummy_robot \
    --human-dataset human_demo --steps 40 --save-freq 40 --batch-size 8
```

Checkpoints: `<output_dir>/checkpoints/<step>/pretrained_model/` (LeRobot `config.json`,
`model.safetensors`, pre/post processors) + `immimic_config.json` (action space, strides, policy Hz,
train config); `<output_dir>/dtw_mapping.json` (+ `_costs.json`) and `train_log.jsonl`. Loadable with
`kinova_lfd.imitation.play.load_diffusion_policy`; the postprocessor outputs the unnormalized 10-d pose.

## 12. Open items

- **Deployment**: policy outputs an absolute EE pose (pos + rot6d + gripper) at `policy_hz`; it needs a
  rollout script that converts it (`pose_to_pos_quat_gripper`) to a `MOVE_TCP` target, or to a twist
  via `(pose_next - pose_now) * hz`, and builds the 10-d `observation.state` from `ee.*` + last gripper
  command. The existing `kortex_play_diffusion.py` / `mj_play_diffusion.py` assume dataset-native
  features and will not work unchanged.
- **Hand-to-tool rotation offset** (`--hand-rot-offset`) is identity: orientation targets from humans
  are not yet aligned with the Gen3 tool frame. Could be estimated from DTW-matched pairs
  (mean of `R_robot @ R_human.T`) once real robot demos exist.
- **Human gripper thresholds** (`--gripper-open-m 0.08`, `--gripper-closed-m 0.045`) were set from one
  demo; teleop gripper is binary, human gripper is continuous.
- Human samples get zero images for cameras they lack (wrist). Default `--cameras tabletop` avoids this.
- Single optimizer step on the summed loss (ImMimic takes two steps); no EMA, no validation split.
- Robot `state` gripper = last commanded gripper (not the measured `gripper.pos`, whose units differ
  between sim and Kortex).
