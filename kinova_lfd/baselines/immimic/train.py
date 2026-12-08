"""ImMimic co-training loop: robot + human LeRobot datasets -> LeRobot Diffusion Policy checkpoint.

Driven by ``scripts/imitation/immimic_train_diffusion.py``. Steps:

1. load shared-space trajectories (robot from ``observation.state``, human via hand retargeting),
2. build or load the DTW mapping (action- or visual-based),
3. build windowed datasets (per-domain stride) and the policy / processors,
4. train on ``L_robot + human_weight * L_mixup`` (see :mod:`.cotrain`),
5. save ``checkpoints/<step>/pretrained_model`` (+ ``last`` symlink) like ``lerobot_train``, with an
   extra ``immimic_config.json`` describing the action space and strides.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from kinova_lfd.baselines.immimic.action_space import POSE_DIM, POSE_NAMES
from kinova_lfd.baselines.immimic.cotrain import MixupSchedule, compute_stats, cotrain_loss, make_policy_config
from kinova_lfd.baselines.immimic.dataset import HumanPairedDataset, TrajectoryWindowDataset, WindowConfig
from kinova_lfd.baselines.immimic.dtw import DTWResult, action_features, build_mapping, mapping_speed_ratio
from kinova_lfd.baselines.immimic.human_retarget import RetargetConfig
from kinova_lfd.baselines.immimic.trajectories import Trajectory, load_human_trajectories, load_robot_trajectories
from kinova_lfd.imitation.dataset import normalize_image_keys, resolve_local_dataset


@dataclass
class ImMimicTrainConfig:
    robot_dataset: str
    human_dataset: str | None
    output_dir: str
    device: str = "cuda"
    cameras: list[str] = field(default_factory=lambda: ["tabletop"])
    image_shape: tuple[int, int] = (96, 128)
    # horizons (LeRobot naming; ImMimic config: To=2, Tp=Ta=32)
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    # strides: frames per policy step. human: a number, "dtw" (match task progress per step via the
    # DTW path slope, like ImMimic's resampling) or "fps" (match wall-clock time per step)
    robot_stride: float = 1.0
    human_stride: float | str = "dtw"
    # DTW mapping
    mapping: str = "action"  # "action", "visual", or a path to an existing mapping JSON
    dtw_top_k: int | None = None
    dtw_gripper_weight: float = 0.0
    dtw_rotation_weight: float = 0.0
    dtw_camera: str = "tabletop"
    # MixUp
    mixup: bool = True
    mixup_schedule: MixupSchedule = field(default_factory=MixupSchedule)
    human_weight: float = 1.0
    stats_from: str = "both"  # "both" or "robot"
    retarget: RetargetConfig = field(default_factory=RetargetConfig)
    robot_episodes: list[int] | None = None
    human_episodes: list[int] | None = None
    # optimization
    steps: int = 100_000
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 1000
    log_freq: int = 100
    save_freq: int = 10_000
    policy_overrides: dict = field(default_factory=dict)


def _infinite(loader: DataLoader):
    while True:
        yield from loader


def _resolve_mapping(
    cfg: ImMimicTrainConfig, robot, human, robot_repo, robot_root, human_repo, human_root
) -> DTWResult | dict:
    out = Path(cfg.output_dir)
    if cfg.mapping not in ("action", "visual"):
        path = Path(cfg.mapping)
        print(f"[immimic] loading DTW mapping from {path}")
        return json.loads(path.read_text())
    t0 = time.time()
    if cfg.mapping == "action":

        def feats(trajs):
            w_g, w_r = cfg.dtw_gripper_weight, cfg.dtw_rotation_weight
            return {t.episode_index: action_features(t.state, w_g, w_r) for t in trajs}

        h_feats, r_feats = feats(human), feats(robot)
        result = build_mapping(h_feats, r_feats, metric="euclidean", top_k=cfg.dtw_top_k)
    else:
        from .visual_features import embed_trajectories

        cam = normalize_image_keys([cfg.dtw_camera])[0]
        h_feats = embed_trajectories(human_repo, human_root, human, cam, device=cfg.device)
        r_feats = embed_trajectories(robot_repo, robot_root, robot, cam, device=cfg.device)
        result = build_mapping(h_feats, r_feats, metric="cosine", top_k=cfg.dtw_top_k)
    result.save(out / "dtw_mapping.json")
    print(
        f"[immimic] {cfg.mapping} DTW over {len(human)}x{len(robot)} episode pairs in {time.time() - t0:.1f}s "
        f"-> {out / 'dtw_mapping.json'}"
    )
    return result


def _human_stride(cfg: ImMimicTrainConfig, robot, human, mapping) -> float:
    """Resolve ``cfg.human_stride``: a number, ``"fps"`` (same wall-clock time per policy step as the
    robot) or ``"dtw"`` (same task progress per step, from the DTW path slope; ImMimic-style)."""
    if isinstance(cfg.human_stride, (int, float)):
        return float(cfg.human_stride)
    if cfg.human_stride == "fps":
        return cfg.robot_stride * human[0].fps / robot[0].fps
    if cfg.human_stride == "dtw":
        ratio = mapping_speed_ratio(mapping)
        stride = cfg.robot_stride / max(ratio, 1e-3)
        print(f"[immimic] DTW: {ratio:.2f} robot frames per human frame -> human stride {stride:.2f}")
        return stride
    raise ValueError(f"human_stride must be a number, 'fps' or 'dtw', got {cfg.human_stride!r}")


def prepare(cfg: ImMimicTrainConfig):
    """Load data, mapping, datasets, policy and processors (everything but the loop)."""
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.diffusion import DiffusionPolicy

    torch.manual_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    robot_repo, robot_root = resolve_local_dataset(cfg.robot_dataset)
    robot = load_robot_trajectories(robot_repo, robot_root, cfg.robot_episodes)
    print(f"[immimic] robot: {len(robot)} episodes, {sum(map(len, robot))} frames @ {robot[0].fps} fps ({robot_root})")

    human: list[Trajectory] = []
    human_repo = human_root = None
    if cfg.human_dataset:
        human_repo, human_root = resolve_local_dataset(cfg.human_dataset)
        human = load_human_trajectories(human_repo, human_root, cfg.retarget, cfg.human_episodes)
        n_frames = sum(map(len, human))
        print(f"[immimic] human: {len(human)} episodes, {n_frames} frames @ {human[0].fps} fps ({human_root})")

    image_keys = normalize_image_keys(cfg.cameras)
    robot_win = WindowConfig(cfg.n_obs_steps, cfg.horizon, cfg.robot_stride, tuple(image_keys), cfg.image_shape)
    robot_ds = TrajectoryWindowDataset(robot_repo, robot_root, robot, robot_win, "robot")
    missing = set(image_keys) - robot_ds.available_image_keys()
    if missing:
        raise ValueError(f"Robot dataset lacks cameras {sorted(missing)}; it must have every policy camera.")

    human_ds = None
    mapping = None
    if human:
        if cfg.mixup or cfg.human_stride == "dtw":
            result = _resolve_mapping(cfg, robot, human, robot_repo, robot_root, human_repo, human_root)
            mapping = result.mapping if isinstance(result, DTWResult) else result
        cfg.human_stride = _human_stride(cfg, robot, human, mapping)
        human_win = WindowConfig(cfg.n_obs_steps, cfg.horizon, cfg.human_stride, tuple(image_keys), cfg.image_shape)
        human_win_ds = TrajectoryWindowDataset(human_repo, human_root, human, human_win, "human")
        absent = set(image_keys) - human_win_ds.available_image_keys()
        if absent:
            print(f"[immimic] human dataset lacks {sorted(absent)}; those cameras are zero-filled for human samples.")
        human_ds = HumanPairedDataset(human_win_ds, robot_ds, mapping if cfg.mixup else None)

    stats_trajs = robot + human if cfg.stats_from == "both" else robot
    stats = compute_stats(stats_trajs, image_keys)
    policy_cfg = make_policy_config(
        state_dim=POSE_DIM,
        action_dim=POSE_DIM,
        image_keys=image_keys,
        image_shape=cfg.image_shape,
        device=cfg.device,
        n_obs_steps=cfg.n_obs_steps,
        horizon=cfg.horizon,
        n_action_steps=cfg.n_action_steps,
        **cfg.policy_overrides,
    )
    policy = DiffusionPolicy(policy_cfg).to(cfg.device)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg, dataset_stats=stats)
    return policy, preprocessor, postprocessor, robot_ds, human_ds, robot


def save_checkpoint(cfg: ImMimicTrainConfig, step: int, policy, preprocessor, postprocessor, robot_fps: float) -> Path:
    ckpt = Path(cfg.output_dir) / "checkpoints" / f"{step:06d}"
    pretrained = ckpt / "pretrained_model"
    policy.save_pretrained(pretrained)
    preprocessor.save_pretrained(pretrained)
    postprocessor.save_pretrained(pretrained)
    meta = {
        "action_space": "ee_pose_rot6d_gripper",
        "state_names": list(POSE_NAMES),
        "action_names": list(POSE_NAMES),
        "action_semantics": "absolute next-frame EE pose in the robot base frame + gripper command",
        "robot_fps": robot_fps,
        "policy_hz": robot_fps / cfg.robot_stride,
        "train_config": asdict(cfg),
    }
    (pretrained / "immimic_config.json").write_text(json.dumps(meta, indent=2, default=str))
    last = Path(cfg.output_dir) / "checkpoints" / "last"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(ckpt.name)
    return pretrained


def train(cfg: ImMimicTrainConfig, *, validate_only: bool = False) -> Path | None:
    policy, preprocessor, postprocessor, robot_ds, human_ds, robot = prepare(cfg)
    device = torch.device(cfg.device)

    loader_kw = dict(batch_size=cfg.batch_size, shuffle=True, drop_last=True, pin_memory=device.type == "cuda")
    workers = cfg.num_workers if human_ds is None else max(cfg.num_workers // 2, 0)
    robot_iter = _infinite(DataLoader(robot_ds, num_workers=workers, persistent_workers=workers > 0, **loader_kw))
    human_iter = None
    if human_ds is not None:
        human_iter = _infinite(DataLoader(human_ds, num_workers=workers, persistent_workers=workers > 0, **loader_kw))

    optimizer = policy.config.get_optimizer_preset().build(policy.get_optim_params())
    scheduler = policy.config.get_scheduler_preset().build(optimizer, num_training_steps=cfg.steps)

    def batch_step(step: int) -> tuple[torch.Tensor, dict[str, float]]:
        robot_b = preprocessor(next(robot_iter))
        human_b = pair_b = lam = None
        if human_iter is not None:
            hb = next(human_iter)
            human_b = preprocessor(hb["human"])
            if "pair" in hb:
                pair_b = preprocessor(hb["pair"])
                lam = cfg.mixup_schedule(step, human_b["action"].shape[0], device)
        loss, info = cotrain_loss(policy, robot_b, human_b, pair_b, lam, cfg.human_weight)
        return loss, info

    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"[immimic] policy {n_params / 1e6:.1f}M params, cameras {list(policy.config.image_features)}, "
        f"strides robot {cfg.robot_stride} / human {cfg.human_stride}, mixup {cfg.mixup} ({cfg.mixup_schedule.mode})"
    )

    if validate_only:
        policy.train()
        loss, info = batch_step(0)
        loss.backward()
        print(f"[immimic] validate-only: one batch OK -> {info}")
        return None

    log_path = Path(cfg.output_dir) / "train_log.jsonl"
    policy.train()
    t_last = time.time()
    pretrained = None
    for step in range(1, cfg.steps + 1):
        loss, info = batch_step(step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        scheduler.step()

        if step % cfg.log_freq == 0 or step == 1:
            info.update(
                step=step,
                lr=scheduler.get_last_lr()[0],
                grad_norm=float(grad_norm),
                sec_per_step=(time.time() - t_last) / (1 if step == 1 else cfg.log_freq),
            )
            t_last = time.time()
            fields = (f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items())
            print("[immimic] " + " ".join(fields))
            with log_path.open("a") as f:
                f.write(json.dumps(info) + "\n")
        if step % cfg.save_freq == 0 or step == cfg.steps:
            pretrained = save_checkpoint(cfg, step, policy, preprocessor, postprocessor, robot[0].fps)
            print(f"[immimic] saved {pretrained}")
    return pretrained
