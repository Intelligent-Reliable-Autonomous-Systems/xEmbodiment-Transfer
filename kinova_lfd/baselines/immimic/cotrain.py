"""ImMimic co-training on top of LeRobot's Diffusion Policy (ImMimic steps 4-5).

The network is LeRobot's ``DiffusionPolicy`` unchanged, so checkpoints load with
:func:`kinova_lfd.imitation.play.load_diffusion_policy`. Only the loss differs: it reuses
``DiffusionModel._prepare_global_conditioning`` (observation encoder), ``unet`` and
``noise_scheduler`` so the conditioning can be mixed between domains, which is what ImMimic's
``DiffusionPolicyUNet.train_on_batch`` does (``ImMimic.md`` section 6):

    cond   = lam * enc(human_obs) + (1 - lam) * enc(robot_pair_obs)      # latent MixUp
    action = lam * human_action   + (1 - lam) * robot_pair_action        # action MixUp
    loss   = L_diff(robot) + human_weight * L_diff(cond, action)

``lam`` comes from :class:`MixupSchedule` (ImMimic: linear 1 -> 0). Actions are mixed after
normalization, as in ImMimic.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.diffusion import DiffusionConfig, DiffusionPolicy
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_IMAGES, OBS_STATE

from kinova_lfd.baselines.immimic.trajectories import Trajectory
from kinova_lfd.imitation import diffusion_config as _state_only_patch  # noqa: F401  (allows camera-less configs)


def make_policy_config(
    *,
    state_dim: int,
    action_dim: int,
    image_keys: list[str],
    image_shape: tuple[int, int],
    device: str,
    n_obs_steps: int,
    horizon: int,
    n_action_steps: int,
    **overrides,
) -> DiffusionConfig:
    input_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(state_dim,))}
    for key in image_keys:
        input_features[key] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, *image_shape))
    output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))}
    return DiffusionConfig(
        device=device,
        push_to_hub=False,
        input_features=input_features,
        output_features=output_features,
        n_obs_steps=n_obs_steps,
        horizon=horizon,
        n_action_steps=n_action_steps,
        **overrides,
    )


def compute_stats(trajs: list[Trajectory], image_keys: list[str]) -> dict[str, dict[str, torch.Tensor]]:
    """Normalization stats for the LeRobot processors (min/max/mean/std per key).

    State and action come from the given trajectories (pass robot + human for ``--stats-from both``).
    Images use ImageNet mean/std, matching the pretrained ResNet18 backbone.
    """
    stats: dict[str, dict[str, torch.Tensor]] = {}
    for key, arrs in ((OBS_STATE, [t.state for t in trajs]), (ACTION, [t.action for t in trajs])):
        x = np.concatenate(arrs).astype(np.float64)
        stats[key] = {
            "min": torch.tensor(x.min(0), dtype=torch.float32),
            "max": torch.tensor(x.max(0), dtype=torch.float32),
            "mean": torch.tensor(x.mean(0), dtype=torch.float32),
            "std": torch.tensor(x.std(0), dtype=torch.float32),
            "count": torch.tensor([len(x)]),
        }
    for key in image_keys:
        stats[key] = {
            "mean": torch.tensor(IMAGENET_STATS["mean"], dtype=torch.float32),
            "std": torch.tensor(IMAGENET_STATS["std"], dtype=torch.float32),
            "min": torch.zeros(3, 1, 1),
            "max": torch.ones(3, 1, 1),
        }
    return stats


@dataclass
class MixupSchedule:
    """Weight ``lam`` on the human sample (``1 - lam`` on its DTW-paired robot sample).

    - ``linear``: ``start -> end`` over ``anneal_steps`` then held (ImMimic: 1 -> 0 over 300 epochs).
    - ``constant``: always ``start``.
    - ``beta``: per-sample ``lam ~ Beta(beta_a, beta_a)`` (classic MixUp; not in the ImMimic code).
    """

    mode: str = "linear"
    start: float = 1.0
    end: float = 0.0
    anneal_steps: int = 50_000
    beta_a: float = 0.4

    def __call__(self, step: int, batch_size: int, device) -> torch.Tensor:
        if self.mode == "beta":
            lam = np.random.beta(self.beta_a, self.beta_a, size=batch_size)
            return torch.as_tensor(lam, dtype=torch.float32, device=device)
        if self.mode == "linear":
            frac = min(1.0, step / max(1, self.anneal_steps))
            value = self.start + (self.end - self.start) * frac
        elif self.mode == "constant":
            value = self.start
        else:
            raise ValueError(f"Unknown mixup schedule {self.mode!r}")
        return torch.full((batch_size,), float(value), device=device)


def _with_stacked_images(policy: DiffusionPolicy, batch: dict) -> dict:
    """Same camera stacking as ``DiffusionPolicy.forward``."""
    if not policy.config.image_features:
        return batch
    batch = dict(batch)
    batch[OBS_IMAGES] = torch.stack([batch[k] for k in policy.config.image_features], dim=-4)
    return batch


def global_conditioning(policy: DiffusionPolicy, batch: dict) -> torch.Tensor:
    """Encoder output ``(B, n_obs_steps * feat_dim)`` for a normalized batch."""
    return policy.diffusion._prepare_global_conditioning(_with_stacked_images(policy, batch))


def denoising_loss(
    policy: DiffusionPolicy, global_cond: torch.Tensor, actions: torch.Tensor, action_is_pad: torch.Tensor | None
) -> torch.Tensor:
    """``DiffusionModel.compute_loss`` with an externally supplied conditioning vector."""
    model = policy.diffusion
    eps = torch.randn_like(actions)
    timesteps = torch.randint(
        0, model.noise_scheduler.config.num_train_timesteps, (actions.shape[0],), device=actions.device
    ).long()
    noisy = model.noise_scheduler.add_noise(actions, eps, timesteps)
    pred = model.unet(noisy, timesteps, global_cond=global_cond)
    target = eps if policy.config.prediction_type == "epsilon" else actions
    loss = F.mse_loss(pred, target, reduction="none")
    if policy.config.do_mask_loss_for_padding and action_is_pad is not None:
        mask = (~action_is_pad).unsqueeze(-1)
        return (loss * mask).sum() / (mask.sum() * loss.shape[-1]).clamp_min(1)
    return loss.mean()


def _encoder_keys(policy: DiffusionPolicy) -> list[str]:
    return [OBS_STATE, *policy.config.image_features]


def cotrain_loss(
    policy: DiffusionPolicy,
    robot: dict,
    human: dict | None,
    pair: dict | None,
    lam: torch.Tensor | None,
    human_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Robot loss plus the (MixUp) human loss. All batches must already be normalized.

    ``human=None`` trains robot-only; ``pair=None`` is plain co-training without MixUp.
    The observation encoder runs once on the concatenation of all batches.
    """
    parts = [b for b in (robot, human, pair) if b is not None]
    sizes = [b[OBS_STATE].shape[0] for b in parts]
    merged = {k: torch.cat([b[k] for b in parts]) for k in _encoder_keys(policy)}
    conds = torch.split(global_conditioning(policy, merged), sizes)

    loss_robot = denoising_loss(policy, conds[0], robot[ACTION], robot.get("action_is_pad"))
    info = {"loss_robot": loss_robot.item()}
    if human is None:
        info["loss"] = info["loss_robot"]
        return loss_robot, info

    cond_h, act_h, pad_h = conds[1], human[ACTION], human.get("action_is_pad")
    if pair is not None:
        assert lam is not None
        cond_h = lam[:, None] * cond_h + (1.0 - lam[:, None]) * conds[2]
        act_h = lam[:, None, None] * act_h + (1.0 - lam[:, None, None]) * pair[ACTION]
        if pad_h is not None and pair.get("action_is_pad") is not None:
            pad_h = pad_h | pair["action_is_pad"]
        info["lambda"] = float(lam.mean().item())
    loss_human = denoising_loss(policy, cond_h, act_h, pad_h)
    loss = loss_robot + human_weight * loss_human
    info.update(loss_human=loss_human.item(), loss=loss.item())
    return loss, info
