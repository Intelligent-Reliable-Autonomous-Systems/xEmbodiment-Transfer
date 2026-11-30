"""Realtime RL policy inference on a background thread.

:class:`RealtimeRLController` runs a (TorchScript) RL policy at ``policy_hz`` on its own
thread, decoupled from the robot control loop. The control loop pushes the latest env
observation every step with :meth:`push_observation` and reads the newest policy output
with :meth:`latest_setpoint`; it never waits on inference (except for the one blocking
warmup in :meth:`start`).

Written by Will Solow, 2026.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Setpoint:
    """One policy output, with the previous one for interpolation."""

    action: np.ndarray
    """Raw policy action (``action_dim``,)."""
    prev_action: np.ndarray
    """Previous policy action (equal to ``action`` for the first one)."""
    stamp: float
    """``time.perf_counter()`` when ``action`` was produced."""
    count: int
    """Number of policy outputs since :meth:`RealtimeRLController.start`."""


class RealtimeRLController:
    """Run an RL policy on a background thread at a fixed rate.

    Each tick the worker takes the most recent observation pushed by the control loop,
    runs the policy, and publishes the action as a :class:`Setpoint`. ``reset`` bumps a
    generation counter and joins the worker, so a result from a stopped run is never
    published.
    """

    def __init__(
        self,
        policy: Callable[[torch.Tensor], torch.Tensor],
        *,
        policy_hz: float,
        device: str | torch.device = "cpu",
    ) -> None:
        """Initialize the controller.

        Args:
            policy: ``policy(obs (1, obs_dim)) -> action (1, action_dim)`` (e.g. RSL-RL exported TorchScript,
                which includes the observation normalizer).
            policy_hz: Inference rate; should match the training env step rate (``1 / (physics_dt * decimation)``).
            device: Torch device the policy runs on.

        """
        if policy_hz <= 0:
            raise ValueError(f"policy_hz must be > 0, got {policy_hz}")
        self.policy = policy
        self.policy_hz = float(policy_hz)
        self.policy_dt = 1.0 / self.policy_hz
        self.device = torch.device(device)

        self._lock = threading.Lock()
        self._obs: np.ndarray | None = None
        self._setpoint: Setpoint | None = None
        self._thread: threading.Thread | None = None
        self._generation = 0
        self._running = threading.Event()
        self._error: BaseException | None = None

    # ------------------------------------------------------------------------------------------
    # Control-loop side

    def push_observation(self, obs: np.ndarray) -> None:
        """Hand the latest policy observation (``obs_dim``,) to the inference thread."""
        obs = np.asarray(obs, dtype=np.float32).reshape(-1).copy()
        with self._lock:
            self._obs = obs

    def latest_setpoint(self) -> Setpoint | None:
        """Newest policy output, or ``None`` before the first one."""
        with self._lock:
            return self._setpoint

    @property
    def alive(self) -> bool:
        """Whether the inference thread is running."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def error(self) -> BaseException | None:
        """Exception that stopped the inference thread, if any."""
        return self._error

    def start(self, obs: np.ndarray) -> Setpoint:
        """Run one blocking inference on ``obs`` and start the background thread.

        Returns:
            The first setpoint, so the caller has a target immediately.

        """
        self.reset()
        self.push_observation(obs)
        with self._lock:
            generation = self._generation
            first_obs = self._obs
        action = self._infer(first_obs)
        setpoint = Setpoint(action=action, prev_action=action, stamp=time.perf_counter(), count=1)
        with self._lock:
            self._setpoint = setpoint
            self._error = None
        self._running.set()
        thread = threading.Thread(target=self._worker, args=(generation,), name="rl-policy", daemon=True)
        self._thread = thread
        thread.start()
        return setpoint

    def reset(self) -> None:
        """Stop the inference thread and clear the observation and setpoint."""
        with self._lock:
            self._generation += 1
            thread = self._thread
        self._running.clear()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with self._lock:
            self._thread = None
            self._obs = None
            self._setpoint = None

    # ------------------------------------------------------------------------------------------
    # Inference thread

    def _infer(self, obs: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action = self.policy(obs_t)
        return action.detach().to("cpu", torch.float64).numpy().reshape(-1)

    def _worker(self, generation: int) -> None:
        # The first setpoint came from ``start``; wait one period before the next.
        next_tick = time.perf_counter() + self.policy_dt
        while self._running.is_set():
            remaining = next_tick - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            # Do not accumulate lag after an overrun: never schedule in the past.
            next_tick = max(next_tick + self.policy_dt, time.perf_counter())

            with self._lock:
                if generation != self._generation:
                    return
                obs = self._obs
                prev = self._setpoint
            if obs is None:
                continue
            try:
                action = self._infer(obs)
            except Exception as exc:  # noqa: BLE001 - surfaced to the control loop via ``error``
                self._error = exc
                print(f"[ERROR][RL-POLICY] Inference failed: {exc!r}")
                return
            with self._lock:
                if generation != self._generation:
                    return
                self._setpoint = Setpoint(
                    action=action,
                    prev_action=prev.action if prev is not None else action,
                    stamp=time.perf_counter(),
                    count=(prev.count + 1) if prev is not None else 1,
                )
