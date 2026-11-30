"""Simple multi-dimensional PID controller for pose / joint setpoint tracking."""

from dataclasses import dataclass

import numpy as np


@dataclass
class PIDGains:
    """Per-axis or scalar PID gains."""

    kp: float | np.ndarray = 1.0
    ki: float | np.ndarray = 0.0
    kd: float | np.ndarray = 0.0


class PIDController:
    """Discrete PID that maps an error vector to a command vector.

    Optional extras on :meth:`__call__`:

    - ``measured_rate``: derivative on measurement. The D term becomes ``-kd * measured_rate``
      instead of ``kd * d(error)/dt``, so setpoint jumps do not cause derivative kicks.
    - ``feedforward``: added to the output before clipping (e.g. the setpoint velocity).

    With ``out_limit`` set and ``anti_windup=True`` the integrator is frozen on axes whose
    output is saturated in the direction of the error (conditional integration).
    """

    def __init__(
        self,
        dim: int = 3,
        gains: PIDGains | None = None,
        *,
        kp: float | np.ndarray = 1.0,
        ki: float | np.ndarray = 0.0,
        kd: float | np.ndarray = 0.0,
        i_limit: float | np.ndarray | None = 1.0,
        out_limit: float | np.ndarray | None = None,
        anti_windup: bool = True,
    ) -> None:
        self.dim = int(dim)
        if gains is not None:
            kp, ki, kd = gains.kp, gains.ki, gains.kd
        self.kp = self._as_gain(kp)
        self.ki = self._as_gain(ki)
        self.kd = self._as_gain(kd)
        self.i_limit = None if i_limit is None else self._as_gain(i_limit)
        self.out_limit = None if out_limit is None else self._as_gain(out_limit)
        self.anti_windup = bool(anti_windup)
        self._integral = np.zeros(self.dim, dtype=np.float64)
        self._prev_error: np.ndarray | None = None

    def _as_gain(self, g: float | np.ndarray) -> np.ndarray:
        arr = np.asarray(g, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(self.dim, float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.shape[0] != self.dim:
            raise ValueError(f"Gain length {arr.shape[0]} != dim {self.dim}")
        return arr

    def reset(self) -> None:
        """Clear integrator and derivative state."""
        self._integral[:] = 0.0
        self._prev_error = None

    def __call__(
        self,
        error: np.ndarray,
        dt: float,
        *,
        measured_rate: np.ndarray | None = None,
        feedforward: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the PID output for ``error`` over timestep ``dt``."""
        dt = max(dt, 1e-6)
        error = np.asarray(error, dtype=np.float64).reshape(-1)

        integral = self._integral + error * dt
        if self.i_limit is not None:
            integral = np.clip(integral, -self.i_limit, self.i_limit)

        if measured_rate is not None:
            derivative = -np.asarray(measured_rate, dtype=np.float64).reshape(-1)
        elif self._prev_error is None:
            derivative = np.zeros(self.dim, dtype=np.float64)
        else:
            derivative = (error - self._prev_error) / dt
        self._prev_error = error.copy()

        u = self.kp * error + self.ki * integral + self.kd * derivative
        if feedforward is not None:
            u = u + np.asarray(feedforward, dtype=np.float64).reshape(-1)

        if self.out_limit is not None:
            clipped = np.clip(u, -self.out_limit, self.out_limit)
            if self.anti_windup:
                saturated = (clipped != u) & (np.sign(error) == np.sign(u))
                integral = np.where(saturated, self._integral, integral)
            u = clipped
        self._integral = integral
        return u
