"""Signal smoothing filters for jitter-free fingertip tracking."""

import math
from typing import Optional, Tuple


class OneEuroFilter1D:
    """One-Euro adaptive low-pass filter for 1D noisy signals.

    Reduces jitter at low speeds while minimizing lag during rapid motion.
    Reference: Casiez et al., CHI 2012.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.025,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("min_cutoff and d_cutoff must be positive.")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        """Reset internal filter state between disconnected strokes."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp: float) -> float:
        """Filter a new scalar sample at the given timestamp (seconds)."""
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(value)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return float(value)

        dt = timestamp - self._t_prev
        if dt <= 1e-6:
            dt = 1.0 / 60.0

        dx = (value - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(timestamp)
        return x_hat


class OneEuroFilter2D:
    """Two-dimensional One-Euro filter for (x, y) screen coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.025,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        """Reset both axes."""
        self._fx.reset()
        self._fy.reset()

    def filter(self, point: Tuple[float, float], timestamp: float) -> Tuple[int, int]:
        """Filter a 2D point and return rounded integer pixel coordinates."""
        x = self._fx.filter(point[0], timestamp)
        y = self._fy.filter(point[1], timestamp)
        return int(round(x)), int(round(y))
