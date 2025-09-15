from cvi.data.types import Decision
from typing import Tuple

class ESCController:
    """Simple single-parameter ESC over freq; duty/pmax fixed for Day1."""
    def __init__(self, bounds: Tuple[float, float], duty: float = 0.5, pmax: float = 0.8, step: float = 0.05):
        self.lo, self.hi = bounds
        self.freq = (self.lo + self.hi) / 2
        self.duty = duty
        self.pmax = pmax
        self.step = step
        self._last_J = None

    def suggest(self) -> Decision:
        return Decision(freq=self.freq, duty=self.duty, pmax=self.pmax)

    def observe(self, reward: float, safe: bool) -> None:
        if not safe:
            self.pmax = max(0.2, self.pmax * 0.9)
            return
        if self._last_J is not None:
            sign = 1.0 if (reward > self._last_J) else -1.0
            self.freq = min(self.hi, max(self.lo, self.freq + sign * self.step))
        self._last_J = reward
