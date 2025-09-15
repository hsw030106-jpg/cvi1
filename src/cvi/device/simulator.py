import math, random
from typing import Dict
import numpy as np
from cvi.data.types import Decision

class SimpleSimulator:
    """Toy simulator producing window arrays: ppg_pi, sto2, skin_temp, imu_motion."""
    def __init__(self, seed: int = 42, f_opt: float = 1.2):
        self.rng = random.Random(seed)
        self.f_opt = f_opt
        self.params = Decision(freq=1.0, duty=0.5, pmax=0.8)

    def apply(self, params: Decision) -> None:
        self.params = params

    def health(self) -> dict:
        return {"ok": True}

    def read_window(self, seconds: int) -> Dict[str, np.ndarray]:
        n = seconds
        df = self.params.freq - self.f_opt
        response = math.exp(-(df**2) / 0.12) * (1.0 - abs(self.params.duty - 0.5)) * self.params.pmax
        noise = np.random.default_rng().normal(0, 0.05, size=n)
        ppg_pi = np.clip(0.3 + 0.6*response + noise, 0.0, 1.0)
        sto2 = np.clip(60 + 15*response + noise*5, 40, 95)
        skin_temp = np.clip(33.5 + 1.5*self.params.pmax + noise, 30, 38)
        imu_motion = np.clip(0.1 + 0.1*self.rng.random(), 0, 1)

        return {
            "ppg_pi": ppg_pi.astype(float),
            "sto2": sto2.astype(float),
            "skin_temp": skin_temp.astype(float),
            "imu_motion": imu_motion if isinstance(imu_motion, np.ndarray) else np.full(n, imu_motion, dtype=float),
        }
