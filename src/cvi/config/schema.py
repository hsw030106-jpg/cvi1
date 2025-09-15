from pydantic import BaseModel, Field
from typing import Tuple, Dict

class ObjectiveCfg(BaseModel):
    weights: Dict[str, float] = Field(default_factory=lambda: {"z_sto2": 0.6, "z_flow": 0.4})
    penalty: Dict[str, float] = Field(default_factory=lambda: {"temp_over": 2.0, "motion": 3.0})
    T_comfort: float = 34.5
    steady_tail_sec: int = 10
    target_zone: Dict[str, float] = Field(default_factory=lambda: {"z_sto2": 0.5, "z_flow": 0.5, "temp_max": 36.0, "motion_max": 0.6})
    normalization: Dict[str, float] = Field(default_factory=lambda: {"baseline_sec": 60})

class SafetyCfg(BaseModel):
    temp_max: float = 36.0
    motion_max: float = 0.8
    contact_min: float = 0.6

class BoundsCfg(BaseModel):
    freq: Tuple[float, float] = (0.5, 2.0)
    duty: Tuple[float, float] = (0.2, 0.8)
    pmax: Tuple[float, float] = (0.2, 1.0)

class Preset(BaseModel):
    objective: ObjectiveCfg = ObjectiveCfg()
    safety: SafetyCfg = SafetyCfg()
    bounds: BoundsCfg = BoundsCfg()
