from pydantic import BaseModel
from typing import Optional

class Sample(BaseModel):
    timestamp: int
    session_id: str = "sim"
    sto2: Optional[float] = None
    ppg_pi: Optional[float] = None
    ipg: Optional[float] = None
    skin_temp: Optional[float] = None
    imu_motion: Optional[float] = None
    snr: Optional[float] = None
    contact_quality: Optional[float] = 1.0
    artifact_flag: int = 0

class WindowMetrics(BaseModel):
    z_sto2: Optional[float] = None
    z_flow: Optional[float] = None
    temp: Optional[float] = None
    motion: Optional[float] = None
    J: float = 0.0
    in_target: bool = False

class Decision(BaseModel):
    freq: float
    duty: float
    pmax: float
