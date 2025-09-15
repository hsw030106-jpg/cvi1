import numpy as np
from typing import Dict

def robust_z(x: np.ndarray, base_len: int) -> np.ndarray:
    xf = np.array(x, dtype=float)           # None → NaN
    if xf.size == 0 or np.all(np.isnan(xf)):
        return np.full_like(xf, np.nan, dtype=float)
    b = xf[:max(1, min(base_len, xf.size))]
    med = np.nanmedian(b)
    mad = np.nanmedian(np.abs(b - med))
    if not np.isfinite(mad) or mad == 0:
        mad = 1e-6
    return (xf - med) / (1.4826 * mad)

def tail_mean(x: np.ndarray, tail: int) -> float:
    if x is None:
        return float('nan')
    xf = np.array(x, dtype=float)
    if xf.size == 0 or np.all(np.isnan(xf)):
        return float('nan')
    tail = min(xf.size, max(1, tail))
    return float(np.nanmean(xf[-tail:]))

def compute_window_features(win: Dict[str, np.ndarray], baseline_sec: int, steady_tail_sec: int) -> Dict[str, float]:
    z_sto2 = None
    if win.get("sto2") is not None:
        rz = robust_z(win["sto2"], baseline_sec)
        z_sto2 = tail_mean(rz, steady_tail_sec)

    z_flow = None
    if win.get("ppg_pi") is not None:
        z_pi = robust_z(win["ppg_pi"], baseline_sec)
        if win.get("ipg") is not None:
            z_ipg = robust_z(win["ipg"], baseline_sec)
            z_flow = tail_mean(0.6*z_pi + 0.4*z_ipg, steady_tail_sec)
        else:
            z_flow = tail_mean(z_pi, steady_tail_sec)

    temp = tail_mean(win.get("skin_temp", np.array([])), steady_tail_sec) if win.get("skin_temp") is not None else float('nan')
    motion = tail_mean(win.get("imu_motion", np.array([])), steady_tail_sec) if win.get("imu_motion") is not None else float('nan')
    return {"z_sto2": z_sto2, "z_flow": z_flow, "temp": temp, "motion": motion}