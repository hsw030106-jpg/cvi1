from typing import Dict
import math

def check_window(metrics: Dict[str, float], cfg: Dict) -> Dict[str, object]:
    s = cfg["safety"]
    temp = metrics.get("temp", float("nan"))
    mot = metrics.get("motion", float("nan"))
    contact = metrics.get("contact", 1.0)

    if not math.isnan(temp) and temp > s.get("temp_max", 36.0):
        return {"safe": False, "reason": "temp_over"}
    if not math.isnan(mot) and mot > s.get("motion_max", 0.8):
        return {"safe": False, "reason": "motion_over"}
    if contact < s.get("contact_min", 0.6):
        return {"safe": False, "reason": "contact_low"}
    return {"safe": True, "reason": None}
