import numpy as np

def contact_from_pi(pi: float) -> float:
    if pi is None:
        return 0.5
    return float(np.clip(0.2 + 0.8*max(pi, 0), 0.0, 1.0))
