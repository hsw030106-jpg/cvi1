from cvi.objective.objective import compute_J, in_target_zone

def test_compute_J():
    cfg = {
        "objective": {
            "weights": {"z_sto2": 0.6, "z_flow": 0.4},
            "penalty": {"temp_over": 2.0, "motion": 3.0},
            "T_comfort": 34.5,
            "steady_tail_sec": 10,
            "target_zone": {"z_sto2": 0.5, "z_flow": 0.5, "temp_max": 36.0, "motion_max": 0.6},
            "normalization": {"baseline_sec": 60},
        },
        "safety": {"temp_max": 36.0, "motion_max": 0.8, "contact_min": 0.6},
        "bounds": {"freq": [0.5, 2.0]}
    }
    m = {"z_sto2": 1.0, "z_flow": 0.5, "temp": 34.5, "motion": 0.1}
    J = compute_J(m, cfg)
    assert J > 0.7
    assert in_target_zone(m, cfg) is True
