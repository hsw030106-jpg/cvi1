from cvi.safety.safety import check_window

def test_safety_temp():
    cfg = {"safety": {"temp_max": 36.0, "motion_max": 0.8, "contact_min": 0.6}}
    assert check_window({"temp": 35.0, "motion": 0.1, "contact": 1.0}, cfg)["safe"]
    assert not check_window({"temp": 37.0, "motion": 0.1, "contact": 1.0}, cfg)["safe"]
