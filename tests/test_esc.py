from cvi.control.esc import ESCController
from cvi.data.types import Decision

def test_esc_moves():
    esc = ESCController(bounds=(0.5, 2.0))
    d0 = esc.suggest()
    esc.observe(reward=0.0, safe=True)
    d1 = esc.suggest()
    assert isinstance(d1, Decision)
