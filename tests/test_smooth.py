import numpy as np

from live_renderer.condition.smooth import ema_scalars, lerp, smooth_scalar_series


def test_lerp():
    assert lerp(0.0, 10.0, 0.5) == 5.0
    assert lerp(0.0, 10.0, 0) == 0.0
    assert lerp(0.0, 10.0, 1) == 10.0


def test_ema_starts_from_first():
    state = ema_scalars(0.6, prev=None, current={"a": 1.0})
    assert state["a"] == 1.0
    n = ema_scalars(0.6, prev=state, current={"a": 2.0})
    # 0.4*1 + 0.6*2 = 1.6
    assert abs(n["a"] - 1.6) < 1e-6


def test_smooth_series_mouth():
    s = [0.0, 0.0, 1.0, 1.0, 0.0]
    out = smooth_scalar_series(0.5, s, debounce_state=False, threshold=None)
    assert len(out) == len(s)
    assert all(0.0 <= x <= 1.0 for x in out)
