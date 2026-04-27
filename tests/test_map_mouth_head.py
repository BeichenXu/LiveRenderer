from live_renderer.condition.smooth import map_mouth_head


def test_map_clamps_mouth():
    m = map_mouth_head(0.5, 0.0, 0.0, 0.0, mouth_scale=2.0, head_scale=1.0)
    assert m["mouth_open"] == 1.0
    m2 = map_mouth_head(0.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    assert m2["head_yaw"] == 0.0
