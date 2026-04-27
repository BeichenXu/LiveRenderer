from live_renderer.device import get_torch_device_info


def test_get_torch_device_info_shape() -> None:
    info = get_torch_device_info()
    assert info.device_type in ("cuda", "cpu")
    assert isinstance(info.cuda_available, bool)
    assert len(info.message) > 0
