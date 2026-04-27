from live_renderer.config import load_config
from live_renderer.renderer.factory import make_renderer
from live_renderer.renderer.stub import StubRenderer


def test_make_renderer_stub() -> None:
    c = load_config()
    c["renderer"] = "stub"
    r = make_renderer(c)
    assert isinstance(r, StubRenderer)
    r.close()
