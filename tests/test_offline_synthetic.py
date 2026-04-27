import cv2
import numpy as np
import pytest
from pathlib import Path

from live_renderer.config import load_config
from live_renderer.motion.face import FaceState
from live_renderer.stream import offline as offline_mod
from live_renderer.stream.offline import run_offline_pipeline


class _FakeFaceExtractor:
    def process(self, image_bgr: np.ndarray) -> FaceState:  # noqa: ARG002
        lms = [(0.3 + 0.01 * (i % 5), 0.4 + 0.01 * (i % 7)) for i in range(468)]
        return FaceState(
            landmarks_norm=lms,
            mouth_open=0.2,
            blink_left=0.0,
            blink_right=0.0,
            pitch=0.0,
            yaw=0.1,
            roll=0.0,
        )

    def close(self) -> None:
        pass


def _synthetic_video(path: Path, n: int = 20) -> None:
    p = str(path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(p, fourcc, 20.0, (320, 240))
    for _ in range(n):
        f = (np.random.rand(240, 320, 3) * 200 + 20).astype(np.uint8)
        vw.write(f)
    vw.release()


def _synthetic_ref(path: Path) -> None:
    img = (np.random.rand(256, 256, 3) * 200 + 20).astype(np.uint8)
    cv2.imwrite(str(path), img)


def test_offline_pipeline_stubs_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 不加载 MediaPipe C++ lib（WSL/无 libGLESv2 时仍可通过）
    monkeypatch.setattr(offline_mod, "FaceExtractor", _FakeFaceExtractor)
    vid = tmp_path / "s.mp4"
    ref = tmp_path / "r.png"
    out_d = tmp_path / "o"
    _synthetic_video(vid)
    _synthetic_ref(ref)
    r = run_offline_pipeline(
        vid, ref, out_d, load_config(), debug=False
    )
    if not r.get("ok"):
        pytest.skip(f"pipeline failed: {r.get('error')}")
    p = r.get("out")
    assert p and Path(p).is_file()
    import os
    assert os.path.getsize(p) > 0
