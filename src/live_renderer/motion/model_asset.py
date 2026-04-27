"""Download and cache MediaPipe Task model (face landmarker)."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

from live_renderer.config import project_root

logger = logging.getLogger(__name__)

# Float16, ~1.3MB
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

_DEFAULT_NAME = "face_landmarker.task"


def face_landmarker_path() -> Path:
    d = project_root() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d / _DEFAULT_NAME


def ensure_face_landmarker_model() -> str:
    p = face_landmarker_path()
    if p.is_file() and p.stat().st_size > 10_000:
        return str(p)
    logger.info("正在下载 %s 到 %s", _DEFAULT_NAME, p)
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, p)  # nosec: B310 — fixed URL, trusted host
    return str(p)
