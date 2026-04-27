from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError:  # pragma: no cover
    mp = None  # type: ignore[assignment, misc]
    python = None  # type: ignore[assignment, misc]
    vision = None  # type: ignore[assignment, misc]

from live_renderer.motion.head_pose import estimate_euler_angles
from live_renderer.motion.model_asset import ensure_face_landmarker_model

# 与旧 Face Mesh 同拓扑：468/478 中前 468 点下标一致
_LEFT_EYE_H = (33, 133)
_LEFT_EYE_V1 = (160, 144)
_LEFT_EYE_V2 = (158, 153)
_RIGHT_EYE_H = (362, 263)
_RIGHT_EYE_V1 = (385, 380)
_RIGHT_EYE_V2 = (387, 373)

_MOUTH_T = 13
_MOUTH_B = 14
_CHEEK_L, _CHEEK_R = 234, 454


def _dist(a: int, b: int, lms: list[tuple[float, float]], w: int, h: int) -> float:
    u1, v1 = lms[a]
    u2, v2 = lms[b]
    x1, y1 = u1 * w, v1 * h
    x2, y2 = u2 * w, v2 * h
    return float(np.hypot(x1 - x2, y1 - y2))


@dataclass
class FaceState:
    landmarks_norm: list[tuple[float, float]] = field(default_factory=list)
    mouth_open: float = 0.0
    blink_left: float = 0.0
    blink_right: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0

    @property
    def landmarks_xy(self) -> list[tuple[float, float]]:
        return self.landmarks_norm


def _ear_one(
    h_idx: tuple[int, int],
    v1: tuple[int, int],
    v2: tuple[int, int],
    lms: list[tuple[float, float]],
    w: int,
    h: int,
) -> float:
    d_h = _dist(h_idx[0], h_idx[1], lms, w, h)
    d_v1 = _dist(v1[0], v1[1], lms, w, h)
    d_v2 = _dist(v2[0], v2[1], lms, w, h)
    if d_h < 1e-6:
        return 0.0
    return (d_v1 + d_v2) / (2.0 * d_h)


def _mouth_open_ratio(lms: list[tuple[float, float]], w: int, h: int) -> float:
    d_v = _dist(_MOUTH_T, _MOUTH_B, lms, w, h)
    d_f = _dist(_CHEEK_L, _CHEEK_R, lms, w, h)
    if d_f < 1e-6:
        return 0.0
    r = d_v / d_f
    return float(min(max((r - 0.02) / 0.2, 0.0), 1.0))


def _lms_to_norm_list(lm) -> list[tuple[float, float]]:  # type: ignore[no-untyped-def]
    return [(float(n.x), float(n.y)) for n in lm]


def extract_from_image_tasks(
    image_bgr: np.ndarray, landmarker: Any, prev: FaceState | None
) -> FaceState:
    if mp is None or vision is None:
        return FaceState()
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(mp_image)
    if not res.face_landmarks:
        if prev and prev.landmarks_norm:
            return prev
        return FaceState()

    lm0 = res.face_landmarks[0]
    lms = _lms_to_norm_list(lm0)
    # 模型输出 468 或 478：前 468 与旧 Face Mesh 一致
    lms_468 = lms[:468] if len(lms) >= 468 else lms
    nmax = len(lms_468)
    for idx in (
        33, 133, 160, 144, 158, 153, 362, 263, 385, 380, 387, 373,
        13, 14, 234, 454,
    ):
        if idx >= nmax:
            if prev and prev.landmarks_norm:
                return prev
            return FaceState()

    el = _ear_one(_LEFT_EYE_H, _LEFT_EYE_V1, _LEFT_EYE_V2, lms_468, w, h)
    er = _ear_one(_RIGHT_EYE_H, _RIGHT_EYE_V1, _RIGHT_EYE_V2, lms_468, w, h)
    b_l = min(max(1.0 - el / 0.3, 0.0), 1.0) if el > 0 else 0.0
    b_r = min(max(1.0 - er / 0.3, 0.0), 1.0) if er > 0 else 0.0
    mo = _mouth_open_ratio(lms_468, w, h)
    # head_pose 用与 mesh 相同索引（需 468 全量时稳定）
    pitch, yaw, roll = estimate_euler_angles(lms_468, w, h)
    return FaceState(
        landmarks_norm=lms_468,
        mouth_open=mo,
        blink_left=b_l,
        blink_right=b_r,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
    )


class FaceExtractor:
    def __init__(self) -> None:
        if mp is None or vision is None or python is None:
            raise RuntimeError("mediapipe 未正确安装或版本过新/过旧，缺少 tasks 接口")
        model = ensure_face_landmarker_model()
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._prev: FaceState | None = None

    def process(self, image_bgr: np.ndarray) -> FaceState:
        s = extract_from_image_tasks(image_bgr, self._landmarker, self._prev)
        self._prev = s
        return s

    def close(self) -> None:
        self._landmarker.close()
