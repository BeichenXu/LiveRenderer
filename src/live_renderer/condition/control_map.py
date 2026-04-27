from __future__ import annotations

import cv2
import numpy as np

from live_renderer.motion.face import FaceState


def draw_control_map(
    width: int,
    height: int,
    face: FaceState | None,
) -> np.ndarray:
    """
    BGR control map: sparse landmark points + a horizon bar for yaw.
    `landmarks_norm` in [0,1] x [0,1].
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if face is None or not face.landmarks_norm:
        return canvas

    w, h = width, height
    for k in range(0, len(face.landmarks_norm), 3):
        u, v = face.landmarks_norm[k]
        x, y = int(u * w), int(v * h)
        cv2.circle(canvas, (x, y), 1, (0, 200, 120), -1, lineType=cv2.LINE_AA)

    # Yaw as horizontal line offset
    y_line = 60
    cx = w // 2
    j = int((face.yaw * 0.4 + 0.5) * w)
    j = max(10, min(w - 10, j))
    cv2.line(canvas, (cx, y_line - 20), (j, y_line + 20), (80, 180, 255), 3, lineType=cv2.LINE_AA)
    return canvas
