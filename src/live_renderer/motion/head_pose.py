from __future__ import annotations

import math

import cv2
import numpy as np

_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

_N = 1
_L_CHIN = 152
_L_LE_L = 33
_L_RE_R = 263
_L_ML = 61
_L_MR = 291


def estimate_euler_angles(landmarks_norm: list[tuple[float, float]], image_w: int, image_h: int) -> tuple[float, float, float]:
    """Return pitch, yaw, roll normalized to [-1, 1] (coarse, good enough for MVP mapping)."""
    if not landmarks_norm or len(landmarks_norm) <= _L_MR:
        return 0.0, 0.0, 0.0

    def p(i: int) -> np.ndarray:
        u, v = landmarks_norm[i]
        return np.array([u * image_w, v * image_h], dtype=np.float32)

    image_points = np.array(
        [p(_N), p(_L_CHIN), p(_L_LE_L), p(_L_RE_R), p(_L_ML), p(_L_MR)], dtype=np.float32
    )
    focal = float(image_w)
    center = (image_w / 2, image_h / 2)
    cam_matrix = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]], dtype=np.float32)
    dist = np.zeros((4, 1), dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(_MODEL_POINTS, image_points, cam_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    if sy < 1e-6:
        pitch = math.atan2(-rmat[1, 2], rmat[1, 1])
        yaw = math.atan2(-rmat[2, 0], sy)
        roll = 0.0
    else:
        pitch = math.atan2(rmat[2, 1], rmat[2, 2])
        yaw = math.atan2(-rmat[2, 0], sy)
        roll = math.atan2(rmat[1, 0], rmat[0, 0])
    deg2 = 180.0 / math.pi
    px, yy, rr = pitch * deg2, yaw * deg2, roll * deg2
    return (
        min(max(px / 45.0, -1.0), 1.0),
        min(max(yy / 45.0, -1.0), 1.0),
        min(max(rr / 45.0, -1.0), 1.0),
    )
