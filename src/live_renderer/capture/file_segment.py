from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from live_renderer.config import project_root


def read_frames_from_video(
    path: str | Path, max_frames: int | None = None
) -> tuple[list[np.ndarray], float]:
    p = str(path)
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {p}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
        n += 1
        if max_frames is not None and n >= max_frames:
            break
    cap.release()
    return frames, fps


def segment_frame_ranges(
    n_frames: int, fps: float, segment_length_sec: float
) -> list[tuple[int, int]]:
    if n_frames == 0 or segment_length_sec <= 0 or fps <= 0:
        return []
    seg = max(1, int(round(segment_length_sec * fps)))
    out: list[tuple[int, int]] = []
    s = 0
    while s < n_frames:
        e = min(n_frames, s + seg)
        out.append((s, e))
        s = e
    return out


def load_video_hierarchy() -> dict[str, Path | None]:
    base = project_root() / "input" / "camera_cache"
    if not base.is_dir():
        return {"default": None}
    vids = sorted(base.glob("*.mp4")) + sorted(base.glob("*.webm")) + sorted(base.glob("*.avi"))
    if not vids:
        return {"default": None}
    return {"default": vids[0]}
