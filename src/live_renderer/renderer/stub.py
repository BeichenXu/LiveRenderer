from __future__ import annotations

import cv2
import numpy as np


class StubRenderer:
    """
    PRD §0.5 / proxy path placeholder: no diffusion model — composite reference + control map
    + a small HUD. Replace with I2I/V2V when model is wired in.
    """

    def __init__(self, output_resolution: int, identity_strength: float, motion_strength: float) -> None:
        self._res = int(output_resolution)
        self._id = float(identity_strength)
        self._mo = float(motion_strength)
        self._ref: np.ndarray | None = None

    def set_reference(self, ref_bgr: np.ndarray) -> None:
        self._ref = ref_bgr.copy()

    def render_frame(self, control_bgr: np.ndarray) -> np.ndarray:
        h = w = self._res
        if self._ref is not None:
            ref = cv2.resize(self._ref, (w, h), interpolation=cv2.INTER_AREA)
        else:
            ref = np.full((h, w, 3), 32, dtype=np.uint8)
        ctrl = cv2.resize(control_bgr, (w, h), interpolation=cv2.INTER_AREA)
        a = min(max((1.0 - self._id) * 0.5 + 0.35, 0.0), 1.0)
        b = min(max((1.0 - self._mo) * 0.3 + 0.2, 0.0), 1.0)
        blend = cv2.addWeighted(ref, 1.0 - b, ctrl, b, 0)
        out = cv2.addWeighted(ref, a, blend, 1.0 - a, 0)
        return out

    def close(self) -> None:
        return
