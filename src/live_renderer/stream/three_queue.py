from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from live_renderer.condition.control_map import draw_control_map
from live_renderer.condition.smooth import ema_scalars, map_mouth_head
from live_renderer.motion.face import FaceExtractor, FaceState
from live_renderer.logutil import setup_logging
from live_renderer.renderer.factory import make_renderer

logger = logging.getLogger(__name__)


@dataclass
class SegmentIn:
    frames: list[np.ndarray]
    index: int


@dataclass
class PipelineStats:
    capture_queue_len: int = 0
    render_queue_len: int = 0
    end_to_end_delay_sec: float = 0.0
    last_fps: float = 0.0


class TriQueuePipeline:
    """
    采集 (外部入队) → 生成 (后台线程) → 播放 (消费 out_q) —— PRD 三队列最小实现。
    `config` 为完整 `load_config()` 结果，含 renderer / diffusion_*。
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._cfg = dict(config)
        self.res = int(config.get("output_resolution", 512))
        self.iden = float(config.get("identity_strength", 0.8))
        self.mot = float(config.get("motion_strength", 0.7))
        self.sm = float(config.get("smoothing_factor", 0.6))
        self.m_scale = float(config.get("mouth_scale", 1.2))
        self.h_scale = float(config.get("head_motion_scale", 0.8))
        self._ref: np.ndarray = np.zeros((32, 32, 3), dtype=np.uint8)
        self.cap_q: queue.Queue[SegmentIn | None] = queue.Queue(maxsize=4)
        self.out_q: queue.Queue[list[np.ndarray] | None] = queue.Queue(maxsize=6)
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._ema: dict[str, float] | None = None
        self.stats = PipelineStats()

    def set_reference(self, ref_bgr: np.ndarray) -> None:
        self._ref = ref_bgr.copy()

    def start(self) -> None:
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_gen, name="lvr-gen", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self.cap_q.put_nowait(None)
        except queue.Full:
            pass
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def put_segment(self, seg: SegmentIn) -> bool:
        try:
            self.cap_q.put(seg, block=False)
            return True
        except queue.Full:
            return False

    def get_play_batch(self) -> list[np.ndarray] | None:
        try:
            b = self.out_q.get_nowait()
        except queue.Empty:
            return None
        if b is None:
            return None
        return b

    def _run_gen(self) -> None:
        setup_logging()
        logger.info("三队列生成线程启动 | renderer=%s", self._cfg.get("renderer", "stub"))
        ex = FaceExtractor()
        r = make_renderer(self._cfg)
        r.set_reference(self._ref)
        ema: dict[str, float] | None = self._ema
        try:
            while not self._stop.is_set():
                try:
                    seg = self.cap_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if seg is None:
                    break
                frames_out: list[np.ndarray] = []
                for fr in seg.frames:
                    raw = ex.process(fr)
                    cur = {
                        "mouth_open": float(raw.mouth_open),
                        "yaw": float(raw.yaw),
                        "pitch": float(raw.pitch),
                        "roll": float(raw.roll),
                    }
                    ema = ema_scalars(self.sm, ema, cur)
                    md = map_mouth_head(
                        ema.get("mouth_open", 0.0),
                        ema.get("yaw", 0.0),
                        ema.get("pitch", 0.0),
                        ema.get("roll", 0.0),
                        self.m_scale,
                        self.h_scale,
                    )
                    fstate = FaceState(
                        landmarks_norm=raw.landmarks_norm,
                        mouth_open=md["mouth_open"],
                        yaw=md["head_yaw"],
                        pitch=md["head_pitch"],
                        roll=md["head_roll"],
                    )
                    ctrl = draw_control_map(self.res, self.res, fstate)
                    frames_out.append(r.render_frame(ctrl))
                if self._stop.is_set():
                    break
                self.out_q.put(frames_out)
                logger.info(
                    "已生成并放入播放队列 | 段 id=%s | 本段输出帧数=%d | 采集队列=%d | 出队前渲染队列约=%d",
                    seg.index,
                    len(frames_out),
                    self.cap_q.qsize(),
                    self.out_q.qsize(),
                )
        finally:
            ex.close()
            r.close()
            logger.info("三队列生成线程结束")