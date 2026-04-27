from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2

from live_renderer.capture.file_segment import read_frames_from_video, segment_frame_ranges
from live_renderer.condition.control_map import draw_control_map
from live_renderer.condition.smooth import ema_scalars, map_mouth_head
from live_renderer.config import project_root
from live_renderer.logutil import setup_logging
from live_renderer.motion.face import FaceExtractor, FaceState
from live_renderer.renderer.factory import make_renderer

logger = logging.getLogger(__name__)


def _write_mp4(frames: list[np.ndarray], out_path: Path, fps: float) -> None:
    if not frames:
        raise ValueError("no frames to write")
    h, w = frames[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"VideoWriter could not open {out_path}")
    for f in frames:
        vw.write(f)
    vw.release()


def _extract_wav_ffmpeg(video: Path, wav_out: Path) -> bool:
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(wav_out),
            ],
            check=True,
            capture_output=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        logger.warning("ffmpeg extract audio failed: %s", e)
        return False
    return True


def _mux_with_delayed_audio(
    video_path: Path, audio_wav: Path, out_path: Path, delay_sec: float
) -> None:
    delay_ms = int(max(0, delay_sec) * 1000)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_wav),
        "-filter_complex",
        f"[1:a]adelay={delay_ms}|{delay_ms}[aout]",
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        logger.warning("ffmpeg mux failed, copying silent video: %s", e)
        shutil.copy2(video_path, out_path)


def run_offline_pipeline(
    video_path: Path,
    ref_image_path: Path,
    out_dir: Path,
    config: dict[str, Any],
    debug: bool = True,
) -> dict[str, Any]:
    setup_logging()
    out_dir = Path(out_dir)
    res = int(config.get("output_resolution", 512))
    fps = float(config.get("fps", 15))
    seg_s = float(config.get("segment_length", 3))
    delay = float(config.get("target_delay", 5))
    sm = float(config.get("smoothing_factor", 0.6))
    m_scale = float(config.get("mouth_scale", 1.2))
    h_scale = float(config.get("head_motion_scale", 0.8))

    root = project_root()
    dbg = root / "debug"
    if debug:
        (dbg / "landmarks").mkdir(parents=True, exist_ok=True)
        (dbg / "pose_maps").mkdir(parents=True, exist_ok=True)
        (dbg / "motion_json").mkdir(parents=True, exist_ok=True)

    frames, v_fps = read_frames_from_video(video_path)
    if not frames:
        logger.error("离线管道失败: 视频无帧 %s", video_path)
        return {"ok": False, "error": "no frames in video", "out": None}
    use_fps = v_fps if v_fps > 1 else fps
    ref = cv2.imread(str(ref_image_path), cv2.IMREAD_COLOR)
    if ref is None:
        logger.error("离线管道失败: 无法读取参考图 %s", ref_image_path)
        return {"ok": False, "error": f"bad reference: {ref_image_path}", "out": None}

    rmode = str((config or {}).get("renderer") or "stub")
    logger.info(
        "离线管道开始 | 视频=%s | 参考图=%s | 输出目录=%s | 帧数=%d | 目标fps=%.2f | "
        "片长=%.1fs | 渲染器=%s",
        video_path,
        ref_image_path,
        out_dir,
        len(frames),
        use_fps,
        seg_s,
        rmode,
    )

    ex = FaceExtractor()
    segs = segment_frame_ranges(len(frames), use_fps, seg_s)
    logger.info("分段数=%d（每段约 %.1f 秒）", len(segs), seg_s)
    cfg_render = dict(config)
    cfg_render["output_resolution"] = res
    renderer = make_renderer(cfg_render)
    renderer.set_reference(ref)

    out_frames: list[np.ndarray] = []
    ema: dict[str, float] | None = None
    try:
        for si, (a, b) in enumerate(segs):
            for j in range(a, b):
                img = frames[j]
                raw = ex.process(img)
                cur = {
                    "mouth_open": float(raw.mouth_open),
                    "yaw": float(raw.yaw),
                    "pitch": float(raw.pitch),
                    "roll": float(raw.roll),
                }
                ema = ema_scalars(sm, ema, cur)
                mapped = map_mouth_head(
                    ema.get("mouth_open", 0.0),
                    ema.get("yaw", 0.0),
                    ema.get("pitch", 0.0),
                    ema.get("roll", 0.0),
                    m_scale,
                    h_scale,
                )
                fstate = FaceState(
                    landmarks_norm=raw.landmarks_norm,
                    mouth_open=mapped["mouth_open"],
                    yaw=mapped["head_yaw"],
                    pitch=mapped["head_pitch"],
                    roll=mapped["head_roll"],
                )
                ctrl = draw_control_map(res, res, fstate)
                out = renderer.render_frame(ctrl)
                out_frames.append(out)
                if debug and j == a:
                    cv2.imwrite(str(dbg / "pose_maps" / f"seg{si:03d}.png"), ctrl)
            logger.debug("片段 %d/%d 帧范围 [%d,%d) 已处理", si + 1, len(segs), a, b)
            if debug and segs:
                mpath = dbg / "motion_json" / f"seg{si:03d}.json"
                mpath.write_text(
                    json.dumps(
                        {
                            "mouth_open": fstate.mouth_open,
                            "yaw": fstate.yaw,
                            "pitch": fstate.pitch,
                            "roll": fstate.roll,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
    finally:
        ex.close()
        renderer.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_video = out_dir / "_video_only.mp4"
    out_fps = min(float(use_fps), 30.0)
    if len(frames) != len(out_frames):
        err = f"frame count mismatch: {len(frames)} vs {len(out_frames)}"
        logger.error("离线管道失败: %s", err)
        return {"ok": False, "error": err, "out": None}
    _write_mp4(out_frames, raw_video, out_fps)
    final = out_dir / "out.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        if _extract_wav_ffmpeg(Path(video_path), wav):
            _mux_with_delayed_audio(raw_video, wav, final, delay)
        else:
            shutil.copy2(raw_video, final)
    logger.info("离线管道完成 | 成片=%s | 无音轨仅视频=%s", final, raw_video)
    return {"ok": True, "out": str(final), "raw_video": str(raw_video)}
