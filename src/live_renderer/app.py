from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from live_renderer.config import default_config_path, load_config, project_root
from live_renderer.logutil import setup_logging
from live_renderer.stream.offline import run_offline_pipeline
from live_renderer.stream.three_queue import SegmentIn, TriQueuePipeline

logger = logging.getLogger(__name__)

_live_state: dict[str, Any] = {}


def _patch_gradio_client_json_schema() -> None:
    """Pydantic v2 等会在 JSON schema 里使用 additionalProperties: true/false（布尔），
    gradio_client 会按 dict 解析并在 ``if "const" in schema`` 处对 bool 求 ``in`` 而崩溃。
    在首次构建 Blocks 前打补丁（见 main）。
    """
    import gradio_client.utils as gcu

    if getattr(gcu, "_lr_json_schema_patched", False):
        return
    _orig = gcu._json_schema_to_python_type

    def _wrap(schema: Any, defs: Any) -> str:
        if schema is True or schema is False:
            return "Any"
        return _orig(schema, defs)

    gcu._json_schema_to_python_type = _wrap
    setattr(gcu, "_lr_json_schema_patched", True)


def _as_path(f: Any) -> str | None:
    if f is None:
        return None
    if isinstance(f, str):
        return f if f else None
    if isinstance(f, Path):
        return str(f) if f.is_file() else str(f)
    p = getattr(f, "name", None)
    if p:
        return str(p)
    return str(f) if f else None


def _offline_run(
    video_file: Any, ref_file: Any, config_json: str
) -> tuple[str | None, str]:
    try:
        extra = json.loads(config_json) if (config_json or "").strip() else {}
    except json.JSONDecodeError as e:
        return None, f"config JSON 错误: {e}"
    vp = _as_path(video_file)
    rp = _as_path(ref_file)
    if not vp or not rp:
        return None, "请上传录制的视频和角色参考图"
    v, r = Path(vp), Path(rp)
    if not v.is_file() or not r.is_file():
        return None, "文件路径无效，请重新上传"
    cfg = load_config()
    cfg.update({k: v2 for k, v2 in extra.items() if v2 is not None})
    out = project_root() / "output" / "final_stream"
    res = run_offline_pipeline(v, r, out, cfg, debug=True)
    if not res.get("ok"):
        return None, res.get("error", "处理失败")
    out_v = res.get("out")
    return str(out_v) if out_v else None, f"已输出: {out_v}"


def _live_start(
    ref_file: Any,
    cam: float,
    renderer_mode: str,
    config_json: str,
    seg_len: float,
    target_delay: float,
) -> str:
    setup_logging()
    if _live_state.get("thread") and _live_state.get("thread").is_alive():  # type: ignore[union-attr]
        return "已有实时线程，先 Stop"
    rp = _as_path(ref_file)
    if not rp or not Path(rp).is_file():
        return "请先上传角色参考图"
    try:
        extra = json.loads(config_json) if (config_json or "").strip() else {}
    except json.JSONDecodeError as e:
        return f"config JSON 错误: {e}"
    cfg = load_config()
    cfg.update(extra)
    cfg["segment_length"] = float(seg_len)
    cfg["target_delay"] = float(target_delay)
    if renderer_mode in ("stub", "diffusion"):
        cfg["renderer"] = renderer_mode
    ref = cv2.imread(rp, cv2.IMREAD_COLOR)
    if ref is None:
        return "无法读取参考图"
    pipe = TriQueuePipeline(cfg)
    pipe.set_reference(ref)
    pipe.start()
    _live_state["pipe"] = pipe
    cap = cv2.VideoCapture(int(cam))
    if not cap.isOpened():
        pipe.stop()
        return f"无法打开摄像头 {int(cam)}"
    _live_state["cap"] = cap
    _live_state["stop"] = False
    th = threading.Thread(target=_live_loop, args=(pipe, cfg), daemon=True)
    _live_state["thread"] = th
    th.start()
    logger.info(
        "准实时已启动 | cam=%s | renderer=%s | 片长=%.1fs | 目标延迟=%.1fs",
        int(cam),
        cfg.get("renderer", "stub"),
        float(seg_len),
        float(target_delay),
    )
    return f"已启动。摄像头 {int(cam)}，片长 {seg_len}s。Stop 可停。"


def _live_loop(pipe: TriQueuePipeline, cfg: dict[str, Any]) -> None:
    cap: cv2.VideoCapture = _live_state.get("cap")  # type: ignore[assignment]
    if cap is None:
        return
    fps = float(cfg.get("fps", 15))
    seg = float(cfg.get("segment_length", 3))
    n = max(1, int(round(fps * seg)))
    _live_state["play_buf"] = None
    buf: list[np.ndarray] = []
    while not _live_state.get("stop", False):
        ok, fr = cap.read()
        if not ok:
            time.sleep(0.02)
            continue
        buf.append(fr)
        if len(buf) >= n:
            seg_in = SegmentIn(frames=buf, index=int(time.time() * 1000) % 1_000_000_000)
            pipe.put_segment(seg_in)
            buf = []
        batch = pipe.get_play_batch()
        if batch is not None:
            _live_state["play_buf"] = batch[-1]
    # cap 由 _live_stop 统一 release


def _live_frame() -> np.ndarray:
    p = _live_state.get("play_buf")
    if p is not None and isinstance(p, np.ndarray) and p.size > 0:
        h, w = 512, 512
        if p.shape[0] > 0 and p.shape[1] > 0:
            return cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)
    return np.zeros((256, 256, 3), dtype=np.uint8)


def _live_stop() -> str:
    setup_logging()
    _live_state["stop"] = True
    t = _live_state.get("thread")
    if t is not None and t.is_alive():
        t.join(timeout=3.0)
    c = _live_state.get("cap")
    if c is not None:
        c.release()
        _live_state["cap"] = None
    p = _live_state.get("pipe")
    if p is not None:
        p.stop()
    _live_state["pipe"] = None
    logger.info("准实时已停止")
    return "已停止"


def _default_config_text() -> str:
    p = default_config_path()
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return json.dumps(load_config(), indent=2, ensure_ascii=False)


def build_ui():
    import gradio as gr

    with gr.Blocks(title="LiveRenderer MVP") as app:
        gr.Markdown("## AI Character Live Renderer — MVP（stub 融合 + MediaPipe 驱动，可换真实 I2I/V2V）")
        with gr.Tabs():
            with gr.Tab("离线成片"):
                v_in = gr.File(label="真人录制视频 (mp4…)", file_types=["video"])
                r_in = gr.File(label="角色参考图", file_types=["image"])
                c_in = gr.Textbox(
                    label="覆盖配置 JSON（可编辑）", lines=6, value=_default_config_text()
                )
                b_run = gr.Button("Run 离线管道")
                v_out = gr.Video(label="输出 (stub)")
                log = gr.Textbox(label="日志")
                b_run.click(
                    _offline_run,
                    inputs=[v_in, r_in, c_in],
                    outputs=[v_out, log],
                )
            with gr.Tab("准实时 (摄像头)"):
                r2 = gr.File(label="角色参考图", file_types=["image"])
                cam = gr.Number(value=0, label="摄像头索引", precision=0)
                r_mode = gr.Radio(
                    choices=["stub", "diffusion"],
                    value="stub",
                    label="渲染器（diffusion 需 pip install -e \".[ai]\" + GPU 推荐）",
                )
                seg_len = gr.Slider(2, 5, value=3, label="片长(秒)", step=0.5)
                delay = gr.Slider(3, 8, value=5, label="目标延迟(秒) 显示用", step=0.5)
                c2 = gr.Textbox(label="配置 JSON 覆盖", lines=2, value="{}")
                b_start = gr.Button("Start")
                b_stop = gr.Button("Stop")
                status = gr.Textbox(label="状态")
                out_img = gr.Image(
                    label="角色输出 (stub，启动后数秒有画面）",
                    type="numpy",
                    height=512,
                )
                b_start.click(
                    _live_start,
                    inputs=[r2, cam, r_mode, c2, seg_len, delay],
                    outputs=status,
                )
                b_stop.click(_live_stop, outputs=status)
        # 准实时 Tab 轮询刷新
        if hasattr(app, "load"):
            app.load(_live_frame, None, [out_img], every=0.1)
    return app


def main() -> None:
    import os
    import sys

    # 先打出说明，避免 Gradio/依赖加载时长时间无输出被误认为「死机」
    print(
        "\n[LiveRenderer] 若此处停顿几十秒，多半在加载 Gradio/依赖，请稍候，并非卡死。",
        flush=True,
    )
    print(
        "[LiveRenderer] 服务启动后本终端会**一直占用**并打印访问地址；要停止请按 Ctrl+C（这是 Web 服务常态）。\n",
        flush=True,
    )
    try:
        import gradio  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "缺少 Gradio。请安装: pip install 'live-renderer[ui]'\n"
            f"原错误: {e}"
        ) from e
    _patch_gradio_client_json_schema()
    setup_logging()
    # 不猜有没有英伟达：若已装带 CUDA 的 torch，这里会直接打印 GPU 名
    try:
        from live_renderer.device import log_torch_device

        log_torch_device(logging.getLogger("live_renderer"))
    except Exception:  # pragma: no cover
        pass
    logger.info("启动 Gradio UI（LIVE_RENDERER_LOG=DEBUG 更详细；WSL 建议不自动开浏览器，见下）")
    print("[LiveRenderer] 正在构建页面…", flush=True)
    ui = build_ui()
    ui.queue()
    # 是否自动开浏览器：显式用 LIVE_RENDERER_OPEN_BROWSER=0/1；未设置时 Windows 默认开，Linux/WSL 默认关（防 webbrowser 假死）
    _ob = (os.environ.get("LIVE_RENDERER_OPEN_BROWSER") or "").strip().lower()
    if _ob in ("0", "false", "no"):
        inbrowser = False
    elif _ob in ("1", "true", "yes"):
        inbrowser = True
    else:
        inbrowser = sys.platform == "win32"
    if not inbrowser:
        print(
            "[LiveRenderer] 已禁用自动打开浏览器（WSL/服务器常见设置）。"
            "请手动打开下方 Gradio 打印的 local URL。需要自动打开可: export LIVE_RENDERER_OPEN_BROWSER=1",
            flush=True,
        )
    port_s = os.environ.get("LIVE_RENDERER_PORT", "7860")
    host = os.environ.get("LIVE_RENDERER_HOST", "127.0.0.1")
    try:
        port = int(port_s)
    except ValueError:
        port = 7860
    print(f"[LiveRenderer] 正在监听 http://{host}:{port} …（启动成功后会显示 Gradio 的准确地址）\n", flush=True)
    # show_api=False：避免 Py3.13 + 部分依赖下 /api 元数据生成触发 gradio_client 的 schema bug
    share = str(os.environ.get("GRADIO_SHARE", "")).lower() == "true"
    try:
        ui.launch(
            inbrowser=inbrowser,
            server_name=host,
            server_port=port,
            show_error=True,
            show_api=False,
            share=share,
        )
    except ValueError as e:
        if "localhost is not accessible" in str(e) and not share:
            print(
                "\n[LiveRenderer] 本环境无法访问 localhost（常见于部分沙箱/代理）。"
                "可临时执行: GRADIO_SHARE=true live-mvp\n"
                "（会尝试 Gradio 公共隧道，仅作调试用；或检查本机代理/防火墙）\n",
                flush=True,
            )
        raise
    except OSError as e:  # pragma: no cover
        if "address already in use" in str(e).lower() or e.errno == 98:
            print(
                f"\n[LiveRenderer] 端口 {port} 已被占用。可换: export LIVE_RENDERER_PORT=7861",
                flush=True,
            )
        raise


if __name__ == "__main__":
    main()
