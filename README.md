# AI Character Live Renderer

用摄像头/麦克风 + 角色参考图，驱动 **MediaPipe 面捕 → 控制图 → 占位融合渲染（Stub）** 的准实时/离线原型；后续可把 `renderer/StubRenderer` 换成真实 I2I/V2V。

- 需求文档：[docs/PRD-v0.1.md](docs/PRD-v0.1.md)
- 计划：[docs/PLAN-v0.1.md](docs/PLAN-v0.1.md)

## 环境

- Python 3.10+
- 可选：系统已安装 [FFmpeg](https://ffmpeg.org/)（离线成片合并延迟音轨、从视频抽音频）
- **真实面捕**（`FaceExtractor` + MediaPipe Tasks）在部分 Linux / WSL 上需 `libEGL` / OpenGL 相关库，若报错 `libGLESv2.so.2: cannot open shared object file`，在 Debian/Ubuntu 上可试：`sudo apt update && sudo apt install -y libgles2-mesa`（或本发行版等价的 `libgles2` 包）

## 安装

```bash
cd /path/to/LiveRenderer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # 仅核心 + pytest（可跑单测、离线管道）
pip install -e ".[ui]"         # 增加 Gradio 与 live-mvp 入口
# 或一次装全: pip install -e ".[all]"
# 真·扩散 I2I（SD-Turbo，默认模型约数 GB 首次会下载到 HF 缓存）:
# pip install -e ".[ai]"
```

首次使用真实面捕时，会在 `models/face_landmarker.task` 缓存 [Face Landmarker](https://developers.google.com/mediapipe/solutions/vision/face_landmarker) 任务模型（需联网，约 1.3MB）。

### 真扩散渲染（替换 Stub）

1. 安装 `pip install -e ".[ai]"`（会装 PyTorch、diffusers 等，体积较大；有 NVIDIA 显卡建议装 [CUDA 版 torch](https://pytorch.org/get-started/locally/) 再 `pip install -e ".[dev,ui]"` 其余用 extras）。
2. 在 `configs/default.json` 或 Gradio/脚本里将 **`"renderer": "diffusion"`**（默认 `stub` 不变，方便无 GPU/CI）。
3. 可调整 `diffusion_model`（如 `stabilityai/sd-turbo`）、`diffusion_steps`、`diffusion_strength`、`diffusion_prompt` 等；**SD-Turbo** 一般 `guidance_scale=0`（代码已按模型名自动处理）。

CPU 上可跑，但**极慢**。

**是否用 NVIDIA GPU 不用猜**：程序会调用 `torch.cuda.is_available()`；若你装的是 **带 CUDA 的 PyTorch** 且驱动正常，启动 `live-mvp` 或首次加载扩散模型时会在日志里打印 **GPU 型号与显存**。若显示走 CPU，多半是装了 CPU 版 torch，到 [pytorch.org](https://pytorch.org/get-started/locally/) 按本机 CUDA 重装即可。

## 运行 UI（MVP）

```bash
live-mvp
# 或: python -m live_renderer.app
```

**终端「卡住」？** 正常现象：`live-mvp` 会**一直占着**当前窗口跑 Web 服务，直到你 **Ctrl+C**；开始十几秒没字，多半在**加载 Gradio/依赖**（程序会先打印几行说明）。WSL/无桌面时**不会自动开浏览器**（可手动点终端里 `http://127.0.0.1:7860` 之类；需要自动开可设 `LIVE_RENDERER_OPEN_BROWSER=1`）。换端口：`LIVE_RENDERER_PORT=7861`。

浏览器中：

- **离线成片**：上传真人视频 + 角色图，用 `configs/default.json` 或文本框里 JSON 覆盖，生成 `output/final_stream/out.mp4`（含音轨时由 FFmpeg 做延迟对齐；无 FFmpeg 时仅落无声视频或复制视频）。
- **准实时**：上传参考图、选摄像头，Start/Stop；输出为 **Stub 融合**（非扩散模型真生成）。

WSL/无摄像环境：准实时可能不可用，请优先用**离线**验证链路。

## OBS

将「准实时 / 离线路径播放窗口」用 OBS 的 **窗口采集** 即可（PRD V0.1 约定）。

## 开发

```bash
pytest
```

## 日志

- 统一格式：`时间 | 级别 | 模块 | 内容`（`live_mvp`、离线管道、三队列、扩散加载等都会打 INFO）。
- 更详细：运行前设环境变量  
  `export LIVE_RENDERER_LOG=DEBUG`（Windows 用 `set LIVE_RENDERER_LOG=DEBUG`）  
  会输出如「每段处理进度」等 DEBUG 行。
- 长耗时步骤（下模型、`pip` 等）**仍以各自命令输出为准**；本项目的 log 只覆盖应用内阶段。

## 项目结构（节选）

- `src/live_renderer/capture` — 视频分片
- `src/live_renderer/motion` — 面部与头部姿态
- `src/live_renderer/condition` — 平滑、控制图
- `src/live_renderer/renderer` — `StubRenderer`（可替换为真实模型）
- `src/live_renderer/stream` — 离线管道、三队列

输入/输出/调试物默认放在 `input/`、`output/`、`debug/`（大文件勿提交，见 `.gitignore`）。
