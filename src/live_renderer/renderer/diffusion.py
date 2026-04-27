from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from live_renderer.device import log_torch_device

logger = logging.getLogger(__name__)


class DiffusionI2IRenderer:
    """
    真·图像生成：参考图 + 控制图 → SD-Turbo（或 compatible）Img2Img。
    需安装: pip install -e ".[ai]"。
    是否用 NVIDIA GPU 由本机 `torch.cuda.is_available()` 决定，见 `get_torch_device_info()`。
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._cfg = config
        self._res = int(config.get("output_resolution", 512))
        self._id = float(config.get("identity_strength", 0.8))
        self._mo = float(config.get("motion_strength", 0.7))
        self._model = str(config.get("diffusion_model", "stabilityai/sd-turbo"))
        self._steps = int(config.get("diffusion_steps", 2))
        self._strength = float(config.get("diffusion_strength", 0.42))
        self._prompt = str(config.get("diffusion_prompt", ""))
        self._neg = str(config.get("diffusion_negative", ""))
        self._cpu_offload = bool(config.get("diffusion_cpu_offload", False))
        self._ctl_w = float(config.get("diffusion_control_weight", 0.28))

        self._ref: np.ndarray | None = None
        self._pipe: Any = None
        self._last_bgr: np.ndarray | None = None

    def set_reference(self, ref_bgr: np.ndarray) -> None:
        self._ref = ref_bgr.copy()
        self._last_bgr = None

    def _ensure_pipe(self) -> None:
        if self._pipe is not None:
            return
        try:
            import torch
            from diffusers import AutoPipelineForImage2Image
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "未安装 diffusers / torch。请执行: pip install -e \".[ai]\""
            ) from e

        log_torch_device(logger, prefix="[Diffusion] 加载前")
        torch_dtype, variant = torch.float32, None
        if torch.cuda.is_available():
            torch_dtype = torch.float16
            try:
                self._pipe = AutoPipelineForImage2Image.from_pretrained(
                    self._model,
                    torch_dtype=torch_dtype,
                    variant="fp16",
                    safety_checker=None,
                )
            except OSError as e:
                logger.warning("fp16 variant 失败，回退 float32: %s", e)
                self._pipe = AutoPipelineForImage2Image.from_pretrained(
                    self._model,
                    torch_dtype=torch.float32,
                    safety_checker=None,
                )
        else:
            self._pipe = AutoPipelineForImage2Image.from_pretrained(
                self._model,
                torch_dtype=torch_dtype,
                safety_checker=None,
            )

        if self._cpu_offload and torch.cuda.is_available():
            self._pipe.enable_model_cpu_offload()
        elif torch.cuda.is_available():
            self._pipe = self._pipe.to("cuda")
        else:
            self._pipe = self._pipe.to("cpu")

        unet = getattr(self._pipe, "unet", None)
        if unet is not None and hasattr(unet, "parameters"):
            p0 = next(unet.parameters())
            logger.info(
                "Diffusion 管线已就绪 | model=%s | unet_device=%s | dtype=%s",
                self._model,
                p0.device,
                p0.dtype,
            )
        else:
            logger.info("Diffusion 管线已就绪 | model=%s", self._model)

    def _blend_init(self, control_bgr: np.ndarray) -> np.ndarray:
        assert self._ref is not None
        h = w = self._res
        ref = cv2.resize(self._ref, (w, h), interpolation=cv2.INTER_AREA)
        ctrl = cv2.resize(control_bgr, (w, h), interpolation=cv2.INTER_AREA)
        w_ref = min(max(0.35 + 0.5 * self._id, 0.2), 0.95)
        base = cv2.addWeighted(ref, w_ref, ctrl, 1.0 - w_ref, 0)
        w_mo = min(max(0.15 * self._mo, 0.0), 0.45)
        init_bgr = cv2.addWeighted(base, 1.0 - w_mo, ctrl, w_mo, 0)
        ctw = min(max(self._ctl_w, 0.0), 0.6)
        if ctw > 0:
            init_bgr = cv2.addWeighted(init_bgr, 1.0 - ctw, ctrl, ctw, 0)
        return init_bgr

    def render_frame(self, control_bgr: np.ndarray) -> np.ndarray:
        if self._ref is None:
            return np.zeros((self._res, self._res, 3), dtype=np.uint8)
        self._ensure_pipe()
        from PIL import Image
        import torch

        init_bgr = self._blend_init(control_bgr)
        # 时序轻约束：与上一输出混合，减闪烁（可调）
        if self._last_bgr is not None and self._last_bgr.shape == init_bgr.shape:
            init_bgr = cv2.addWeighted(self._last_bgr, 0.2, init_bgr, 0.8, 0)
        rgb = cv2.cvtColor(init_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        is_turbo = "turbo" in self._model.lower()
        guidance = 0.0 if is_turbo else 7.0
        neg = None if is_turbo and not self._neg.strip() else (self._neg or None)
        with torch.inference_mode():
            out = self._pipe(  # type: ignore[operator]
                prompt=self._prompt,
                image=pil,
                strength=self._strength,
                num_inference_steps=max(1, self._steps),
                guidance_scale=guidance,
                negative_prompt=neg,
            )
        out_im = out.images[0] if hasattr(out, "images") else out[0]  # type: ignore[union-attr]
        o = np.array(out_im.convert("RGB"))
        out_bgr = cv2.cvtColor(o, cv2.COLOR_RGB2BGR)
        self._last_bgr = out_bgr.copy()
        return out_bgr

    def close(self) -> None:
        self._pipe = None
        self._last_bgr = None
        try:
            import gc
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        except Exception:  # pragma: no cover
            pass
