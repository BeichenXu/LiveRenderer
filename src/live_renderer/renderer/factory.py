from __future__ import annotations

import logging
from typing import Any

from live_renderer.renderer.stub import StubRenderer

logger = logging.getLogger(__name__)


def make_renderer(config: dict[str, Any]) -> Any:
    """
    根据 config["renderer"] 返回 StubRenderer 或 DiffusionI2IRenderer。
    约定接口: set_reference, render_frame, close
    """
    r = (config.get("renderer") or "stub") or "stub"
    if str(r).lower() == "diffusion":
        from live_renderer.renderer.diffusion import DiffusionI2IRenderer

        logger.info("渲染器: diffusion (model=%s)", config.get("diffusion_model", ""))
        return DiffusionI2IRenderer(config)
    logger.info("渲染器: stub (融合占位)")
    return StubRenderer(
        int(config.get("output_resolution", 512)),
        float(config.get("identity_strength", 0.8)),
        float(config.get("motion_strength", 0.7)),
    )
