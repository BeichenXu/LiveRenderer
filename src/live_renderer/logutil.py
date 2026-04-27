"""
统一日志：启动前调用 setup_logging()。

环境变量:
  LIVE_RENDERER_LOG — DEBUG / INFO / WARNING（默认 INFO）
"""

from __future__ import annotations

import logging
import os


def setup_logging(default_level: int = logging.INFO) -> None:
    raw = (os.environ.get("LIVE_RENDERER_LOG") or "").strip().upper()
    level = default_level
    if raw:
        level = getattr(logging, raw, default_level)

    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    for noisy in ("httpx", "httpcore", "urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
