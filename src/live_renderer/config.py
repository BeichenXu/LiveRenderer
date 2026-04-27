from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

_CONFIG_DEFAULT: dict = {
    "segment_length": 3,
    "target_delay": 5,
    "output_resolution": 512,
    "fps": 15,
    "mouth_scale": 1.2,
    "head_motion_scale": 0.8,
    "blink_threshold": 0.7,
    "smoothing_factor": 0.6,
    "identity_strength": 0.8,
    "motion_strength": 0.7,
    # stub | diffusion
    "renderer": "stub",
    "diffusion_model": "stabilityai/sd-turbo",
    "diffusion_steps": 2,
    "diffusion_strength": 0.42,
    "diffusion_prompt": (
        "anime character, consistent face, same hairstyle and outfit, "
        "portrait, high quality, clean lines"
    ),
    "diffusion_negative": (
        "lowres, bad anatomy, deformed, duplicate face, watermark, text, "
        "blurry, extra limbs"
    ),
    "diffusion_cpu_offload": False,
    "diffusion_control_weight": 0.28,
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return project_root() / "configs" / "default.json"


def load_config(path: Path | None = None) -> dict:
    path = path or default_config_path()
    data = deepcopy(_CONFIG_DEFAULT)
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        data.update(user)
    return data
