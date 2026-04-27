import json
from pathlib import Path

import pytest

from live_renderer.config import load_config, project_root


def test_load_config_defaults():
    cfg = load_config()
    assert cfg["segment_length"] == 3
    assert cfg["output_resolution"] == 512
    assert cfg["fps"] == 15
    assert 0 <= cfg["smoothing_factor"] <= 1


def test_load_config_from_path(tmp_path: Path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"segment_length": 2, "fps": 10}), encoding="utf-8")
    cfg = load_config(p)
    assert cfg["segment_length"] == 2
    assert cfg["fps"] == 10
    # defaults filled for other keys
    assert "output_resolution" in cfg


def test_project_root_exists():
    root = project_root()
    assert (root / "configs" / "default.json").is_file()
