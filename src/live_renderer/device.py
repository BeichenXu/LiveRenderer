"""
推理设备说明：不猜「有没有英伟达」，由本机已安装的 PyTorch 直接查询 CUDA。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TorchDeviceInfo:
    """当前 PyTorch 能用的设备与名称（NVIDIA 由 CUDA 能力体现）。"""

    cuda_available: bool
    device_type: str  # "cuda" | "cpu"
    device_name: str  # 如 NVIDIA GeForce RTX 4090，或 "CPU (PyTorch 未编 CUDA 或无可用 GPU)"
    cuda_version: str | None
    message: str


def get_torch_device_info() -> TorchDeviceInfo:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return TorchDeviceInfo(
            cuda_available=False,
            device_type="cpu",
            device_name="(未安装 torch)",
            cuda_version=None,
            message="未安装 PyTorch。安装 live-renderer[ai] 后重试。",
        )

    cv = None
    if torch.cuda.is_available():
        name = str(torch.cuda.get_device_name(0))
        try:
            cv = str(torch.version.cuda) if torch.version.cuda else None
        except Exception:  # pragma: no cover
            cv = None
        vram = None
        try:
            m = int(torch.cuda.get_device_properties(0).total_memory)
            vram = f", {m / (1024**3):.1f} GiB 显存"
        except Exception:  # pragma: no cover
            vram = ""
        return TorchDeviceInfo(
            cuda_available=True,
            device_type="cuda",
            device_name=name,
            cuda_version=cv,
            message=f"NVIDIA/Accelerated: CUDA 可用。GPU0={name}{vram}。torch CUDA {cv or '?'}。",
        )

    # CPU：说明常见原因
    is_built = bool(getattr(torch.version, "cuda", None))
    if not is_built:
        why = "当前 torch 为 CPU 版 wheel（未带 CUDA 运行时）；若本机是 NVIDIA 需安装 cuda 版 PyTorch，见 https://pytorch.org/get-started/locally/"
    else:
        why = "PyTorch 已编 CUDA 但未检测到可用 GPU（驱动/无卡/多卡环境可再查 CUDA_VISIBLE_DEVICES）"
    return TorchDeviceInfo(
        cuda_available=False,
        device_type="cpu",
        device_name="CPU",
        cuda_version=None,
        message=why,
    )


def log_torch_device(logger: Any, *, prefix: str = "[设备]") -> TorchDeviceInfo:
    """打一条日志，启动时或加载模型前可调用。"""
    info = get_torch_device_info()
    logger.info("%s %s", prefix, info.message)
    return info
