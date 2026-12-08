"""Hardware device detection, optimal dtype selection, and runtime telemetry."""

from __future__ import annotations

import platform
from typing import Any

import torch


def resolve_device_and_dtype(
    preferred_device: str = "auto",
    prefer_bf16: bool = True,
) -> tuple[torch.device, torch.dtype]:
    """Select compute device and optimal floating-point precision safely."""
    pref = preferred_device.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif pref == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif pref == "mps":
        has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        device = torch.device("mps" if has_mps else "cpu")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        if prefer_bf16 and bf16_supported:
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
    elif device.type == "mps":
        dtype = torch.float32
    else:
        dtype = torch.float32

    return device, dtype


def collect_hardware_info() -> dict[str, Any]:
    """Capture host CPU, GPU, and library version metadata for run reproducibility."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        ),
        "cpu_count": platform.os.cpu_count() if hasattr(platform, "os") else None,
    }

    try:
        import os

        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass

    try:
        import transformers

        info["transformers_version"] = transformers.__version__
    except Exception:
        info["transformers_version"] = None

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["cuda_version"] = torch.version.cuda
    else:
        info["gpu_name"] = None
        info["gpu_count"] = 0
        info["gpu_vram_gb"] = 0.0

    return info
