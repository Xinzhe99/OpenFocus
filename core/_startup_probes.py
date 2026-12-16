"""Lightweight startup availability probes that avoid eager heavy imports."""
from __future__ import annotations

import importlib.util
import sys


def fast_ai_fusion_available() -> bool:
    """Return True if ONNX Runtime is importable without loading numpy/MFF."""
    module = sys.modules.get("core.multi_focus_fusion")
    if module is not None:
        return bool(module.is_ai_fusion_available())
    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except (ImportError, ValueError):
        return False


def cached_device_probes():
    """Return ``(neural_device_kind, openfocus_gpu_available)`` without eager import."""
    module = sys.modules.get("core.multi_focus_fusion")
    if module is not None:
        return module.neural_device_kind, module.openfocus_gpu_available
    return (lambda: None), (lambda: None)
