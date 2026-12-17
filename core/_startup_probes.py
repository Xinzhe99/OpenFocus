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


class _IdleNeuralRuntime:
    """Zero-import stub used by the status timer until neural_runtime loads off-thread."""

    @staticmethod
    def prefer_v4_device(kind):
        return kind

    @staticmethod
    def unadmitted_accelerator():
        return None

    @staticmethod
    def admitted_kind(kind):
        return kind

    @staticmethod
    def is_accelerator(kind) -> bool:
        return False

    @staticmethod
    def display_name(kind) -> str:
        return str(kind or "CPU")

    @staticmethod
    def device_diagnostics() -> dict:
        return {"hardware": (), "providers": ("CPUExecutionProvider",), "probe_errors": ()}


def _short_render_device_name(report: str) -> str:
    names = []
    for device in report.replace(' / ', ' + ').split(' + '):
        if device.startswith('OpenCL: '):
            device = device.removeprefix('OpenCL: ')
        else:
            backend, sep, model = device.partition(' (')
            if sep and model.endswith(')') and backend in ('DirectML', 'CUDA', 'ROCm', 'OpenVINO GPU', 'CoreML'):
                device = model[:-1]
        if device not in names:
            names.append(device)
    return ' + '.join(names)


def cached_status_probes():
    """Return status-bar device helpers without eagerly importing cv2/numpy/rawpy."""
    mff = sys.modules.get("core.multi_focus_fusion")
    nr = sys.modules.get("fusion_methods.neural_runtime")
    return (
        (mff.neural_device_kind if mff is not None else (lambda: None)),
        (mff.openfocus_gpu_available if mff is not None else (lambda: None)),
        (mff.openfocus_gpu_name if mff is not None else (lambda: None)),
        (mff.short_render_device_name if mff is not None else _short_render_device_name),
        (nr if nr is not None else _IdleNeuralRuntime),
    )
