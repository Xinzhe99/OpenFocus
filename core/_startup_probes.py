"""Lightweight startup availability probes that avoid eager heavy imports."""
from __future__ import annotations

import importlib.util
import sys


def fast_ai_fusion_available() -> bool:
    """Return True if the built-in native StackMFF engine or ONNX Runtime is importable without loading numpy/MFF."""
    module = sys.modules.get("core.multi_focus_fusion")
    if module is not None:
        # The module may be mid-import (partially initialized); fall through to the
        # find_spec probe instead of raising AttributeError.
        fn = getattr(module, "is_ai_fusion_available", None)
        if callable(fn):
            return bool(fn())
    try:
        return (
            importlib.util.find_spec("core._openfocus_native") is not None
            or importlib.util.find_spec("onnxruntime") is not None
        )
    except (ImportError, ValueError):
        return False


def cached_device_probes():
    """Return ``(neural_device_kind, openfocus_gpu_available)`` without eager import."""
    module = sys.modules.get("core.multi_focus_fusion")
    _none = lambda: None
    return getattr(module, "neural_device_kind", _none), getattr(module, "openfocus_gpu_available", _none)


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
            if sep and model.endswith(')') and backend in ('OpenCL Native', 'DirectML', 'CUDA', 'ROCm', 'OpenVINO GPU', 'CoreML'):
                device = model[:-1]
        if device not in names:
            names.append(device)
    return ' + '.join(names)


_NEURAL_STATUS_METHODS = ('prefer_v4_device', 'unadmitted_accelerator', 'admitted_kind',
                          'is_accelerator', 'display_name', 'device_diagnostics')


def cached_status_probes():
    """Return status-bar device helpers without eagerly importing cv2/numpy/rawpy."""
    mff = sys.modules.get("core.multi_focus_fusion")
    # A partially initialized neural_runtime lacks the status helpers; use the idle stub.
    nr = sys.modules.get("fusion_methods.neural_runtime")
    if nr is not None and not all(hasattr(nr, name) for name in _NEURAL_STATUS_METHODS):
        nr = None
    _none = lambda: None
    return (
        getattr(mff, "neural_device_kind", _none),
        getattr(mff, "openfocus_gpu_available", _none),
        getattr(mff, "openfocus_gpu_name", _none),
        getattr(mff, "short_render_device_name", _short_render_device_name),
        nr if nr is not None else _IdleNeuralRuntime,
    )
