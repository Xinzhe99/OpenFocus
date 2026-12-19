# -*- coding: utf-8 -*-
"""One accelerator decision for every PyTorch back-end."""
import logging
import os
import subprocess
import sys
import threading

KIND_CUDA, KIND_ROCM, KIND_XPU, KIND_MPS, KIND_CPU, KIND_UNAVAILABLE = "CUDA", "ROCM", "XPU", "MPS", "CPU", "N/A"
DEVICE_MEMORY_KINDS = (KIND_CUDA, KIND_ROCM, KIND_XPU)
ACCELERATOR_KINDS = DEVICE_MEMORY_KINDS + (KIND_MPS,)
_DISPLAY_NAMES = {KIND_CUDA: "CUDA", KIND_ROCM: "ROCm", KIND_XPU: "XPU", KIND_MPS: "MPS", KIND_CPU: "CPU", KIND_UNAVAILABLE: "N/A"}
_DEVICE_TYPES = {KIND_CUDA: "cuda", KIND_ROCM: "cuda", KIND_XPU: "xpu", KIND_MPS: "mps", KIND_CPU: "cpu"}
_LOCK = threading.RLock()
_KIND = _XPU_AVAILABLE = _ROCM_AVAILABLE = None
_ROCM_PROBE_TIMEOUT = _XPU_PROBE_TIMEOUT = 45

def loaded_torch():
    """The already-imported torch module, or None. Never imports."""
    return sys.modules.get("torch")

def _safe_attr(owner, name):
    try:
        return getattr(owner, name, None)
    except Exception:
        logging.getLogger("openfocus.core.torch_backend").debug('Torch attribute probe failed', exc_info=True)
        return None

def _available(owner) -> bool:
    if owner is None:
        return False
    try:
        return bool(owner.is_available())
    except Exception:
        logging.getLogger("openfocus.core.torch_backend").debug('Accelerator availability probe failed', exc_info=True)
        return False

def _probe_command(frozen_flag, fn_name):
    if getattr(sys, "frozen", False):
        return [sys.executable, frozen_flag]
    paths = [os.path.abspath(path) for path in sys.path if isinstance(path, str)]
    return [sys.executable, "-c",
            f"import sys; sys.path[:] = {paths!r}; from core.torch_backend import {fn_name}; sys.exit({fn_name}())"]

def _run_isolated_probe(command, label, timeout):
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode not in (0, 1):
            logging.getLogger("openfocus.core.torch_backend").warning(
                "Isolated %s probe exited with status %s", label, result.returncode)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as error:
        logging.getLogger("openfocus.core.torch_backend").warning("Isolated %s probe failed: %s", label, error)
        return False

def _run_rocm_probe():
    try:
        import torch
        if not _safe_attr(_safe_attr(torch, "version"), "hip") or not _available(_safe_attr(torch, "cuda")):
            return 1
        return 0 if (torch.tensor([1.0, 2.0], device="cuda") + 1).cpu().tolist() == [2.0, 3.0] else 2
    except Exception:
        logging.getLogger("openfocus.core.torch_backend").debug('ROCm probe failed', exc_info=True)
        return 2

def _rocm_probe_command():
    return _probe_command("--_openfocus-rocm-probe", "_run_rocm_probe")

def _rocm_available():
    global _ROCM_AVAILABLE
    with _LOCK:
        if _ROCM_AVAILABLE is None:
            _ROCM_AVAILABLE = _run_isolated_probe(_rocm_probe_command(), "ROCm", _ROCM_PROBE_TIMEOUT)
        return _ROCM_AVAILABLE

def _run_xpu_probe():
    try:
        import torch
        if not _available(_safe_attr(torch, "xpu")):
            return 1
        values = torch.tensor([1.0, 2.0], device="xpu")
        return 0 if values[torch.tensor([1], device="xpu")].cpu().item() == 2.0 else 2
    except Exception:
        logging.getLogger("openfocus.core.torch_backend").debug('XPU probe failed', exc_info=True)
        return 2

def _xpu_probe_command():
    return _probe_command("--_openfocus-xpu-probe", "_run_xpu_probe")

def _xpu_available(module):
    global _XPU_AVAILABLE
    if _safe_attr(module, "xpu") is None:
        return False
    if not _safe_attr(_safe_attr(module, "version"), "xpu") and _safe_attr(_safe_attr(module, "_C"), "_has_xpu") is False:
        return False
    with _LOCK:
        if _XPU_AVAILABLE is None:
            _XPU_AVAILABLE = _run_isolated_probe(_xpu_probe_command(), "XPU", _XPU_PROBE_TIMEOUT)
        return _XPU_AVAILABLE

def detect_kind(torch_module=None):
    """Classify *torch_module*; never raises."""
    if (module := loaded_torch() if torch_module is None else torch_module) is None:
        return None
    if _safe_attr(_safe_attr(module, "version"), "hip"):
        if _rocm_available():
            return KIND_ROCM
    elif _available(_safe_attr(module, "cuda")):
        return KIND_CUDA
    if _xpu_available(module):
        return KIND_XPU
    if _available(_safe_attr(_safe_attr(module, "backends"), "mps")):
        return KIND_MPS
    return KIND_CPU

def ensure_torch():
    """Import torch once and return a fully initialized module."""
    global _KIND
    with _LOCK:
        import torch as module
        if _KIND is None or _KIND == KIND_UNAVAILABLE:
            _KIND = detect_kind(module)
        return module

def probe_kind(import_if_needed=False):
    """Cached backend kind, or None until an import has completed."""
    global _KIND
    with _LOCK:
        if (_KIND is not None and _KIND != KIND_UNAVAILABLE) or not import_if_needed:
            return _KIND
        try:
            ensure_torch()
        except Exception:
            _KIND = KIND_UNAVAILABLE
        return _KIND

def cached_kind():
    """The last probe result without importing or re-probing."""
    return _KIND

def reset_cache():
    """Forget the cached kind (tests, or a driver installed mid-session)."""
    global _KIND, _XPU_AVAILABLE, _ROCM_AVAILABLE
    with _LOCK:
        _KIND = _XPU_AVAILABLE = _ROCM_AVAILABLE = None

def is_accelerator(kind) -> bool:
    return str(kind).upper() in ACCELERATOR_KINDS

def has_device_memory(kind) -> bool:
    """True when the backend owns a separately budgetable VRAM pool."""
    return str(kind).upper() in DEVICE_MEMORY_KINDS

def gpu_toggle_state(kind, use_gpu, torch_installed):
    """Return the GPU action's enabled and checked states."""
    enabled = is_accelerator(kind) or (kind is None and bool(torch_installed))
    return enabled, bool(enabled and use_gpu)

def device_type(kind) -> str:
    return _DEVICE_TYPES.get(str(kind).upper(), "cpu")

def display_name(kind) -> str:
    return _DISPLAY_NAMES.get(str(kind).upper(), str(kind))

def device_label(torch_module=None, kind=None):
    """Human-readable adapter name, falling back to the backend name."""
    module = loaded_torch() if torch_module is None else torch_module
    kind = detect_kind(module) if kind is None else str(kind).upper()
    try:
        if kind in (KIND_CUDA, KIND_ROCM):
            return str(module.cuda.get_device_name(0))
        if kind == KIND_XPU:
            return str(module.xpu.get_device_name(0))
    except Exception:
        logging.getLogger("openfocus.core.torch_backend").debug('Device name lookup failed', exc_info=True)
    return display_name(kind)

def resolve_device(use_gpu, torch_module=None):
    """Pick the device for one job; CPU unless an accelerator is usable."""
    module = ensure_torch() if torch_module is None else torch_module
    kind = detect_kind(module)
    return module.device(device_type(kind) if use_gpu and kind in ACCELERATOR_KINDS else "cpu")

def kind_of_device(device, torch_module=None):
    """Backend kind for an already-selected ``torch.device``."""
    name = str(getattr(device, "type", device)).split(":")[0].lower()
    if name == "cuda":
        module = loaded_torch() if torch_module is None else torch_module
        return KIND_ROCM if getattr(getattr(module, "version", None), "hip", None) else KIND_CUDA
    return {"xpu": KIND_XPU, "mps": KIND_MPS, "cpu": KIND_CPU}.get(name, KIND_CPU)

def device_memory(kind, torch_module=None):
    """(free, total) bytes for a separately budgetable device, or None."""
    if (module := loaded_torch() if torch_module is None else torch_module) is None:
        return None
    kind = str(kind).upper()
    try:
        if kind in (KIND_CUDA, KIND_ROCM):
            hip = _safe_attr(_safe_attr(module, "version"), "hip")
            if not (_rocm_available() if hip else module.cuda.is_available()):
                return None
            free, total = module.cuda.mem_get_info()
        elif kind == KIND_XPU:
            xpu = getattr(module, "xpu", None)
            mem_get_info = getattr(xpu, "mem_get_info", None) if xpu is not None and _xpu_available(module) else None
            if mem_get_info is None:
                return None
            free, total = mem_get_info()
        else:
            return None
        free, total = int(free), int(total)
        return (free, total) if 0 <= free <= total and total > 0 else None
    except Exception:
        logging.getLogger("openfocus.core.torch_backend").debug('Device memory query failed', exc_info=True)
        return None

def mps_memory(torch_module=None):
    """(free, total) shared-memory bytes for MPS, or None when unknowable."""
    if (module := loaded_torch() if torch_module is None else torch_module) is None:
        return None
    try:
        recommended, allocated = int(module.mps.recommended_max_memory()), int(module.mps.driver_allocated_memory())
    except Exception:
        logging.getLogger("openfocus.core.torch_backend").debug('MPS memory query failed', exc_info=True)
        return None
    return (recommended - allocated, recommended) if recommended > 0 and 0 <= allocated <= recommended else None

def empty_cache(device, torch_module=None):
    """Best-effort cache release before reading a memory figure."""
    module = loaded_torch() if torch_module is None else torch_module
    name = str(getattr(device, "type", device)).split(":")[0].lower()
    if module is not None and name in ("cuda", "xpu", "mps") and (backend := _safe_attr(module, name)) is not None:
        try:
            backend.empty_cache()
        except (AttributeError, RuntimeError):
            pass

def synchronize(device, torch_module=None):
    """Wait for enqueued device work; CPU is a no-op."""
    module = loaded_torch() if torch_module is None else torch_module
    name = str(getattr(device, "type", device)).split(":")[0].lower()
    if module is None or name == "cpu":
        return
    if name == "mps":
        module.mps.synchronize()
    elif name in ("cuda", "xpu"):
        getattr(module, name).synchronize(device)
