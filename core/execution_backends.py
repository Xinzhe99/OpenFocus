"""Unified execution-backend facade for OpenFocus fusion.

Three backend families execute a fusion job:

* ``classical_cpu`` -- classical algorithms on the host (NumPy/OpenCV plus the
  optional C++ native acceleration path);
* ``classical_opencl`` -- classical algorithms on the GPU through the resident
  OpenCL post chains (zero-copy ingest and device-side epilogue);
* ``neural`` -- ONNX/native-worker models dispatched by the neural runtime.

``inspect_backends`` reports what this process can execute without probing
hardware unless explicitly asked, and ``plan_classical_device_route`` turns a
fusion context into an observable ``ExecutionRoute`` describing ingest,
exposure and epilogue placement together with any device fallback reason.
Headless by design: no PyQt6, no eager torch or pyopencl imports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.algorithms import classical_opencl_fusion_ids, device_epilogue_fusion_ids, get_fusion

BACKEND_CLASSICAL_CPU = 'classical_cpu'
BACKEND_CLASSICAL_OPENCL = 'classical_opencl'
BACKEND_NEURAL = 'neural'

CLASSICAL_OPENCL_ALGORITHMS = classical_opencl_fusion_ids()
OPENFOCUS_EPILOGUE_ALGORITHMS = device_epilogue_fusion_ids()


@dataclass(frozen=True, slots=True)
class BackendInventory:
    """What the current process can execute; probing stays opt-in."""

    native_cpp_available: bool
    opencl_available: bool | None  # None when not probed
    opencl_device: str
    neural_device: str | None  # None when not probed
    neural_providers: tuple[str, ...]
    torch_kind: str | None

    def to_dict(self) -> dict[str, object]:
        return {'native_cpp': self.native_cpp_available, 'opencl_available': self.opencl_available,
                'opencl_device': self.opencl_device, 'neural_device': self.neural_device,
                'neural_providers': self.neural_providers, 'torch_kind': self.torch_kind}


@dataclass(frozen=True, slots=True)
class ExecutionRoute:
    """Observable placement plan for one fusion execution."""

    algorithm: str
    backend_family: str
    streaming_align: bool
    tiling: bool
    ingest_mode: str  # 'streaming_passthrough' | 'deferred_passthrough' | 'host_baked'
    exposure_mode: str  # 'none' | 'streaming_luma' | 'streaming_rgb' | 'deferred_device' | 'host_baked'
    epilogue_mode: str  # 'device' | 'host'
    reuse_only_cache: bool
    device_fallback_reason: str = ''

    def to_dict(self) -> dict[str, object]:
        return {'algorithm': self.algorithm, 'backend_family': self.backend_family,
                'streaming_align': self.streaming_align, 'tiling': self.tiling, 'ingest_mode': self.ingest_mode,
                'exposure_mode': self.exposure_mode, 'epilogue_mode': self.epilogue_mode,
                'reuse_only_cache': self.reuse_only_cache, 'device_fallback_reason': self.device_fallback_reason}


def backend_family_for(algorithm: str, *, use_gpu: bool) -> str:
    """Map an algorithm to the backend family that will execute it."""
    spec = get_fusion(algorithm)
    if spec.neural:
        return BACKEND_NEURAL
    return BACKEND_CLASSICAL_OPENCL if (use_gpu and spec.opencl) else BACKEND_CLASSICAL_CPU


def inspect_backends(*, probe_opencl: bool = False, probe_neural: bool = False) -> BackendInventory:
    """Report backend availability; GPU/torch probing stays opt-in."""
    from core._native import native_available
    from core.torch_backend import cached_kind

    opencl_available: bool | None = None
    opencl_device = ''
    if probe_opencl:
        try:
            from fusion_methods._openfocus_gpu_base import probe_device_name
            opencl_device = probe_device_name()
            opencl_available = bool(opencl_device)
        except (ImportError, RuntimeError, OSError):
            opencl_available, opencl_device = False, ''

    neural_device: str | None = None
    neural_providers: tuple[str, ...] = ()
    try:
        from fusion_methods import neural_runtime
        if probe_neural:
            neural_runtime.resolve_device(True)
        diagnostics = neural_runtime.device_diagnostics()
        selected = diagnostics.get('selected')
        neural_device = str(selected) if selected else None
        neural_providers = tuple(diagnostics.get('providers') or ())
    except (ImportError, RuntimeError, OSError):
        pass

    return BackendInventory(native_cpp_available=bool(native_available()), opencl_available=opencl_available,
                            opencl_device=opencl_device, neural_device=neural_device,
                            neural_providers=neural_providers, torch_kind=cached_kind())


def _ensure_openfocus_gpu_available() -> bool:
    from core.multi_focus_fusion import ensure_openfocus_gpu_available
    return bool(ensure_openfocus_gpu_available())


def plan_classical_device_route(
        *, algorithm: str, use_gpu: bool, tiling: bool, mask_regions, img_resize, height: int, width: int,
        min_pixels: int, count: int, base_frame: str, base_sigma: float, base_scale: int, sharpen_strength: int,
        source_all_uint8: bool, input_source, exposure_gains, exposure_match: bool, exposure_match_rgb: bool,
        reuse_only: bool, streaming_ingest=None, measure_gains: bool = False,
        ensure_gpu_available=None) -> tuple[object | None, object | None, ExecutionRoute]:
    """Plan device ingest/epilogue for a classical fusion and report the route.

    With ``measure_gains``, photos whose exposure gain is still open may be aligned on the device too.
    Returns ``(device_ingest, device_epilogue_plan, route)``; either plan is
    ``None`` when the classical OpenCL device path does not apply.
    """
    fallback_reason = ''
    device_ingest = None
    device_epilogue_plan = None
    if algorithm not in CLASSICAL_OPENCL_ALGORITHMS:
        pass  # not a classical-OpenCL algorithm; the route still records its family
    elif not use_gpu:
        fallback_reason = 'gpu_disabled'
    elif tiling:
        fallback_reason = 'tiling'
    elif mask_regions:
        fallback_reason = 'mask_regions'
    elif img_resize is not None:
        fallback_reason = 'img_resize'
    elif height * width < min_pixels:
        fallback_reason = 'small_frame'
    elif not (ensure_gpu_available() if ensure_gpu_available is not None else _ensure_openfocus_gpu_available()):
        fallback_reason = 'gpu_unavailable'

    if algorithm in CLASSICAL_OPENCL_ALGORITHMS and not fallback_reason:
        from fusion_methods._openfocus_gpu_base import GpuError
        from fusion_methods._openfocus_gpu_post import DeviceEpiloguePlan, GpuPostChain
        try:
            chain = streaming_ingest.chain if streaming_ingest is not None else GpuPostChain()
        except GpuError:
            chain = None
        if chain is None:
            fallback_reason = 'opencl_init_error'
        else:
            from core._device_ingest_handoff import build_device_ingest_plan
            device_ingest = (streaming_ingest if streaming_ingest is not None
                             else build_device_ingest_plan(chain, input_source, exposure_gains, measure_gains=measure_gains))
            if algorithm in OPENFOCUS_EPILOGUE_ALGORITHMS:
                device_epilogue_plan = DeviceEpiloguePlan(
                    base_frame_index=None if base_frame == 'none' else (count - 1 if base_frame == 'last' else 0),
                    base_sigma=base_sigma, base_scale=base_scale, sharpen_strength=sharpen_strength,
                    out_dtype=np.dtype(np.uint8 if source_all_uint8 else np.float32), chain=chain)

    if streaming_ingest is not None and device_ingest is streaming_ingest:
        ingest_mode = 'streaming_passthrough'
    elif device_ingest is not None and getattr(device_ingest, 'passthrough', False):
        ingest_mode = 'deferred_passthrough'
    else:
        ingest_mode = 'host_baked'

    if not exposure_match:
        exposure_mode = 'none'
    elif (streaming_ingest is not None and getattr(streaming_ingest, 'handles_exposure', False)
          and getattr(streaming_ingest, '_async_rgb_gains', False)):
        exposure_mode = 'streaming_rgb'
    elif streaming_ingest is not None and getattr(streaming_ingest, 'handles_exposure', False):
        exposure_mode = 'streaming_luma'
    elif device_ingest is not None and getattr(device_ingest, 'passthrough', False):
        exposure_mode = 'deferred_device'
    else:
        exposure_mode = 'host_baked'

    route = ExecutionRoute(
        algorithm=algorithm, backend_family=backend_family_for(algorithm, use_gpu=use_gpu),
        streaming_align=streaming_ingest is not None, tiling=tiling,
        ingest_mode=ingest_mode, exposure_mode=exposure_mode,
        epilogue_mode='device' if device_epilogue_plan is not None else 'host',
        reuse_only_cache=reuse_only, device_fallback_reason=fallback_reason)
    return device_ingest, device_epilogue_plan, route


def device_warps(ingest, frames):
    """Name of the device that aligned ``frames`` on their way into the fusion, and the same by alignment method."""
    if ingest is None:
        return None, {}
    from core.source_frames import ProcessedFrame, _match_alignment_processor
    from fusion_methods._openfocus_gpu import opencl_device_name
    from fusion_methods._openfocus_gpu_post import DeviceIngestPlan

    if type(ingest) is not DeviceIngestPlan or not ingest.passthrough or ingest.chain.frame_uploads < len(frames):
        return None, {}
    device, methods = opencl_device_name(ingest.chain.device), {}
    for frame in frames:
        while isinstance(frame, ProcessedFrame):
            if (matched := _match_alignment_processor(frame.processor)) is not None:
                methods[matched[1].method if matched[0] == 'perspective' else 'openfocus'] = device
            frame = frame.source
    methods.pop('', None)
    return device, methods


__all__ = ['BACKEND_CLASSICAL_CPU', 'BACKEND_CLASSICAL_OPENCL', 'BACKEND_NEURAL', 'CLASSICAL_OPENCL_ALGORITHMS',
           'OPENFOCUS_EPILOGUE_ALGORITHMS', 'BackendInventory', 'ExecutionRoute', 'backend_family_for', 'device_warps',
           'inspect_backends', 'plan_classical_device_route']
