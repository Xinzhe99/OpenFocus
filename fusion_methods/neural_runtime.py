"""Admit and dispatch StackMFF inference to installed native and ONNX engines."""
import atexit
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
import json
import hashlib
import os
import sys
import types
import tempfile
import uuid
import threading
import time
import traceback

import cv2
import numpy as np

from core.models.attention_workspace import (V4_ONNX_SHA256, V4_ONNX_SIZE,
                                             released_attention_workspace_bytes,
                                             v4_torch_workspace_bytes)

from utils.logging_setup import get_logger, log_action
from utils.performance_profile import current as _profile

_LOG = get_logger(__name__)
_LOCK = threading.RLock()
_NEURAL_POOL_LOCK = threading.Lock()


@dataclass
class RuntimeState:
    """Mutable runtime state for neural inference backend selection and lifecycle."""

    sessions: OrderedDict = field(default_factory=OrderedDict)
    traced: dict = field(default_factory=dict)
    pack: object = None
    job_pack: object = None
    worker: object = None
    worker_cuda_tile: object = None
    idle_v4_cuda: object = None
    borrowed_v4_cuda: bool = False
    v4_cuda_cancel: object = None
    job_ram_limit: object = None
    job_vram_limit: object = None
    job_retry_block: object = None
    worker_failure: object = None
    failed_shapes: dict = field(default_factory=dict)
    failed_v4_fuse_shapes: dict = field(default_factory=dict)
    fallback_reasons: list = field(default_factory=list)
    job_devices: list = field(default_factory=list)
    device: object = None
    directml_adapter_index: int = 0
    adapter_name: str = ''
    actual_device: object = None
    job_accelerator: object = None
    fallback_cpu: bool = False
    cpu_fallback_callback: object = None
    actual_checkpoint: object = None
    available_providers: tuple = ()
    hardware_adapters: tuple = ()
    probe_errors: tuple = ()
    unadmitted: object = None
    neural_pool: object = None
    neural_pool_workers: int = 0
    generation: int = 0

    def reset(self) -> None:
        """Atomically reset all mutable runtime state and retire active workers and pools."""
        with _LOCK:
            self.generation += 1
            worker = self.worker
            self.worker = None
            idle = self.idle_v4_cuda
            self.idle_v4_cuda = None
            self.pack = None
            self.job_pack = None
            self.worker_cuda_tile = None
            self.borrowed_v4_cuda = False
            self.v4_cuda_cancel = None
            self.job_ram_limit = None
            self.job_vram_limit = None
            self.job_retry_block = None
            self.worker_failure = None
            self.sessions.clear()
            traced_items = list(self.traced.items())
            self.traced.clear()
            self.failed_shapes.clear()
            self.failed_v4_fuse_shapes.clear()
            self.fallback_reasons.clear()
            self.job_devices.clear()
            self.device = None
            self.directml_adapter_index = 0
            self.adapter_name = ''
            self.actual_device = None
            self.job_accelerator = None
            self.fallback_cpu = False
            self.cpu_fallback_callback = None
            self.actual_checkpoint = None
            self.available_providers = ()
            self.hardware_adapters = ()
            self.probe_errors = ()
            self.unadmitted = None
            with _NEURAL_POOL_LOCK:
                pool = self.neural_pool
                self.neural_pool = None
                self.neural_pool_workers = 0
        for key, session in traced_items:
            _finish_traced_session(key, session)
        if worker is not None:
            close_fn = getattr(worker, 'close', None)
            if callable(close_fn):
                close_fn()
        if idle is not None:
            idle_worker = idle[0] if isinstance(idle, (tuple, list)) and idle else idle
            close_fn = getattr(idle_worker, 'close', None)
            if callable(close_fn):
                close_fn()
        if pool is not None:
            pool.shutdown(wait=False)


_STATE = RuntimeState()


def runtime_state() -> RuntimeState:
    """Return the process-wide neural runtime state container."""
    return _STATE


def reset_runtime_state() -> None:
    """Atomically reset all mutable neural runtime state."""
    _STATE.reset()

_PROVIDER = {'CPU': 'CPUExecutionProvider', 'DIRECTML': 'DmlExecutionProvider',
             'CUDA': 'CUDAExecutionProvider', 'ROCM': 'ROCMExecutionProvider',
             'OPENVINO': 'OpenVINOExecutionProvider', 'COREML': 'CoreMLExecutionProvider'}
_ORT_ORDER = ('CUDA', 'ROCM', 'DIRECTML', 'OPENVINO', 'COREML')
_NVIDIA_NATIVE = ('TENSORRT', 'TORCH_CUDA')
_NATIVE_ORDER = (*_NVIDIA_NATIVE, 'TORCH_MPS')
_NATIVE_TORCH = ('TORCH_CUDA', 'TORCH_MPS')
# A refresh publishes one immutable installation snapshot. A live job holds
# its own reference, so an installer cannot switch its interpreter mid-job.
# Verified accelerator that logits() will not admit because its free memory
# cannot be read; AI jobs then run on CPU.
# Providers whose jobs logits() admits only against known free device memory.
VRAM_GATED_KINDS = ('DIRECTML', 'CUDA', 'ROCM', 'OPENVINO', 'TENSORRT', 'TORCH_CUDA')
UNIFIED_MEMORY_KINDS = ('COREML', 'TORCH_MPS')


def native_startup_bytes(kind):
    return 512 * 1024**2 if kind in _NATIVE_ORDER else 0


def device_diagnostics():
    """Cached hardware, provider capability and job execution; never probes."""
    return {'hardware': _STATE.hardware_adapters, 'providers': _STATE.available_providers,
            'ort_selected': _STATE.device,
            'selected': cached_device(), 'adapter': _adapter_name(cached_device()),
            'eligible_native': _STATE.pack[0] if _STATE.pack else (),
            'actual_devices': tuple(_STATE.job_devices), 'fallback_reasons': tuple(_STATE.fallback_reasons),
            'actual': _STATE.actual_device, 'checkpoint': _STATE.actual_checkpoint,
            'fallback_cpu': _STATE.fallback_cpu, 'probe_errors': _STATE.probe_errors,
            'unadmitted': _STATE.unadmitted}


def unadmitted_accelerator():
    """The verified accelerator AI jobs cannot use (free memory unreadable), or None."""
    return _STATE.unadmitted


def admitted_kind(kind):
    """The device AI jobs will actually run on: CPU for an unadmitted accelerator.

    A provider that passes the probe but whose free memory cannot be read is
    sent to CPU by every job, so it must not be shown as ready.
    """
    if kind is not None and kind == _STATE.unadmitted:
        return 'CPU'
    return kind


def _vram_snapshot(kind):
    """Probe kind's free memory; None when the probe itself fails.

    Provider selection and every job read it the same way, so a probe error
    means unknown memory (CPU) in both places instead of failing the job.
    """
    from core.resource_policy import probe_resources
    try:
        return probe_resources(kind)
    except Exception:
        _LOG.warning('%s memory probe failed; treating free memory as unknown',
                     kind, exc_info=True)
        return None


def _vram_unknown(snapshot):
    return snapshot is None or not snapshot.vram_known


def _memory_unreadable(kind):
    return kind in VRAM_GATED_KINDS and _vram_unknown(_vram_snapshot(kind))


def _record_admission(kind, snapshot):
    """Keep the reported admission tied to the latest probe a job acted on."""
    with _LOCK:
        if _vram_unknown(snapshot):
            _STATE.unadmitted = kind
        elif _STATE.unadmitted == kind:
            _STATE.unadmitted = None


def finish_inference_job():
    with _LOCK:
        _STATE.worker_cuda_tile = None
        _STATE.borrowed_v4_cuda = False
        worker, _STATE.worker = _STATE.worker, None
    if worker is not None:
        worker.close()


atexit.register(finish_inference_job)


def has_idle_v4_cuda_worker():
    return _STATE.idle_v4_cuda is not None


def release_idle_v4_cuda_worker():
    with _LOCK:
        idle, _STATE.idle_v4_cuda = _STATE.idle_v4_cuda, None
    if idle is not None:
        idle[0].close()


atexit.register(release_idle_v4_cuda_worker)


def reclaim_reused_v4_cuda_worker():
    """Retire a warm process before retrying a memory-limited render."""
    if _STATE.v4_cuda_cancel is None:
        return False
    if _STATE.idle_v4_cuda is not None:
        release_idle_v4_cuda_worker()
    elif _STATE.borrowed_v4_cuda:
        finish_inference_job()
    else:
        return False
    return True


def _v4_cuda_has_commit_headroom(snapshot, device_bytes):
    from core.resource_policy import RESERVE_BYTES

    # Windows can charge CUDA allocations against system commit. Keep room for
    # the next tile's device workspace and host work before retaining a process.
    headroom = snapshot.commit_headroom
    return (headroom is None
            or headroom >= device_bytes + native_startup_bytes('TORCH_CUDA') + RESERVE_BYTES)


def _refresh_idle_v4_cuda(block_size, *, prewarming=False):
    from constants import TILE_BLOCK_SIZE
    from core.resource_policy import ram_ceiling, vram_budget

    block_size = TILE_BLOCK_SIZE if block_size is None else int(block_size)
    engines = refresh_accelerator_pack()
    if _STATE.idle_v4_cuda is None and not prewarming:
        return False
    pack = _STATE.pack
    if engines is None:
        engines = pack[0] if pack else ()
    if 'TORCH_CUDA' not in engines:
        release_idle_v4_cuda_worker()
        return False
    snapshot = _vram_snapshot('TORCH_CUDA')
    required = estimate_linear_device_bytes(2, block_size, block_size, 'TORCH_CUDA')
    fits = (snapshot is not None and vram_budget(snapshot) >= required
            and ram_ceiling(snapshot) >= native_startup_bytes('TORCH_CUDA')
            and _v4_cuda_has_commit_headroom(snapshot, required))
    idle = _STATE.idle_v4_cuda
    if idle is not None:
        worker, idle_pack = idle
        if not fits or idle_pack != _STATE.pack or worker.process.poll() is not None:
            release_idle_v4_cuda_worker()
    return fits


def _worker_command_for_device(pack, device):
    command = pack[1]
    if device == 'TORCH_CUDA' and 'TENSORRT' in pack[0]:
        return (*command, '--torch-cuda')
    return command


def prewarm_v4_cuda_worker(should_cancel) -> bool:
    """Start the managed CUDA interpreter while the desktop is idle."""
    from constants import TILE_BLOCK_SIZE
    from fusion_methods.inference_client import Worker, WorkerLost

    if not _refresh_idle_v4_cuda(TILE_BLOCK_SIZE, prewarming=True):
        return False
    with _LOCK:
        if _STATE.idle_v4_cuda is not None:
            return True
        gen = _STATE.generation
        pack = _STATE.pack
    if not pack or not pack[1] or 'TORCH_CUDA' not in pack[0]:
        return False
    try:
        worker = Worker(_worker_command_for_device(pack, 'TORCH_CUDA'), should_cancel)
    except (OSError, WorkerLost):
        _LOG.debug('Could not prewarm the StackMFF V4 CUDA worker', exc_info=True)
        return False
    if 'TORCH_CUDA' not in worker.backends:
        worker.close()
        return False
    published = False
    with _LOCK:
        if _STATE.generation == gen and _STATE.idle_v4_cuda is None and _STATE.pack == pack:
            _STATE.idle_v4_cuda = worker, pack
            published = True
    if not published:
        worker.close()
        return False
    return True


@contextmanager
def reuse_v4_cuda_worker(should_cancel, block_size):
    """Allow one serialized desktop render to borrow and return the CUDA worker."""
    _refresh_idle_v4_cuda(block_size)
    _STATE.v4_cuda_cancel = should_cancel
    try:
        yield
    finally:
        _STATE.v4_cuda_cancel = None


def _checkout_v4_cuda_worker():
    with _LOCK:
        gen = _STATE.generation
        idle = _STATE.idle_v4_cuda
    if idle is None:
        return
    worker, pack = idle
    alive = worker.process.poll() is None
    stale_worker = None
    with _LOCK:
        if _STATE.generation != gen or _STATE.idle_v4_cuda is not idle:
            return
        _STATE.idle_v4_cuda = None
        if alive and _STATE.worker is None:
            _STATE.worker, _STATE.job_pack = worker, pack
            _STATE.borrowed_v4_cuda = True
        else:
            stale_worker = worker
    if stale_worker is not None:
        stale_worker.close()


def _park_v4_cuda_worker():
    from core.resource_policy import probe_memory
    from fusion_methods.inference_client import WorkerLost

    with _LOCK:
        gen = _STATE.generation
        worker = _STATE.worker
        cancel_fn = _STATE.v4_cuda_cancel
        tile = _STATE.worker_cuda_tile
        job_pack = _STATE.job_pack
    if worker is None or cancel_fn is None or not tile or not _is_v4_checkpoint(tile[0]):
        return
    try:
        worker.trim_cuda_cache(cancel_fn)
    except (OSError, WorkerLost):
        _LOG.debug('Could not retain the StackMFF V4 CUDA worker', exc_info=True)
        return
    _, shape = tile
    device_bytes = estimate_linear_device_bytes(*shape, 'TORCH_CUDA')
    if not _v4_cuda_has_commit_headroom(probe_memory(), device_bytes):
        return
    replaced_idle = None
    with _LOCK:
        if _STATE.generation != gen or _STATE.worker is not worker or _STATE.v4_cuda_cancel is None:
            return
        replaced_idle = _STATE.idle_v4_cuda
        _STATE.idle_v4_cuda = worker, job_pack
        _STATE.worker = None
        _STATE.worker_cuda_tile = None
        _STATE.borrowed_v4_cuda = False
    if replaced_idle is not None and replaced_idle[0] is not worker:
        replaced_idle[0].close()


@contextmanager
def inference_job(owned=True, *, on_cpu_fallback=None):
    """Enter after acquiring the heavy-job lease. Nested callers borrow it."""
    if owned:
        start_inference_job()
        _STATE.cpu_fallback_callback = on_cpu_fallback
    completed = False
    try:
        yield
        completed = True
    finally:
        if owned:
            _STATE.cpu_fallback_callback = None
            try:
                if completed:
                    _park_v4_cuda_worker()
            finally:
                finish_inference_job()
                # Release provider allocations before the next job's resource snapshot.
                _clear_sessions(accelerators_only=True)


def start_inference_job():
    """Reset actual-device reporting and fallback for a new serialized job."""
    from fusion_methods.neural_common import reset_stackmff_kernels

    reset_stackmff_kernels()
    finish_inference_job()
    _STATE.job_pack = _STATE.worker_failure = None
    _STATE.job_ram_limit = _STATE.job_vram_limit = None
    _STATE.job_retry_block = None
    _STATE.failed_shapes.clear()
    _STATE.failed_v4_fuse_shapes.clear()
    _STATE.fallback_reasons.clear()
    _STATE.job_devices.clear()
    _STATE.actual_device = _STATE.job_accelerator = _STATE.actual_checkpoint = None
    _STATE.fallback_cpu = False


def actual_device():
    """Device actually used by the current job, or None before inference."""
    return _STATE.actual_device


def actual_device_report():
    """Name the device used by this job, retaining successful GPU work on fallback."""
    if len(_STATE.job_devices) > 1:
        return ' + '.join(display_name(kind) for kind in sorted(_STATE.job_devices, key=lambda k: k != 'CPU'))
    if _STATE.actual_device == 'CPU' and _STATE.job_accelerator is not None:
        return 'CPU + ' + display_name(_STATE.job_accelerator)
    return display_name(_STATE.actual_device or 'CPU')


def cached_device():
    """Return the latest verified device, or None before probing."""
    pack = _STATE.pack
    return pack[0][0] if pack and pack[0] else _STATE.device



def is_accelerator(kind):
    return kind in _ORT_ORDER or kind in _NATIVE_ORDER


def _adapter_name(kind):
    if kind in _NATIVE_ORDER:
        pack = _STATE.job_pack if _STATE.job_pack is not None else _STATE.pack
        return pack[2] if pack and kind in pack[0] else ''
    return _STATE.adapter_name if kind == _STATE.device else ''


def display_name(kind, *, include_adapter=True):
    provider = {'DIRECTML': 'DirectML', 'CUDA': 'CUDA', 'ROCM': 'ROCm',
                'OPENVINO': 'OpenVINO GPU', 'COREML': 'CoreML',
                'TENSORRT': 'TensorRT', 'TORCH_CUDA': 'PyTorch CUDA',
                'TORCH_MPS': 'PyTorch MPS'}.get(kind, str(kind))
    adapter = _adapter_name(kind) if include_adapter else ''
    return f'{provider} ({adapter})' if adapter else provider


def gpu_toggle_state(kind, use_gpu, available):
    enabled = is_accelerator(kind) or (kind is None and bool(available))
    return enabled, bool(enabled and use_gpu)


def _driver_adapter_name(kind, index):
    """Query the driver ordinal configured as the execution provider's device_id."""
    # OpenVINO's auto-selected GPU and CoreML's compute units are opaque
    # here. Keep the provider label when we cannot identify its adapter.
    if kind not in ('CUDA', 'ROCM'):
        return ''
    import ctypes

    name = ctypes.create_string_buffer(256)
    try:
        if kind == 'CUDA':
            driver = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1')
            device = ctypes.c_int()
            if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), index):
                return ''
            status = driver.cuDeviceGetName(name, len(name), device.value)
        else:
            driver = ctypes.CDLL('amdhip64.dll' if sys.platform == 'win32' else 'libamdhip64.so')
            if driver.hipInit(0):
                return ''
            status = driver.hipDeviceGetName(name, len(name), index)
        if status == 0:
            return name.value.decode('utf-8', errors='replace').strip()
    except (OSError, AttributeError, ValueError):
        _LOG.debug('Could not identify the %s adapter', kind, exc_info=True)
    return ''


class _ProfiledSession:
    """Inspect placement once per model/shape session, then reuse it normally."""

    def __init__(self, session, device):
        self.session = session
        self.device = device
        self.actual_device = None
        self._profiling = True

    def _finish_profile(self, inspect):
        self._profiling = False
        profile = self.session.end_profiling()
        try:
            if not inspect:
                return
            with open(profile, encoding='utf-8') as stream:
                events = json.load(stream)
            providers = {event.get('args', {}).get('provider') for event in events}
            if _PROVIDER[self.device] in providers:
                return self.device
            if _PROVIDER['CPU'] in providers:
                return 'CPU'
            raise RuntimeError('ONNX profile contains no verified execution provider')
        finally:
            if profile:
                os.remove(profile)

    def run(self, outputs, inputs):
        try:
            result = self.session.run(outputs, inputs)
        except Exception:
            if self._profiling:
                try:
                    self._finish_profile(False)
                except Exception:
                    _LOG.warning('Could not remove failed inference profile\n%s', traceback.format_exc())
            raise
        if self._profiling:
            self.actual_device = self._finish_profile(True)
        return result


class _CpuSession:
    """A CPU session that releases its arena's unused memory after each run.

    The arena would otherwise keep the working set of both inference scales
    between tiles and after the render.
    """

    def __init__(self, session, run_options):
        self.session = session
        self._run_options = run_options

    def run(self, outputs, inputs):
        return self.session.run(outputs, inputs, self._run_options)


def refresh_accelerator_pack():
    """Refresh local pack eligibility without importing its engines or running a model."""
    from core.inference_pack import pack_status, worker_command
    with _LOCK:
        try:
            command = worker_command()
            status = pack_status() if command else None
        except (OSError, KeyError, ValueError, TypeError):
            _LOG.warning('Optional accelerator installation could not be read', exc_info=True)
            command, status = None, None
        adapter = status.device if status and status.supported else ''
        engines = tuple(k for k in _NATIVE_ORDER if adapter and k in status.backends)
        _STATE.pack = (engines, tuple(command or ()), adapter)
        return engines


def resolve_device(use_gpu):
    if not use_gpu:
        return 'CPU'
    pack = _STATE.pack
    if pack is None:
        engines = refresh_accelerator_pack()
        if engines is None:
            pack = _STATE.pack
            engines = pack[0] if pack else ()
    else:
        engines = pack[0]
    if engines:
        return engines[0]
    return resolve_ort_device()


def resolve_ort_device():
    """Probe the compact-runtime provider independently of native pack eligibility."""
    with _LOCK:
        if _STATE.device is None:
            _STATE.unadmitted = None
            _STATE.adapter_name = ''
            import onnxruntime as ort
            from utils.weights import weights_path
            available = ort.get_available_providers()
            from core.resource_policy import directml_adapters
            _STATE.available_providers = tuple(available)
            _STATE.hardware_adapters = tuple(directml_adapters())
            errors = []
            log_action('neural_provider_probe', providers=available,
                       hardware=_STATE.hardware_adapters)
            device = 'CPU'
            for kind in _ORT_ORDER:
                if _PROVIDER[kind] not in available:
                    continue
                if kind == 'DIRECTML':
                    candidates = _STATE.hardware_adapters or [(0, '', 0, 0)]
                else:
                    candidates = [(0, '', 0, 0)]
                for adapter_index, adapter_name, _vendor, _memory in candidates:
                    try:
                        options = ort.SessionOptions()
                        options.profile_file_prefix = os.path.join(tempfile.gettempdir(), 'openfocus-ort-' + uuid.uuid4().hex)
                        options.enable_profiling = True
                        options.intra_op_num_threads = 1
                        for name, value in zip(('layers', 'height', 'width'), (2, 64, 64)):
                            options.add_free_dimension_override_by_name(name, value)
                        if kind == 'DIRECTML':
                            options.enable_mem_pattern = False
                            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                        provider = _provider(kind, adapter_index)
                        session = ort.InferenceSession(weights_path('stackmff_v3_final.onnx'),
                            sess_options=options, providers=[provider, 'CPUExecutionProvider'])
                        session.disable_fallback()
                        session = _ProfiledSession(session, kind)
                        session.run(['logits'], {'input': np.zeros((1, 2, 64, 64), dtype=np.float32)})
                        if session.actual_device != kind:
                            raise RuntimeError(f'{kind} did not execute any model nodes')
                        if kind == 'DIRECTML':
                            from core.resource_policy import set_directml_adapter
                            set_directml_adapter(adapter_index)
                            _STATE.directml_adapter_index = adapter_index
                        _STATE.adapter_name = (adapter_name.strip() if kind == 'DIRECTML'
                                         else _driver_adapter_name(kind, adapter_index))
                        if _memory_unreadable(kind):
                            _STATE.unadmitted = kind
                        device = kind
                        break
                    except Exception as error:
                        errors.append(f'{kind} adapter {adapter_index}: {type(error).__name__}: {error}')
                        _LOG.warning('%s provider probe failed for adapter %s', kind,
                                     adapter_index, exc_info=True)
                if device != 'CPU':
                    break
            _STATE.device = device
            _STATE.probe_errors = tuple(errors)
            log_action('neural_provider_selected', provider=_PROVIDER[device],
                       adapter=_STATE.adapter_name or None,
                       adapter_index=adapter_index if is_accelerator(device) else None,
                       fallback=device == 'CPU', probe_errors=errors)
        return _STATE.device


def _provider(kind, index=0):
    if kind in ('DIRECTML', 'CUDA', 'ROCM'):
        return _PROVIDER[kind], {'device_id': index}
    if kind == 'OPENVINO':
        return _PROVIDER[kind], {'device_type': 'GPU'}
    return _PROVIDER[kind]

def _is_v4_checkpoint(path) -> bool:
    try:
        info = os.stat(path)
        if info.st_size != V4_ONNX_SIZE:
            return False
        identity = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
        return _matches_v4_digest(os.path.abspath(path), identity)
    except (OSError, TypeError, ValueError):
        return False


@lru_cache(maxsize=16)
def _matches_v4_digest(path, _identity):
    with open(path, 'rb') as graph:
        return hashlib.sha256(graph.read(V4_ONNX_SIZE + 1)).hexdigest() == V4_ONNX_SHA256


def estimate_inference_bytes(n, h, w, kind, *, linear_layers: bool = False):
    hp, wp = h + (-h) % 64, w + (-w) % 64
    pixels = hp * wp
    feature_base = 7 if kind == 'CPU' else 12
    workspace = 0
    if linear_layers:
        # StreamFocusNet: O(N) summary/refinement without quadratic N^2 attention.
        if kind == 'CPU':
            # The ONNX CPU provider holds several spatial feature buffers at
            # once. The largest recorded peak was about 605 bytes per padded
            # pixel and input layer, excluding the already allocated input.
            return n * pixels * 640 + (4 << 20)
        if kind == 'TORCH_CUDA':
            # Budget the shared stack buffer and room for host transfer scratch.
            return n * pixels * 8 + (4 << 20)
        if kind == 'TORCH_MPS':
            return (v4_torch_workspace_bytes(n, hp, wp, mixed_precision=False)
                    + n * pixels * 8)
        attention = (pixels // 16) * 48 * 4 * (n + 6)
        return (int(n * pixels * 3 * 4 * (feature_base + 4))
                + attention
                + n * pixels * 4 * 4 + 4 * 1024 * 1024)
    if kind in _NATIVE_TORCH:
        # Only the released checkpoints enter these engines, with bounded
        # attention enabled by the app-supplied worker source.
        attention = released_attention_workspace_bytes(n, hp, wp)
    else:
        attention = pixels // 16 * 3 * 4 * (n * 64 + n * n)
    if kind == 'TENSORRT':
        from core.inference_tensorrt import workspace_bytes
        workspace = workspace_bytes(n, hp, wp)
    return (int(n * pixels * 3 * 4 * (feature_base + 4))
            + attention
            + n * pixels * 4 * 6 + 4 * 1024 * 1024 + workspace)


def estimate_linear_inference_bytes(n, h, w, kind):
    """Estimate inference working set for O(N) StreamFocusNet graphs."""
    return estimate_inference_bytes(n, h, w, kind, linear_layers=True)


def estimate_linear_device_bytes(n, h, w, kind):
    """Estimate the full device working set of a V4 inference."""
    hp, wp = h + (-h) % 64, w + (-w) % 64
    if kind == 'TORCH_CUDA':
        return v4_torch_workspace_bytes(n, hp, wp, mixed_precision=True)
    if kind == 'DIRECTML':
        # Compiled provider buffers, full-stack activations and transfers.
        return hp * wp * n * (1152 + 24) + (64 << 20)
    if kind == 'TENSORRT':
        from core.inference_tensorrt import workspace_bytes
        return hp * wp * n * 640 + (64 << 20) + workspace_bytes(n, hp, wp)
    return estimate_linear_inference_bytes(n, h, w, kind) + hp * wp * n * 24


def _session_key(path, shape, device, threads):
    path = os.path.abspath(path)
    stat = os.stat(path)
    adapter = _STATE.directml_adapter_index if device == 'DIRECTML' else 0
    return (path, stat.st_mtime_ns, stat.st_size, shape, device, adapter, int(threads or 1))


# Optional ONNX Runtime operator traces (Chrome trace JSON), CPU sessions only.
# Accelerated sessions already profile their first run to verify placement.
OPERATOR_PROFILE_ENV = 'OPENFOCUS_ORT_OPERATOR_PROFILE'
OPERATOR_PROFILE_DIR_ENV = 'OPENFOCUS_ORT_PROFILE_DIR'


def operator_trace_directory():
    """Configured trace directory, or None when operator tracing is off or unusable."""
    if os.environ.get(OPERATOR_PROFILE_ENV) != '1':
        return None
    directory = os.environ.get(OPERATOR_PROFILE_DIR_ENV)
    if not directory:
        from utils.logging_setup import logs_dir
        directory = os.path.join(str(logs_dir()), 'ort-traces')
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        # A diagnostic must not fail the render it observes.
        _LOG.warning('ONNX Runtime operator traces disabled: cannot use %s', directory,
                     exc_info=True)
        return None
    return directory


def _finish_traced_session(key, session):
    if session is None:
        return
    try:
        path = session.end_profiling()
        log_action('ort_operator_trace', file=os.path.basename(path) if path else None,
                   shape=list(key[3]), threads=key[6])
    except Exception:
        _LOG.warning('Could not finish an ONNX Runtime operator trace\n%s', traceback.format_exc())


def _end_trace(key):
    with _LOCK:
        session = _STATE.traced.pop(key, None)
    _finish_traced_session(key, session)


def finish_operator_traces():
    """End every open operator trace so ORT writes its file."""
    with _LOCK:
        traced_items = list(_STATE.traced.items())
        _STATE.traced.clear()
    for key, session in traced_items:
        _finish_traced_session(key, session)


atexit.register(finish_operator_traces)


def _describe_session(key):
    """Path-free session identity for performance reports."""
    return (os.path.basename(key[0]), tuple(int(v) for v in key[3]), key[4], key[6])


def _clear_sessions(*, accelerators_only=False):
    cleared = []
    with _LOCK:
        keys = tuple(key for key in _STATE.sessions if not accelerators_only or key[4] != 'CPU')
        for key in keys:
            _STATE.sessions.pop(key, None)
            cleared.append((key, _STATE.traced.pop(key, None)))
    profile = _profile()
    if profile.enabled and keys:
        profile.sessions_cleared([_describe_session(key) for key in keys])
    for key, traced_session in cleared:
        _finish_traced_session(key, traced_session)


def _lookup_session(key):
    with _LOCK:
        cached = _STATE.sessions.get(key)
        if cached is not None:
            _STATE.sessions.move_to_end(key)
        return cached, _STATE.generation


def _session(path, shape, device, threads):
    import onnxruntime as ort
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'ONNX model not found: {path}')
    key = _session_key(path, shape, device, threads)
    adapter = key[5]
    profile = _profile()
    cached, gen = _lookup_session(key)
    if profile.enabled:
        profile.session_lookup(_describe_session(key), cached is not None)
    if cached is not None:
        return cached
    # Two shapes keep the full and reduced inference scales compiled.
    # Admission in logits accounts for the retained accelerator session.
    evicted_items = []
    with _LOCK:
        while len(_STATE.sessions) >= 2:
            evicted_key, evicted_sess = _STATE.sessions.popitem(last=False)
            evicted_traced = _STATE.traced.pop(evicted_key, None)
            evicted_items.append((evicted_key, evicted_sess, evicted_traced))
    while evicted_items:
        evicted_key, evicted_sess, evicted_traced = evicted_items.pop(0)
        _finish_traced_session(evicted_key, evicted_traced)
        del evicted_sess, evicted_traced
        _LOG.debug('Neural session evicted shape=%s device=%s threads=%s for shape=%s',
                   evicted_key[3], evicted_key[4], evicted_key[6], shape)
        if profile.enabled:
            profile.session_evicted(_describe_session(evicted_key))
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(threads or 1))
    if device == 'CPU':
        # Buffer reuse keeps a buffer allocated from the first tensor
        # planned into it until the last one, so a run held about 2.5
        # times the memory it holds without reuse, and took longer.
        # Without reuse, the first run of a shape allocates each tensor
        # separately. The arena keeps that run fast, and _CpuSession
        # asks it to release its unused memory when every run ends.
        options.enable_mem_reuse = False
    else:
        options.enable_cpu_mem_arena = False
    trace_directory = operator_trace_directory() if device == 'CPU' else None
    if device != 'CPU':
        options.enable_profiling = True
        options.profile_file_prefix = os.path.join(
            tempfile.gettempdir(), 'openfocus-ort-' + uuid.uuid4().hex)
    elif trace_directory is not None:
        options.enable_profiling = True
        options.profile_file_prefix = os.path.join(
            trace_directory, 'openfocus-ort-{}-t{}-{}'.format(
                'x'.join(str(int(v)) for v in shape), options.intra_op_num_threads,
                uuid.uuid4().hex[:8]))
    # DirectML needs concrete dimensions for attention MatMul.
    for name, value in zip(('layers', 'height', 'width'), shape):
        options.add_free_dimension_override_by_name(name, int(value))
    if device == 'DIRECTML':
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    provider = _provider(device, adapter if device == 'DIRECTML' else 0)
    constructed = time.perf_counter_ns() if profile.enabled else 0
    session = ort.InferenceSession(path, sess_options=options,
                                   providers=[provider, 'CPUExecutionProvider']
                                   if device != 'CPU' else ['CPUExecutionProvider'])
    session.disable_fallback()
    if profile.enabled:
        constructed = time.perf_counter_ns() - constructed
    if device != 'CPU' and _PROVIDER[device] not in session.get_providers():
        try:
            _ProfiledSession(session, device)._finish_profile(False)
        finally:
            raise RuntimeError(f'{device} provider did not initialize')
    hashed = time.perf_counter_ns() if profile.enabled else 0
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(64 * 1024), b''):
            digest.update(block)
    if profile.enabled:
        profile.session_built(time.perf_counter_ns() - hashed, constructed)
    log_action('neural_session', checkpoint=os.path.basename(path),
               checkpoint_sha256=digest.hexdigest(), provider=_PROVIDER[device],
               adapter=display_name(device), adapter_index=adapter,
               shape=shape, threads=options.intra_op_num_threads)
    raw_traced = None
    if device != 'CPU':
        session = _ProfiledSession(session, device)
    else:
        if trace_directory is not None:
            raw_traced = session
        run_options = ort.RunOptions()
        run_options.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'cpu:0')
        session = _CpuSession(session, run_options)
    extra_evicted = []
    with _LOCK:
        if _STATE.generation == gen:
            while len(_STATE.sessions) >= 2 and key not in _STATE.sessions:
                evicted_key, evicted_sess = _STATE.sessions.popitem(last=False)
                evicted_traced = _STATE.traced.pop(evicted_key, None)
                extra_evicted.append((evicted_key, evicted_sess, evicted_traced))
            if raw_traced is not None:
                old_traced = _STATE.traced.pop(key, None)
                if old_traced is not None:
                    extra_evicted.append((key, None, old_traced))
                _STATE.traced[key] = raw_traced
            _STATE.sessions[key] = session
            _STATE.sessions.move_to_end(key)
        elif raw_traced is not None:
            extra_evicted.append((key, None, raw_traced))
    while extra_evicted:
        evicted_key, evicted_sess, evicted_traced = extra_evicted.pop(0)
        _finish_traced_session(evicted_key, evicted_traced)
        del evicted_sess, evicted_traced
    return session


def _log_session_failure(shape, session, device):
    """Record bounded failure context without paths or exception text."""
    try:
        from utils.memory import failure_memory_snapshot
        details = failure_memory_snapshot()
        details['shape'] = [int(value) for value in shape]
        if device in _PROVIDER:
            details['requested_provider'] = _PROVIDER[device]
        actual = ('CPU' if session is not None and device == 'CPU'
                  else getattr(session, 'actual_device', None))
        if actual in _PROVIDER:
            details['provider'] = _PROVIDER[actual]
        log_action('neural_session_failure', **details)
    except Exception:
        pass


def _mark_cpu_fallback():
    if _STATE.fallback_cpu:
        return
    _STATE.fallback_cpu = True
    reasons = tuple(_STATE.fallback_reasons)
    log_action('neural_cpu_fallback', reasons=reasons)
    if _STATE.cpu_fallback_callback is not None:
        _STATE.cpu_fallback_callback(reasons)


def apply_inference_budget(plan, *, retry_block=None):
    """Carry a serialized stage's frozen limits into actual shape admission."""
    _STATE.job_retry_block = retry_block
    _STATE.job_ram_limit = plan.ram_budget
    kind = 'TORCH_CUDA' if plan.device_kind in _NVIDIA_NATIVE else plan.device_kind
    _STATE.job_vram_limit = (kind, plan.vram_budget) if plan.vram_budget else None
    if plan.device_fallback:
        if plan.device_fallback not in _STATE.fallback_reasons:
            _STATE.fallback_reasons.append(plan.device_fallback)
        if plan.device_kind == 'CPU':
            _mark_cpu_fallback()


def candidate_devices(device, *, probe_ort=True):
    """Yield increasingly compatible engines, deferring ORT probes until needed."""
    if device == 'CPU':
        yield 'CPU'
        return
    if device in _NATIVE_ORDER:
        pack = _STATE.job_pack if _STATE.job_pack is not None else _STATE.pack
        yield device
        if pack:
            yield from (kind for kind in _NATIVE_ORDER[_NATIVE_ORDER.index(device) + 1:]
                        if kind in pack[0])
        device = resolve_ort_device() if probe_ort else _STATE.device
    if device in _ORT_ORDER:
        yield device
    for kind in _ORT_ORDER:
        if kind != device and _PROVIDER[kind] in _STATE.available_providers:
            yield kind
    yield 'CPU'


def prefer_v4_device(kind, model_path=None):
    """Prefer streamed CUDA for the verified V4 graph with the managed pack."""
    pack = _STATE.job_pack if _STATE.job_pack is not None else _STATE.pack
    if kind != 'TENSORRT' or not pack or 'TORCH_CUDA' not in pack[0]:
        return kind
    if model_path is None:
        from utils.weights import weights_path
        model_path = weights_path('stackmff_v4_flash.onnx')
    return 'TORCH_CUDA' if _is_v4_checkpoint(model_path) else kind


def resolve_job_device(use_gpu, *, linear_layers=False, model_path=None):
    device = resolve_device(use_gpu)
    if linear_layers:
        device = prefer_v4_device(device, model_path)
    if device == 'CPU' and use_gpu:
        # A provider declined the bundled probe graph, but a custom graph may
        # be supported. Try it with real placement verification in logits().
        device = next((k for k in _ORT_ORDER if _PROVIDER[k] in _STATE.available_providers), device)
        if device == 'CPU':
            reason = 'no eligible GPU inference backend'
            if reason not in _STATE.fallback_reasons:
                _STATE.fallback_reasons.append(reason)
            _mark_cpu_fallback()
    return device


def _worker_covers_cuda_tile(path, shape):
    tile = _STATE.worker_cuda_tile
    if tile is None:
        return False
    model, (layers, height, width) = tile
    n, hp, wp = shape
    return model == path and layers == n and hp <= height and wp <= width


def _memory_refusal(path, shape, device, threads, *, reclaim=True):
    linear_layers = _is_v4_checkpoint(path)
    n, hp, wp = shape
    streamed_cuda = linear_layers and device == 'TORCH_CUDA'
    if device == 'TORCH_MPS' or streamed_cuda:
        from core.resource_policy import probe_memory, ram_ceiling
        # The staged planes already exist. Admit worker memory in addition
        # to those planes. A live reading reflects any already started worker.
        required = estimate_inference_bytes(*shape, device, linear_layers=linear_layers)
        if not streamed_cuda:
            required += n * hp * wp * 4
        startup = native_startup_bytes(device)
        if _STATE.job_ram_limit is not None and required + startup > _STATE.job_ram_limit:
            return f'Host memory plan budget {_STATE.job_ram_limit} bytes, requires {required + startup}'
        if _STATE.worker is None:
            required += startup
        snapshot = probe_memory()
        if not snapshot.ram_known:
            return 'available host memory could not be read'
        budget = ram_ceiling(snapshot)
        if required > budget:
            return f'Host memory budget {budget} bytes, requires {required}'
        if not streamed_cuda:
            return None
    from core.resource_policy import vram_budget
    if device not in VRAM_GATED_KINDS:
        return None
    if device in _PROVIDER:
        try:
            session = _STATE.sessions.get(_session_key(path, shape, device, threads))
        except OSError:
            session = None
        if session is not None and session.actual_device == device:
            return None
        del session
    required = (estimate_linear_device_bytes(*shape, device) if linear_layers else
                estimate_inference_bytes(*shape, device) + n * hp * wp * 24)
    pool = 'TORCH_CUDA' if device in _NVIDIA_NATIVE else device
    limit = (_STATE.job_vram_limit[1] if _STATE.job_vram_limit is not None and _STATE.job_vram_limit[0] == pool
             else None)
    if limit is not None and required > limit:
        return f'GPU memory plan budget {limit} bytes, requires {required}'
    if device == 'TORCH_CUDA' and _worker_covers_cuda_tile(path, shape):
        # The worker's caching allocator retains its working set. A driver
        # probe counts that reusable space as unavailable. The worker still
        # verifies the checkpoint and reports any allocation failure.
        return None
    snapshot = _vram_snapshot(device)
    if reclaim and (_vram_unknown(snapshot) or required > vram_budget(snapshot)) and (_STATE.sessions or _STATE.worker):
        _clear_sessions()
        finish_inference_job()
        snapshot = _vram_snapshot(device)
    _record_admission(device, snapshot)
    if _vram_unknown(snapshot):
        return 'free GPU memory could not be read'
    budget = vram_budget(snapshot)
    if limit is not None:
        budget = min(budget, limit)
    if required > budget:
        return f'GPU memory budget {budget} bytes, requires {required}'
    return None


def _run_ort(planes, path, device, threads, should_cancel, profile):
    from fusion_methods.neural_common import cancel
    from core.registration import RegistrationCancelled
    session = None
    try:
        with profile.stage('session.acquire'):
            session = _session(path, planes.shape[1:], device, threads)
        cancel(should_cancel)
        with profile.stage('session.run'):
            result = session.run(['logits'], {'input': planes})[0]
    except RegistrationCancelled:
        raise
    except Exception:
        _log_session_failure(planes.shape[1:], session, device)
        raise
    return result, 'CPU' if device == 'CPU' else session.actual_device


def _admit_native_pack():
    """Return a consistent (generation, pack) snapshot, refreshing outside _LOCK if needed."""
    from fusion_methods.inference_client import WorkerLost

    with _LOCK:
        gen = _STATE.generation
        pack = _STATE.job_pack if _STATE.job_pack is not None else _STATE.pack
    if pack is None:
        refresh_accelerator_pack()
        with _LOCK:
            gen = _STATE.generation
            pack = _STATE.job_pack if _STATE.job_pack is not None else _STATE.pack
    if not pack or not pack[1]:
        raise WorkerLost('Optional accelerator pack is unavailable')
    return gen, pack


def _acquire_native_worker(path, device, host_bytes, shape, should_cancel, profile):
    """Checkout or start the native worker process and validate device availability."""
    from fusion_methods.inference_client import Worker, WorkerLost, WorkerError

    with _LOCK:
        if _STATE.worker_failure:
            raise WorkerLost(_STATE.worker_failure)
    gen, job_pack = _admit_native_pack()
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    while True:
        with _LOCK:
            if _STATE.generation != gen:
                re_admit = True
            else:
                re_admit = False
                need_checkout = (
                    _STATE.v4_cuda_cancel is not None
                    and _STATE.idle_v4_cuda is not None
                    and device == 'TORCH_CUDA'
                    and _STATE.worker is None
                )
        if re_admit:
            gen, job_pack = _admit_native_pack()
            continue
        if need_checkout:
            _checkout_v4_cuda_worker()
        with _LOCK:
            if _STATE.generation != gen:
                re_admit = True
            else:
                worker = _STATE.worker
                if worker is not None and _STATE.job_pack is None:
                    _STATE.job_pack = _STATE.pack if _STATE.pack is not None else job_pack
        if re_admit:
            gen, job_pack = _admit_native_pack()
            continue
        if worker is not None and device == 'TENSORRT' and device not in worker.backends:
            finish_inference_job()
            continue
        if worker is not None:
            break
        if device in VRAM_GATED_KINDS:
            # Leave physical/commit headroom for importing CUDA libraries.
            from core.resource_policy import require_memory
            with _LOCK:
                ram_limit = _STATE.job_ram_limit
            require_memory(native_startup_bytes(device) + int(host_bytes), None, ram_limit)
        re_admit = False
        with _LOCK:
            if _STATE.generation != gen:
                re_admit = True
            else:
                worker = _STATE.worker
                if worker is None:
                    if _STATE.job_pack is not None:
                        job_pack = _STATE.job_pack
                    elif _STATE.pack is None:
                        re_admit = True
                    elif not _STATE.pack[1]:
                        raise WorkerLost('Optional accelerator pack is unavailable')
                    else:
                        job_pack = _STATE.pack
                        _STATE.job_pack = job_pack
        if re_admit:
            gen, job_pack = _admit_native_pack()
            continue
        if worker is not None:
            break
        command = _worker_command_for_device(job_pack, device)
        worker = Worker(command, should_cancel)
        published = False
        with _LOCK:
            if (
                _STATE.generation == gen
                and _STATE.worker is None
                and (_STATE.job_pack == job_pack or (_STATE.job_pack is None and _STATE.pack == job_pack))
            ):
                _STATE.worker = worker
                _STATE.job_pack = job_pack
                published = True
        if not published:
            worker.close()
            raise _RuntimeResetError('Inference runtime was reset during worker startup')
        if shape is not None:
            refusal = _memory_refusal(path, shape, device, 1, reclaim=False)
            if refusal:
                raise WorkerError(refusal)
        break
    if device not in worker.backends:
        raise WorkerError('Engine unavailable on this GPU/driver')
    if profile.enabled and _STATE.v4_cuda_cancel is not None and device == 'TORCH_CUDA':
        profile.add('render', 'native_worker_pid', worker.process.pid)
    return worker


def _run_native(planes, path, device, should_cancel, profile):
    from fusion_methods.inference_client import WorkerLost
    from core.inference_pack import pack_root
    with _LOCK:
        gen = _STATE.generation
    worker = None
    try:
        with profile.stage('session.acquire'):
            worker = _acquire_native_worker(path, device, planes.nbytes, planes.shape[1:], should_cancel, profile)
        with profile.stage('session.run'):
            result = worker.run(device, path, planes, pack_root() / 'engine-cache', should_cancel)
        with _LOCK:
            if _STATE.worker is worker:
                if device != 'TORCH_CUDA':
                    _STATE.worker_cuda_tile = None
                elif not _worker_covers_cuda_tile(path, planes.shape[1:]):
                    _STATE.worker_cuda_tile = path, planes.shape[1:]
        return result, device
    except (FileNotFoundError, _RuntimeResetError):
        raise
    except (WorkerLost, OSError) as exc:
        message = str(exc)
        with _LOCK:
            owns_worker = worker is not None and _STATE.worker is worker
            same_gen = _STATE.generation == gen
            if owns_worker or same_gen:
                _STATE.worker_failure = message
        if owns_worker or same_gen:
            finish_inference_job()
        raise WorkerLost(message) from None


def _record_fallback(device, shape, reason):
    message = f'{device} {tuple(shape)}: {reason}'
    if message not in _STATE.fallback_reasons:
        _STATE.fallback_reasons.append(message)
        _LOG.warning('Neural fallback: %s', message)


class NeuralTileMemoryError(MemoryError):
    def __init__(self, block_size, reason):
        super().__init__(reason)
        self.block_size = block_size


class _RuntimeResetError(RuntimeError):
    """Raised when runtime state resets concurrently during worker startup."""


def _is_memory_failure(error):
    if isinstance(error, MemoryError):
        return True
    if isinstance(error, UnicodeDecodeError):
        # The Windows provider can return localized driver text in the system
        # code page. ONNX Runtime's Python exception still holds the HRESULT.
        message = error.object.decode('ascii', errors='ignore')
    else:
        message = str(error)
    message = message.lower()
    return any(marker in message for marker in ('8007000e', 'out of memory',
                                                  'failed to allocate', 'bad_alloc'))


def logits(planes, path, device, threads, should_cancel=None):
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN, cancel
    from core.registration import RegistrationCancelled
    cancel(should_cancel)
    h, w = planes.shape[-2:]
    ph, pw = (-h) % ATTENTION_PAD_ALIGN, (-w) % ATTENTION_PAD_ALIGN
    if ph or pw:
        mode = 'reflect' if ph < h and pw < w else 'edge'
        planes = np.pad(planes, ((0, 0), (0, 0), (0, ph), (0, pw)), mode=mode)
    planes = np.ascontiguousarray(planes, dtype=np.float32)
    shape = planes.shape[1:]
    requested = device
    model = os.path.abspath(path)
    linear_layers = _is_v4_checkpoint(model)
    profile = _profile()
    placed_on_cpu = None
    memory_failure = None
    for device in candidate_devices(requested):
        cancel(should_cancel)
        with _LOCK:
            attempt_gen = _STATE.generation
        key = (model, shape, device)
        if key in _STATE.failed_shapes:
            continue
        if device == 'CPU' and placed_on_cpu is not None:
            result = placed_on_cpu
            _mark_cpu_fallback()
            break
        if placed_on_cpu is not None:
            # Trying another GPU must not retain an extra full stack of logits.
            placed_on_cpu = result = None
        if _STATE.v4_cuda_cancel is not None and _STATE.idle_v4_cuda is not None:
            if linear_layers and device == 'TORCH_CUDA' and _STATE.worker is None:
                _checkout_v4_cuda_worker()
            else:
                release_idle_v4_cuda_worker()
        if device == 'CPU':
            if memory_failure is not None and _STATE.job_retry_block is not None:
                raise NeuralTileMemoryError(_STATE.job_retry_block, memory_failure)
            if linear_layers or requested != 'CPU':
                from core.resource_policy import ResourceLimitError, probe_memory, require_memory

                required = estimate_inference_bytes(*shape, device, linear_layers=linear_layers)
                try:
                    require_memory(required, probe_memory(), _STATE.job_ram_limit)
                except ResourceLimitError as exc:
                    if linear_layers and _STATE.job_retry_block is not None:
                        raise NeuralTileMemoryError(_STATE.job_retry_block, str(exc)) from exc
                    raise
            if requested != 'CPU':
                _mark_cpu_fallback()
        reason = _memory_refusal(model, shape, device, threads)
        reset_invalidated = False
        if reason is None:
            try:
                if device in _NATIVE_ORDER:
                    result, actual = _run_native(planes, model, device, should_cancel, profile)
                else:
                    result, actual = _run_ort(planes, path, device, threads, should_cancel, profile)
                if actual == device:
                    break
                # Keep usable CPU-placed logits in case another GPU cannot run.
                placed_on_cpu = result
                reason = 'all graph nodes were placed on CPU'
            except (RegistrationCancelled, FileNotFoundError, PermissionError):
                raise
            except _RuntimeResetError:
                reason = 'inference runtime was reset during worker startup'
                reset_invalidated = True
            except Exception as exc:
                if device == 'CPU':
                    if linear_layers and _STATE.job_retry_block is not None and _is_memory_failure(exc):
                        raise NeuralTileMemoryError(_STATE.job_retry_block, str(exc)) from exc
                    raise
                from fusion_methods.inference_client import WorkerError
                if _is_memory_failure(exc):
                    reason = 'inference ran out of memory'
                else:
                    reason = str(exc) if isinstance(exc, WorkerError) else f'inference failed ({type(exc).__name__})'
                _LOG.warning('%s inference failed for %s %s\n%s', device, os.path.basename(path),
                             shape, traceback.format_exc())
        if reason.startswith(('GPU memory', 'Host memory', 'inference ran out of memory')):
            memory_failure = f'{device} {tuple(shape)}: {reason}'
        cancel(should_cancel)
        with _LOCK:
            same_gen = (not reset_invalidated) and (_STATE.generation == attempt_gen)
            if same_gen:
                _STATE.failed_shapes[key] = reason
        if same_gen:
            _record_fallback(device, shape, reason)
            _clear_sessions()
            if device in _NATIVE_ORDER and _STATE.worker is not None:
                # Release native allocations before admission on another engine.
                finish_inference_job()
    if device not in _STATE.job_devices:
        _STATE.job_devices.append(device)
    _STATE.actual_device = device
    if is_accelerator(device):
        _STATE.job_accelerator = device
    checkpoint_name = os.path.basename(model)
    _STATE.actual_checkpoint = checkpoint_name
    if profile.enabled:
        profile.session_run((checkpoint_name, tuple(int(v) for v in shape), device,
                             int(threads or 1)))
        profile.add('threads', 'session_intra_op', max(1, int(threads or 1)))
        profile.add('render', 'actual_provider', _PROVIDER.get(device, device))
    _LOG.debug('Neural inference checkpoint=%s provider=%s adapter=%s shape=%s output=%s fallback=%s',
               checkpoint_name, _PROVIDER.get(device, device), display_name(device), shape,
               result.shape, _STATE.fallback_cpu)
    cancel(should_cancel)
    return result[..., :h, :w]


_IN_NEURAL_WORKER = threading.local()


def _shutdown_neural_pool():
    with _NEURAL_POOL_LOCK:
        pool, _STATE.neural_pool = _STATE.neural_pool, None
        _STATE.neural_pool_workers = 0
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


atexit.register(_shutdown_neural_pool)


def _get_neural_pool(workers):
    target = max(1, min(workers, min(8, max(2, os.cpu_count() or 2))))
    with _NEURAL_POOL_LOCK:
        if _STATE.neural_pool is None or _STATE.neural_pool_workers < target:
            old = _STATE.neural_pool
            _STATE.neural_pool = ThreadPoolExecutor(max_workers=target, thread_name_prefix='openfocus-neural')
            _STATE.neural_pool_workers = target
            if old is not None:
                old.shutdown(wait=False)
        return _STATE.neural_pool


def run_neural_tasks(workers, items, fn):
    """Execute fn across items using the persistent bounded pool, joining all futures."""
    items = list(items)
    if workers <= 1 or len(items) <= 1 or getattr(_IN_NEURAL_WORKER, 'active', False):
        return [fn(item) for item in items]
    target = min(workers, len(items))
    pool = _get_neural_pool(target)

    def _run(item):
        _IN_NEURAL_WORKER.active = True
        try:
            return fn(item)
        finally:
            _IN_NEURAL_WORKER.active = False

    futures = []
    for item in items[1:]:
        while True:
            try:
                futures.append(pool.submit(_run, item))
                break
            except RuntimeError:
                with _NEURAL_POOL_LOCK:
                    still_current = _STATE.neural_pool is pool
                if still_current:
                    raise
                pool = _get_neural_pool(target)
    results = [None] * len(items)
    first_exc = None
    try:
        results[0] = fn(items[0])
    except BaseException as exc:
        first_exc = exc
    finally:
        for i, fut in enumerate(futures, 1):
            try:
                results[i] = fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
    return results


def softmax(x):
    return _softmax_shifted(x - x.max(axis=1, keepdims=True))


def _softmax_slice(x):
    x -= x.max(axis=1, keepdims=True)
    return _softmax_shifted(x)


def softmax_inplace(x):
    """Normalize an owned, writable float32 logits buffer over all layers."""
    return _softmax_slice(x)


_DEFAULT_SOFTMAX_INPLACE = softmax_inplace


def _run_softmax_inplace(x, threads=1):
    if softmax_inplace is not _DEFAULT_SOFTMAX_INPLACE:
        return softmax_inplace(x)
    if x.ndim == 4 and x.shape[2] >= 1 and x.shape[1] >= 1 and x.shape[3] >= 1:
        h = x.shape[2]
        row_bytes = max(1, x.shape[0] * x.shape[1] * x.shape[3] * x.itemsize)
        strip_rows = max(1, min(h, (1 << 20) // row_bytes))
        workers = max(1, min(8, int(threads or 1)))

        def _softmax_band(rng):
            y0, y1 = rng
            for top in range(y0, y1, strip_rows):
                _softmax_slice(x[:, :, top:min(y1, top + strip_rows), :])

        if workers > 1 and x.size >= 262144 and h >= 2:
            parts = min(workers, h)
            step = (h + parts - 1) // parts
            ranges = [(y0, min(h, y0 + step)) for y0 in range(0, h, step)]
            run_neural_tasks(workers, ranges, _softmax_band)
            return x
        if x.size >= 65536 and strip_rows < h:
            _softmax_band((0, h))
            return x
    return softmax_inplace(x)


_DEFAULT_RUN_SOFTMAX_INPLACE = _run_softmax_inplace


def _softmax_shifted(x):
    np.exp(x, out=x)
    x /= x.sum(axis=1, keepdims=True)
    return x


def _resize_antialias(planes, scale, should_cancel=None):
    return _resize_antialias_impl(planes, scale, should_cancel, 1)


def _resize_antialias_impl(planes, scale, should_cancel, workers):
    from fusion_methods.neural_common import StackMFFKernelUnavailable, cancel, load_stackmff_kernels

    if (planes.ndim == 4 and planes.dtype == np.float32 and planes.size >= 65536
            and min(planes.shape[-2:]) > 1):
        cancel(should_cancel)
        kernels = load_stackmff_kernels()
        if kernels is not None:
            try:
                return _resize_antialias_native(planes, scale, should_cancel, workers, kernels)
            except StackMFFKernelUnavailable:
                pass

    h, w = planes.shape[-2:]
    if (scale == 0.75 and planes.dtype == np.float32 and h and w
            and h % 4 == 0 and w % 4 == 0):
        return _resize_three_quarters(planes, should_cancel)
    return _resize_triangle(planes, scale, should_cancel)


def _resize_triangle(planes, scale, should_cancel=None):
    """Antialiased bilinear resize of the last two axes, at any scale."""
    from fusion_methods.neural_common import cancel
    result = planes
    for axis in (2, 3):
        cancel(should_cancel)
        old = result.shape[axis]
        new = max(1, int(old * scale))
        if new == old == 1:
            continue
        src = np.moveaxis(result, axis, -1)
        dst = np.empty(src.shape[:-1] + (new,), dtype=np.float32)
        for i in range(new):
            cancel(should_cancel)
            center = (i + 0.5) / scale - 0.5
            radius = max(1.0, 1.0 / scale)
            first = max(0, int(np.floor(center - radius)) + 1)
            last = min(old, int(np.ceil(center + radius)))
            weights = np.maximum(0, 1 - np.abs(np.arange(first, last) - center) / radius).astype(np.float32)
            weights /= weights.sum()
            dst[..., i] = np.sum(src[..., first:last] * weights, axis=-1)
        result = np.moveaxis(dst, -1, axis)
    return result


def _resize_antialias_native(planes, scale, should_cancel, workers, kernels):
    from fusion_methods.neural_common import cancel

    batches, layers, height, width = planes.shape
    y_taps = kernels.precompute_antialias_taps(height, scale)
    x_taps = kernels.precompute_antialias_taps(width, scale)
    out_h, out_w = len(y_taps[0]), len(x_taps[0])
    out = np.empty((batches, layers, out_h, out_w), dtype=np.float32)
    # Large planes check cancellation within a layer. Small tiles keep batching.
    row_block = min(out_h, max(1, (1024 * 1024) // width))
    layer_block = min(8, max(1, (1024 * 1024) // (width * row_block)))

    def resize_range(batch, start, stop):
        scratch = np.empty(width, dtype=np.float32)
        for first in range(start, stop, layer_block):
            last = min(stop, first + layer_block)
            for top in range(0, out_h, row_block):
                cancel(should_cancel)
                kernels.resize_antialias_range(
                    planes, batch, first, last, *y_taps, *x_taps, out,
                    top, min(out_h, top + row_block), scratch)

    if workers > 1 and layers >= 8:
        step = (layers + workers - 1) // workers
        starts = range(0, layers, step)
        for batch in range(batches):
            cancel(should_cancel)

            def resize_partition(start, batch=batch):
                resize_range(batch, start, min(layers, start + step))

            run_neural_tasks(workers, starts, resize_partition)
    else:
        for batch in range(batches):
            resize_range(batch, 0, layers)
    cancel(should_cancel)
    return out


_DEFAULT_RESIZE_ANTIALIAS = _resize_antialias


def _run_resize_antialias(planes, scale, should_cancel=None, threads=1):
    if _resize_antialias is not _DEFAULT_RESIZE_ANTIALIAS:
        return _resize_antialias(planes, scale, should_cancel)
    workers = max(1, min(8, int(threads or 1)))
    return _resize_antialias_impl(planes, scale, should_cancel, workers)


def _resize_three_quarters_axis(source, dest, should_cancel):
    """Reduce the first axis by 3/4: four input rows make three output rows.

    These are the weights `_resize_triangle` computes at this scale. Output
    centers repeat at input offsets 1/6, 3/2 and 17/6 with radius 4/3, so the
    outer two outputs also read one row of the neighbouring group. At either
    end of the axis that row is missing, and renormalizing the two remaining
    taps gives 7/10 and 3/10. Products are summed in input order, which keeps
    every float32 result identical to the general filter.
    """
    from fusion_methods.neural_common import cancel

    a, b, c, d = (source[offset::4] for offset in range(4))
    dest[0] = a[0] * 0.7 + b[0] * 0.3
    dest[-1] = c[-1] * 0.3 + d[-1] * 0.7
    # Bound temporary products and the work between cancellation checks.
    groups = max(1, 262144 // source.shape[1])
    for start in range(0, len(a), groups):
        if start:
            cancel(should_cancel)
        stop = min(start + groups, len(a))
        dest[3 * start + 1:3 * stop:3] = b[start:stop] * 0.5 + c[start:stop] * 0.5
        first = max(1, start)
        dest[3 * first:3 * stop:3] = (d[first - 1:stop - 1] * (1 / 11)
                                      + a[first:stop] * (7 / 11) + b[first:stop] * (3 / 11))
        last = min(stop, len(a) - 1)
        dest[3 * start + 2:3 * last + 2:3] = (c[start:last] * (3 / 11)
                                               + d[start:last] * (7 / 11) + a[start + 1:last + 1] * (1 / 11))


def _resize_three_quarters(planes, should_cancel=None):
    """`_resize_triangle` at 3/4 scale for float32 planes of whole four-row groups.

    Each plane is finished before the next starts, so the intermediate
    vertical pass is one plane however deep the stack is.
    """
    from fusion_methods.neural_common import cancel
    cancel(should_cancel)
    h, w = planes.shape[-2:]
    height, width = 3 * h // 4, 3 * w // 4
    result = np.empty((*planes.shape[:2], height, width), dtype=np.float32)
    vertical = np.empty((height, w), dtype=np.float32)
    for batch, layer in np.ndindex(planes.shape[:2]):
        cancel(should_cancel)
        _resize_three_quarters_axis(planes[batch, layer], vertical, should_cancel)
        cancel(should_cancel)
        _resize_three_quarters_axis(vertical.T, result[batch, layer].T, should_cancel)
    return result


def probabilities(planes, path, device, threads, sigma, cancel=None, *, dual_scale=True, scales=None):
    from fusion_methods.neural_common import (
        StackMFFKernelUnavailable, cancel as check, load_stackmff_kernels,
    )
    if scales is None:
        infer_scales = (1.0, 0.75) if dual_scale else (1.0,)
    else:
        infer_scales = tuple(float(scale) for scale in scales)
        if not infer_scales or any(scale <= 0.0 for scale in infer_scales):
            raise ValueError(f'Invalid inference scales: {scales!r}')
    profile = _profile()
    h, w = planes.shape[-2:]
    workers = max(1, min(8, int(threads or 1)))
    if len(infer_scales) == 1 and abs(infer_scales[0] - 1.0) < 1e-6:
        with profile.stage('logits.full'):
            p = logits(planes, path, device, threads, cancel)
        with profile.stage('softmax.full'):
            p = _run_softmax_inplace(p, workers)
        check(cancel)
        n_layers = p.shape[1]
        spatial_px = h * w
        scratch_workers = min(workers, max(1, (32 << 20) // max(1, spatial_px * 4)))
        if spatial_px <= 4096:
            scratch_workers = min(4, scratch_workers)
    elif infer_scales == (1.0, 0.75):
        with profile.stage('logits.full'):
            p = logits(planes, path, device, threads, cancel)
        with profile.stage('softmax.full'):
            p = _run_softmax_inplace(p, workers)
        check(cancel)
        n_layers = p.shape[1]
        spatial_px = h * w
        scratch_workers = min(workers, max(1, (32 << 20) // max(1, spatial_px * 4)))
        if spatial_px <= 4096:
            scratch_workers = min(4, scratch_workers)
        with profile.stage('resize.0.75'):
            small = _run_resize_antialias(planes, 0.75, cancel, workers)
        with profile.stage('logits.reduced'):
            q = logits(small, path, device, threads, cancel)
        del small
        with profile.stage('softmax.reduced'):
            q = _run_softmax_inplace(q, workers)
        with profile.stage('upsample_combine'):
            if scratch_workers > 1 and n_layers >= 8:
                step = (n_layers + scratch_workers - 1) // scratch_workers
                ranges = [(n0, min(n_layers, n0 + step)) for n0 in range(0, n_layers, step)]

                def _upsample_range(rng_pair):
                    scratch = np.empty((h, w), np.float32)
                    for n in range(*rng_pair):
                        check(cancel)
                        cv2.resize(q[0, n], (w, h), dst=scratch, interpolation=cv2.INTER_LINEAR)
                        p[0, n] += scratch
                        p[:, n] *= np.float32(0.5)

                run_neural_tasks(scratch_workers, ranges, _upsample_range)
            else:
                scratch = np.empty((h, w), np.float32)
                for n in range(n_layers):
                    check(cancel)
                    cv2.resize(q[0, n], (w, h), dst=scratch, interpolation=cv2.INTER_LINEAR)
                    p[0, n] += scratch
                p *= 0.5
            del q
    else:
        acc = None
        for scale in infer_scales:
            scaled = planes if abs(scale - 1.0) < 1e-6 else _run_resize_antialias(planes, scale, cancel, workers)
            q = _run_softmax_inplace(logits(scaled, path, device, threads, cancel), workers)
            if scaled is not planes:
                del scaled
            if q.shape[-2:] != (h, w):
                up = np.empty((q.shape[0], q.shape[1], h, w), dtype=np.float32)
                for n in range(q.shape[1]):
                    check(cancel)
                    up[0, n] = cv2.resize(q[0, n], (w, h), interpolation=cv2.INTER_LINEAR)
                q = up
            acc = q if acc is None else (acc + q)
        p = acc / np.float32(len(infer_scales))
        check(cancel)
        n_layers = p.shape[1]
        spatial_px = h * w
        scratch_workers = min(workers, max(1, (32 << 20) // max(1, spatial_px * 4)))
        if spatial_px <= 4096:
            scratch_workers = min(4, scratch_workers)
    if sigma:
        with profile.stage('gaussian'):
            radius = int(3 * sigma + 0.5)
            ksize = (radius * 2 + 1,) * 2
            if scratch_workers > 1 and n_layers >= 8:
                step = (n_layers + scratch_workers - 1) // scratch_workers
                ranges = [(n0, min(n_layers, n0 + step)) for n0 in range(0, n_layers, step)]

                def _blur_range(rng_pair):
                    scratch = np.empty((h, w), np.float32)
                    for n in range(rng_pair[0], rng_pair[1]):
                        check(cancel)
                        cv2.GaussianBlur(p[0, n], ksize, sigma,
                                         dst=scratch, borderType=cv2.BORDER_REPLICATE)
                        p[0, n] = scratch

                run_neural_tasks(scratch_workers, ranges, _blur_range)
            else:
                scratch = np.empty((h, w), np.float32)
                for n in range(n_layers):
                    check(cancel)
                    cv2.GaussianBlur(p[0, n], ksize, sigma,
                                     dst=scratch, borderType=cv2.BORDER_REPLICATE)
                    p[0, n] = scratch
            check(cancel)
            normalized = False
            kernels = (load_stackmff_kernels()
                       if p.ndim == 4 and p.dtype == np.float32 and p.flags.c_contiguous
                       and n_layers >= 1 and h >= 1 and w >= 1
                       else None)
            if kernels is not None:
                try:
                    parts = (min(workers, h, max(1, (h * w) // 4096))
                             if (workers > 1 and p.size >= 65536 and h >= 2 and h * w >= 8192) else 1)
                    if parts > 1:
                        ystep = (h + parts - 1) // parts
                        yranges = [(y0, min(h, y0 + ystep)) for y0 in range(0, h, ystep)]
                        run_neural_tasks(parts, yranges,
                                         lambda rng: kernels.normalize_probs_rows(p, rng[0], rng[1]))
                    else:
                        kernels.normalize_probs_rows(p, 0, h)
                    normalized = True
                except StackMFFKernelUnavailable:
                    pass
            if not normalized:
                if workers > 1 and p.size >= 65536 and h >= 2:
                    row_bytes = max(1, p.shape[0] * n_layers * w * p.itemsize)
                    strip_rows = max(1, min(h, (1 << 20) // row_bytes))
                    parts = min(workers, h)
                    ystep = (h + parts - 1) // parts
                    yranges = [(y0, min(h, y0 + ystep)) for y0 in range(0, h, ystep)]

                    def _norm_band(rng):
                        for top in range(rng[0], rng[1], strip_rows):
                            sub = p[:, :, top:min(rng[1], top + strip_rows), :]
                            sub /= sub.sum(axis=1, keepdims=True)

                    run_neural_tasks(parts, yranges, _norm_band)
                else:
                    p /= p.sum(axis=1, keepdims=True)
    check(cancel)
    return p


_DEFAULT_LOGITS = logits
_DEFAULT_RUN_NATIVE = _run_native


def can_use_v4_gpu_direct(model_path, device):
    """True when StackMFF V4 can fuse directly in the native CUDA worker without CPU logit round-trips."""
    return (
        device == 'TORCH_CUDA'
        and bool(model_path)
        and _is_v4_checkpoint(os.path.abspath(model_path))
        and logits is _DEFAULT_LOGITS
        and _run_native is _DEFAULT_RUN_NATIVE
        and softmax_inplace is _DEFAULT_SOFTMAX_INPLACE
        and _run_softmax_inplace is _DEFAULT_RUN_SOFTMAX_INPLACE
    )


def _record_v4_direct_success(model, shape_p, device, threads, profile, *, worker=None):
    with _LOCK:
        if device not in _STATE.job_devices:
            _STATE.job_devices.append(device)
        _STATE.actual_device = device
        if is_accelerator(device):
            _STATE.job_accelerator = device
        checkpoint_name = os.path.basename(model)
        _STATE.actual_checkpoint = checkpoint_name
        if (worker is None or _STATE.worker is worker) and not _worker_covers_cuda_tile(model, shape_p):
            _STATE.worker_cuda_tile = model, shape_p
    if profile.enabled:
        profile.session_run((checkpoint_name, tuple(int(v) for v in shape_p), device,
                             int(threads or 1)))
        profile.add('threads', 'session_intra_op', max(1, int(threads or 1)))
        profile.add('render', 'actual_provider', _PROVIDER.get(device, device))


def fuse_v4_native(frames, model_path, device, mode, sigma, should_cancel, *,
                   want_focus=False, threads=1):
    """Execute StackMFF V4 end-to-end inside the native CUDA worker, or return None on fallback."""
    from core.inference_pack import pack_root
    from core.registration import RegistrationCancelled
    from core.resource_policy import ResourceLimitError
    from core.source_frames import resolve_frame
    from fusion_methods.inference_client import WorkerError, WorkerLost
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN, cancel

    cancel(should_cancel)
    if not can_use_v4_gpu_direct(model_path, device):
        return None
    model = os.path.abspath(model_path)
    n = len(frames)
    h, w = frames[0].shape[:2]
    c = frames[0].shape[2] if frames[0].ndim == 3 else 1
    if c not in (1, 3):
        return None
    hp = h + (-h) % ATTENTION_PAD_ALIGN
    wp = w + (-w) % ATTENTION_PAD_ALIGN
    shape_p = (n, hp, wp)
    if (model, shape_p, device) in _STATE.failed_v4_fuse_shapes or (model, shape_p, device) in _STATE.failed_shapes:
        return None
    dtypes = {np.dtype(f.dtype) for f in frames}
    if dtypes == {np.dtype(np.uint8)}:
        target_dtype = np.uint8
    elif dtypes == {np.dtype(np.uint16)}:
        target_dtype = np.uint16
    elif dtypes == {np.dtype(np.float32)}:
        target_dtype = np.float32
    else:
        target_dtype = np.float32

    in_bytes = n * h * w * c * np.dtype(target_dtype).itemsize
    out_bytes = h * w * (c + int(bool(want_focus))) * 4
    reason = _memory_refusal(model, shape_p, device, 1)
    if reason is not None:
        return None

    profile = _profile()
    with _LOCK:
        gen = _STATE.generation
    worker = None
    try:
        with profile.stage('session.acquire'):
            worker = _acquire_native_worker(model, device, in_bytes + out_bytes, shape_p, should_cancel, profile)
        if 'fuse_v4' not in getattr(worker, 'ops', ()):
            return None
        workers = max(1, min(8, int(threads or 1)))
        all_nd = all(isinstance(f, np.ndarray) for f in frames)

        def _pack_frame(idx, dst):
            raw = frames[idx] if all_nd else resolve_frame(frames[idx], should_cancel=should_cancel)
            src = raw[:, :, None] if raw.ndim == 2 else raw
            if target_dtype is np.float32 and src.dtype == np.uint16:
                np.multiply(src, np.float32(255.0 / 65535.0), out=dst[idx], dtype=np.float32)
            else:
                np.copyto(dst[idx], src)

        def _fill(mapped_in):
            if workers > 1 and all_nd and n >= 4:
                step = (n + workers - 1) // workers
                ranges = [(i0, min(n, i0 + step)) for i0 in range(0, n, step)]

                def _pack_range(rng):
                    for i in range(rng[0], rng[1]):
                        cancel(should_cancel)
                        _pack_frame(i, mapped_in)

                run_neural_tasks(workers, ranges, _pack_range)
            else:
                for i in range(n):
                    cancel(should_cancel)
                    _pack_frame(i, mapped_in)

        with profile.stage('session.run'):
            fused, focus = worker.fuse_v4(
                device, model, None, pack_root() / 'engine-cache',
                mode=mode, sigma=sigma, bgr=True, want_focus=want_focus,
                should_cancel=should_cancel,
                shape=(n, h, w, c), dtype=target_dtype, fill_fn=_fill,
            )
    except RegistrationCancelled:
        raise
    except FileNotFoundError:
        raise
    except _RuntimeResetError:
        return None
    except (WorkerLost, OSError) as exc:
        message = str(exc)
        with _LOCK:
            owns_worker = worker is not None and _STATE.worker is worker
            same_gen = _STATE.generation == gen
            if owns_worker or same_gen:
                _STATE.worker_failure = message
        if owns_worker or same_gen:
            finish_inference_job()
        return None
    except ResourceLimitError as exc:
        _record_fallback(device, shape_p, str(exc))
        _STATE.failed_v4_fuse_shapes[(model, shape_p, device)] = str(exc)
        return None
    except WorkerError as exc:
        _record_fallback(device, shape_p, str(exc))
        _STATE.failed_v4_fuse_shapes[(model, shape_p, device)] = str(exc)
        return None

    _record_v4_direct_success(model, shape_p, device, threads, profile, worker=worker)
    cancel(should_cancel)
    return fused, focus


_LEGACY_STATE_ATTRS = {
    '_ACTUAL_CHECKPOINT': 'actual_checkpoint',
    '_ACTUAL_DEVICE': 'actual_device',
    '_ADAPTER_NAME': 'adapter_name',
    '_AVAILABLE_PROVIDERS': 'available_providers',
    '_BORROWED_V4_CUDA': 'borrowed_v4_cuda',
    '_CPU_FALLBACK_CALLBACK': 'cpu_fallback_callback',
    '_DEVICE': 'device',
    '_DIRECTML_ADAPTER_INDEX': 'directml_adapter_index',
    '_FAILED_SHAPES': 'failed_shapes',
    '_FAILED_V4_FUSE_SHAPES': 'failed_v4_fuse_shapes',
    '_FALLBACK_CPU': 'fallback_cpu',
    '_FALLBACK_REASONS': 'fallback_reasons',
    '_HARDWARE_ADAPTERS': 'hardware_adapters',
    '_IDLE_V4_CUDA': 'idle_v4_cuda',
    '_JOB_ACCELERATOR': 'job_accelerator',
    '_JOB_DEVICES': 'job_devices',
    '_JOB_PACK': 'job_pack',
    '_JOB_RAM_LIMIT': 'job_ram_limit',
    '_JOB_RETRY_BLOCK': 'job_retry_block',
    '_JOB_VRAM_LIMIT': 'job_vram_limit',
    '_NEURAL_POOL': 'neural_pool',
    '_NEURAL_POOL_WORKERS': 'neural_pool_workers',
    '_PACK': 'pack',
    '_PROBE_ERRORS': 'probe_errors',
    '_SESSIONS': 'sessions',
    '_TRACED': 'traced',
    '_UNADMITTED': 'unadmitted',
    '_V4_CUDA_CANCEL': 'v4_cuda_cancel',
    '_WORKER': 'worker',
    '_WORKER_CUDA_TILE': 'worker_cuda_tile',
    '_WORKER_FAILURE': 'worker_failure',
}


def _make_state_property(field_name: str) -> property:
    return property(
        lambda _mod: getattr(_STATE, field_name),
        lambda _mod, value: setattr(_STATE, field_name, value),
    )


class _NeuralRuntimeModule(types.ModuleType):
    """Preserve module-level attribute reads and monkeypatches backed by _STATE."""


for _legacy_attr, _state_field in _LEGACY_STATE_ATTRS.items():
    setattr(_NeuralRuntimeModule, _legacy_attr, _make_state_property(_state_field))

sys.modules[__name__].__class__ = _NeuralRuntimeModule
