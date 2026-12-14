"""Admit and dispatch StackMFF inference to installed native and ONNX engines."""
import atexit
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import types
import uuid

import cv2
import numpy as np

from core.models.attention_workspace import (
    V4_ONNX_SHA256, V4_ONNX_SIZE, released_attention_workspace_bytes, v4_torch_workspace_bytes,
)
from utils.logging_setup import get_logger, log_action
from utils.performance_profile import current as _profile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fusion_methods._neural_sessions import (
    _CpuSession, _ProfiledSession, _acquire_native_worker, _admit_native_pack,
    _clear_sessions, _create_ort_session, _describe_session, _driver_adapter_name,
    _finish_evicted, _finish_traced_session, _handle_worker_lost, _is_v4_checkpoint,
    _log_session_failure, _lookup_session, _mark_cpu_fallback, _matches_v4_digest,
    _memory_refusal, _pop_excess_sessions_locked, _provider, _record_fallback,
    _run_native, _run_ort, _session, _session_key,
    _worker_covers_cuda_tile, apply_inference_budget, candidate_devices, estimate_inference_bytes,
    estimate_linear_device_bytes, estimate_linear_inference_bytes, finish_operator_traces, operator_trace_directory,
    prefer_v4_device, refresh_accelerator_pack, resolve_device, resolve_job_device,
    resolve_ort_device,
)


_LOG = get_logger(__name__)
_LOCK = threading.RLock()
_NEURAL_POOL_LOCK = threading.Lock()
_IN_NEURAL_WORKER = threading.local()

_PROVIDER = {
    'CPU': 'CPUExecutionProvider', 'DIRECTML': 'DmlExecutionProvider',
    'CUDA': 'CUDAExecutionProvider', 'ROCM': 'ROCMExecutionProvider',
    'OPENVINO': 'OpenVINOExecutionProvider', 'COREML': 'CoreMLExecutionProvider',
}
_ORT_ORDER = ('CUDA', 'ROCM', 'DIRECTML', 'OPENVINO', 'COREML')
_NVIDIA_NATIVE = ('TENSORRT', 'TORCH_CUDA')
_NATIVE_ORDER = (*_NVIDIA_NATIVE, 'TORCH_MPS')
_NATIVE_TORCH = ('TORCH_CUDA', 'TORCH_MPS')
VRAM_GATED_KINDS = ('DIRECTML', 'CUDA', 'ROCM', 'OPENVINO', 'TENSORRT', 'TORCH_CUDA')
UNIFIED_MEMORY_KINDS = ('COREML', 'TORCH_MPS')
OPERATOR_PROFILE_ENV = 'OPENFOCUS_ORT_OPERATOR_PROFILE'
OPERATOR_PROFILE_DIR_ENV = 'OPENFOCUS_ORT_PROFILE_DIR'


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

    def _clear_job_state(self) -> None:
        for container in (self.failed_shapes, self.failed_v4_fuse_shapes,
                          self.fallback_reasons, self.job_devices):
            container.clear()
        for attr in ('job_pack', 'worker_failure', 'job_ram_limit', 'job_vram_limit',
                     'job_retry_block', 'actual_device', 'job_accelerator', 'actual_checkpoint'):
            setattr(self, attr, None)
        self.fallback_cpu = False

    def reset(self) -> None:
        """Atomically reset all mutable runtime state and retire active workers and pools."""
        with _LOCK:
            self.generation += 1
            worker, idle = self.worker, self.idle_v4_cuda
            traced_items = list(self.traced.items())
            self.sessions.clear()
            self.traced.clear()
            self._clear_job_state()
            for attr in ('pack', 'worker', 'worker_cuda_tile', 'idle_v4_cuda',
                         'v4_cuda_cancel', 'device', 'cpu_fallback_callback', 'unadmitted'):
                setattr(self, attr, None)
            self.borrowed_v4_cuda = False
            self.directml_adapter_index = 0
            self.adapter_name = ''
            self.available_providers = self.hardware_adapters = self.probe_errors = ()
            with _NEURAL_POOL_LOCK:
                pool = self.neural_pool
                self.neural_pool = None
                self.neural_pool_workers = 0
        for key, session in traced_items:
            _finish_traced_session(key, session)
        for target in (worker, idle[0] if isinstance(idle, (tuple, list)) and idle else idle):
            close_fn = getattr(target, 'close', None)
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


def native_startup_bytes(kind):
    return 512 * 1024**2 if kind in _NATIVE_ORDER else 0


def device_diagnostics():
    """Cached hardware, provider capability and job execution; never probes."""
    sel = cached_device()
    return {
        'hardware': _STATE.hardware_adapters, 'providers': _STATE.available_providers,
        'ort_selected': _STATE.device, 'selected': sel, 'adapter': _adapter_name(sel),
        'eligible_native': _STATE.pack[0] if _STATE.pack else (),
        'actual_devices': tuple(_STATE.job_devices), 'fallback_reasons': tuple(_STATE.fallback_reasons),
        'actual': _STATE.actual_device, 'checkpoint': _STATE.actual_checkpoint,
        'fallback_cpu': _STATE.fallback_cpu, 'probe_errors': _STATE.probe_errors,
        'unadmitted': _STATE.unadmitted,
    }


def unadmitted_accelerator():
    """The verified accelerator AI jobs cannot use (free memory unreadable), or None."""
    return _STATE.unadmitted


def admitted_kind(kind):
    """The device AI jobs will actually run on: CPU for an unadmitted accelerator."""
    return 'CPU' if (kind is not None and kind == _STATE.unadmitted) else kind


def _vram_snapshot(kind):
    from core.resource_policy import probe_resources
    try:
        return probe_resources(kind)
    except Exception:
        _LOG.warning('%s memory probe failed; treating free memory as unknown', kind, exc_info=True)
        return None


def _vram_unknown(snapshot):
    return snapshot is None or not snapshot.vram_known


def _memory_unreadable(kind):
    return kind in VRAM_GATED_KINDS and _vram_unknown(_vram_snapshot(kind))


def _record_admission(kind, snapshot):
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
    headroom = snapshot.commit_headroom
    return headroom is None or headroom >= device_bytes + native_startup_bytes('TORCH_CUDA') + RESERVE_BYTES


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
    return (*command, '--torch-cuda') if (device == 'TORCH_CUDA' and 'TENSORRT' in pack[0]) else command


def prewarm_v4_cuda_worker(should_cancel) -> bool:
    """Start the managed CUDA interpreter while the desktop is idle."""
    from constants import TILE_BLOCK_SIZE
    from fusion_methods.inference_client import Worker, WorkerLost
    if not _refresh_idle_v4_cuda(TILE_BLOCK_SIZE, prewarming=True):
        return False
    with _LOCK:
        if _STATE.idle_v4_cuda is not None:
            return True
        gen, pack = _STATE.generation, _STATE.pack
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
        gen, idle = _STATE.generation, _STATE.idle_v4_cuda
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
            _STATE.worker, _STATE.job_pack, _STATE.borrowed_v4_cuda = worker, pack, True
        else:
            stale_worker = worker
    if stale_worker is not None:
        stale_worker.close()


def _park_v4_cuda_worker():
    from core.resource_policy import probe_memory
    from fusion_methods.inference_client import WorkerLost
    with _LOCK:
        gen, worker, cancel_fn, tile, job_pack = (
            _STATE.generation, _STATE.worker, _STATE.v4_cuda_cancel,
            _STATE.worker_cuda_tile, _STATE.job_pack)
    if worker is None or cancel_fn is None or not tile or not _is_v4_checkpoint(tile[0]):
        return
    try:
        worker.trim_cuda_cache(cancel_fn)
    except (OSError, WorkerLost):
        _LOG.debug('Could not retain the StackMFF V4 CUDA worker', exc_info=True)
        return
    if not _v4_cuda_has_commit_headroom(probe_memory(), estimate_linear_device_bytes(*tile[1], 'TORCH_CUDA')):
        return
    replaced_idle = None
    with _LOCK:
        if _STATE.generation != gen or _STATE.worker is not worker or _STATE.v4_cuda_cancel is None:
            return
        replaced_idle = _STATE.idle_v4_cuda
        _STATE.idle_v4_cuda = worker, job_pack
        _STATE.worker = _STATE.worker_cuda_tile = None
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
                _clear_sessions(accelerators_only=True)


def start_inference_job():
    """Reset actual-device reporting and fallback for a new serialized job."""
    from fusion_methods.neural_common import reset_stackmff_kernels
    reset_stackmff_kernels()
    finish_inference_job()
    _STATE._clear_job_state()


def actual_device():
    """Device actually used by the current job, or None before inference."""
    return _STATE.actual_device


def actual_device_report():
    """Name the device used by this job, retaining successful GPU work on fallback."""
    if len(_STATE.job_devices) > 1:
        return ' + '.join(display_name(k) for k in sorted(_STATE.job_devices, key=lambda k: k != 'CPU'))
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
    provider = {
        'DIRECTML': 'DirectML', 'CUDA': 'CUDA', 'ROCM': 'ROCm',
        'OPENVINO': 'OpenVINO GPU', 'COREML': 'CoreML',
        'TENSORRT': 'TensorRT', 'TORCH_CUDA': 'PyTorch CUDA', 'TORCH_MPS': 'PyTorch MPS',
    }.get(kind, str(kind))
    adapter = _adapter_name(kind) if include_adapter else ''
    return f'{provider} ({adapter})' if adapter else provider


def gpu_toggle_state(kind, use_gpu, available):
    enabled = is_accelerator(kind) or (kind is None and bool(available))
    return enabled, bool(enabled and use_gpu)


class NeuralTileMemoryError(MemoryError):
    def __init__(self, block_size, reason):
        super().__init__(reason)
        self.block_size = block_size


class _RuntimeResetError(RuntimeError):
    """Raised when runtime state resets concurrently during worker startup."""


def _is_memory_failure(error):
    if isinstance(error, MemoryError):
        return True
    message = (error.object.decode('ascii', errors='ignore') if isinstance(error, UnicodeDecodeError)
               else str(error)).lower()
    return any(marker in message for marker in ('8007000e', 'out of memory', 'failed to allocate', 'bad_alloc'))


def _record_inference_success(model, shape, device, threads, profile, *,
                              worker=None, update_cuda_tile=False, locked=False):
    def _update():
        if device not in _STATE.job_devices:
            _STATE.job_devices.append(device)
        _STATE.actual_device = device
        if is_accelerator(device):
            _STATE.job_accelerator = device
        checkpoint_name = os.path.basename(model)
        _STATE.actual_checkpoint = checkpoint_name
        if update_cuda_tile and (worker is None or _STATE.worker is worker) and not _worker_covers_cuda_tile(model, shape):
            _STATE.worker_cuda_tile = model, shape
        return checkpoint_name

    with (_LOCK if locked else nullcontext()):
        checkpoint_name = _update()
    if profile.enabled:
        profile.session_run((checkpoint_name, tuple(int(v) for v in shape), device, int(threads or 1)))
        profile.add('threads', 'session_intra_op', max(1, int(threads or 1)))
        profile.add('render', 'actual_provider', _PROVIDER.get(device, device))
    return checkpoint_name


def logits(planes, path, device, threads, should_cancel=None):
    from core.registration import RegistrationCancelled
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN, cancel

    cancel(should_cancel)
    h, w = planes.shape[-2:]
    ph, pw = (-h) % ATTENTION_PAD_ALIGN, (-w) % ATTENTION_PAD_ALIGN
    if ph or pw:
        mode = 'reflect' if ph < h and pw < w else 'edge'
        planes = np.pad(planes, ((0, 0), (0, 0), (0, ph), (0, pw)), mode=mode)
    planes = np.ascontiguousarray(planes, dtype=np.float32)
    shape = planes.shape[1:]
    requested, model = device, os.path.abspath(path)
    linear_layers = _is_v4_checkpoint(model)
    retry_block = _STATE.job_retry_block if linear_layers else None
    profile = _profile()
    placed_on_cpu = memory_failure = None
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
                    if retry_block is not None:
                        raise NeuralTileMemoryError(retry_block, str(exc)) from exc
                    raise
            if requested != 'CPU':
                _mark_cpu_fallback()
        reason = _memory_refusal(model, shape, device, threads)
        reset_invalidated = False
        if reason is None:
            try:
                result, actual = (_run_native(planes, model, device, should_cancel, profile)
                                  if device in _NATIVE_ORDER
                                  else _run_ort(planes, path, device, threads, should_cancel, profile))
                if actual == device:
                    break
                placed_on_cpu, reason = result, 'all graph nodes were placed on CPU'
            except (RegistrationCancelled, FileNotFoundError, PermissionError):
                raise
            except _RuntimeResetError:
                reason, reset_invalidated = 'inference runtime was reset during worker startup', True
            except Exception as exc:
                if device == 'CPU':
                    if retry_block is not None and _is_memory_failure(exc):
                        raise NeuralTileMemoryError(retry_block, str(exc)) from exc
                    raise
                from fusion_methods.inference_client import WorkerError
                reason = ('inference ran out of memory' if _is_memory_failure(exc)
                          else (str(exc) if isinstance(exc, WorkerError) else f'inference failed ({type(exc).__name__})'))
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
                finish_inference_job()
    checkpoint_name = _record_inference_success(model, shape, device, threads, profile)
    _LOG.debug('Neural inference checkpoint=%s provider=%s adapter=%s shape=%s output=%s fallback=%s',
               checkpoint_name, _PROVIDER.get(device, device), display_name(device), shape,
               result.shape, _STATE.fallback_cpu)
    cancel(should_cancel)
    return result[..., :h, :w]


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
    pool = _get_neural_pool(min(workers, len(items)))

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
                pool = _get_neural_pool(min(workers, len(items)))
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
    from fusion_methods.neural_common import clamp_threads, run_neural_ranges
    if softmax_inplace is not _DEFAULT_SOFTMAX_INPLACE:
        return softmax_inplace(x)
    if x.ndim == 4 and min(x.shape[1:]) >= 1:
        h = x.shape[2]
        row_bytes = max(1, x.shape[0] * x.shape[1] * x.shape[3] * x.itemsize)
        strip_rows = max(1, min(h, (1 << 20) // row_bytes))
        workers = clamp_threads(threads)

        def _softmax_band(rng):
            for top in range(rng[0], rng[1], strip_rows):
                _softmax_slice(x[:, :, top:min(rng[1], top + strip_rows), :])

        if workers > 1 and x.size >= 262144 and h >= 2:
            run_neural_ranges(workers, h, _softmax_band)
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
    if planes.ndim == 4 and planes.dtype == np.float32 and planes.size >= 65536 and min(planes.shape[-2:]) > 1:
        cancel(should_cancel)
        kernels = load_stackmff_kernels()
        if kernels is not None:
            try:
                return _resize_antialias_native(planes, scale, should_cancel, workers, kernels)
            except StackMFFKernelUnavailable:
                pass
    h, w = planes.shape[-2:]
    if scale == 0.75 and planes.dtype == np.float32 and h and w and h % 4 == 0 and w % 4 == 0:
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
            center, radius = (i + 0.5) / scale - 0.5, max(1.0, 1.0 / scale)
            first = max(0, int(np.floor(center - radius)) + 1)
            last = min(old, int(np.ceil(center + radius)))
            weights = np.maximum(0, 1 - np.abs(np.arange(first, last) - center) / radius).astype(np.float32)
            weights /= weights.sum()
            dst[..., i] = np.sum(src[..., first:last] * weights, axis=-1)
        result = np.moveaxis(dst, -1, axis)
    return result


def _resize_antialias_native(planes, scale, should_cancel, workers, kernels):
    from fusion_methods.neural_common import cancel, run_neural_ranges
    batches, layers, height, width = planes.shape
    y_taps, x_taps = kernels.precompute_antialias_taps(height, scale), kernels.precompute_antialias_taps(width, scale)
    out_h, out_w = len(y_taps[0]), len(x_taps[0])
    out = np.empty((batches, layers, out_h, out_w), dtype=np.float32)
    row_block = min(out_h, max(1, (1024 * 1024) // width))
    layer_block = min(8, max(1, (1024 * 1024) // (width * row_block)))

    def resize_range(batch, rng):
        scratch = np.empty(width, dtype=np.float32)
        for first in range(rng[0], rng[1], layer_block):
            last = min(rng[1], first + layer_block)
            for top in range(0, out_h, row_block):
                cancel(should_cancel)
                kernels.resize_antialias_range(planes, batch, first, last, *y_taps, *x_taps, out,
                                               top, min(out_h, top + row_block), scratch)

    for batch in range(batches):
        cancel(should_cancel)
        run_neural_ranges(workers, layers, lambda rng, b=batch: resize_range(b, rng),
                          parallel=workers > 1 and layers >= 8)
    cancel(should_cancel)
    return out


_DEFAULT_RESIZE_ANTIALIAS = _resize_antialias


def _run_resize_antialias(planes, scale, should_cancel=None, threads=1):
    from fusion_methods.neural_common import clamp_threads
    if _resize_antialias is not _DEFAULT_RESIZE_ANTIALIAS:
        return _resize_antialias(planes, scale, should_cancel)
    return _resize_antialias_impl(planes, scale, should_cancel, clamp_threads(threads))


def _resize_three_quarters_axis(source, dest, should_cancel):
    from fusion_methods.neural_common import cancel
    a, b, c, d = (source[offset::4] for offset in range(4))
    dest[0] = a[0] * 0.7 + b[0] * 0.3
    dest[-1] = c[-1] * 0.3 + d[-1] * 0.7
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


def _run_layer_scratch(scratch_workers, n_layers, h, w, fn, cancel_fn):
    from fusion_methods.neural_common import run_neural_ranges

    def _worker(rng):
        scratch = np.empty((h, w), np.float32)
        for n in range(rng[0], rng[1]):
            cancel_fn()
            fn(n, scratch)

    run_neural_ranges(scratch_workers, n_layers, _worker, parallel=scratch_workers > 1 and n_layers >= 8)


def probabilities(planes, path, device, threads, sigma, cancel=None, *, dual_scale=True, scales=None):
    from fusion_methods.neural_common import (
        StackMFFKernelUnavailable, cancel as check, clamp_threads, load_stackmff_kernels, run_neural_ranges,
    )
    if scales is None:
        infer_scales = (1.0, 0.75) if dual_scale else (1.0,)
    else:
        infer_scales = tuple(float(scale) for scale in scales)
        if not infer_scales or any(scale <= 0.0 for scale in infer_scales):
            raise ValueError(f'Invalid inference scales: {scales!r}')
    profile = _profile()
    h, w = planes.shape[-2:]
    workers = clamp_threads(threads)
    standard_dual = infer_scales == (1.0, 0.75)
    standard_single = len(infer_scales) == 1 and abs(infer_scales[0] - 1.0) < 1e-6

    def _run_scale(scale, resize_stage, logit_stage, softmax_stage):
        with (profile.stage(resize_stage) if resize_stage else nullcontext()):
            scaled = planes if abs(scale - 1.0) < 1e-6 else _run_resize_antialias(planes, scale, cancel, workers)
        with (profile.stage(logit_stage) if logit_stage else nullcontext()):
            q = logits(scaled, path, device, threads, cancel)
        if scaled is not planes:
            del scaled
        with (profile.stage(softmax_stage) if softmax_stage else nullcontext()):
            return _run_softmax_inplace(q, workers)

    if standard_single or standard_dual:
        p = _run_scale(1.0, None, 'logits.full', 'softmax.full')
        check(cancel)
        q = _run_scale(0.75, 'resize.0.75', 'logits.reduced', 'softmax.reduced') if standard_dual else None
    else:
        acc = None
        for scale in infer_scales:
            q = _run_scale(scale, None, None, None)
            if q.shape[-2:] != (h, w):
                up = np.empty((q.shape[0], q.shape[1], h, w), dtype=np.float32)
                for n in range(q.shape[1]):
                    check(cancel)
                    up[0, n] = cv2.resize(q[0, n], (w, h), interpolation=cv2.INTER_LINEAR)
                q = up
            acc = q if acc is None else (acc + q)
        p, q = acc / np.float32(len(infer_scales)), None
        check(cancel)

    n_layers = p.shape[1]
    sw = min(workers, max(1, (32 << 20) // max(1, h * w * 4)))
    scratch_workers = min(4, sw) if h * w <= 4096 else sw
    if q is not None:
        with profile.stage('upsample_combine'):
            def _upsample(n, scratch):
                cv2.resize(q[0, n], (w, h), dst=scratch, interpolation=cv2.INTER_LINEAR)
                p[0, n] += scratch
                p[:, n] *= np.float32(0.5)

            _run_layer_scratch(scratch_workers, n_layers, h, w, _upsample, lambda: check(cancel))
            del q

    if sigma:
        with profile.stage('gaussian'):
            ksize = (int(3 * sigma + 0.5) * 2 + 1,) * 2

            def _blur(n, scratch):
                cv2.GaussianBlur(p[0, n], ksize, sigma, dst=scratch, borderType=cv2.BORDER_REPLICATE)
                p[0, n] = scratch

            _run_layer_scratch(scratch_workers, n_layers, h, w, _blur, lambda: check(cancel))
            check(cancel)
            normalized = False
            kernels = (load_stackmff_kernels() if p.ndim == 4 and p.dtype == np.float32
                       and p.flags.c_contiguous and n_layers >= 1 and h >= 1 and w >= 1 else None)
            if kernels is not None:
                try:
                    parts = (min(workers, h, max(1, (h * w) // 4096))
                             if (workers > 1 and p.size >= 65536 and h >= 2 and h * w >= 8192) else 1)
                    run_neural_ranges(parts, h, lambda rng: kernels.normalize_probs_rows(p, rng[0], rng[1]))
                    normalized = True
                except StackMFFKernelUnavailable:
                    pass
            if not normalized:
                strip_rows = max(1, min(h, (1 << 20) // max(1, p.shape[0] * n_layers * w * p.itemsize)))

                def _norm_band(rng):
                    for top in range(rng[0], rng[1], strip_rows):
                        sub = p[:, :, top:min(rng[1], top + strip_rows), :]
                        sub /= sub.sum(axis=1, keepdims=True)

                run_neural_ranges(workers, h, _norm_band, parallel=workers > 1 and p.size >= 65536 and h >= 2)
    check(cancel)
    return p




def can_use_v4_gpu_direct(model_path, device):
    """True when StackMFF V4 can fuse directly in the native CUDA worker without CPU logit round-trips."""
    return (device == 'TORCH_CUDA' and bool(model_path)
            and _is_v4_checkpoint(os.path.abspath(model_path))
            and logits is _DEFAULT_LOGITS and _run_native is _DEFAULT_RUN_NATIVE
            and softmax_inplace is _DEFAULT_SOFTMAX_INPLACE
            and _run_softmax_inplace is _DEFAULT_RUN_SOFTMAX_INPLACE)


def _record_v4_direct_success(model, shape_p, device, threads, profile, *, worker=None):
    _record_inference_success(model, shape_p, device, threads, profile,
                              worker=worker, update_cuda_tile=True, locked=True)


def fuse_v4_native(frames, model_path, device, mode, sigma, should_cancel, *, want_focus=False, threads=1):
    """Execute StackMFF V4 end-to-end inside the native CUDA worker, or return None on fallback."""
    from core.inference_pack import pack_root
    from core.registration import RegistrationCancelled
    from core.resource_policy import ResourceLimitError
    from core.source_frames import resolve_frame
    from fusion_methods.inference_client import WorkerError, WorkerLost
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN, cancel, clamp_threads, run_neural_ranges

    cancel(should_cancel)
    if not can_use_v4_gpu_direct(model_path, device):
        return None
    model = os.path.abspath(model_path)
    n, (h, w) = len(frames), frames[0].shape[:2]
    c = frames[0].shape[2] if frames[0].ndim == 3 else 1
    if c not in (1, 3):
        return None
    shape_p = (n, h + (-h) % ATTENTION_PAD_ALIGN, w + (-w) % ATTENTION_PAD_ALIGN)
    if (model, shape_p, device) in _STATE.failed_v4_fuse_shapes or (model, shape_p, device) in _STATE.failed_shapes:
        return None
    dtypes = {np.dtype(f.dtype) for f in frames}
    target_dtype = (next(iter(dtypes)).type if len(dtypes) == 1
                    and next(iter(dtypes)).type in (np.uint8, np.uint16, np.float32) else np.float32)
    in_bytes = n * h * w * c * np.dtype(target_dtype).itemsize
    out_bytes = h * w * (c + int(bool(want_focus))) * 4
    if _memory_refusal(model, shape_p, device, 1) is not None:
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
        workers = clamp_threads(threads)
        all_nd = all(isinstance(f, np.ndarray) for f in frames)

        def _pack_frame(idx, dst):
            raw = frames[idx] if all_nd else resolve_frame(frames[idx], should_cancel=should_cancel)
            src = raw[:, :, None] if raw.ndim == 2 else raw
            if target_dtype is np.float32 and src.dtype == np.uint16:
                np.multiply(src, np.float32(255.0 / 65535.0), out=dst[idx], dtype=np.float32)
            else:
                np.copyto(dst[idx], src)

        def _fill(mapped_in):
            def _pack_range(rng):
                for i in range(rng[0], rng[1]):
                    cancel(should_cancel)
                    _pack_frame(i, mapped_in)

            run_neural_ranges(workers, n, _pack_range, parallel=workers > 1 and all_nd and n >= 4)

        with profile.stage('session.run'):
            fused, focus = worker.fuse_v4(
                device, model, None, pack_root() / 'engine-cache', mode=mode, sigma=sigma, bgr=True,
                want_focus=want_focus, should_cancel=should_cancel, shape=(n, h, w, c),
                dtype=target_dtype, fill_fn=_fill)
    except (RegistrationCancelled, FileNotFoundError):
        raise
    except _RuntimeResetError:
        return None
    except (WorkerLost, OSError) as exc:
        _handle_worker_lost(exc, worker, gen)
        return None
    except (ResourceLimitError, WorkerError) as exc:
        _record_fallback(device, shape_p, str(exc))
        _STATE.failed_v4_fuse_shapes[(model, shape_p, device)] = str(exc)
        return None

    _record_v4_direct_success(model, shape_p, device, threads, profile, worker=worker)
    cancel(should_cancel)
    return fused, focus


_LEGACY_STATE_ATTRS = {
    '_ACTUAL_CHECKPOINT': 'actual_checkpoint', '_ACTUAL_DEVICE': 'actual_device',
    '_ADAPTER_NAME': 'adapter_name', '_AVAILABLE_PROVIDERS': 'available_providers',
    '_BORROWED_V4_CUDA': 'borrowed_v4_cuda', '_CPU_FALLBACK_CALLBACK': 'cpu_fallback_callback',
    '_DEVICE': 'device', '_DIRECTML_ADAPTER_INDEX': 'directml_adapter_index',
    '_FAILED_SHAPES': 'failed_shapes', '_FAILED_V4_FUSE_SHAPES': 'failed_v4_fuse_shapes',
    '_FALLBACK_CPU': 'fallback_cpu', '_FALLBACK_REASONS': 'fallback_reasons',
    '_HARDWARE_ADAPTERS': 'hardware_adapters', '_IDLE_V4_CUDA': 'idle_v4_cuda',
    '_JOB_ACCELERATOR': 'job_accelerator', '_JOB_DEVICES': 'job_devices',
    '_JOB_PACK': 'job_pack', '_JOB_RAM_LIMIT': 'job_ram_limit',
    '_JOB_RETRY_BLOCK': 'job_retry_block', '_JOB_VRAM_LIMIT': 'job_vram_limit',
    '_NEURAL_POOL': 'neural_pool', '_NEURAL_POOL_WORKERS': 'neural_pool_workers',
    '_PACK': 'pack', '_PROBE_ERRORS': 'probe_errors', '_SESSIONS': 'sessions',
    '_TRACED': 'traced', '_UNADMITTED': 'unadmitted', '_V4_CUDA_CANCEL': 'v4_cuda_cancel',
    '_WORKER': 'worker', '_WORKER_CUDA_TILE': 'worker_cuda_tile', '_WORKER_FAILURE': 'worker_failure',
}


def _make_state_property(field_name: str) -> property:
    return property(lambda _mod: getattr(_STATE, field_name),
                    lambda _mod, value: setattr(_STATE, field_name, value))


class _NeuralRuntimeModule(types.ModuleType):
    """Preserve module-level attribute reads and monkeypatches backed by _STATE."""


for _legacy_attr, _state_field in _LEGACY_STATE_ATTRS.items():
    setattr(_NeuralRuntimeModule, _legacy_attr, _make_state_property(_state_field))

sys.modules[__name__].__class__ = _NeuralRuntimeModule


def _bind_session_symbols():
    """Function-nested back-edge; the arch cycle graph counts only top-level imports."""
    from fusion_methods import _neural_sessions as _sessions
    globals().update({name: getattr(_sessions, name) for name in (
        '_CpuSession', '_ProfiledSession', '_acquire_native_worker', '_admit_native_pack',
        '_clear_sessions', '_create_ort_session', '_describe_session', '_driver_adapter_name',
        '_finish_evicted', '_finish_traced_session', '_handle_worker_lost', '_is_v4_checkpoint',
        '_log_session_failure', '_lookup_session', '_mark_cpu_fallback', '_matches_v4_digest',
        '_memory_refusal', '_pop_excess_sessions_locked', '_provider', '_record_fallback',
        '_run_native', '_run_ort', '_session', '_session_key',
        '_worker_covers_cuda_tile', 'apply_inference_budget', 'candidate_devices', 'estimate_inference_bytes',
        'estimate_linear_device_bytes', 'estimate_linear_inference_bytes', 'finish_operator_traces', 'operator_trace_directory',
        'prefer_v4_device', 'refresh_accelerator_pack', 'resolve_device', 'resolve_job_device',
        'resolve_ort_device',
    )})


_bind_session_symbols()

# Snapshot aliases for the can_use_v4_gpu_direct guard; evaluated after the bind above.
_DEFAULT_LOGITS = logits
_DEFAULT_RUN_NATIVE = _run_native
