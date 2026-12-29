"""Session construction, device resolution and native-worker dispatch for StackMFF.

Extracted from fusion_methods/neural_runtime.py; every symbol is re-exported there.
"""
import atexit
from functools import lru_cache
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
import uuid

import numpy as np

from core.models.attention_workspace import (
    V4_ONNX_SHA256, V4_ONNX_SIZE, released_attention_workspace_bytes, v4_torch_workspace_bytes,
)
from fusion_methods._neural_state import (
    OPERATOR_PROFILE_DIR_ENV, OPERATOR_PROFILE_ENV, VRAM_GATED_KINDS,
    _BUILTIN_GPU_ORDER, _LOCK, _LOG, _NATIVE_ORDER, _NATIVE_TORCH, _NVIDIA_NATIVE, _ORT_ORDER, _PROVIDER,
    _RuntimeResetError, _STATE,
)
from utils.performance_profile import current as _profile

def _bind_runtime_symbols():
    """Function-nested back-edge; the arch cycle graph counts only top-level imports."""
    from fusion_methods import neural_runtime as _runtime_module
    global _runtime
    _runtime = _runtime_module
    global _checkout_v4_cuda_worker, _memory_unreadable, _record_admission, _vram_snapshot
    global _vram_unknown, _worker_command_for_device, display_name, finish_inference_job
    global is_accelerator, native_startup_bytes
    _checkout_v4_cuda_worker = _runtime._checkout_v4_cuda_worker
    _memory_unreadable = _runtime._memory_unreadable
    _record_admission = _runtime._record_admission
    _vram_snapshot = _runtime._vram_snapshot
    _vram_unknown = _runtime._vram_unknown
    _worker_command_for_device = _runtime._worker_command_for_device
    display_name = _runtime.display_name
    finish_inference_job = _runtime.finish_inference_job
    is_accelerator = _runtime.is_accelerator
    native_startup_bytes = _runtime.native_startup_bytes


_bind_runtime_symbols()

def _driver_adapter_name(kind, index):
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
        self.session, self.device = session, device
        self.actual_device = None
        self._profiling = True

    def _finish_profile(self, inspect):
        self._profiling = False
        profile = self.session.end_profiling()
        try:
            if not inspect:
                return None
            with open(profile, encoding='utf-8') as stream:
                providers = {event.get('args', {}).get('provider') for event in json.load(stream)}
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
    """A CPU session that releases its arena's unused memory after each run."""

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


def _native_stackmff_disabled() -> bool:
    return os.environ.get('OPENFOCUS_DISABLE_NATIVE_STACKMFF') == '1'


def _load_native_stackmff():
    if _native_stackmff_disabled():
        return None
    try:
        from core import _openfocus_native as native
        if hasattr(native, 'stackmff_native_logits'):
            return native
    except (ImportError, OSError):
        pass
    return None


def _native_stackmff_logits_fn():
    native = _load_native_stackmff()
    return getattr(native, 'stackmff_native_logits', None) if native is not None else None


def _probe_native_opencl():
    """Probe the built-in zero-dependency OpenCL GPU engine once per runtime generation."""
    if _native_stackmff_disabled():
        return None
    with _LOCK:
        cached = _STATE.native_opencl
        if cached is not None:
            return cached
        native = _load_native_stackmff()
        if native is None:
            _STATE.native_opencl = (False, '', 0)
            return _STATE.native_opencl
        try:
            info = native.stackmff_native_info()
            avail = bool(info.get('gpu_available'))
            name = str(info.get('gpu_name') or '').strip()
            vram = int(info.get('gpu_vram_bytes') or 0)
        except Exception:
            _LOG.debug('Built-in OpenCL StackMFF probe failed', exc_info=True)
            avail, name, vram = False, '', 0
        _STATE.native_opencl = (avail, name, vram)
        if avail:
            if _memory_unreadable('OPENCL'):
                _STATE.unadmitted = 'OPENCL'
            _runtime.log_action('neural_native_opencl_selected', adapter=name or None, vram_bytes=vram)
        return _STATE.native_opencl


def _native_arch(path: str) -> str:
    native = _load_native_stackmff()
    if native is None or not path:
        return ''
    try:
        return str(native.stackmff_detect_arch(os.path.abspath(path)) or '')
    except (OSError, RuntimeError, ValueError, AttributeError):
        _LOG.debug('Built-in StackMFF architecture detection failed for %s', path, exc_info=True)
        return ''


def resolve_device(use_gpu):
    if not use_gpu:
        return 'CPU'
    pack = _STATE.pack
    if pack is None:
        engines = _runtime.refresh_accelerator_pack()
        if engines is None:
            engines = _STATE.pack[0] if _STATE.pack else ()
    else:
        engines = pack[0]
    if engines:
        return engines[0]
    native_cl = _probe_native_opencl()
    if native_cl and native_cl[0]:
        with _LOCK:
            _STATE.device = 'OPENCL'
        return 'OPENCL'
    if _native_stackmff_logits_fn() is not None:
        with _LOCK:
            _STATE.device = 'CPU'
        return 'CPU'
    return resolve_ort_device()


def _create_ort_session(ort, path, shape, kind, threads, adapter_index=0,
                        *, profile_prefix=None, probe=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1 if probe else max(1, int(threads or 1))
    if not probe:
        if kind == 'CPU':
            options.enable_mem_reuse = False
        else:
            options.enable_cpu_mem_arena = False
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = profile_prefix
    for name, value in zip(('layers', 'height', 'width'), shape):
        options.add_free_dimension_override_by_name(name, int(value))
    if kind == 'DIRECTML':
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    providers = ([_provider(kind, adapter_index), 'CPUExecutionProvider']
                 if kind != 'CPU' else ['CPUExecutionProvider'])
    session = ort.InferenceSession(path, sess_options=options, providers=providers)
    session.disable_fallback()
    return session, options


def resolve_ort_device():
    """Probe the compact-runtime provider independently of native pack eligibility."""
    with _LOCK:
        if _STATE.device is None:
            _STATE.unadmitted = None
            _STATE.adapter_name = ''
            try:
                import onnxruntime as ort
            except (ImportError, OSError):
                _STATE.available_providers = ()
                _STATE.hardware_adapters = ()
                _STATE.probe_errors = ()
                _STATE.device = 'CPU'
                _LOG.debug('ONNX Runtime is unavailable; falling back to CPU', exc_info=True)
                return _STATE.device
            from core.resource_policy import directml_adapters
            from utils.weights import weights_path

            available = ort.get_available_providers()
            _STATE.available_providers = tuple(available)
            _STATE.hardware_adapters = tuple(directml_adapters())
            errors = []
            _runtime.log_action('neural_provider_probe', providers=available, hardware=_STATE.hardware_adapters)
            device, chosen_adapter = 'CPU', 0
            for kind in _ORT_ORDER:
                if _PROVIDER[kind] not in available:
                    continue
                candidates = ((_STATE.hardware_adapters or [(0, '', 0, 0)])
                              if kind == 'DIRECTML' else [(0, '', 0, 0)])
                for adapter_index, adapter_name, _vendor, _memory in candidates:
                    try:
                        prefix = os.path.join(tempfile.gettempdir(), 'openfocus-ort-' + uuid.uuid4().hex)
                        raw_sess, _ = _create_ort_session(
                            ort, weights_path('stackmff_v3_final.onnx'), (2, 64, 64),
                            kind, 1, adapter_index, profile_prefix=prefix, probe=True)
                        session = _ProfiledSession(raw_sess, kind)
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
                        device, chosen_adapter = kind, adapter_index
                        break
                    except Exception as error:
                        errors.append(f'{kind} adapter {adapter_index}: {type(error).__name__}: {error}')
                        _LOG.warning('%s provider probe failed for adapter %s', kind, adapter_index, exc_info=True)
                if device != 'CPU':
                    break
            _STATE.device = device
            _STATE.probe_errors = tuple(errors)
            _runtime.log_action('neural_provider_selected', provider=_PROVIDER[device],
                       adapter=_STATE.adapter_name or None,
                       adapter_index=chosen_adapter if is_accelerator(device) else None,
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
        return _matches_v4_digest(os.path.abspath(path),
                                  (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns))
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
        if kind == 'CPU':
            if _native_stackmff_logits_fn() is not None:
                # Native C++17 V4 streams one frame at a time: input/output planes plus O(1) state.
                return int(n * pixels * 8) + int(pixels * 256) + (32 << 20)
            return n * pixels * 640 + (4 << 20)
        if kind == 'OPENCL':
            return n * pixels * 8 + (4 << 20)
        if kind == 'TORCH_CUDA':
            return n * pixels * 8 + (4 << 20)
        if kind == 'TORCH_MPS':
            return v4_torch_workspace_bytes(n, hp, wp, mixed_precision=False) + n * pixels * 8
        attention = (pixels // 16) * 48 * 4 * (n + 6)
        return int(n * pixels * 3 * 4 * (feature_base + 4)) + attention + n * pixels * 4 * 4 + (4 << 20)
    if kind == 'OPENCL':
        # Chunked Flash-Window-Attention OpenCL engine: feature map [N, h, w, 48] + bounded ~350 MiB temp.
        return int(n * (pixels // 16) * 48 * 4 * 5 // 4) + (64 << 20)
    attention = (released_attention_workspace_bytes(n, hp, wp) if kind in _NATIVE_TORCH
                 else (pixels // 16) * 3 * 4 * (n * 64 + n * n))
    if kind == 'TENSORRT':
        from core.inference_tensorrt import workspace_bytes
        workspace = workspace_bytes(n, hp, wp)
    return int(n * pixels * 3 * 4 * (feature_base + 4)) + attention + n * pixels * 4 * 6 + (4 << 20) + workspace


def estimate_linear_inference_bytes(n, h, w, kind):
    """Estimate inference working set for O(N) StreamFocusNet graphs."""
    return estimate_inference_bytes(n, h, w, kind, linear_layers=True)


def estimate_linear_device_bytes(n, h, w, kind):
    """Estimate the full device working set of a V4 inference."""
    hp, wp = h + (-h) % 64, w + (-w) % 64
    if kind == 'OPENCL':
        # Bounded streaming OpenCL V4: FP16 feature cache is automatically disabled when VRAM is tight,
        # so minimum required device memory is O(chunk * hp * wp).
        chunk = min(n, 8 if hp * wp <= 512 * 512 else (4 if hp * wp <= 1024 * 1024 else 2))
        return chunk * hp * wp * 96 + hp * wp * 64 + (64 << 20)
    if kind == 'TORCH_CUDA':
        return v4_torch_workspace_bytes(n, hp, wp, mixed_precision=True)
    if kind == 'DIRECTML':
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
        _LOG.warning('ONNX Runtime operator traces disabled: cannot use %s', directory, exc_info=True)
        return None
    return directory


def _finish_traced_session(key, session):
    if session is None:
        return
    try:
        path = session.end_profiling()
        _runtime.log_action('ort_operator_trace', file=os.path.basename(path) if path else None,
                   shape=list(key[3]), threads=key[6])
    except Exception:
        _LOG.warning('Could not finish an ONNX Runtime operator trace\n%s', traceback.format_exc())


def finish_operator_traces():
    """End every open operator trace so ORT writes its file."""
    with _LOCK:
        traced_items = list(_STATE.traced.items())
        _STATE.traced.clear()
    for key, session in traced_items:
        _finish_traced_session(key, session)


atexit.register(finish_operator_traces)


def _describe_session(key):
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
    native = _load_native_stackmff()
    if native is not None and hasattr(native, 'stackmff_release_gpu_cache'):
        try:
            native.stackmff_release_gpu_cache()
        except Exception:
            _LOG.debug('Could not release built-in StackMFF GPU cache', exc_info=True)


def _lookup_session(key):
    with _LOCK:
        cached = _STATE.sessions.get(key)
        if cached is not None:
            _STATE.sessions.move_to_end(key)
        return cached, _STATE.generation


def _pop_excess_sessions_locked(exclude_key=None):
    evicted = []
    while len(_STATE.sessions) >= 2 and (exclude_key is None or exclude_key not in _STATE.sessions):
        evicted_key, evicted_sess = _STATE.sessions.popitem(last=False)
        evicted.append((evicted_key, evicted_sess, _STATE.traced.pop(evicted_key, None)))
    return evicted


def _finish_evicted(evicted, *, log_shape=None, profile=None):
    while evicted:
        evicted_key, evicted_sess, evicted_traced = evicted.pop(0)
        _finish_traced_session(evicted_key, evicted_traced)
        del evicted_sess, evicted_traced
        if log_shape is not None:
            _LOG.debug('Neural session evicted shape=%s device=%s threads=%s for shape=%s',
                       evicted_key[3], evicted_key[4], evicted_key[6], log_shape)
        if profile is not None and profile.enabled:
            profile.session_evicted(_describe_session(evicted_key))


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
    with _LOCK:
        evicted = _pop_excess_sessions_locked()
    _finish_evicted(evicted, log_shape=shape, profile=profile)

    trace_directory = _runtime.operator_trace_directory() if device == 'CPU' else None
    prefix = None
    if device != 'CPU':
        prefix = os.path.join(tempfile.gettempdir(), 'openfocus-ort-' + uuid.uuid4().hex)
    elif trace_directory is not None:
        prefix = os.path.join(
            trace_directory,
            f"openfocus-ort-{'x'.join(str(int(v)) for v in shape)}-t{max(1, int(threads or 1))}-{uuid.uuid4().hex[:8]}")
    constructed = time.perf_counter_ns() if profile.enabled else 0
    session, options = _create_ort_session(
        ort, path, shape, device, threads, adapter if device == 'DIRECTML' else 0,
        profile_prefix=prefix, probe=False)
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
    _runtime.log_action('neural_session', checkpoint=os.path.basename(path), checkpoint_sha256=digest.hexdigest(),
               provider=_PROVIDER[device], adapter=display_name(device), adapter_index=adapter,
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
    with _LOCK:
        if _STATE.generation == gen:
            extra_evicted = _pop_excess_sessions_locked(exclude_key=key)
            if raw_traced is not None:
                old_traced = _STATE.traced.pop(key, None)
                if old_traced is not None:
                    extra_evicted.append((key, None, old_traced))
                _STATE.traced[key] = raw_traced
            _STATE.sessions[key] = session
            _STATE.sessions.move_to_end(key)
        else:
            extra_evicted = [(key, None, raw_traced)] if raw_traced is not None else []
    _finish_evicted(extra_evicted)
    return session


def _log_session_failure(shape, session, device):
    try:
        from utils.memory import failure_memory_snapshot
        details = failure_memory_snapshot()
        details['shape'] = [int(value) for value in shape]
        if device in _PROVIDER:
            details['requested_provider'] = _PROVIDER[device]
        actual = 'CPU' if session is not None and device == 'CPU' else getattr(session, 'actual_device', None)
        if actual in _PROVIDER:
            details['provider'] = _PROVIDER[actual]
        _runtime.log_action('neural_session_failure', **details)
    except Exception:
        _LOG.debug('Could not log neural session failure', exc_info=True)


def _mark_cpu_fallback():
    if _STATE.fallback_cpu:
        return
    _STATE.fallback_cpu = True
    reasons = tuple(_STATE.fallback_reasons)
    _runtime.log_action('neural_cpu_fallback', reasons=reasons)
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
    if device in _BUILTIN_GPU_ORDER:
        yield device
        device = resolve_ort_device() if probe_ort else _STATE.device
    if device in _NATIVE_ORDER:
        pack = _STATE.job_pack if _STATE.job_pack is not None else _STATE.pack
        yield device
        if pack:
            yield from (kind for kind in _NATIVE_ORDER[_NATIVE_ORDER.index(device) + 1:] if kind in pack[0])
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
    device = _runtime.resolve_device(use_gpu)
    if linear_layers:
        device = prefer_v4_device(device, model_path)
    if device == 'CPU' and use_gpu:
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
    return model == path and layers == shape[0] and shape[1] <= height and shape[2] <= width


def _memory_refusal(path, shape, device, threads, *, reclaim=True):
    linear_layers = _is_v4_checkpoint(path)
    n, hp, wp = shape
    streamed_cuda = linear_layers and device == 'TORCH_CUDA'
    if device == 'TORCH_MPS' or streamed_cuda:
        from core.resource_policy import probe_memory, ram_ceiling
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
    required = (estimate_linear_device_bytes(*shape, device) if linear_layers
                else estimate_inference_bytes(*shape, device) + n * hp * wp * 24)
    pool = 'TORCH_CUDA' if device in _NVIDIA_NATIVE else device
    limit = _STATE.job_vram_limit[1] if (_STATE.job_vram_limit is not None and _STATE.job_vram_limit[0] == pool) else None
    if limit is not None and required > limit:
        return f'GPU memory plan budget {limit} bytes, requires {required}'
    if device == 'TORCH_CUDA' and _worker_covers_cuda_tile(path, shape):
        return None
    snapshot = _runtime._vram_snapshot(device)
    if reclaim and (_vram_unknown(snapshot) or required > vram_budget(snapshot)) and (_STATE.sessions or _STATE.worker):
        _clear_sessions()
        finish_inference_job()
        snapshot = _runtime._vram_snapshot(device)
    _record_admission(device, snapshot)
    if _vram_unknown(snapshot):
        return 'free GPU memory could not be read'
    budget = min(vram_budget(snapshot), limit) if limit is not None else vram_budget(snapshot)
    if required > budget:
        return f'GPU memory budget {budget} bytes, requires {required}'
    return None


def _run_native_builtin(planes, path, device, threads, should_cancel, profile):
    from fusion_methods.neural_common import cancel
    native = _load_native_stackmff()
    if native is None:
        raise RuntimeError('Built-in native StackMFF engine is unavailable')
    cancel(should_cancel)
    use_gpu = device == 'OPENCL'
    with profile.stage('session.run'):
        result, actual = native.stackmff_native_logits(
            planes, os.path.abspath(path), use_gpu=use_gpu, num_threads=max(1, int(threads or 1)))
    cancel(should_cancel)
    return result, str(actual or device)


def _run_logits_for_device(planes, path, model, device, threads, should_cancel, profile, *, allow_builtin_cpu):
    if device in _BUILTIN_GPU_ORDER:
        if not _native_arch(model):
            raise RuntimeError('Checkpoint architecture is not supported by built-in OpenCL engine')
        return _run_native_builtin(planes, model, device, threads, should_cancel, profile)
    if device in _NATIVE_ORDER:
        return _runtime._run_native(planes, model, device, should_cancel, profile)
    if allow_builtin_cpu and device == 'CPU' and operator_trace_directory() is None and _native_arch(model):
        return _run_native_builtin(planes, model, 'CPU', threads, should_cancel, profile)
    return _runtime._run_ort(planes, path, device, threads, should_cancel, profile)


def _run_ort(planes, path, device, threads, should_cancel, profile):
    from core.registration import RegistrationCancelled
    from fusion_methods.neural_common import cancel
    session = None
    try:
        with profile.stage('session.acquire'):
            session = _runtime._session(path, planes.shape[1:], device, threads)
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
    from fusion_methods.inference_client import WorkerLost
    for attempt in range(2):
        with _LOCK:
            gen = _STATE.generation
            pack = _STATE.job_pack if _STATE.job_pack is not None else _STATE.pack
        if pack is not None or attempt == 1:
            break
        _runtime.refresh_accelerator_pack()
    if not pack or not pack[1]:
        raise WorkerLost('Optional accelerator pack is unavailable')
    return gen, pack


def _acquire_native_worker(path, device, host_bytes, shape, should_cancel, profile):
    from fusion_methods.inference_client import Worker, WorkerError, WorkerLost
    with _LOCK:
        if _STATE.worker_failure:
            raise WorkerLost(_STATE.worker_failure)
    gen, job_pack = _runtime._admit_native_pack()
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    while True:
        with _LOCK:
            need_checkout = (_STATE.generation == gen and _STATE.v4_cuda_cancel is not None
                             and _STATE.idle_v4_cuda is not None and device == 'TORCH_CUDA'
                             and _STATE.worker is None)
        if need_checkout:
            _checkout_v4_cuda_worker()
        with _LOCK:
            if _STATE.generation != gen:
                worker, re_admit = None, True
            else:
                re_admit = False
                worker = _STATE.worker
                if worker is not None:
                    if _STATE.job_pack is None:
                        _STATE.job_pack = _STATE.pack if _STATE.pack is not None else job_pack
                elif _STATE.job_pack is not None:
                    job_pack = _STATE.job_pack
                elif _STATE.pack is None:
                    re_admit = True
                elif not _STATE.pack[1]:
                    raise WorkerLost('Optional accelerator pack is unavailable')
                else:
                    job_pack = _STATE.job_pack = _STATE.pack
            ram_limit = _STATE.job_ram_limit
        if re_admit:
            gen, job_pack = _runtime._admit_native_pack()
            continue
        if worker is not None:
            if device == 'TENSORRT' and device not in worker.backends:
                finish_inference_job()
                continue
            break
        if device in VRAM_GATED_KINDS:
            from core.resource_policy import require_memory
            require_memory(native_startup_bytes(device) + int(host_bytes), None, ram_limit)
        worker = Worker(_worker_command_for_device(job_pack, device), should_cancel)
        published = False
        with _LOCK:
            if (_STATE.generation == gen and _STATE.worker is None
                    and (_STATE.job_pack == job_pack or (_STATE.job_pack is None and _STATE.pack == job_pack))):
                _STATE.worker, _STATE.job_pack, published = worker, job_pack, True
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


def _handle_worker_lost(exc, worker, gen):
    message = str(exc)
    with _LOCK:
        owns_worker = worker is not None and _STATE.worker is worker
        same_gen = _STATE.generation == gen
        if owns_worker or same_gen:
            _STATE.worker_failure = message
    if owns_worker or same_gen:
        finish_inference_job()
    return message


def _run_native(planes, path, device, should_cancel, profile):
    from core.inference_pack import pack_root
    from fusion_methods.inference_client import WorkerLost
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
        raise WorkerLost(_handle_worker_lost(exc, worker, gen)) from None


def _record_fallback(device, shape, reason):
    message = f'{device} {tuple(shape)}: {reason}'
    if message not in _STATE.fallback_reasons:
        _STATE.fallback_reasons.append(message)
        _LOG.warning('Neural fallback: %s', message)


_RUNTIME_EXPORTS = (
    '_CpuSession', '_ProfiledSession', '_acquire_native_worker', '_admit_native_pack',
    '_clear_sessions', '_create_ort_session', '_describe_session', '_driver_adapter_name',
    '_finish_evicted', '_finish_traced_session', '_handle_worker_lost', '_is_v4_checkpoint',
    '_load_native_stackmff', '_log_session_failure', '_lookup_session', '_mark_cpu_fallback',
    '_matches_v4_digest', '_memory_refusal', '_native_arch', '_native_stackmff_disabled',
    '_native_stackmff_logits_fn',
    '_pop_excess_sessions_locked', '_probe_native_opencl', '_provider', '_record_fallback',
    '_run_logits_for_device', '_run_native', '_run_native_builtin', '_run_ort', '_session', '_session_key',
    '_worker_covers_cuda_tile', 'apply_inference_budget', 'candidate_devices', 'estimate_inference_bytes',
    'estimate_linear_device_bytes', 'estimate_linear_inference_bytes', 'finish_operator_traces',
    'operator_trace_directory', 'prefer_v4_device', 'refresh_accelerator_pack', 'resolve_device',
    'resolve_job_device', 'resolve_ort_device',
)
