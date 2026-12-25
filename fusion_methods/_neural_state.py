"""Process-wide neural runtime state: provider tables, locks and shared mutable state.

Pure leaf module (stdlib and logging only): neither fusion_methods.neural_runtime nor
fusion_methods._neural_sessions may be imported here, so every module can share _STATE
and the provider tables without a top-level import cycle.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import threading
from typing import Any

from utils.logging_setup import get_logger

_LOG = get_logger('fusion_methods.neural_runtime')
_LOCK = threading.RLock()
_NEURAL_POOL_LOCK = threading.Lock()
_IN_NEURAL_WORKER = threading.local()

_PROVIDER = {
    'CPU': 'CPUExecutionProvider', 'OPENCL': 'OpenCLNative', 'DIRECTML': 'DmlExecutionProvider',
    'CUDA': 'CUDAExecutionProvider', 'ROCM': 'ROCMExecutionProvider',
    'OPENVINO': 'OpenVINOExecutionProvider', 'COREML': 'CoreMLExecutionProvider',
}
_BUILTIN_GPU_ORDER = ('OPENCL',)
_ORT_ORDER = ('CUDA', 'ROCM', 'DIRECTML', 'OPENVINO', 'COREML')
_NVIDIA_NATIVE = ('TENSORRT', 'TORCH_CUDA')
_NATIVE_ORDER = (*_NVIDIA_NATIVE, 'TORCH_MPS')
_NATIVE_TORCH = ('TORCH_CUDA', 'TORCH_MPS')
VRAM_GATED_KINDS = ('OPENCL', 'DIRECTML', 'CUDA', 'ROCM', 'OPENVINO', 'TENSORRT', 'TORCH_CUDA')
UNIFIED_MEMORY_KINDS = ('COREML', 'TORCH_MPS')
OPERATOR_PROFILE_ENV = 'OPENFOCUS_ORT_OPERATOR_PROFILE'
OPERATOR_PROFILE_DIR_ENV = 'OPENFOCUS_ORT_PROFILE_DIR'


class _RuntimeResetError(RuntimeError):
    """Raised when runtime state resets concurrently during worker startup."""


@dataclass
class RuntimeState:
    """Mutable runtime state for neural inference backend selection and lifecycle."""

    sessions: OrderedDict = field(default_factory=OrderedDict)
    traced: dict = field(default_factory=dict)
    native_opencl: object = None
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
    neural_pool: Any = None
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

    def reset(self, *, finish_traced=None) -> None:
        """Atomically reset all mutable runtime state and retire active workers and pools.

        finish_traced(key, session) is invoked for every traced session retired here.
        """
        with _LOCK:
            self.generation += 1
            worker, idle = self.worker, self.idle_v4_cuda
            traced_items = list(self.traced.items())
            self.sessions.clear()
            self.traced.clear()
            self._clear_job_state()
            for attr in ('native_opencl', 'pack', 'worker', 'worker_cuda_tile', 'idle_v4_cuda',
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
            if finish_traced is not None:
                finish_traced(key, session)
        for target in (worker, idle[0] if isinstance(idle, (tuple, list)) and idle else idle):
            close_fn = getattr(target, 'close', None)
            if callable(close_fn):
                close_fn()
        if pool is not None:
            pool.shutdown(wait=False)


def collect_neural_futures(first_item, fn, futures):
    """Run first_item inline, join futures, and cancel queued work on first failure."""
    results = [None] * (len(futures) + 1)
    first_exc = None
    try:
        results[0] = fn(first_item)
    except BaseException as exc:
        first_exc = exc
        for fut in futures:
            fut.cancel()
    finally:
        for i, fut in enumerate(futures, 1):
            if first_exc is not None and fut.cancelled():
                continue
            try:
                results[i] = fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
                    for pending in futures[i:]:
                        pending.cancel()
        if first_exc is not None:
            raise first_exc
    return results


_STATE = RuntimeState()

__all__ = [
    'collect_neural_futures',
    '_BUILTIN_GPU_ORDER', '_IN_NEURAL_WORKER', '_LOCK', '_LOG', '_NATIVE_ORDER', '_NATIVE_TORCH',
    '_NEURAL_POOL_LOCK', '_NVIDIA_NATIVE', '_ORT_ORDER', '_PROVIDER',
    '_RuntimeResetError', '_STATE', 'OPERATOR_PROFILE_DIR_ENV', 'OPERATOR_PROFILE_ENV',
    'RuntimeState', 'UNIFIED_MEMORY_KINDS', 'VRAM_GATED_KINDS',
]