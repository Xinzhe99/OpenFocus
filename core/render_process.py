"""One crash-isolated process per GUI render, using the existing pipeline."""
from __future__ import annotations

import atexit
from contextlib import nullcontext
import gc
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback


from core import frame_storage as storage
from core.algorithms import (
    get_fusion, get_registration, register_fusion,
    register_registration,
)
from core.frame_transport import (
    FrameDecoder, FrameEncoder,
    unwrap_source_request,
)
from core.registration import RegistrationCancelled
from core.resource_policy import (
    _ADMISSION_BYTE_FIELDS, _ADMISSION_BYTES_LIMIT, ResourceLimitError,
    heavy_job, process_budget,
)
from core.resource_policy import make_process_budget  # noqa: F401
from core._render_runner import HeadlessRenderJob
from core.workers import _render_error_category
from locales import trans
from utils.logging_setup import get_logger, log_action  # noqa: F401
from utils.report_bundle import _MAX_FRAMES, safe_exception

logger = get_logger(__name__)
_CANCEL_GRACE_SECONDS = 3.0
_V4_CUDA_IDLE_SECONDS = 120.0
_LIVE_PREVIEW_EDGE = 512
_PREVIEW_RGB_MODE = 3  # mirrors fusion_live_preview.PREVIEW_MODE_RGB
_ERROR_STATE_FIELDS = (
    'alignment_reused', 'alignment_computed', 'alignment_report',
    'alignment_report_provenance', 'performance_report',
)
_SUCCESS_STATE_FIELDS = (
    *_ERROR_STATE_FIELDS, 'prepared_cache', 'rendered_depth', 'fusion_details',
    'registration_details', 'defect_repair', 'render_timings', 'cache_aligned_images',
)
_RENDER_STAGES = ('prepare', 'align', 'fuse', 'mask', 'finish', 'finalize', 'publish')
_ERROR_CATEGORIES = ('resource_limit', 'memory', 'os', 'value', 'runtime', 'other')
_ERROR_ORIGINS = ('child_worker', 'child_setup_or_transfer')
_CHILD_EXIT_ORIGIN = 'child_exit'
_RENDER_SOURCE_FILES = tuple(Path(__file__).with_name(f'{name}.py') for name in (
    'render_process', 'frame_transport', 'source_frames', 'frame_storage',
    'frame_resolution_cache', 'workers', '_render_runner', 'registration', 'resource_policy',
    'algorithms', 'multi_focus_fusion', 'render_context',
    'fusion_live_preview', '_perspective_gpu',
))


def _windows_source_run():
    return sys.platform == 'win32' and not getattr(sys, 'frozen', False)


def _render_source_revision():
    digest = sha256()
    try:
        for path in _RENDER_SOURCE_FILES:
            digest.update(sha256(path.read_bytes()).digest())
    except OSError:
        return None
    return digest.digest()


_LOADED_SOURCE_REVISION = _render_source_revision() if _windows_source_run() else None


def _current_source_revision():
    if not _windows_source_run():
        return None, True
    rev = _LOADED_SOURCE_REVISION
    return rev, (rev is not None and _render_source_revision() == rev)


def _exit_reason(code):
    if os.name == 'nt' and code is not None and (code < 0 or code > 0x7fffffff):
        return f'NTSTATUS 0x{code & 0xffffffff:08X}'
    if code is not None and code < 0:
        number = -code
        try:
            name = signal.Signals(number).name
        except ValueError:
            name = str(number)
        return f'{name} ({signal.strsignal(number)})'
    return f'exit code {code}'


def _bounded_exit_code(code):
    if type(code) is not int or code < -(2**31):
        return None
    if os.name == 'nt':
        return code & 0xffffffff if code < 2**32 else None
    return code if code < 2**31 else None


def _error_kind(exc):
    cls = type(exc)
    name = getattr(cls, '__name__', '') or ''
    module = getattr(cls, '__module__', '') or ''
    qualified = f'{module}.{name}'
    return qualified if module and module != 'builtins' and len(qualified) <= 64 else name


def _error_cause(exc):
    cause = getattr(exc, '__cause__', None)
    if not isinstance(cause, BaseException) or cause is exc:
        return None
    out = {'kind': _error_kind(cause)}
    code = getattr(cause, 'code', None)
    if type(code) is int and -(2**31) <= code < 2**31:
        out['code'] = code
    return out


def _capture_error_details(exc):
    details = {}
    if isinstance(exc, ResourceLimitError):
        if (admission := _validated_admission(exc.admission)) is not None:
            details['admission'] = admission
    try:
        frames = ((frame.f_code.co_filename, line, frame.f_code.co_name)
                  for frame, line in traceback.walk_tb(exc.__traceback__))
        error = safe_exception(_error_kind(exc), frames, message=str(exc), cause=_error_cause(exc))
        if error['stack_lines']:
            details['error'] = error
    except Exception:
        logger.debug('Error detail extraction failed', exc_info=True)
    return details


def _validated_error(error):
    if type(error) is not dict:
        return None
    kind, lines, stack = error.get('kind'), error.get('stack_lines'), error.get('stack', [])
    if (type(kind) is not str or len(kind) > 64 or type(lines) is not list
            or not 0 < len(lines) <= _MAX_FRAMES
            or any(type(line) is not int or not 0 < line < 10**9 for line in lines)
            or type(stack) is not list or len(stack) > len(lines)):
        return None
    frames, remaining = [], iter(lines)
    for frame in stack:
        if type(frame) is not dict:
            return None
        file, line, function = frame.get('file'), frame.get('line'), frame.get('function')
        if (type(file) is not str or len(file) > 64 or type(function) is not str
                or len(function) > 64 or type(line) is not int or line not in remaining):
            return None
        frames.append((file, line, function))
    safe = safe_exception(kind, frames, message=error.get('message', ''), cause=error.get('cause'))
    if safe['kind'] != kind or safe.get('stack', []) != stack:
        return None
    safe['stack_lines'] = list(lines)
    return safe


def _validated_admission(admission):
    if type(admission) is not dict:
        return None
    status = admission.get('resource_status')
    if type(status) is not str or status not in ('unknown', 'insufficient'):
        return None
    safe = {'resource_status': status}
    for name in _ADMISSION_BYTE_FIELDS:
        value = admission.get(name)
        if type(value) is int and 0 <= value <= _ADMISSION_BYTES_LIMIT:
            safe[name] = value
    return safe


class _LivePreviewMailbox:
    """One latest grayscale map shared with the spawned child, outside the pipe."""

    def __init__(self, shared):
        self._pixels, self._metadata, self._lock = self.shared = shared
        self._last_read, self._seq = 0, 0

    @classmethod
    def create(cls, context):
        return cls((context.RawArray('B', _LIVE_PREVIEW_EDGE ** 2 * 3), context.RawArray('q', 6), context.Lock()))

    def reset(self):
        with self._lock:
            self._metadata[:] = (0, 0, 0, 0, 0, 0)
            self._last_read = 0

    def publish(self, gray, done, total, blending):
        height, width = gray.shape[:2]
        channels = 3 if int(blending) == _PREVIEW_RGB_MODE else 1
        if not (0 < width <= _LIVE_PREVIEW_EDGE and 0 < height <= _LIVE_PREVIEW_EDGE and 0 < done <= total):
            return
        view = memoryview(gray)
        payload = view.cast('B') if view.c_contiguous else memoryview(view.tobytes())
        size = width * height * channels
        if len(payload) < size:
            return
        if not self._lock.acquire(False):
            return
        try:
            self._seq += 1
            memoryview(self._pixels).cast('B')[:size] = payload
            self._metadata[:] = (width, height, done, total, int(blending), self._seq)
        finally:
            self._lock.release()

    def take(self):
        if not self._lock.acquire(False):
            return None
        try:
            width, height, done, total, mode, seq = self._metadata[:]
            if seq <= self._last_read:
                return None
            size = width * height * (3 if mode == _PREVIEW_RGB_MODE else 1)
            gray = bytes(memoryview(self._pixels)[:size])
            self._last_read = seq
            return gray, width, height, done, total, (mode if mode >= 2 else bool(mode))
        finally:
            self._lock.release()


class _ChildRenderWorker(HeadlessRenderJob):
    def __init__(self, cancel_event, *args, **kwargs):
        self._cancel_event, self._local_cancelled, self._error_details = cancel_event, False, None
        super().__init__(*args, **kwargs)

    @property
    def is_cancelled(self):
        return self._local_cancelled or self._cancel_event.is_set()

    @is_cancelled.setter
    def is_cancelled(self, value):
        self._local_cancelled = bool(value)

    def _record_render_error(self, exc):
        super()._record_render_error(exc)
        self._error_details = _capture_error_details(exc)


class _Relay:
    def __init__(self, connection, cancel_event):
        self.connection, self.cancel_event = connection, cancel_event
        self.lock = threading.RLock()
        self.last_progress, self.last_stage, self.directories = None, 'prepare', set()

    def send(self, message):
        with self.lock:
            try:
                self.connection.send(message)
                return True
            except (EOFError, OSError):
                self.cancel_event.set()
                return False

    def progress(self, done, total):
        with self.lock:
            now = time.monotonic()
            if self.last_progress is None or now - self.last_progress >= .1 or done >= total:
                self.last_progress = now
                self.send(('progress', int(done), int(total)))

    def stage(self, stage):
        if stage != 'waiting':
            with self.lock:
                self.last_stage = stage if stage in _RENDER_STAGES else 'unknown'
                self.last_progress = None
                self.send(('stage', stage))

    def cpu_fallback(self, reasons):
        self.send(('cpu_fallback', reasons))

    def shared_memory(self, name):
        self.send(('shm', name))

    def temporary_file(self, path):
        state = storage.capture_scratch()
        directory = state.directory if state is not None and state.owned else None
        if directory is not None:
            with self.lock:
                self.directories.add(directory)
        self.send(('scratch', path, directory))


def _restore_algorithms(fusions, registrations):
    for specs, lookup, register in (
            (fusions, get_fusion, register_fusion),
            (registrations, get_registration, register_registration)):
        for spec in specs:
            try:
                lookup(spec.id)
            except ValueError:
                register(spec)


def _send_child_error(relay, exc):
    logger.error('isolated render failed', exc_info=exc)
    relay.send(('error', str(exc), None,
                (_render_error_category(exc), 'child_setup_or_transfer', relay.last_stage),
                _capture_error_details(exc)))


def _init_child_process():
    from utils.runtime_limits import configure_native_thread_env
    from utils.diagnostics import install_exception_hooks
    from utils.logging_setup import setup_logging
    configure_native_thread_env()
    setup_logging()
    install_exception_hooks()


def _run_decoded_render_job(connection, cancel_event, relay, request, budget, directory,
                            language, *, mailbox=None, live_preview_requested=False,
                            persistent=False):
    """Execute one isolated render job and relay results, errors, and cleanup."""
    from core.raw_develop import override_raw_develop_settings
    from utils.logging_setup import set_log_level
    trans.current_lang = language
    worker = inputs = None
    results, errors = [], []
    try:
        if _windows_source_run() and multiprocessing.parent_process() is not None:
            request = unwrap_source_request(request, _LOADED_SOURCE_REVISION)
            if request is None:
                raise RuntimeError(trans.t('render_source_changed'))
        if mailbox is None and isinstance(request, tuple) and len(request) == 3 and request[0] == 'live_preview':
            _, request, shared = request
            mailbox, live_preview_requested = _LivePreviewMailbox(shared), True
        storage.restore_storage_directory(directory)
        with process_budget(budget), storage.observe_temp_files(relay.temporary_file):
            inputs = FrameDecoder(should_cancel=cancel_event.is_set).decode(request)
            set_log_level(inputs['log_level'])
            _restore_algorithms(inputs['fusions'], inputs['registrations'])
            worker = _ChildRenderWorker(cancel_event, *inputs['args'], **inputs['kwargs'])
            if live_preview_requested and mailbox is not None:
                worker.live_preview_sink = mailbox.publish
            worker.progress_signal.connect(relay.progress)
            worker.stage_signal.connect(relay.stage)
            worker.cpu_fallback_signal.connect(relay.cpu_fallback)
            worker.finished_signal.connect(lambda *result: results.append(result))
            worker.error_signal.connect(errors.append)
            gpu_scope = nullcontext()
            if persistent:
                if worker.algorithm == 'stackmffv4' and worker.use_gpu:
                    from constants import TILE_BLOCK_SIZE
                    from fusion_methods import neural_runtime
                    block_size = TILE_BLOCK_SIZE if worker.tile_block_size is None else int(worker.tile_block_size)
                    gpu_scope = neural_runtime.reuse_v4_cuda_worker(cancel_event.is_set, block_size)
                elif (runtime := sys.modules.get('fusion_methods.neural_runtime')) is not None:
                    runtime.release_idle_v4_cuda_worker()
            with gpu_scope, override_raw_develop_settings(inputs['raw_develop']):
                worker.run()
            if errors and persistent and (runtime := sys.modules.get('fusion_methods.neural_runtime')) is not None:
                runtime.release_idle_v4_cuda_worker()
            if errors:
                state = {name: getattr(worker, name) for name in _ERROR_STATE_FIELDS}
                with FrameEncoder(allow_shared_memory=False) as encoder:
                    metadata = ((worker._render_error_category, 'child_worker', relay.last_stage)
                                if worker._render_error_category is not None else None)
                    message = ('error', errors[-1], encoder.encode(state), metadata)
                    if metadata is not None and worker._error_details:
                        message += (worker._error_details,)
                    relay.send(message)
            elif not results:
                raise RuntimeError('Render worker produced neither a result nor an error')
            else:
                relay.stage('publish')
                state = {name: getattr(worker, name) for name in _SUCCESS_STATE_FIELDS}
                with FrameEncoder(cancel_event.is_set, on_shared_memory=relay.shared_memory) as encoder:
                    payload = encoder.encode({'result': results[-1], 'state': state})
                    paths = encoder.owned_paths
                    if relay.send(('completed', payload, paths, relay.directories)):
                        while not connection.poll(.05):
                            if cancel_event.is_set():
                                break
                        if not cancel_event.is_set() and connection.recv() == 'accepted':
                            storage.disown_temp_files(paths)
                            from core import scratch_registry
                            scratch_registry.forget([*paths, *relay.directories])
    finally:
        if worker is not None:
            for sig in (worker.progress_signal, worker.stage_signal,
                        worker.cpu_fallback_signal, worker.finished_signal, worker.error_signal):
                try:
                    sig.disconnect()
                except TypeError:
                    pass
            for attr in ('raw_images', 'aligned_images', 'prepared_cache', 'rendered_depth', 'live_preview_sink'):
                if hasattr(worker, attr):
                    setattr(worker, attr, None)
        results.clear()
        errors.clear()
        if isinstance(inputs, dict):
            inputs.clear()


def _run_relayed_job(connection, cancel_event, request, budget, directory, language, **kwargs):
    relay = _Relay(connection, cancel_event)
    try:
        _run_decoded_render_job(connection, cancel_event, relay, request, budget, directory, language, **kwargs)
    except RegistrationCancelled:
        relay.send(('error', 'CANCELLED: render cancelled', None, None))
    except Exception as exc:
        _send_child_error(relay, exc)


def _render_child(connection, cancel_event, request, budget, directory, language):
    """Top-level spawn target; image computation never runs in the GUI process."""
    _init_child_process()
    try:
        _run_relayed_job(connection, cancel_event, request, budget, directory, language)
    finally:
        connection.close()


_DEFAULT_GET_CONTEXT = multiprocessing.get_context
_DEFAULT_RENDER_CHILD = _render_child
_PERSISTENT_LOCK = threading.Lock()
_PERSISTENT_HANDLE = None
_PERSISTENT_GENERATION = 0
_PREWARM = None
_PREWARM_CANCEL = None


def _terminate_process(proc, cancel_event=None, *, bounded=False):
    if proc.is_alive() and cancel_event is not None:
        try:
            cancel_event.set()
        except Exception:
            logger.debug('Cancel event set failed', exc_info=True)
        proc.join(_CANCEL_GRACE_SECONDS)
    if proc.is_alive():
        proc.terminate()
        proc.join(0.2 if bounded else 1.0)
    if proc.is_alive():
        proc.kill()
        proc.join(0.2 if bounded else None)


class _PersistentWorkerHandle:
    """Long-lived isolated render child reused across compatible GUI renders."""

    def __init__(self, process, parent_conn, cancel_event, directory, source_revision, mailbox, generation):
        self.process, self.parent_conn, self.cancel_event = process, parent_conn, cancel_event
        self.directory, self.source_revision, self.mailbox = directory, source_revision, mailbox
        self.generation, self.v4_cuda_warm, self.v4_cuda_warm_until = generation, False, 0.0

    def set_v4_cuda_warm(self, warm: bool, *, now: float | None = None) -> None:
        self.v4_cuda_warm = bool(warm)
        self.v4_cuda_warm_until = (
            (time.monotonic() if now is None else now) + _V4_CUDA_IDLE_SECONDS if self.v4_cuda_warm else 0.0)

    def is_v4_cuda_warm(self, *, now: float | None = None) -> bool:
        if not self.v4_cuda_warm:
            return False
        current = time.monotonic() if now is None else now
        if self.v4_cuda_warm_until > 0.0 and current >= self.v4_cuda_warm_until:
            self.v4_cuda_warm, self.v4_cuda_warm_until = False, 0.0
            return False
        return True

    def compatible(self, directory, source_revision):
        return (self.process is not None and self.process.is_alive()
                and self.directory == directory and self.source_revision == source_revision)

    def close(self, *, bounded=False):
        proc, conn, cancel_event = self.process, self.parent_conn, self.cancel_event
        self.process = self.parent_conn = self.cancel_event = self.mailbox = None
        if proc is not None and proc.pid is not None:
            if proc.is_alive() and conn is not None:
                try:
                    conn.send('shutdown')
                except (BrokenPipeError, EOFError, OSError):
                    pass
                proc.join(0.2 if bounded else 1.0)
            _terminate_process(proc, None if bounded else cancel_event, bounded=bounded)
        for resource, err in ((conn, OSError), (proc, ValueError)):
            if resource is not None:
                try:
                    resource.close()
                except err:
                    pass


def _create_persistent_worker(context, directory, source_revision, generation):
    cancel_event = context.Event()
    parent, child = context.Pipe()
    try:
        mailbox = _LivePreviewMailbox.create(context)
        process = context.Process(
            target=_persistent_render_child, args=(child, cancel_event, directory, mailbox.shared),
            name='OpenFocus render', daemon=True)
        return _PersistentWorkerHandle(
            process, parent, cancel_event, directory, source_revision, mailbox, generation), child
    except BaseException:
        child.close()
        parent.close()
        raise


def cancel_prewarm(wait_timeout: float = 0.0) -> None:
    """Ask any in-flight background prewarm to yield immediately."""
    with _PERSISTENT_LOCK:
        prewarm, cancel = _PREWARM, _PREWARM_CANCEL
    if cancel is not None:
        cancel.set()
    if wait_timeout > 0 and prewarm is not None:
        owner, finished = prewarm
        if owner is not threading.current_thread():
            finished.wait(wait_timeout)


def shutdown_persistent_worker(*, background=False):
    """Retire the cached child and cancel any background warmup."""
    global _PERSISTENT_HANDLE, _PERSISTENT_GENERATION
    with _PERSISTENT_LOCK:
        _PERSISTENT_GENERATION += 1
        handle, _PERSISTENT_HANDLE = _PERSISTENT_HANDLE, None
        prewarm, cancel = _PREWARM, _PREWARM_CANCEL
    if cancel is not None:
        cancel.set()
    if handle is None and prewarm is None:
        return

    def retire():
        try:
            if handle is not None:
                handle.close(bounded=True)
        finally:
            if prewarm is not None:
                owner, finished = prewarm
                if owner is not caller:
                    finished.wait(1.0)

    caller = threading.current_thread()
    if background:
        threading.Thread(target=retire, name='openfocus-render-retire', daemon=True).start()
    else:
        retire()


def _handle_v4_cuda_warm(handle) -> bool:
    if handle is None:
        return False
    checker = getattr(handle, 'is_v4_cuda_warm', None)
    return bool(checker()) if callable(checker) else bool(getattr(handle, 'v4_cuda_warm', False))


def _set_handle_v4_cuda_warm(handle, warm: bool) -> None:
    setter = getattr(handle, 'set_v4_cuda_warm', None)
    if callable(setter):
        setter(warm)
    else:
        handle.v4_cuda_warm = bool(warm)


def _idle_v4_cuda_warm(message) -> bool:
    return (isinstance(message, tuple) and len(message) >= 2
            and isinstance(message[1], dict) and bool(message[1].get('v4_cuda_warm', False)))


def prewarm_persistent_worker(directory=None, *, min_ram_bytes=512 * 1024**2,
                              block: bool = False, warm_v4_cuda: bool = False) -> bool:
    """Schedule an idle render-child warmup, or report its result if blocking."""
    global _PREWARM, _PREWARM_CANCEL
    if not _persistent_worker_enabled():
        return False
    scratch = storage.capture_scratch()
    if directory is None and scratch is not None:
        directory = scratch.explicit_directory
    elif directory is not None:
        directory = os.path.abspath(os.fsdecode(directory))
    inherit_directory, warmed = (directory is None and scratch is None), False

    def cancelled():
        if cancel_event.is_set():
            return True
        with _PERSISTENT_LOCK:
            return generation != _PERSISTENT_GENERATION

    def run():
        global _PREWARM, _PREWARM_CANCEL
        nonlocal warmed
        try:
            with heavy_job(cancelled, preempt_background=False):
                with _PERSISTENT_LOCK:
                    if _PERSISTENT_HANDLE is not None and (
                        not warm_v4_cuda or _handle_v4_cuda_warm(_PERSISTENT_HANDLE)
                    ):
                        return
                source_revision, ok = _current_source_revision()
                if not ok:
                    return
                from core.resource_policy import probe_memory, ram_budget
                if ram_budget(probe_memory()) < int(min_ram_bytes) or cancelled():
                    return
                target_dir = directory
                if inherit_directory:
                    with storage.scratch_directory() as scratch_dir:
                        target_dir = scratch_dir.explicit_directory
                warmed = _warm_persistent_worker(
                    target_dir, source_revision, generation, cancelled, warm_v4_cuda=warm_v4_cuda)
        except RegistrationCancelled:
            pass
        except Exception:
            logger.debug('could not prewarm isolated render worker', exc_info=True)
        finally:
            with _PERSISTENT_LOCK:
                _PREWARM = _PREWARM_CANCEL = None
                finished.set()

    with _PERSISTENT_LOCK:
        if _PREWARM is not None or (
            _PERSISTENT_HANDLE is not None and (not warm_v4_cuda or _handle_v4_cuda_warm(_PERSISTENT_HANDLE))
        ):
            return False
        generation = _PERSISTENT_GENERATION
        finished, cancel_event = threading.Event(), threading.Event()
        if block:
            _PREWARM, _PREWARM_CANCEL = (threading.current_thread(), finished), cancel_event
        else:
            thread = threading.Thread(target=run, name='openfocus-render-prewarm', daemon=True)
            _PREWARM, _PREWARM_CANCEL = (thread, finished), cancel_event
            try:
                thread.start()
            except RuntimeError:
                _PREWARM = _PREWARM_CANCEL = None
                return False
    if block:
        run()
        return warmed
    return True


def _warm_persistent_worker(directory, source_revision, generation, cancelled, *, warm_v4_cuda=False):
    child = None
    handle = _checkout_persistent_worker(directory, source_revision) if warm_v4_cuda else None
    if handle is None:
        handle, child = _create_persistent_worker(
            multiprocessing.get_context('spawn'), directory, source_revision, generation)
    try:
        if cancelled():
            return False
        if child is not None:
            handle.process.start()
            child.close()
            child = None
        if cancelled():
            return False
        parent = handle.parent_conn
        parent.send('warmup_v4_cuda' if warm_v4_cuda else 'warmup')
        deadline = time.monotonic() + (75.0 if warm_v4_cuda else 15.0)
        while not cancelled() and time.monotonic() < deadline and handle.process.is_alive():
            if parent.poll(0.1):
                reply = parent.recv()
                if isinstance(reply, tuple) and reply and reply[0] == 'idle':
                    v4_warmed = bool(warm_v4_cuda and _idle_v4_cuda_warm(reply))
                    _set_handle_v4_cuda_warm(handle, _idle_v4_cuda_warm(reply))
                    checked_in = _checkin_persistent_worker(handle, bounded=True)
                    handle = None
                    return bool(checked_in and (not warm_v4_cuda or v4_warmed))
                break
        return False
    finally:
        if child is not None:
            child.close()
        if handle is not None:
            if warm_v4_cuda:
                handle.cancel_event.set()
            handle.close(bounded=True)


atexit.register(shutdown_persistent_worker)


def _persistent_worker_enabled():
    return (multiprocessing.get_context is _DEFAULT_GET_CONTEXT
            and _render_child is _DEFAULT_RENDER_CHILD
            and not os.environ.get('OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER'))


def _checkout_persistent_worker(directory, source_revision):
    global _PERSISTENT_HANDLE
    with _PERSISTENT_LOCK:
        handle = _PERSISTENT_HANDLE
        if handle is not None:
            _PERSISTENT_HANDLE = None
            if handle.compatible(directory, source_revision):
                return handle
    if handle is not None:
        handle.close()
    return None


def _checkin_persistent_worker(handle, *, bounded=False):
    global _PERSISTENT_HANDLE
    with _PERSISTENT_LOCK:
        if (handle.generation == _PERSISTENT_GENERATION and _PERSISTENT_HANDLE is None
                and handle.process is not None and handle.process.is_alive()):
            _PERSISTENT_HANDLE = handle
            return True
    handle.close(bounded=bounded)
    return False


def _run_one_persistent_job(connection, cancel_event, request, budget, job_directory, language,
                            mailbox, live_preview_requested):
    """Run a single render job in a dedicated stack frame so all mmaps close on return."""
    _run_relayed_job(connection, cancel_event, request, budget, job_directory, language,
                     mailbox=mailbox, live_preview_requested=live_preview_requested, persistent=True)


def _persistent_render_child(connection, cancel_event, directory, mailbox_shared):
    """Persistent top-level spawn target handling sequential isolated renders."""
    _init_child_process()
    storage.restore_storage_directory(directory)
    mailbox = _LivePreviewMailbox(mailbox_shared) if mailbox_shared is not None else None
    opencl_warmed = False

    def _child_v4_cuda_warm() -> bool:
        runtime_mod = sys.modules.get('fusion_methods.neural_runtime')
        return bool(runtime_mod is not None and runtime_mod.has_idle_v4_cuda_worker())

    try:
        while True:
            try:
                runtime = sys.modules.get('fusion_methods.neural_runtime')
                if runtime is not None and runtime.has_idle_v4_cuda_worker():
                    if not connection.poll(_V4_CUDA_IDLE_SECONDS):
                        runtime.release_idle_v4_cuda_worker()
                command = connection.recv()
            except (EOFError, OSError):
                break
            if command is None or command == 'shutdown':
                break
            if command in ('warmup', 'warmup_v4_cuda'):
                if command == 'warmup_v4_cuda':
                    from fusion_methods.neural_runtime import prewarm_v4_cuda_worker
                    try:
                        prewarm_v4_cuda_worker(cancel_event.is_set)
                    except RegistrationCancelled:
                        break
                if not opencl_warmed and not cancel_event.is_set():
                    import core.openfocus_alignment  # noqa: F401
                    import fusion_methods.openfocus_bc  # noqa: F401
                    from fusion_methods._openfocus_gpu import warm_programs
                    warm_programs()
                    opencl_warmed = True
                try:
                    connection.send(('idle', {'v4_cuda_warm': _child_v4_cuda_warm()}))
                except (EOFError, OSError):
                    break
                continue
            _, request, budget, job_directory, language, live_preview_requested = command
            _run_one_persistent_job(
                connection, cancel_event, request, budget, job_directory,
                language, mailbox, live_preview_requested)
            command = request = budget = None
            from core import source_frames
            source_frames.SOURCE_CACHE.clear()
            source_frames.PREVIEW_CACHE.clear()
            gc.collect()
            gc.collect()
            if cancel_event.is_set():
                break
            try:
                connection.send(('idle', {'v4_cuda_warm': _child_v4_cuda_warm()}))
            except (EOFError, OSError):
                break
    finally:
        if (runtime := sys.modules.get('fusion_methods.neural_runtime')) is not None:
            runtime.release_idle_v4_cuda_worker()
        connection.close()


def _cleanup_files(paths, directories):
    for path in paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning('could not remove render scratch file %s', path, exc_info=True)
    for directory in directories:
        try:
            os.rmdir(directory)
        except OSError:
            pass


class _RenderExchange:
    """Parent-side job messages and tentative result ownership."""

    def __init__(self, worker):
        self.worker = worker
        self.files, self.directories, self.shared_memory = set(), set(), set()
        self.packet = self.decoder = self.error = self.error_metadata = None
        self.last_stage, self.idle_v4_cuda_warm = 'prepare', False

    def restore_state(self, state, fields=_SUCCESS_STATE_FIELDS):
        for name in fields:
            setattr(self.worker, name, state[name])

    def discard_shared_memory(self):
        from core.frame_transport import discard_shared_memory
        for name in self.shared_memory:
            try:
                discard_shared_memory(name)
            except OSError:
                logger.warning('could not release render shared memory', exc_info=True)
        self.shared_memory.clear()

    def receive(self, message, connection):
        kind = message[0]
        if kind == 'scratch':
            from core import scratch_registry
            scratch_registry.register(message[1])
            self.files.add(message[1])
            if message[2] is not None:
                if message[2] not in self.directories:
                    scratch_registry.register(message[2])
                    self.directories.add(message[2])
        elif kind == 'shm':
            self.shared_memory.add(message[1])
        elif kind == 'progress':
            self.worker.progress_signal.emit(*message[1:])
        elif kind == 'stage':
            stage = message[1]
            self.last_stage = stage if type(stage) is str and stage in _RENDER_STAGES else 'unknown'
            self.worker.stage_signal.emit(stage)
        elif kind == 'cpu_fallback':
            self.worker.cpu_fallback_signal.emit(message[1])
        elif kind == 'error':
            self.error_metadata, self.error = None, message[1]
            metadata = message[3] if len(message) > 3 else None
            if type(metadata) is tuple and len(metadata) == 3:
                category, origin, stage = metadata
                self.error_metadata = {
                    'error_category': category if type(category) is str and category in _ERROR_CATEGORIES else 'other',
                    'error_origin': origin if type(origin) is str and origin in _ERROR_ORIGINS else 'child_setup_or_transfer',
                    'render_stage': stage if type(stage) is str and stage in _RENDER_STAGES else 'unknown',
                }
                if type(details := message[4] if len(message) > 4 else None) is dict:
                    if (error := _validated_error(details.get('error'))) is not None:
                        self.error_metadata['error'] = error
                    if (admission := _validated_admission(details.get('admission'))) is not None:
                        self.error_metadata['admission'] = admission
            if message[2] is not None:
                self.restore_state(FrameDecoder().decode(message[2]), _ERROR_STATE_FIELDS)
        elif kind == 'completed':
            if self.worker._check_current():
                connection.send('cancelled')
            else:
                self.decoder = FrameDecoder(owned_paths=message[2], owned_directories=message[3])
                self.packet = self.decoder.decode(message[1])
                connection.send('accepted')
