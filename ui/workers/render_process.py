"""Qt QThread wrapper managing a crash-isolated render child process."""
from __future__ import annotations

import multiprocessing

from core import frame_storage as storage, render_process as _rp
from core.algorithms import fusion_algorithms, registration_algorithms
from core.frame_transport import FrameEncoder, LEGACY_SOURCE_REQUEST_ERROR, wrap_source_request
from core.raw_develop import load_saved_raw_develop_settings
from core.registration import RegistrationCancelled
from core.render_process import (
    _CHILD_EXIT_ORIGIN,
    _exit_reason,
)
from core.resource_policy import heavy_job
from core.workers import _render_error_category
from locales import trans
from ui.workers.render import RenderWorker
from utils.logging_setup import get_logger

logger = get_logger(__name__)


class RenderProcessWorker(RenderWorker):
    """Retain RenderWorker's signal/lifecycle API, isolating its native work."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('retain_aligned_pixels', True)
        super().__init__(*args, **kwargs)
        self.storage_directory, self.live_preview_requested = None, False
        self._render_args, self._render_kwargs = args, kwargs
        # A reused child keeps the settings file as it first read it, so every job brings its own.
        self.raw_develop = load_saved_raw_develop_settings()
        self._live_preview_mailbox = self._process = self._cancel_event = None
        self.child_pid = self.failure_category = self._child_error_evidence = None

    def take_live_preview(self):
        """Poll from the GUI thread without waiting for the child."""
        mailbox = self._live_preview_mailbox
        return mailbox.take() if mailbox is not None else None

    def cancel(self):
        super().cancel()
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _check_current(self):
        current = self.disk_cache.get('is_current') if self.disk_cache else None
        if callable(current) and not current():
            self.cancel()
        return self.is_cancelled

    def run(self):
        self.failure_category = self.fusion_details = self.defect_repair = None
        self.registration_details = self._child_error_evidence = None
        self.render_timings = {}
        result = error = None
        try:
            _rp.log_action('render_dispatch.worker_started')
            self.stage_signal.emit('waiting')
            with heavy_job(self._check_current, acquire_lease=False), storage.scratch_directory() as scratch:
                _rp.log_action('render_dispatch.admitted')
                if self.storage_directory is not None:
                    scratch.explicit_directory = self.storage_directory
                self.stage_signal.emit('prepare')
                result = self._run_process()
        except RegistrationCancelled:
            error = 'CANCELLED: render cancelled'
        except Exception as exc:
            evidence = self._child_error_evidence
            if evidence is not None:
                if not self.is_cancelled:
                    self.failure_category = evidence['error_category']
                    try:
                        _rp.log_action('render_child_error', **evidence)
                    except Exception:
                        logger.debug('Child error action log failed', exc_info=True)
                    logger.exception('could not complete isolated render', extra={
                        'report_child_evidence': evidence,
                        'report_workload': {'method': self.algorithm, 'registration': self.alignment,
                                            'frame_count': len(self.raw_images), 'preview': self.preview},
                    })
            elif not self.is_cancelled:
                if isinstance(exc, MemoryError):
                    self.failure_category = _render_error_category(exc)
                logger.exception('could not complete isolated render')
            error = str(exc)
        self._live_preview_mailbox = None
        if self.is_cancelled:
            self.failure_category, result, error = None, None, 'CANCELLED: render cancelled'
        if error is not None:
            self.fusion_details = self.registration_details = None
            self.error_signal.emit(error)
        elif result is not None:
            self.finished_signal.emit(*result)
        self._child_error_evidence = None

    def _encode_request_payload(self, encoder, source_revision, *, live_preview_mailbox=None):
        request = encoder.encode({
            'args': self._render_args, 'kwargs': self._render_kwargs,
            'fusions': fusion_algorithms(), 'registrations': registration_algorithms(),
            'log_level': logger.getEffectiveLevel(), 'raw_develop': self.raw_develop.to_dict(),
        })
        if live_preview_mailbox is not None:
            request = ('live_preview', request, live_preview_mailbox.shared)
        if source_revision is not None:
            request = wrap_source_request(request, source_revision)
        return request

    def _poll_child_exchange(self, process, parent, cancel_event, exchange, *, stop_on_idle=False):
        """Relay messages until the child exits or signals idle; enforce cancel grace."""
        cancel_deadline, idle_confirmed = None, False
        while True:
            if self._check_current():
                cancel_event.set()
                if cancel_deadline is None:
                    cancel_deadline = _rp.time.monotonic() + _rp._CANCEL_GRACE_SECONDS
                elif process.is_alive() and _rp.time.monotonic() >= cancel_deadline:
                    process.terminate()
                    process.join(1)
                    if process.is_alive():
                        process.kill()
            try:
                available = parent.poll(.05)
                message = parent.recv() if available else None
            except (EOFError, OSError):
                message, available = None, False
            if message is not None:
                if stop_on_idle and message[0] == 'idle':
                    exchange.idle_v4_cuda_warm = _rp._idle_v4_cuda_warm(message)
                    idle_confirmed = True
                    break
                exchange.receive(message, parent)
            if not process.is_alive() and not available:
                break
        return idle_confirmed

    def _raise_child_crash(self, exit_code_raw, exchange):
        evidence = dict(exchange.error_metadata or {'error_category': 'runtime'})
        evidence.update(error_origin=_CHILD_EXIT_ORIGIN, render_stage=exchange.last_stage)
        if (exit_code := _rp._bounded_exit_code(exit_code_raw)) is not None:
            evidence['exit_code'] = exit_code
        self._child_error_evidence = evidence
        raise RuntimeError(trans.t('render_worker_crashed').format(reason=_exit_reason(exit_code_raw)))

    def _finalize_exchange_result(self, exchange, source_revision):
        if exchange.error is not None:
            self._child_error_evidence = exchange.error_metadata
            if source_revision is not None and exchange.error == LEGACY_SOURCE_REQUEST_ERROR:
                raise RuntimeError(trans.t('render_source_changed'))
            raise RuntimeError(exchange.error)
        exchange.restore_state(exchange.packet['state'])
        return exchange.packet['result'], exchange.decoder.adopted_paths

    def _cleanup_exchange(self, exchange, adopted):
        if not adopted:
            exchange.packet = exchange.decoder = None
        exchange.discard_shared_memory()
        _rp._cleanup_files(exchange.files - adopted, exchange.directories)
        self._process = self._cancel_event = None

    def _start_and_collect(self, process, parent, child, cancel_event, exchange,
                           source_revision, *, persistent_msg=None):
        if process.pid is None:
            _rp.log_action('render_dispatch.spawn_started')
            process.start()
            _rp.log_action('render_dispatch.spawn_completed')
        if child is not None:
            child.close()
        self.child_pid = process.pid
        persistent = persistent_msg is not None
        if persistent:
            parent.send(persistent_msg)
        idle_confirmed = self._poll_child_exchange(
            process, parent, cancel_event, exchange, stop_on_idle=persistent)
        if not idle_confirmed and not process.is_alive():
            process.join()
        if self.is_cancelled:
            raise RegistrationCancelled()
        if ((not idle_confirmed and process.exitcode not in (0, None))
                or (exchange.packet is None and exchange.error is None)):
            exit_code_raw = process.exitcode if (not persistent or not process.is_alive()) else -1
            self._raise_child_crash(exit_code_raw, exchange)
        result, adopted = self._finalize_exchange_result(exchange, source_revision)
        return result, adopted, idle_confirmed

    def _run_process(self):
        source_revision, ok = _rp._current_source_revision()
        if not ok:
            raise RuntimeError(trans.t('render_source_changed'))
        if _rp._persistent_worker_enabled():
            return self._run_persistent_process(source_revision)
        context = multiprocessing.get_context('spawn')
        self._cancel_event = context.Event()
        parent, child = context.Pipe()
        process, exchange, adopted = None, _rp._RenderExchange(self), set()
        with FrameEncoder(self._check_current) as encoder:
            try:
                _rp.log_action('render_dispatch.ipc_ready')
                mailbox = _rp._LivePreviewMailbox.create(context) if self.live_preview_requested else None
                self._live_preview_mailbox = mailbox
                request = self._encode_request_payload(encoder, source_revision, live_preview_mailbox=mailbox)
                _rp.log_action('render_dispatch.request_encoded')
                budget = _rp.make_process_budget(storage.ram_snapshot_bytes())
                scratch = storage.capture_scratch()
                directory = scratch.explicit_directory if scratch is not None else None
                process = context.Process(
                    target=_rp._render_child,
                    args=(child, self._cancel_event, request, budget, directory, trans.current_lang),
                    name='OpenFocus render', daemon=True)
                self._process = process
                result, adopted, _ = self._start_and_collect(
                    process, parent, child, self._cancel_event, exchange, source_revision)
                return result
            finally:
                if process is not None and process.pid is not None:
                    _rp._terminate_process(process, self._cancel_event, bounded=False)
                parent.close()
                child.close()
                if process is not None:
                    process.close()
                self._cleanup_exchange(exchange, adopted)

    def _run_persistent_process(self, source_revision):
        context = multiprocessing.get_context('spawn')
        scratch = storage.capture_scratch()
        directory = scratch.explicit_directory if scratch is not None else None
        with _rp._PERSISTENT_LOCK:
            generation = _rp._PERSISTENT_GENERATION
        handle, child = _rp._checkout_persistent_worker(directory, source_revision), None
        if handle is None:
            handle, child = _rp._create_persistent_worker(context, directory, source_revision, generation)
        parent, process, cancel_event, mailbox = (
            handle.parent_conn, handle.process, handle.cancel_event, handle.mailbox)
        mailbox.reset()
        self._live_preview_mailbox = mailbox if self.live_preview_requested else None
        self._cancel_event, self._process = cancel_event, process
        exchange, adopted, reusable = _rp._RenderExchange(self), set(), False
        with FrameEncoder(self._check_current) as encoder:
            try:
                _rp.log_action('render_dispatch.ipc_ready')
                request = self._encode_request_payload(encoder, source_revision)
                _rp.log_action('render_dispatch.request_encoded')
                budget = _rp.make_process_budget(storage.ram_snapshot_bytes())
                msg = ('run', request, budget, directory, trans.current_lang, bool(self.live_preview_requested))
                result, adopted, idle_confirmed = self._start_and_collect(
                    process, parent, child, cancel_event, exchange, source_revision, persistent_msg=msg)
                child = None
                category = (exchange.error_metadata or {}).get('error_category')
                reusable = (idle_confirmed and process.is_alive() and not cancel_event.is_set()
                            and category not in ('resource_limit', 'memory'))
                return result
            finally:
                if child is not None:
                    try:
                        child.close()
                    except OSError:
                        pass
                if reusable:
                    _rp._set_handle_v4_cuda_warm(handle, exchange.idle_v4_cuda_warm)
                    _rp._checkin_persistent_worker(handle)
                else:
                    handle.close()
                self._cleanup_exchange(exchange, adopted)
