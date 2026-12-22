"""Qt QFileSystemWatcher/QThread/QObject Watch Folder engine."""
from __future__ import annotations

from collections import deque
from contextlib import suppress
from dataclasses import replace
import json
import os
import tempfile
import time
from types import MappingProxyType
from typing import Callable, Optional, Sequence

from PyQt6.QtCore import QFileSystemWatcher, QObject, QThread, QTimer, pyqtSignal, pyqtSlot

from core import watch_folder as _wf
from core.capture_review import CaptureFile, CaptureGroup, compile_step_pattern
from core.watch_folder import (
    StackCandidate,
    WatchFolderConfig,
    _PartialRender,
    _RenderProduct,
    _RenderStack,
    _WatchJob,
)
from ui.capture_review import CaptureMonitor
from utils.logging_setup import get_logger
from utils.platform_utils import configure_native_worker_stack
from utils.settings_store import watch_folder_pair
from utils.sorting import natural_sort_key

logger = get_logger(__name__)


class _WatchRenderWorker(QThread):
    def __init__(self, job: _WatchJob, render_fn: _RenderStack, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.job, self._render_fn, self._cancelled = job, render_fn, False
        self.product: _RenderProduct | None = None
        self.elapsed, self.error = 0.0, ""

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        from core.registration import RegistrationCancelled
        started = time.monotonic()
        try:
            args = (self.job.candidate, self.job.config, lambda: self._cancelled)
            if self._render_fn is _wf._default_render_stack and self.job.partial_path:
                self.product = _wf._default_render_stack(
                    *args, partial_path=self.job.partial_path, partial_signature=self.job.partial_signature)
            else:
                self.product = self._render_fn(*args)
        except (RegistrationCancelled, InterruptedError):
            self.error = "CANCELLED"
        except Exception as exc:
            self.error = "CANCELLED" if self._cancelled else str(exc) or type(exc).__name__
        finally:
            self.elapsed = time.monotonic() - started

class FolderMonitorEngine(QObject):
    """Watches a folder for completed focus stacks and renders them automatically."""
    started = pyqtSignal(str)
    stopped = pyqtSignal()
    paused_changed = pyqtSignal(bool)
    stack_detected = pyqtSignal(str, int)
    stack_completed = pyqtSignal(str, str, float, int)
    stack_failed = pyqtSignal(str, str, object)
    stack_partial = pyqtSignal(object, str, float, int)
    stack_retry_resolved = pyqtSignal(str)
    retry_changed = pyqtSignal()
    log_message = pyqtSignal(str, str)
    status_changed = pyqtSignal(str)
    waiting_frames_changed = pyqtSignal(int)

    def __init__(
        self, parent: Optional[QObject] = None, *, render_fn: Optional[_RenderStack] = None,
        clock: Callable[[], float] = time.monotonic, can_start_job: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__(parent)
        self._render_fn, self._clock, self._can_start_job = render_fn or _wf._default_render_stack, clock, can_start_job
        self._config: Optional[WatchFolderConfig] = None
        self._folder_pair, self._running, self._paused, self._status = "", False, False, "idle"
        self._waiting_frames = self._processed_count = self._root_batch_index = 0
        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(self._on_fs_event)
        self._watcher.fileChanged.connect(self._on_fs_event)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_poll_tick)
        self._pending_stability, self._processed_stacks, self._processed_root_files = {}, {}, set()
        self._ledger_key, self._session_ready, self._ledger_data, self._ledger_scope = None, False, {}, {}
        self._claimed_root_files, self._in_flight_ids, self._queue = set(), set(), deque()
        self._retry_jobs_by_pair, self._retry_jobs, self._retry_requests = {}, {}, set()
        self._active_worker, self._retiring_workers = None, set()
        self._capture, self._capture_root_paths = CaptureMonitor(self), frozenset()

    @property
    def is_running(self) -> bool: return self._running
    @property
    def is_paused(self) -> bool: return self._paused
    @property
    def status(self) -> str: return self._status
    @property
    def waiting_frames(self) -> int: return self._waiting_frames
    @property
    def processed_count(self) -> int: return self._processed_count
    @property
    def queue_size(self) -> int: return len(self._queue)
    @property
    def config(self) -> Optional[WatchFolderConfig]: return self._config
    @property
    def capture_review(self) -> CaptureMonitor: return self._capture
    @property
    def has_running_workers(self) -> bool:
        return self._capture.busy or self._active_worker is not None or bool(self._retiring_workers)

    def _set_status(self, state: str) -> None:
        if state != self._status:
            self._status = state
            self.status_changed.emit(state)

    def _set_waiting_frames(self, count: int) -> None:
        if count != self._waiting_frames:
            self._waiting_frames = count
            self.waiting_frames_changed.emit(count)

    def _load_session(self) -> None:
        key = (ledger_path := self._config.ledger_path, self._folder_pair)
        if ledger_path or self._ledger_key != key:
            self._load_ledger(ledger_path)
        self._ledger_key, self._session_ready = key, True
        for job in self._retry_jobs.values():
            if job.candidate.is_root_batch:
                self._root_batch_index = max(self._root_batch_index, job.root_batch_index)
                self._claimed_root_files.update(self._root_paths(job.candidate))

    def _load_ledger(self, ledger_path: Optional[str]) -> None:
        self._processed_stacks.clear()
        self._processed_root_files.clear()
        self._root_batch_index = 0
        self._ledger_data = self._ledger_scope = {"folder_pair": self._folder_pair}
        if not ledger_path or not os.path.isfile(ledger_path):
            return
        try:
            with open(ledger_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if not isinstance(payload, dict):
                return
            legacy = "folder_pair" not in payload
            scope = (payload if payload.setdefault("folder_pair", self._folder_pair) == self._folder_pair
                     else payload.setdefault("folder_pairs", {}).setdefault(self._folder_pair, {}))
            if isinstance(stacks := scope.get("stacks"), dict):
                self._processed_stacks.update({str(k): str(v) for k, v in stacks.items()})
            if isinstance(root_files := scope.get("root_files"), list):
                self._processed_root_files.update(str(p) for p in root_files)
            self._root_batch_index = int(scope.get("root_batch_index", 0) or 0)
            self._ledger_data, self._ledger_scope = payload, scope
            if legacy:
                self._save_ledger(ledger_path)
        except Exception:
            logger.warning("Could not load watch-folder ledger %s", ledger_path, exc_info=True)

    def _save_ledger(self, ledger_path: Optional[str]) -> None:
        if not ledger_path:
            return
        ledger_dir = os.path.dirname(os.path.abspath(ledger_path))
        try:
            os.makedirs(ledger_dir, exist_ok=True)
            self._ledger_scope.update(stacks=self._processed_stacks,
                                      root_files=sorted(self._processed_root_files),
                                      root_batch_index=self._root_batch_index)
            fd, tmp_path = tempfile.mkstemp(prefix=".openfocus-ledger-", suffix=".tmp", dir=ledger_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self._ledger_data, fh, indent=2, sort_keys=True)
                os.replace(tmp_path, ledger_path)
            except Exception:
                with suppress(OSError):
                    os.unlink(tmp_path)
                raise
        except Exception:
            logger.warning("Could not persist watch-folder ledger", exc_info=True)

    def _reset_watcher(self) -> None:
        for paths in (self._watcher.directories(), self._watcher.files()):
            if paths:
                self._watcher.removePaths(paths)

    def _sync_watcher_dirs(self, subdirs: Sequence[str]) -> None:
        if (cfg := self._config) is None or not self._running:
            return
        wanted = {os.path.normpath(cfg.watch_dir), *(os.path.normpath(p) for p in subdirs)}
        current = {os.path.normpath(p) for p in self._watcher.directories()}
        if to_remove := sorted(current - wanted):
            self._watcher.removePaths(to_remove)
        if to_add := [p for p in sorted(wanted - current) if os.path.isdir(p)]:
            self._watcher.addPaths(to_add)

    def start(self, config: WatchFolderConfig) -> None:
        """Start monitoring ``config.watch_dir``."""
        watch_dir, output_dir = os.path.abspath(config.watch_dir or ""), os.path.abspath(config.output_dir or "")
        if not watch_dir or not os.path.isdir(watch_dir):
            raise ValueError(f"Watch folder does not exist: {config.watch_dir}")
        if not output_dir:
            raise ValueError("Output folder must be specified")
        step_pattern = compile_step_pattern(config.capture_step_pattern)
        os.makedirs(output_dir, exist_ok=True)
        if self._running:
            self.stop()
        self._config = replace(
            config, watch_dir=watch_dir, output_dir=output_dir,
            settle_seconds=max(0.0, float(config.settle_seconds)),
            poll_interval_ms=max(100, int(config.poll_interval_ms)),
            min_frames=max(1, int(config.min_frames)), expected_frames=max(0, int(config.expected_frames)),
            filename_template=config.filename_template or "", output_name_prefix=config.output_name_prefix or "",
            play_sound=bool(config.play_sound), thread_count=int(config.thread_count), use_gpu=bool(config.use_gpu),
            fusion_parameters=MappingProxyType(dict(config.fusion_parameters)),
            registration_parameters=MappingProxyType(dict(config.registration_parameters)))
        self._folder_pair = watch_folder_pair(os.path.realpath(watch_dir), os.path.realpath(output_dir))
        self._retry_jobs = self._retry_jobs_by_pair.setdefault(self._folder_pair, {})
        self._session_ready, self._processed_count = False, 0
        for coll in (self._pending_stability, self._in_flight_ids, self._claimed_root_files, self._queue):
            coll.clear()
        self._capture.reset(step_pattern)
        self._capture_root_paths = frozenset()
        if not self._retiring_workers:
            self._load_session()
        self._running, self._paused = True, False
        self._reset_watcher()
        self._watcher.addPath(watch_dir)
        self._timer.start(self._config.poll_interval_ms)
        self._set_status("watching")
        self.started.emit(watch_dir)
        self.log_message.emit("info", f"Monitoring started: {watch_dir}")
        self.scan_once()

    def pause(self) -> None:
        if not self._running or self._paused:
            return
        self._paused = True
        self._capture.pause()
        self._set_status("paused")
        self._set_waiting_frames(0)
        self.paused_changed.emit(True)
        self.log_message.emit("warning", "Monitoring paused")

    def resume(self) -> None:
        if not self._running or not self._paused:
            return
        self._paused = False
        self._capture.resume()
        self._set_status("processing" if self._active_worker is not None else "watching")
        self.paused_changed.emit(False)
        self.log_message.emit("info", "Monitoring resumed")
        self.scan_once()
        self._drain_queue()

    def stop(self) -> None:
        if not self._running and self._active_worker is None:
            return
        self._running = self._paused = False
        self._timer.stop()
        self._reset_watcher()
        for coll in (self._pending_stability, self._queue, self._retry_requests,
                     self._in_flight_ids, self._claimed_root_files):
            coll.clear()
        self._capture.reset()
        self._capture_root_paths = frozenset()
        if (worker := self._active_worker) is not None:
            self._active_worker = None
            worker.cancel()
            self._retiring_workers.add(worker)
        self._set_status("idle")
        self._set_waiting_frames(0)
        self.stopped.emit()
        self.log_message.emit("info", "Monitoring stopped")

    def shutdown(self, timeout_ms: int = 3000) -> None:
        """Stop monitoring and wait briefly for any active worker before exit."""
        self.stop()
        self._capture.wait(timeout_ms)
        for worker in tuple(self._retiring_workers):
            if not worker.isRunning() or worker.wait(timeout_ms):
                self._finish_worker(worker)

    def has_retry_job(self, job: _WatchJob) -> bool:
        return self._retry_jobs_by_pair.get(job.folder_pair, {}).get(job.candidate.stack_id) is job

    def can_retry(self, job: _WatchJob) -> bool:
        return (self._running and not self._retiring_workers and job.folder_pair == self._folder_pair
                and self.has_retry_job(job) and job not in self._retry_requests
                and job.candidate.stack_id not in self._in_flight_ids)

    def retry(self, job: _WatchJob) -> bool:
        """Request one retry of the original job after its inputs settle."""
        if not self.can_retry(job):
            return False
        self._retry_requests.add(job)
        self.retry_changed.emit()
        self.scan_once()
        return True

    @staticmethod
    def _root_paths(candidate: StackCandidate) -> frozenset[str]:
        return frozenset(os.path.normcase(os.path.realpath(path)) for path in candidate.file_paths)

    def _on_fs_event(self, _path: str) -> None:
        if self._running and not self._paused:
            self.scan_once()

    def _on_poll_tick(self) -> None:
        if self._running and not self._paused:
            self.scan_once()

    def _try_admit(self, stability_id: str, count: int, sig: str, writing: bool,
                   observed: int, admission: int, clock: float, active_ids: set[str],
                   waiting_frames: int, *, skip: bool = False) -> tuple[bool, int]:
        if count < observed:
            self._pending_stability.pop(stability_id, None)
            return False, waiting_frames
        active_ids.add(stability_id)
        if skip:
            self._pending_stability.pop(stability_id, None)
            return False, waiting_frames
        if not self._is_admission_stable(stability_id, sig, writing, clock):
            return False, waiting_frames
        return (True, waiting_frames) if count >= admission else (False, max(waiting_frames, count))

    def scan_once(self, now: Optional[float] = None) -> list[StackCandidate]:
        """Scan the watch directory once and enqueue newly stabilized stacks."""
        cfg = self._config
        if cfg is None or not self._running or self._paused or self._retiring_workers:
            return []
        clock = self._clock() if now is None else float(now)
        try:
            root_names = sorted(os.listdir(cfg.watch_dir), key=natural_sort_key) if os.path.isdir(cfg.watch_dir) else None
        except OSError:
            root_names = None
        if root_names is None:
            self._capture.update([], clock, 0.0)
            self._set_waiting_frames(0)
            return []
        output_real, expect_frames = os.path.normcase(os.path.realpath(cfg.output_dir)), cfg.expected_frames > 0
        admission_frames, observed_frames = max(cfg.min_frames, cfg.expected_frames), 1 if expect_frames else cfg.min_frames
        waiting_frames, active_ids, subdirs_to_watch, enqueued, capture_groups = 0, set(), [], [], []
        for name in root_names:
            if name.startswith((".", "~")) or not os.path.isdir(sub_path := os.path.join(cfg.watch_dir, name)):
                continue
            sub_real = os.path.normcase(os.path.realpath(sub_path))
            if sub_real == output_real or output_real.startswith(sub_real + os.sep):
                continue
            subdirs_to_watch.append(sub_path)
            stack_id, retry_job = f"dir:{name}", self._retry_jobs.get(f"dir:{name}")
            src_cfg = retry_job.config if retry_job is not None else cfg
            entries, writing, _, pending = _wf._list_stack_files(sub_path, ignore_hidden=src_cfg.expected_frames > 0)
            sig = _wf._snapshot_digest(entries) if entries else ""
            already_submitted = self._processed_stacks.get(stack_id) == sig
            if (entries or pending) and (pending or not already_submitted or self._capture.tracks(stack_id)):
                capture_groups.append(CaptureGroup(stack_id, name, _wf._capture_files(entries, pending),
                                                   already_submitted and not pending))
            if not entries and not pending and retry_job is None:
                sub_videos, sub_vid_writing = _wf._list_video_files(sub_path, ignore_hidden=src_cfg.expected_frames > 0)
                if sub_videos:
                    waiting_frames = self._scan_video_entries(
                        sub_videos, sub_vid_writing, sub_path, clock, active_ids, waiting_frames, enqueued,
                        id_prefix=f"video:{name}/", single_name=name,
                    )
                    continue
            if retry_job is not None:
                if retry_job in self._retry_requests and len(entries) >= cfg.min_frames:
                    active_ids.add(stack_id)
                    self._scan_retry(retry_job, entries, writing, clock, enqueued)
                continue
            ready, waiting_frames = self._try_admit(
                stack_id, len(entries), sig, writing, observed_frames, admission_frames, clock, active_ids,
                waiting_frames, skip=already_submitted or stack_id in self._in_flight_ids)
            if ready:
                cand = StackCandidate(stack_id, name, sub_path, tuple(item[1] for item in entries), sig, False)
                self._enqueue_candidate(cand)
                enqueued.append(cand)
        root_videos, root_vid_writing = _wf._list_video_files(cfg.watch_dir, ignore_hidden=expect_frames)
        if root_videos:
            waiting_frames = self._scan_video_entries(
                root_videos, root_vid_writing, cfg.watch_dir, clock, active_ids, waiting_frames, enqueued,
                id_prefix="video:",
            )
        root_retries = [job for job in self._retry_requests if job.candidate.is_root_batch]
        retained_paths = (self._capture_root_paths.union(*(self._root_paths(j.candidate) for j in root_retries))
                          if root_retries else self._capture_root_paths)
        root_entries, root_writing, previous_root, pending_root = _wf._list_stack_files(
            cfg.watch_dir, excluded_paths=self._processed_root_files | self._claimed_root_files,
            retained_paths=retained_paths, ignore_hidden=expect_frames)
        if root_retries:
            by_name = {os.path.normcase(entry[0]): entry for entry in previous_root}
            for job in sorted(root_retries, key=lambda j: j.root_batch_index):
                active_ids.add(job.candidate.stack_id)
                snapshot, writing = [], root_writing
                for path in job.candidate.file_paths:
                    name = os.path.basename(path)
                    size, modified = entry[2:] if (entry := by_name.get(os.path.normcase(name))) else (0, 0)
                    writing |= entry is not None and size == 0
                    snapshot.append((name, path, size, modified))
                self._scan_retry(job, snapshot, writing, clock, enqueued)
            if retained_paths != self._capture_root_paths:
                previous_root = [e for e in previous_root
                                 if os.path.normcase(os.path.realpath(e[1])) in self._capture_root_paths]
        root_id, current_root = "root:incoming", _wf._capture_files(root_entries, pending_root)
        capture_index = self._root_batch_index + bool(current_root)
        if current_root or previous_root:
            batch_name = f"{os.path.basename(cfg.watch_dir) or 'WatchStack'}_batch_{capture_index:03d}"
            capture_groups.append(CaptureGroup(f"capture:{capture_index}", batch_name,
                                               current_root or previous_root, not current_root))
        root_sig = _wf._snapshot_digest(root_entries) if root_entries else ""
        ready, waiting_frames = self._try_admit(
            root_id, len(root_entries), root_sig, root_writing, observed_frames, admission_frames,
            clock, active_ids, waiting_frames)
        if ready:
            self._root_batch_index = capture_index
            cand = StackCandidate(f"root:{root_sig[:12]}", batch_name, cfg.watch_dir,
                                  tuple(item[1] for item in root_entries), root_sig, True)
            self._capture_root_paths = self._root_paths(cand)
            self._claimed_root_files.update(self._capture_root_paths)
            self._pending_stability.pop(root_id, None)
            self._enqueue_candidate(cand)
            enqueued.append(cand)
        for stale_id in [k for k in self._pending_stability if k not in active_ids]:
            self._pending_stability.pop(stale_id, None)
        self._sync_watcher_dirs(subdirs_to_watch)
        self._capture.update(capture_groups, clock, max(0.25, cfg.settle_seconds))
        if self._queue:
            self._drain_queue()
        self._set_waiting_frames(waiting_frames)
        return enqueued

    def _scan_video_entries(
        self, videos: list[CaptureFile], writing: bool, source_dir: str, clock: float,
        active_ids: set[str], waiting_frames: int, enqueued: list[StackCandidate], *,
        id_prefix: str, single_name: str = "",
    ) -> int:
        for entry in videos:
            vname, vpath = entry[0], entry[1]
            stack_id = f"{id_prefix}{vname}"
            stem = single_name if (single_name and len(videos) == 1) else (os.path.splitext(vname)[0] or vname)
            sig = _wf._snapshot_digest([entry])
            retry_job = self._retry_jobs.get(stack_id)
            if retry_job is not None:
                if retry_job in self._retry_requests:
                    active_ids.add(stack_id)
                    self._scan_retry(retry_job, [entry], writing, clock, enqueued)
                continue
            already_submitted = self._processed_stacks.get(stack_id) == sig
            ready, waiting_frames = self._try_admit(
                stack_id, 1, sig, writing, 1, 1, clock, active_ids, waiting_frames,
                skip=already_submitted or stack_id in self._in_flight_ids,
            )
            if ready:
                cand = StackCandidate(stack_id, stem, source_dir, (vpath,), sig, False)
                self._enqueue_candidate(cand)
                enqueued.append(cand)
        return waiting_frames

    def _scan_retry(self, job: _WatchJob, entries: list[CaptureFile], writing: bool,
                    clock: float, enqueued: list[StackCandidate]) -> None:
        stack_id, signature = job.candidate.stack_id, _wf._snapshot_digest(entries)
        if writing:
            self._pending_stability[stack_id] = (signature, clock)
        elif self._is_stabilized(stack_id, signature, clock, self._config.settle_seconds):
            self._retry_requests.remove(job)
            self._pending_stability.pop(stack_id, None)
            if self._processed_stacks.get(stack_id) == signature:
                self._retry_jobs.pop(stack_id)
                self.stack_retry_resolved.emit(job.candidate.name)
                return
            job.candidate = replace(job.candidate, signature=signature, file_paths=tuple(e[1] for e in entries))
            self._in_flight_ids.add(stack_id)
            self._queue.append(job)
            enqueued.append(job.candidate)

    def _is_admission_stable(self, stack_id: str, signature: str, writing: bool, clock: float) -> bool:
        if not writing:
            return self._is_stabilized(stack_id, signature, clock, self._config.settle_seconds)
        if self._config.expected_frames:
            self._pending_stability.pop(stack_id, None)
        else:
            self._pending_stability[stack_id] = (signature, clock)
        return False

    def _is_stabilized(self, stack_id: str, signature: str, now: float, settle_seconds: float) -> bool:
        prev = self._pending_stability.get(stack_id)
        if prev is None or prev[0] != signature:
            self._pending_stability[stack_id] = (signature, now)
            return settle_seconds <= 0.0
        return (now - prev[1]) >= settle_seconds

    def _enqueue_candidate(self, candidate: StackCandidate) -> None:
        self._pending_stability.pop(candidate.stack_id, None)
        self._in_flight_ids.add(candidate.stack_id)
        self._queue.append(_WatchJob(candidate, self._config, self._folder_pair,
                                     self._root_batch_index if candidate.is_root_batch else 0))
        self.stack_detected.emit(candidate.name, len(candidate.file_paths))
        self.log_message.emit("info", f"Detected stack '{candidate.name}' ({len(candidate.file_paths)} frames)")

    def _drain_queue(self) -> None:
        if not self._running or self._paused or self._active_worker is not None or self._retiring_workers:
            return
        if not self._queue or self._config is None:
            if self._running and not self._paused:
                self._set_status("watching")
            return
        if self._can_start_job is not None and not self._can_start_job():
            return
        self._set_status("processing")
        worker = _WatchRenderWorker(self._queue.popleft(), self._render_fn, parent=self)
        worker.finished.connect(self._on_worker_finished)
        self._active_worker = worker
        worker.start()

    def _record_worker_completion(self, worker: _WatchRenderWorker) -> None:
        if worker is not self._active_worker and worker not in self._retiring_workers:
            return
        job, candidate, cfg, product = worker.job, worker.job.candidate, worker.job.config, worker.product
        current_run = worker is self._active_worker or self._config is cfg
        if product is None and not current_run and worker.error == "CANCELLED":
            return
        self._in_flight_ids.discard(candidate.stack_id)
        if isinstance(product, _PartialRender):
            job.partial_path, job.partial_signature = product.path, product.readable_signature
            self._retry_jobs_by_pair[job.folder_pair][candidate.stack_id] = job
            outcome = "partial"
        elif product is not None:
            self._retry_jobs_by_pair[job.folder_pair].pop(candidate.stack_id, None)
            self._processed_stacks[candidate.stack_id] = candidate.signature
            if candidate.is_root_batch:
                paths = self._root_paths(candidate)
                self._claimed_root_files.difference_update(paths)
                self._processed_root_files.update(paths)
            self._save_ledger(self._ledger_key[0])
            outcome = "success"
            if not current_run:
                return
        elif worker.error == "CANCELLED":
            if candidate.is_root_batch and not self.has_retry_job(job):
                self._claimed_root_files.difference_update(self._root_paths(candidate))
            outcome = "cancelled"
        else:
            self._retry_jobs_by_pair[job.folder_pair][candidate.stack_id] = job
            outcome = "failed"
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs, record_feature_event
        elapsed = worker.elapsed
        if is_feature_telemetry_enabled():
            record_feature_event(
                feature="watch_folder", outcome="failed" if outcome == "partial" else outcome,
                source="watch", fusion_method=cfg.fusion_method, align_method=cfg.alignment_method,
                duration_ms=int(round(elapsed * 1000)),
                error_code="decode_failed" if outcome == "partial" else worker.error or None,
                **profile_stack_inputs(paths=candidate.file_paths))
        if isinstance(product, _PartialRender):
            self.stack_partial.emit(job, product.path, elapsed, product.skipped)
            self.log_message.emit("warning", f"Partial '{candidate.name}': {product.skipped} input(s) skipped")
        elif product is not None:
            output_path, file_count = product if isinstance(product, tuple) else (product, 1)
            self._processed_count += 1
            self.stack_completed.emit(candidate.name, output_path, elapsed, file_count)
            self.log_message.emit("success", f"Completed '{candidate.name}' -> {output_path} ({file_count} file(s), {elapsed:.1f}s)")
            if self._running and cfg.play_sound:
                from utils.sound_notify import play_completion_sound
                play_completion_sound(True)
        elif outcome == "failed":
            self.stack_failed.emit(candidate.name, worker.error, job)
            self.log_message.emit("error", f"Failed '{candidate.name}': {worker.error}")

    @pyqtSlot()
    def _on_worker_finished(self) -> None:
        if isinstance(worker := self.sender(), _WatchRenderWorker):
            self._finish_worker(worker)

    def _finish_worker(self, worker: _WatchRenderWorker) -> None:
        if worker is not self._active_worker and worker not in self._retiring_workers:
            return
        self._record_worker_completion(worker)
        reload_ledger = not self._session_ready
        self._retiring_workers.discard(worker)
        if self._active_worker is worker:
            self._active_worker = None
        worker.deleteLater()
        if reload_ledger:
            self._load_session()
        if self._running and not self._paused:
            if reload_ledger:
                self.scan_once()
            self._drain_queue()
        elif not self._running:
            self._set_status("idle")
        self.retry_changed.emit()
