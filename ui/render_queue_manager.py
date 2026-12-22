"""Qt QObject FIFO render queue manager for the desktop UI."""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Optional

from PyQt6.QtCore import QObject, pyqtSignal

from core.render_queue import (
    FINISHED_STATUSES,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_RUNNING,
    RenderQueueItem,
)
from utils.logging_setup import get_logger

logger = get_logger(__name__)


class RenderQueueManager(QObject):
    """Manages FIFO background execution of queued OpenFocus render jobs."""

    queue_changed = pyqtSignal()
    pending_changed = pyqtSignal()
    job_started = pyqtSignal(str)
    job_progress = pyqtSignal(str, int, str)
    job_completed = pyqtSignal(str, object)
    job_failed = pyqtSignal(str, str)
    job_cancelled = pyqtSignal(str)
    all_jobs_finished = pyqtSignal()

    def __init__(
        self, *, runner: Optional[Callable[[RenderQueueItem], Any]] = None,
        cancel_runner: Optional[Callable[[RenderQueueItem], None]] = None,
        is_pipeline_busy: Optional[Callable[[], bool]] = None, parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self._runner, self._cancel_runner, self._is_pipeline_busy = runner, cancel_runner, is_pipeline_busy
        self._items: list[RenderQueueItem] = []
        self._active_item: Optional[RenderQueueItem] = None
        self._paused = self.restoring = self._draining = False
        self.prepare_source = None

    def set_handlers(
        self, *, runner: Optional[Callable[[RenderQueueItem], Any]] = None,
        cancel_runner: Optional[Callable[[RenderQueueItem], None]] = None,
        is_pipeline_busy: Optional[Callable[[], bool]] = None,
    ) -> None:
        if runner is not None:
            self._runner = runner
        if cancel_runner is not None:
            self._cancel_runner = cancel_runner
        if is_pipeline_busy is not None:
            self._is_pipeline_busy = is_pipeline_busy

    def restore_pending(self, items: list[RenderQueueItem]) -> None:
        self.restoring = False
        if items:
            self._paused = True
            self._items[:0] = items
        self.queue_changed.emit()
        self._drain_next()

    def pending_items(self) -> list[RenderQueueItem]:
        return [item for item in self._items if item.status == STATUS_QUEUED]

    def can_resume(self) -> bool:
        head = self._next_queued()
        return (not self.restoring and (head is None or not head.source_issue)
                and not any(i.status == STATUS_QUEUED and i.source_issue and i.checking_source for i in self._items))

    def enqueue(self, item: RenderQueueItem) -> str:
        """Append a frozen job snapshot and start immediately if idle."""
        frozen = item.snapshot_copy()
        while self._find(frozen.job_id) is not None:
            frozen.job_id = uuid.uuid4().hex[:12]
        self._items.append(frozen)
        self.pending_changed.emit()
        self.queue_changed.emit()
        self._drain_next()
        return frozen.job_id

    @staticmethod
    def _cancel_queued(item: RenderQueueItem, now: float) -> None:
        item.status, item.finished_at, item.elapsed_seconds, item.roi_snapshot = STATUS_CANCELLED, now, 0.0, None

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued job immediately or request cancellation of the running job."""
        item = self._find(job_id)
        if item is None:
            return False
        if item.status == STATUS_QUEUED:
            self._cancel_queued(item, time.time())
            self.job_cancelled.emit(job_id)
            self.pending_changed.emit()
            self.queue_changed.emit()
            return True
        if item.status == STATUS_RUNNING and item is self._active_item:
            if callable(self._cancel_runner):
                self._cancel_runner(item)
            else:
                self.notify_job_cancelled(job_id)
            return True
        return False

    def remove_job(self, job_id: str) -> bool:
        """Remove a non-running job from the queue history."""
        for idx, item in enumerate(self._items):
            if item.job_id == job_id:
                if item.status == STATUS_RUNNING:
                    return False
                self._items.pop(idx)
                if item.status == STATUS_QUEUED:
                    self.pending_changed.emit()
                self.queue_changed.emit()
                return True
        return False

    def move_job(self, job_id: str, delta: int) -> bool:
        """Reorder a queued job up (delta < 0) or down (delta > 0) among queued items."""
        if delta == 0:
            return False
        queued_positions = [idx for idx, item in enumerate(self._items) if item.status == STATUS_QUEUED]
        target_pos = next((q for q, i in enumerate(queued_positions) if self._items[i].job_id == job_id), None)
        if target_pos is None:
            return False
        new_pos = max(0, min(len(queued_positions) - 1, target_pos + int(delta)))
        if new_pos == target_pos:
            return False
        queued_items = [self._items[i] for i in queued_positions]
        queued_items.insert(new_pos, queued_items.pop(target_pos))
        for slot, item in zip(queued_positions, queued_items):
            self._items[slot] = item
        self.pending_changed.emit()
        self.queue_changed.emit()
        return True

    def clear_finished(self) -> int:
        """Remove completed, failed, and cancelled jobs from the queue list."""
        before = len(self._items)
        self._items = [item for item in self._items if item.status not in FINISHED_STATUSES]
        removed = before - len(self._items)
        if removed:
            self.queue_changed.emit()
        return removed

    def pause(self) -> None:
        if not self._paused:
            self._paused = True
            self.queue_changed.emit()

    def resume(self) -> None:
        if self._paused and (self.restoring or self.can_resume()):
            self._paused = False
            self.queue_changed.emit()
            self._drain_next()

    def is_paused(self) -> bool:
        return self._paused

    def items(self) -> list[RenderQueueItem]:
        return list(self._items)

    def get_job(self, job_id: str) -> Optional[RenderQueueItem]:
        return self._find(job_id)

    def active_job(self) -> Optional[RenderQueueItem]:
        return self._active_item

    def pending_count(self) -> int:
        return sum(1 for item in self._items if item.status == STATUS_QUEUED)

    def active_and_pending_count(self) -> int:
        return sum(1 for item in self._items if item.status in (STATUS_QUEUED, STATUS_RUNNING))

    def is_running(self) -> bool:
        return self._active_item is not None

    def cancel_pending_jobs(self) -> int:
        """Cancel every currently queued job."""
        now = time.time()
        cancelled = [item.job_id for item in self._items
                     if item.status == STATUS_QUEUED and (self._cancel_queued(item, now) or True)]
        for job_id in cancelled:
            self.job_cancelled.emit(job_id)
        if cancelled:
            self.pending_changed.emit()
            self.queue_changed.emit()
        return len(cancelled)

    def notify_job_progress(self, job_id: str, percent: int, stage_text: str = "") -> None:
        item = self._active_item
        if item is None or item.job_id != job_id or item.status != STATUS_RUNNING:
            return
        item.progress = pct = max(0, min(100, int(percent)))
        if stage_text:
            item.progress_text = str(stage_text)
        self.job_progress.emit(job_id, pct, item.progress_text)

    def _finish_running(self, job_id: str, status: str, outcome: str) -> Optional[RenderQueueItem]:
        item = self._active_item
        if item is None or item.job_id != job_id or item.status != STATUS_RUNNING:
            return None
        now = time.time()
        item.status, item.finished_at, item.roi_snapshot = status, now, None
        if item.started_at is not None:
            item.elapsed_seconds = max(0.0, now - item.started_at)
        self._active_item = None
        from utils.feature_telemetry import record_feature_event
        record_feature_event(feature="render_queue", outcome=outcome, source="gui")
        return item

    def notify_job_completed(self, job_id: str, *, result_name: str = "", result_output_id: str = "") -> None:
        if (item := self._finish_running(job_id, STATUS_COMPLETED, "success")) is None:
            return
        item.progress, item.result_name, item.error_message = 100, str(result_name or ""), ""
        item.result_output_id = str(result_output_id or "")
        if item.result_output_id and (not item.result_output_ids or item.result_output_ids[-1] != item.result_output_id):
            item.result_output_ids.append(item.result_output_id)
        self.job_completed.emit(job_id, item)
        self.queue_changed.emit()
        self._after_job_ended()

    def notify_job_failed(self, job_id: str, error_message: str) -> None:
        if (item := self._finish_running(job_id, STATUS_FAILED, "failed")) is None:
            return
        item.error_message = str(error_message or "")
        self.job_failed.emit(job_id, item.error_message)
        self.queue_changed.emit()
        self._after_job_ended()

    def notify_job_cancelled(self, job_id: str) -> None:
        if self._finish_running(job_id, STATUS_CANCELLED, "cancelled") is None:
            return
        self.job_cancelled.emit(job_id)
        self.queue_changed.emit()
        self._after_job_ended()

    def notify_pipeline_idle(self) -> None:
        """Kick off queued jobs once an external manual render completes."""
        self._drain_next()

    def _find(self, job_id: str) -> Optional[RenderQueueItem]:
        return next((item for item in self._items if item.job_id == job_id), None)

    def _next_queued(self) -> Optional[RenderQueueItem]:
        return next((item for item in self._items if item.status == STATUS_QUEUED), None)

    def _pipeline_busy(self) -> bool:
        if callable(self._is_pipeline_busy):
            try:
                return bool(self._is_pipeline_busy())
            except Exception:
                logger.debug("Pipeline busy probe failed", exc_info=True)
                return False
        return False

    def _after_job_ended(self) -> None:
        if self._draining:
            return
        if self.pending_count() == 0:
            self.all_jobs_finished.emit()
        elif not self._paused:
            self._drain_next()

    def _drain_next(self) -> None:
        if self._draining or self.restoring:
            return
        self._draining = True
        try:
            ran_any = False
            while not self._paused and self._active_item is None:
                if self._pipeline_busy() or (item := self._next_queued()) is None or self._runner is None:
                    break
                if item.source_issue:
                    self.pause()
                    break
                if self.prepare_source is not None and not self.prepare_source(item):
                    break
                item.status, item.started_at, item.progress, item.progress_text = STATUS_RUNNING, time.time(), 0, ""
                self._active_item, ran_any = item, True
                self.pending_changed.emit()
                self.job_started.emit(item.job_id)
                self.queue_changed.emit()
                if self._active_item is not item:
                    continue
                try:
                    outcome = self._runner(item)
                except Exception as exc:
                    if self._active_item is item and item.status == STATUS_RUNNING:
                        self.notify_job_failed(item.job_id, str(exc))
                    continue
                if outcome in ("busy", "loading"):
                    if self._active_item is item and item.status == STATUS_RUNNING:
                        item.status, item.started_at, self._active_item = STATUS_QUEUED, None, None
                        self.pending_changed.emit()
                        self.queue_changed.emit()
                    break
                if outcome in (None, True, "started", "preflight"):
                    if self._active_item is not None:
                        break
                    continue
                if outcome == "cancelled":
                    self.notify_job_cancelled(item.job_id)
                    continue
                if self._active_item is item and item.status == STATUS_RUNNING:
                    self.notify_job_failed(item.job_id, str(outcome) if outcome is not False else "Render failed to start")
            if ran_any and self._active_item is None and self.pending_count() == 0:
                self.all_jobs_finished.emit()
        finally:
            self._draining = False
