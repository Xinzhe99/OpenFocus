"""Qt QThread/QObject capture-review monitor for Watch Folder."""
from __future__ import annotations

from heapq import nlargest

from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot

from core import capture_review as _cr
from core.capture_review import (
    CaptureFinding,
    CaptureGroup,
    CaptureReport,
    _FrameChecks,
    _GroupRequest,
)
from utils.logging_setup import get_logger
from utils.platform_utils import configure_native_worker_stack

logger = get_logger(__name__)


class _ReviewWorker(QThread):
    def __init__(self, checks, groups, parent):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.checks, self.groups, self.results, self.cancelled = checks, groups, (), False

    def cancel(self):
        self.cancelled = True
        self.requestInterruption()

    def run(self):
        from core.frame_storage import scratch_directory
        try:
            with scratch_directory(separate=True):
                self.results = self.checks.review(self.groups, self.isInterruptionRequested)
        except InterruptedError:
            pass
        except Exception:
            logger.warning('Capture review failed', exc_info=True)


class CaptureMonitor(QObject):
    """Track stable versions on the caller thread, with at most one decoder running."""

    changed = pyqtSignal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self._worker = self._pattern = self._failed_revision = None
        self._checks, self._paused, self._groups, self._revision = _FrameChecks(), False, (), 0
        self._results, self._observed, self._gaps, self._totals = {}, {}, {}, (0, 0, 0, 0, 0)
        self.report = CaptureReport()

    @property
    def busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def tracks(self, key: str) -> bool:
        return key in self._observed

    def reset(self, pattern=None):
        if self._worker is not None:
            self._worker.cancel()
        self._checks, self._pattern, self._paused, self._groups = _FrameChecks(), pattern, False, ()
        self._results.clear()
        self._gaps.clear()
        self._observed.clear()
        self._revision += 1
        self._totals = (0, 0, 0, 0, 0)
        self._publish()

    def pause(self):
        self._paused = True
        if self._worker is not None:
            self._worker.cancel()

    def resume(self):
        self._paused = False

    def wait(self, timeout_ms):
        if self.busy:
            self._worker.wait(timeout_ms)

    def update(self, groups: list[CaptureGroup], now: float, settle: float):
        selected = nlargest(_cr._MAX_GROUPS, groups, key=lambda g: (not g.submitted, max(f[3] for f in g.files)))
        observations, requests, gaps = {}, [], {}
        unnumbered = selected_count = 0
        for group in selected:
            prior = self._observed.get(group.key, {})
            first_seen = observations[group.key] = {file: prior.get(file, now) for file in group.files}
            if len(group.files) > _cr._MAX_FRAMES:
                latest = set(nlargest(_cr._MAX_FRAMES, group.files, key=lambda f: (first_seen[f], f[3])))
                files = [f for f in group.files if f in latest]
            else:
                files = group.files
            selected_count += len(files)
            stable = [f if f[2] > 0 and now - first_seen[f] >= settle else None for f in files]
            while stable and stable[-1] is None:
                stable.pop()
            start = next((i for i, f in enumerate(stable) if f is not None), len(stable))
            requests.append(_GroupRequest(group.key, group.name, tuple(stable[start:])))
            if self._pattern:
                if (found := self._numbered_gaps(group, first_seen, now - settle)) is None:
                    unnumbered += 1
                else:
                    gaps[group.key] = found
        self._observed, self._gaps = observations, gaps
        requests = tuple(requests)
        if requests != self._groups:
            if not requests:
                if self._worker is not None:
                    self._worker.cancel()
                self._checks = _FrameChecks()
            self._groups = requests
            self._revision += 1
            self._results = {g.key: self._results[g.key] for g in requests
                             if g.key in self._results and self._results[g.key].request == g}
        self._totals = (sum(len(g.files) for g in groups), len(groups), selected_count, len(selected), unnumbered)
        self._publish()
        self._dispatch()

    def _numbered_gaps(self, group, first_seen, settled_before):
        steps, settled = set(), []
        for file in group.files:
            if (match := self._pattern.fullmatch(file[0])) is None or (number := int(match[1])) in steps:
                return None
            steps.add(number)
            if file[2] > 0 and first_seen[file] <= settled_before:
                settled.append(number)
        if len(settled) < 2:
            return ()
        low, high = min(settled), max(settled)
        ordered = sorted(number for number in steps if low <= number <= high)
        return tuple(CaptureFinding(group.name, 'gap', s + 1, e - 1) for s, e in zip(ordered, ordered[1:]) if e - s > 1)

    def _publish(self):
        checked = unavailable = 0
        findings = []
        for group in self._groups:
            findings.extend(self._gaps.get(group.key, ()))
            if (result := self._results.get(group.key)) is not None:
                checked += result.checked
                unavailable += result.unavailable
                findings.extend(reversed(result.findings))
        report = CaptureReport(
            *self._totals[:4], checked, unavailable, self._totals[4],
            tuple(findings[:_cr._MAX_FINDINGS]), max(0, len(findings) - _cr._MAX_FINDINGS),
            self._failed_revision == self._revision)
        if report != self.report:
            self.report = report
            self.changed.emit(report)

    def _dispatch(self):
        if self._paused or self._worker is not None or self._failed_revision == self._revision:
            return
        if any(sum(f is not None for f in g.files) > (r.checked if r else 0)
               for g in self._groups for r in (self._results.get(g.key),)):
            self._worker = _ReviewWorker(self._checks, self._groups, parent=self)
            self._worker.finished.connect(self._worker_finished)
            self._worker.start()

    @pyqtSlot()
    def _worker_finished(self):
        worker, self._worker = self._worker, None
        if worker.checks is self._checks and not worker.cancelled:
            groups = {group.key: group for group in self._groups}
            for result in worker.results:
                if groups.get(result.request.key) == result.request:
                    self._results[result.request.key] = result
            if not worker.results and self._groups == worker.groups:
                self._failed_revision = self._revision
            self._publish()
        worker.deleteLater()
        self._dispatch()
