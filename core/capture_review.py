"""Bounded, advisory checks on individually stable watch-folder files."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from heapq import nlargest
import math
import os
import re

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot

from core.source_frames import _small, scan_source
from core.stack_review import analyze_frames
from utils.image_utils import to_display_uint8
from utils.logging_setup import get_logger
from utils.platform_utils import configure_native_worker_stack

logger = get_logger(__name__)
_MAX_GROUPS, _MAX_FRAMES, _MAX_FINDINGS, _DECODE_BATCH, _REVIEW_EDGE = 4, 96, 24, 6, 256
CaptureFile = tuple[str, str, int, int]


def compile_step_pattern(pattern: str) -> re.Pattern | None:
    """Read a literal filename template with one explicit decimal step field."""
    if not pattern:
        return None
    if pattern.count('{step}') != 1 or '/' in pattern or '\\' in pattern:
        raise ValueError('Expected a filename pattern with one {step} field')
    prefix, suffix = pattern.split('{step}')
    if any(mark in prefix + suffix for mark in '{}*?'):
        raise ValueError('Only literal filename text and {step} are accepted')
    return re.compile(re.escape(prefix) + r'([0-9]{1,12})' + re.escape(suffix), re.IGNORECASE)


@dataclass(frozen=True)
class CaptureGroup:
    key: str
    name: str
    files: list[CaptureFile]
    submitted: bool = False


@dataclass(frozen=True)
class CaptureFinding:
    group: str
    kind: str
    first: str | int
    second: str | int


@dataclass(frozen=True)
class CaptureReport:
    total_files: int = 0
    total_groups: int = 0
    selected_files: int = 0
    selected_groups: int = 0
    checked: int = 0
    unavailable: int = 0
    unnumbered_groups: int = 0
    findings: tuple[CaptureFinding, ...] = ()
    hidden_findings: int = 0
    failed: bool = False


@dataclass(frozen=True)
class _GroupRequest:
    key: str
    name: str
    files: tuple[CaptureFile | None, ...]


@dataclass(frozen=True)
class _GroupResult:
    request: _GroupRequest
    checked: int
    unavailable: int
    findings: tuple[CaptureFinding, ...]


@dataclass
class _Sample:
    pixels: np.ndarray
    native_shape: tuple[int, ...]
    digest: bytes
    features: tuple | None = None


def _gray(pixels):
    return pixels if pixels.ndim == 2 else cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)


def _read_sample(file: CaptureFile, cancelled) -> _Sample | None:
    _, path, size, mtime = file
    try:
        before = os.stat(path)
        if (before.st_size, before.st_mtime_ns) != (size, mtime):
            return None
        frames = scan_source(path, page_index=-1, should_cancel=cancelled)
        if not frames or not frames[0].preview_is_available:
            return None
        frame = frames[0]
        preview = frame.preview
        pixels = to_display_uint8(_small(np.fromfile(preview.path, dtype=preview.dtype).reshape(preview.shape), _REVIEW_EDGE))
        after = os.stat(path)
        if (after.st_size, after.st_mtime_ns) == (size, mtime):
            return _Sample(pixels, frame.native_shape, blake2b(pixels, digest_size=16).digest())
    except InterruptedError:
        raise
    except Exception:
        logger.debug('Could not review captured frame %s', path, exc_info=True)
    return None


class _FrameChecks:
    def __init__(self):
        self.samples: dict[CaptureFile, _Sample | None] = {}
        self.pairs: dict[tuple[CaptureFile, CaptureFile], str | None] = {}
        self._orb = self._matcher = self._window = None

    def review(self, groups: tuple[_GroupRequest, ...], cancelled) -> tuple[_GroupResult, ...]:
        wanted = {file for group in groups for file in group.files if file is not None}
        for stale in self.samples.keys() - wanted:
            del self.samples[stale]
        budget = _DECODE_BATCH
        for group in groups:
            for file in group.files:
                if cancelled():
                    raise InterruptedError
                if file is not None and file not in self.samples:
                    self.samples[file] = _read_sample(file, cancelled)
                    budget -= 1
                    if not budget:
                        break
            if not budget:
                break
        results, pairs = [], {}
        for group in groups:
            if cancelled():
                raise InterruptedError
            results.append(self._group_result(group, pairs))
        self.pairs = pairs
        return tuple(results)

    def _group_result(self, group: _GroupRequest, pairs) -> _GroupResult:
        checked = unavailable = 0
        previous_file = previous = None
        exact, findings = {}, []
        for file in group.files:
            sample = self.samples.get(file)
            if file in self.samples:
                checked += 1
                unavailable += sample is None
            if sample is None:
                previous_file = previous = None
                continue
            reference = exact.setdefault((sample.native_shape, sample.digest), file)
            kind = 'duplicate' if reference != file else None
            if kind is None and previous is not None:
                reference, pair = previous_file, (previous_file, file)
                kind = self.pairs[pair] if pair in self.pairs else self._compare(previous, sample)
                pairs[pair] = kind
            if kind is not None:
                findings.append(CaptureFinding(group.name, kind, file[0], reference[0]))
            previous_file, previous = file, sample
        return _GroupResult(group, checked, unavailable, tuple(findings))

    def _compare(self, previous: _Sample, current: _Sample) -> str | None:
        if previous.native_shape != current.native_shape:
            return None
        if analyze_frames((previous.pixels, current.pixels)):
            return 'duplicate'
        try:
            h, w = previous.pixels.shape[:2]
            if min(h, w) < 48 or (h, w) != current.pixels.shape[:2]:
                return None
            motion = self._similarity_motion(previous, current)
            if motion is None:
                motion = self._large_translation(previous, current)
            return 'shift' if motion else None
        except cv2.error:
            return None

    def _features(self, sample: _Sample):
        if sample.features is None:
            if self._orb is None:
                self._orb = cv2.ORB_create(nfeatures=320, edgeThreshold=16, fastThreshold=12)
                self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            points, vectors = self._orb.detectAndCompute(_gray(sample.pixels), None)
            sample.features = np.array([point.pt for point in points], np.float32), vectors
        return sample.features

    def _similarity_motion(self, previous: _Sample, current: _Sample) -> bool | None:
        h, w = previous.pixels.shape[:2]
        src_pts, src_vec = self._features(previous)
        dst_pts, dst_vec = self._features(current)
        if src_vec is None or dst_vec is None or min(len(src_vec), len(dst_vec)) < 12:
            return None
        good = [p[0] for p in self._matcher.knnMatch(src_vec, dst_vec, k=2)
                if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < 12:
            return None
        src, dst = src_pts[[m.queryIdx for m in good]], dst_pts[[m.trainIdx for m in good]]
        matrix, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.0, maxIters=160)
        if matrix is None or inliers is None:
            return None
        mask = inliers.ravel().astype(bool)
        if np.unique(dst[mask], axis=0).shape[0] < max(12, 0.6 * len(good)):
            return None
        spread_x, spread_y = np.ptp(src[mask], axis=0)
        if spread_x < 0.2 * w or spread_y < 0.2 * h:
            return None
        a, b, tx = matrix[0]
        _, _, ty = matrix[1]
        dx, dy = ((a - 1) * w / 2 + b * h / 2 + tx) / w, (-b * w / 2 + (a - 1) * h / 2 + ty) / h
        return (math.hypot(dx, dy) >= 0.12 or abs(math.atan2(b, a)) >= math.radians(8)
                or abs(math.hypot(a, b) - 1) >= 0.1)

    def _large_translation(self, previous: _Sample, current: _Sample) -> bool:
        first, second = _gray(previous.pixels), _gray(current.pixels)
        h, w = first.shape
        if self._window is None or self._window.shape != first.shape:
            self._window = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(first.astype(np.float32), second.astype(np.float32), self._window)
        if (not all(math.isfinite(v) for v in (dx, dy, response)) or response < 0.25
                or math.hypot(dx / w, dy / h) < 0.12 or abs(dx) > w / 2 or abs(dy) > h / 2):
            return False
        x, y = round(dx), round(dy)
        left, right, top, bottom = max(0, -x), min(w, w - x), max(0, -y), min(h, h - y)
        source, target = first[top:bottom, left:right], second[top + y:bottom + y, left + x:right + x]
        if min(cv2.meanStdDev(source)[1].item(), cv2.meanStdDev(target)[1].item()) < 2:
            return False
        return (cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED).item() >= max(
            0.7, cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED).item() + 0.2))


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
        selected = nlargest(_MAX_GROUPS, groups, key=lambda g: (not g.submitted, max(f[3] for f in g.files)))
        observations, requests, gaps = {}, [], {}
        unnumbered = selected_count = 0
        for group in selected:
            prior = self._observed.get(group.key, {})
            first_seen = observations[group.key] = {file: prior.get(file, now) for file in group.files}
            if len(group.files) > _MAX_FRAMES:
                latest = set(nlargest(_MAX_FRAMES, group.files, key=lambda f: (first_seen[f], f[3])))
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
            tuple(findings[:_MAX_FINDINGS]), max(0, len(findings) - _MAX_FINDINGS),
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
