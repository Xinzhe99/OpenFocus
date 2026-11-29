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

_MAX_GROUPS = 4
_MAX_FRAMES = 96
_MAX_FINDINGS = 24
_DECODE_BATCH = 6
_REVIEW_EDGE = 256

# File name, absolute path, byte size and modification time in nanoseconds.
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
    # Keep placeholders for newer files still being written, so pair checks do
    # not compare across an unstable intermediate frame.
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
        # Review one file as one capture. The source preview decoder also
        # handles EXIF orientation, reduced JPEG decoding, and embedded RAW.
        frames = scan_source(path, page_index=-1, should_cancel=cancelled)
        if not frames or not frames[0].preview_is_available:
            return None
        frame = frames[0]
        preview = frame.preview
        # Load this short-lived preview without inserting it into the shared
        # display cache used by the rest of the desktop.
        pixels = np.fromfile(preview.path, dtype=preview.dtype).reshape(preview.shape)
        pixels = to_display_uint8(_small(pixels, _REVIEW_EDGE))
        after = os.stat(path)
        if (after.st_size, after.st_mtime_ns) == (size, mtime):
            return _Sample(pixels, frame.native_shape, blake2b(pixels, digest_size=16).digest())
    except InterruptedError:
        raise
    except Exception:
        # Preview errors are advisory. The normal renderer owns decode errors.
        logger.debug('Could not review captured frame %s', path, exc_info=True)
    return None


class _FrameChecks:
    """Reuse one small preview per file version and one result per adjacent pair."""

    def __init__(self):
        self.samples: dict[CaptureFile, _Sample | None] = {}
        self.pairs: dict[tuple[CaptureFile, CaptureFile], str | None] = {}
        self._orb = None
        self._matcher = None
        self._window = None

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
        results = []
        pairs = {}
        for group in groups:
            if cancelled():
                raise InterruptedError
            results.append(self._group_result(group, pairs))
        self.pairs = pairs
        return tuple(results)

    def _group_result(self, group: _GroupRequest, pairs) -> _GroupResult:
        checked = unavailable = 0
        previous_file = previous = None
        exact = {}
        findings = []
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
                reference = previous_file
                pair = previous_file, file
                if pair in self.pairs:
                    kind = self.pairs[pair]
                else:
                    kind = self._compare(previous, sample)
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
        # Require geometrically consistent, spatially spread matches. A focus
        # change, a blank image or an unrelated scene may yield no estimate.
        h, w = previous.pixels.shape[:2]
        src_points, src_vectors = self._features(previous)
        dst_points, dst_vectors = self._features(current)
        if src_vectors is None or dst_vectors is None or min(len(src_vectors), len(dst_vectors)) < 12:
            return None
        matches = self._matcher.knnMatch(src_vectors, dst_vectors, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(good) < 12:
            return None
        src = src_points[[match.queryIdx for match in good]]
        dst = dst_points[[match.trainIdx for match in good]]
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
        dx = ((a - 1) * w / 2 + b * h / 2 + tx) / w
        dy = (-b * w / 2 + (a - 1) * h / 2 + ty) / h
        return (math.hypot(dx, dy) >= 0.12 or abs(math.atan2(b, a)) >= math.radians(8)
                or abs(math.hypot(a, b) - 1) >= 0.1)

    def _large_translation(self, previous: _Sample, current: _Sample) -> bool:
        # Sparse specimens may lack enough ORB features for a transform. Confirm
        # a strong phase peak against the overlapping images before flagging it.
        first = _gray(previous.pixels)
        second = _gray(current.pixels)
        h, w = first.shape
        if self._window is None or self._window.shape != first.shape:
            self._window = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(
            first.astype(np.float32), second.astype(np.float32), self._window)
        if (not all(math.isfinite(value) for value in (dx, dy, response)) or response < 0.25
                or math.hypot(dx / w, dy / h) < 0.12 or abs(dx) > w / 2 or abs(dy) > h / 2):
            return False
        x, y = round(dx), round(dy)
        left, right = max(0, -x), min(w, w - x)
        top, bottom = max(0, -y), min(h, h - y)
        source = first[top:bottom, left:right]
        target = second[top + y:bottom + y, left + x:right + x]
        if min(cv2.meanStdDev(source)[1].item(), cv2.meanStdDev(target)[1].item()) < 2:
            return False
        corrected = cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED).item()
        original = cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED).item()
        return corrected >= 0.7 and corrected >= original + 0.2


class _ReviewWorker(QThread):
    def __init__(self, checks, groups, parent):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.checks = checks
        self.groups = groups
        self.results = ()
        self.cancelled = False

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
        self._worker = None
        self._checks = _FrameChecks()
        self._pattern = None
        self._paused = False
        self._groups = ()
        self._results = {}
        self._observed: dict[str, dict[CaptureFile, float]] = {}
        self._revision = 0
        self._failed_revision = None
        self._totals = (0, 0, 0, 0, 0)
        self._gaps = {}
        self.report = CaptureReport()

    @property
    def busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def tracks(self, key: str) -> bool:
        return key in self._observed

    def reset(self, pattern=None):
        if self._worker is not None:
            self._worker.cancel()
        self._checks = _FrameChecks()
        self._pattern = pattern
        self._paused = False
        self._groups = ()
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
        # Active stacks take precedence over previously submitted stacks. Within
        # either category, show the most recently modified groups first.
        selected = nlargest(_MAX_GROUPS, groups, key=lambda group: (
            not group.submitted, max(file[3] for file in group.files)))
        observations = {}
        requests = []
        gaps = {}
        unnumbered = selected_count = 0
        for group in selected:
            prior = self._observed.get(group.key, {})
            first_seen = observations[group.key] = {file: prior.get(file, now) for file in group.files}
            if len(group.files) > _MAX_FRAMES:
                # Prefer new arrivals even when a copy preserves old file dates.
                latest = set(nlargest(_MAX_FRAMES, group.files, key=lambda file: (first_seen[file], file[3])))
                files = [file for file in group.files if file in latest]
            else:
                files = group.files
            selected_count += len(files)
            stable = [file if file[2] > 0 and now - first_seen[file] >= settle else None for file in files]
            while stable and stable[-1] is None:
                stable.pop()
            start = next((index for index, file in enumerate(stable) if file is not None), len(stable))
            requests.append(_GroupRequest(group.key, group.name, tuple(stable[start:])))
            if self._pattern:
                found = self._numbered_gaps(group, first_seen, now - settle)
                if found is None:
                    unnumbered += 1
                else:
                    gaps[group.key] = found
        self._observed = observations
        self._gaps = gaps
        requests = tuple(requests)
        if requests != self._groups:
            if not requests:
                if self._worker is not None:
                    self._worker.cancel()
                self._checks = _FrameChecks()
            self._groups = requests
            self._revision += 1
            self._results = {group.key: self._results[group.key] for group in requests
                             if group.key in self._results and self._results[group.key].request == group}
        self._totals = (sum(len(group.files) for group in groups), len(groups),
                        selected_count, len(selected), unnumbered)
        self._publish()
        self._dispatch()

    def _numbered_gaps(self, group, first_seen, settled_before):
        steps = set()
        settled = []
        for file in group.files:
            match = self._pattern.fullmatch(file[0])
            if match is None:
                return None
            number = int(match[1])
            if number in steps:
                return None
            steps.add(number)
            if file[2] > 0 and first_seen[file] <= settled_before:
                settled.append(number)
        if len(settled) < 2:
            return ()
        low, high = min(settled), max(settled)
        ordered = sorted(number for number in steps if low <= number <= high)
        return tuple(CaptureFinding(group.name, 'gap', start + 1, end - 1)
                     for start, end in zip(ordered, ordered[1:]) if end - start > 1)

    def _publish(self):
        checked = unavailable = 0
        findings = []
        for group in self._groups:
            findings.extend(self._gaps.get(group.key, ()))
            result = self._results.get(group.key)
            if result is not None:
                checked += result.checked
                unavailable += result.unavailable
                findings.extend(reversed(result.findings))
        report = CaptureReport(
            *self._totals[:4], checked, unavailable, self._totals[4],
            tuple(findings[:_MAX_FINDINGS]), max(0, len(findings) - _MAX_FINDINGS),
            self._failed_revision == self._revision,
        )
        if report != self.report:
            self.report = report
            self.changed.emit(report)

    def _dispatch(self):
        if self._paused or self._worker is not None or self._failed_revision == self._revision:
            return
        if any(sum(file is not None for file in group.files) > (result.checked if result else 0)
               for group in self._groups for result in (self._results.get(group.key),)):
            self._worker = _ReviewWorker(self._checks, self._groups, parent=self)
            self._worker.finished.connect(self._worker_finished)
            self._worker.start()

    @pyqtSlot()
    def _worker_finished(self):
        worker = self._worker
        self._worker = None
        if worker.checks is self._checks and not worker.cancelled:
            groups = {group.key: group for group in self._groups}
            for result in worker.results:
                key = result.request.key
                if groups.get(key) == result.request:
                    self._results[key] = result
            if not worker.results and self._groups == worker.groups:
                self._failed_revision = self._revision
            self._publish()
        worker.deleteLater()
        self._dispatch()
