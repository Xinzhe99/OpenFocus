"""Pure-Python elapsed time and ETA estimator for batch processing."""
from __future__ import annotations

from collections import deque
import math
import time
from typing import Callable


def format_duration(seconds: float) -> str:
    """Format non-negative seconds as ``MM:SS`` or ``H:MM:SS``."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "00:00"
    if not math.isfinite(value) or value <= 0.0:
        return "00:00"
    whole = int(value)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class BatchEtaEstimator:
    """Hybrid overall + rolling-window ETA estimator for batch jobs."""

    def __init__(self, total: int = 0, *, now: float | None = None, window: int = 12) -> None:
        t = time.monotonic() if now is None else float(now)
        self.started_at: float = t
        self.total: int = max(0, int(total))
        self.completed: int = 0
        self.last_completed_at: float = t
        self._window: int = max(1, int(window))
        self._recent: deque[float] = deque(maxlen=self._window)

    def update(self, completed: int, total: int, *, now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        if total >= 0:
            self.total = int(total)
        done = max(0, int(completed))
        if done > self.completed:
            delta = done - self.completed
            dt = max(0.0, t - self.last_completed_at)
            per_item = dt / delta
            for _ in range(min(delta, self._window)):
                self._recent.append(per_item)
            self.completed = done
            self.last_completed_at = t

    def elapsed_seconds(self, *, now: float | None = None) -> float:
        t = time.monotonic() if now is None else float(now)
        return max(0.0, t - self.started_at)

    def remaining_seconds(self, *, now: float | None = None) -> float | None:
        if self.total <= 0 or self.completed <= 0:
            return None
        if self.completed >= self.total:
            return 0.0
        t = time.monotonic() if now is None else float(now)
        overall_rate = max(0.0, self.last_completed_at - self.started_at) / self.completed
        if self.completed >= 3 and self._recent:
            recent_rate = sum(self._recent) / len(self._recent)
            rate = 0.5 * overall_rate + 0.5 * recent_rate
        else:
            rate = overall_rate
        return max(0.0, (self.total - self.completed) * rate - max(0.0, t - self.last_completed_at))

    def format_status_line(self, translate: Callable[[str], str], *, now: float | None = None) -> str:
        elapsed = format_duration(self.elapsed_seconds(now=now))
        if self.total > 0 and self.completed >= self.total:
            return translate("batch_eta_elapsed_only").format(elapsed=elapsed)
        remaining = self.remaining_seconds(now=now)
        if remaining is None:
            return translate("batch_eta_elapsed_estimating").format(elapsed=elapsed)
        return translate("batch_eta_elapsed_remaining").format(
            elapsed=elapsed,
            remaining=format_duration(remaining),
        )
