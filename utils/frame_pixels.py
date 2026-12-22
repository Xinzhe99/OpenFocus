"""Bounded preview geometry and thread-safe progress state for lazy consumers."""
from copy import copy
import threading

PREVIEW_MAX_SIDE = 1200
PIXEL_PROGRESS_DELAY_MS = 250

_pixel_worker_runner = None


def register_pixel_worker_runner(runner) -> None:
    """Register the desktop UI background pixel runner (called by ui.frame_pixels)."""
    global _pixel_worker_runner
    _pixel_worker_runner = runner


def preview_label_config(config, source_shape, preview_shape):
    """Map absolute working-image label coordinates onto a preview."""
    sx, sy = preview_shape[1] / source_shape[1], preview_shape[0] / source_shape[0]
    result = copy(config)
    for name, factor in (("x_location", sx), ("y_location", sy), ("font_size", min(sx, sy))):
        if isinstance(result, dict):
            result[name] = float(result.get(name, 0)) * factor
        else:
            setattr(result, name, float(getattr(result, name)) * factor)
    return result


def preview_scale_config(config, source_shape, preview_shape):
    if not config or source_shape[:2] == preview_shape[:2]:
        return config
    result = dict(config)
    scale = preview_shape[1] / source_shape[1]
    result["px_um"] /= scale
    result["font_size"] = result.get("font_size", 0) * scale
    return result


class PixelProgress:
    """Thread-safe progress handle shared by a pixel operation and its dialog."""

    def __init__(self):
        self._lock = threading.Lock()
        self._done = self._total = 0
        self._cancel = threading.Event()

    def update(self, done, total=None):
        with self._lock:
            self._done = int(done)
            if total is not None:
                self._total = int(total)

    def snapshot(self):
        with self._lock:
            return self._done, self._total

    def cancel(self):
        self._cancel.set()

    @property
    def cancelled(self):
        return self._cancel.is_set()


def run_pixel_worker(parent, title, operation, *, show_progress=True,
                     progress=None, cancellable=False, delay_ms=PIXEL_PROGRESS_DELAY_MS):
    """Run ``operation`` via the registered desktop worker, or directly when headless."""
    runner = _pixel_worker_runner
    if runner is not None:
        return runner(parent, title, operation, show_progress=show_progress,
                      progress=progress, cancellable=cancellable, delay_ms=delay_ms)
    return operation()


def invoke_pixel_worker(worker_fn, parent, title, operation, *, progress=None,
                        cancellable=False, show_progress=True):
    """Call ``worker_fn`` passing progress kwargs only when supported."""
    if worker_fn is run_pixel_worker or worker_fn is _pixel_worker_runner:
        return worker_fn(parent, title, operation, show_progress=show_progress,
                         progress=progress, cancellable=cancellable)
    return worker_fn(parent, title, operation)


def preview_pixels(frame, parent=None):
    """Return bounded display pixels, generating missing previews off the UI thread when active."""
    from core.source_frames import ProcessedFrame, SourceFrame, display_image
    if isinstance(frame, ProcessedFrame) or (isinstance(frame, SourceFrame) and frame.preview is None):
        return run_pixel_worker(parent, "OpenFocus", lambda: display_image(frame))
    return display_image(frame)
