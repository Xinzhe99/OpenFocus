"""The selected photo of the retouch window in full resolution, loaded after its quick preview."""
from __future__ import annotations

import weakref

import numpy as np

from utils.logging_setup import get_logger

_logger = get_logger(__name__)
_REST_MS = 200                              # how long a photo stays selected before it is loaded in full
_KEEP_BYTES = (64 << 20, 512 << 20)         # least and most for the pictures of recent photos


class _RetouchSharpSourceMixin:
    """Large photos first appear as a small preview, which is quick to browse but blurry when enlarged."""

    _sharp_worker = None

    def _wants_sharp_source(self) -> bool:
        """Whether the screen shows the selected photo larger than its preview."""
        display = self._source_clean_display
        if (self._closing or self.doc is None or not self._source_ready or display is None
                or self._source_display_index != self.doc.frame_index or self._source_request in self._sharp_failed):
            return False
        frame = self.doc.active_frame
        shown = min(1.0, self.view.scale * max(1.0, self.source_canvas.devicePixelRatioF()))
        return max(display.shape[:2]) < max(frame.width, frame.height) * shown - 1

    def _update_sharp_source(self) -> None:
        if self._sharp_worker is None and not self._sharp_timer.isActive() and self._wants_sharp_source():
            self._sharp_timer.start()

    def _drop_sharp_source(self) -> None:
        """Stop loading a photo that is not selected any more."""
        self._sharp_timer.stop()
        if self._sharp_worker is not None:
            self._sharp_worker.requestInterruption()

    def _load_sharp_source(self) -> None:
        if self._sharp_worker is not None or not self._wants_sharp_source():
            return
        from dialogs import retouch
        index, metadata = self.doc.frame_index, getattr(self.record.context, "linear_dng_metadata", None)
        worker = retouch._SourceWorker(self.doc.frames[index], index, self._source_request, metadata,
                                       self.doc.prepared_source(index), self._source_develop_threads(metadata))
        self._sharp_worker = worker
        retouch._SOURCE_WORKERS.add(worker)
        self._set_source_header(index, loading=True)
        dialog_ref = weakref.ref(self)

        def finished():
            retouch._SOURCE_WORKERS.discard(worker)
            dialog = dialog_ref()
            try:
                if dialog is not None:
                    dialog._sharp_source_finished(worker)
            finally:
                worker.input_frame = worker.prepared = worker.pixels = None
                worker.display = worker.masked_display = worker.valid = worker.display_valid = worker.error = None
                worker.deleteLater()

        worker.finished.connect(finished)
        worker.start()

    def _sharp_source_finished(self, worker) -> None:
        if self._sharp_worker is not worker:
            return
        self._sharp_worker = None
        if self._closing:
            return
        if worker.request != self._source_request or not self._source_ready:
            self._update_sharp_source()
            return
        index = worker.index
        self._set_source_header(index)
        if worker.display is None:
            if worker.error is not None:
                self._sharp_failed.add(worker.request)          # its preview stays
                _logger.warning("could not show photo %d in full resolution: %s", index + 1, worker.error)
            return
        if worker.pixels is not None:
            self.doc.retain_prepared_source(index, worker.pixels, worker.valid, mask_ready=worker.native_valid_ready)
        self._display_proxy_budget = _keep_bytes()
        self._remember_display_proxy(index, worker.display, worker.display_valid, worker.masked_display)
        self._publish_source(index, worker.request, worker.display, worker.display_valid, worker.masked_display)


def _keep_bytes() -> int:
    from utils._retouch_detail import _free_memory
    return int(np.clip(_free_memory() // 16, *_KEEP_BYTES))
