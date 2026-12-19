"""Pure helpers, constants, and lightweight Qt signals for RenderManager."""
from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot

from core.algorithms import default_base_frame
from locales import trans
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_STORAGE_UNSET = object()
_ECC_SCALE_RECOVERY = "ecc-scale-recovery"
_RENDER_STAGE_KEYS = {
    "waiting": "render_stage_waiting", "prepare": "render_stage_prepare", "align": "render_stage_align",
    "fuse": "render_stage_fuse", "mask": "fusion_mask_applying",
    "finalize": "render_stage_finalize", "publish": "render_stage_publish",
}
_ALIGNMENT_REASON_KEYS = {
    "low detector quality": "alignment_reason_low_quality",
    "motion outside limits": "alignment_reason_outside_limits",
    "horizontal shift outside limits": "alignment_reason_shift_x_limit",
    "vertical shift outside limits": "alignment_reason_shift_y_limit",
    "rotation outside limits": "alignment_reason_rotation_limit",
    "scale change outside limits": "alignment_reason_scale_limit",
    "reference alignment fell back": "alignment_reason_reference_fallback",
    "insufficient features": "alignment_reason_insufficient_features",
    "insufficient matches": "alignment_reason_insufficient_matches",
    "homography estimation failed": "alignment_reason_homography_failed",
    "ECC failed to converge": "alignment_reason_ecc_failed",
}


def _lazy(module, name):
    """Resolve a deferred render dependency at call time; keeps GUI startup light."""
    return getattr(__import__(module, fromlist=[name]), name)


def _base_frame(method, enabled):
    return default_base_frame(method, enabled)


def _brightness_option(window, option: str, method: str) -> bool:
    getter = getattr(window, "brightness_option_for", None)
    return bool(getter(option, method)) if callable(getter) else bool(getattr(window, option, False))


def _alignment_detail(entries, names, indices, *, status="failed"):
    for entry in entries:
        index = entry.get("frame_index")
        if entry.get("status") != status or not isinstance(index, int) or not 0 <= index < len(names):
            continue
        number = indices[index] + 1 if index < len(indices) else index + 1
        desc = trans.t("alignment_report_frame").format(
            number=number, name=names[index], method=entry.get("method", ""), status=trans.t(f"alignment_report_{status}"),
        )
        reason = entry.get("reason")
        if reason:
            desc += f"\n{trans.t('alignment_detail_reason')}: {trans.t(_ALIGNMENT_REASON_KEYS[reason]) if reason in _ALIGNMENT_REASON_KEYS else reason}"
        return desc
    return ""


def _with_queued_develop(frame, develop):
    from dataclasses import replace

    if isinstance(frame, _lazy("core.source_frames", "SourceFrame")) and frame._raw_kind:
        return replace(frame, _raw_develop_override=develop)
    if isinstance(frame, _lazy("core.source_frames", "ProcessedFrame")):
        source = _with_queued_develop(frame.source, develop)
        if source is not frame.source:
            return replace(frame, source=source)
    return frame


def _set_window_registration_state(window, images, included=(), frame_ids=(), filenames=()) -> None:
    window.registration_results = images
    window.registered_source_indices = list(included)
    window.registration_frame_ids = list(frame_ids)
    window.registration_filenames = list(filenames)


def _clear_output_selection(window) -> None:
    try:
        window.output_list.clearSelection()
        window.output_list.setCurrentRow(-1)
    except Exception:
        logger.debug("output list selection clear failed", exc_info=True)


class _StorageProbe(QObject):
    completed = pyqtSignal(object)

    def __init__(self, parent, on_complete):
        super().__init__(parent)
        self._on_complete = on_complete
        self.completed.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    @pyqtSlot(object)
    def _deliver(self, result):
        # Qt drops queued delivery to this slot if the window destroys the probe.
        self.deleteLater()
        self._on_complete(result)

    def start(self, estimate):
        import threading

        def run():
            from core.frame_storage import assess_scratch, scratch_directory

            try:
                with scratch_directory(separate=True, explicit_directory=None):
                    result = assess_scratch(*estimate)
            except Exception as exc:
                logger.info("storage preflight unavailable", exc_info=True)
                result = {"status": "unknown", "directory": None, "explicit": False, "reason": str(exc)}
            try:
                self.completed.emit(result)
            except RuntimeError:
                pass

        threading.Thread(target=run, name="openfocus-storage-preflight", daemon=True).start()


class _StorageCancellation:
    def __init__(self, manager, request):
        self.manager, self.request = manager, request

    def cancel(self):
        self.manager.cancel_storage_preflight(self.request)


class RenderSignals(QObject):
    """Lightweight render lifecycle notifications for UI observers."""

    render_started = pyqtSignal()
    render_finished = pyqtSignal(bool)
