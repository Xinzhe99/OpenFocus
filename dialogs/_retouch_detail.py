"""Detail Brush of the retouch window: a stroke waits while its photo is found and read in the background."""
from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QMessageBox

from dialogs._retouch_widgets import _eliding_btn, _make_check_option
from dialogs._retouch_workers import _RetouchProgressDialog, _TaskWorker
from locales import trans
from ui._qt_builders import make_card
from ui.context_help import register_help_target
from ui.frame_pixels import safe_disconnect
from utils._retouch_detail import STRENGTH_RANGE, load_photo
from utils._retouch_hidden import CLEAREST
from utils.design_tokens import SPACE
from utils.platform_utils import configure_native_worker_stack

_SHOW_WAIT_MS = 300
_HARDNESS = 85          # percent; only fine detail is added, so a soft edge would just leave a blurry seam


class _DetailWorker(QThread):
    """Works out the detail for a stroke or for its next part, or reads the photo that was chosen."""

    ready = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)
    progress = pyqtSignal(int, int, int)

    def __init__(self, document, x, y, index, request, *, start=None):
        super().__init__()
        configure_native_worker_stack(self)
        self.document, self.place, self.index, self.request, self.start_point = document, (x, y), index, request, start

    def run(self):
        document, found, cancelled = self.document, None, self.isInterruptionRequested

        def progress(done, total):
            self.progress.emit(self.request, done, total)
        try:
            from core.source_frames import without_source_cache_growth
            with without_source_cache_growth():
                if self.start_point is not None:
                    hidden = document.hidden_detail
                    hidden.prepare(document, document.detail_step, hidden.along(document, self.start_point, self.place),
                                   cancelled, progress)
                elif self.index is None:
                    found = document.find_detail(*self.place, cancelled, progress)
                else:
                    load_photo(document, *self.place, self.index, cancelled=cancelled)
                    found = self.index, 0
            if not cancelled():
                self.ready.emit(self.request, found)
        except InterruptedError:
            pass
        except Exception as exc:
            if not cancelled():
                self.failed.emit(self.request, str(exc))
        finally:
            self.document = None


@dataclass
class _WaitingStroke:
    points: list
    automatic: bool
    begun: bool = False         # the first part is painted already
    notice: str = ""            # what was said about that part
    released: bool = False
    checked: str = ""


class _WholePictureWorker(_TaskWorker):
    """Adds the detail in the whole picture."""

    shared = pyqtSignal(int)

    def __init__(self, document):
        super().__init__()
        configure_native_worker_stack(self)
        self.document = document

    def run(self):
        try:
            self.result = self.document.recover_everywhere(
                self.isInterruptionRequested, lambda share: self.shared.emit(int(100 * share)))
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error = str(exc) or type(exc).__name__
        finally:
            self.cancelled = self.result != "committed" and self.isInterruptionRequested()
            self.document = None


class _RetouchDetailMixin:
    """Detail Brush options, and the stroke that is recorded until its photo is ready."""

    _waiting_stroke = _detail_worker = None
    _detail_request = 0
    _other_hardness = _HARDNESS     # of the Detail Brush while another tool is chosen, and the other way round

    def _build_detail_card(self, side, no_key: str) -> None:
        self.detail_options_box, options = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        self.num_detail_strength = self._make_number_row(
            "", *STRENGTH_RANGE, self.doc.detail_strength,
            trans.t("retouch_detail_strength_hint") + "\n" + no_key,
            self._on_detail_strength_changed, control_prefix="retouch_detail_strength")
        options.addWidget(self.num_detail_strength)
        self.chk_detail_auto, _ = _make_check_option(
            options, "retouch_detail_auto", trans.t("retouch_detail_auto_hint") + "\n" + no_key,
            lambda _on: self._cancel_waiting_stroke(), control_id="retouch_detail_auto")
        self.chk_detail_auto.setChecked(True)
        self.btn_detail_all = _eliding_btn(
            trans.t("retouch_detail_all"), self._recover_whole_picture, layout=options,
            tip=trans.t("retouch_detail_all_hint") + "\n" + no_key, control_id="retouch_detail_all")
        self._whole_picture_possible = self.doc.hidden_detail.has_recovery(self.doc)
        side.addWidget(self.detail_options_box)
        register_help_target(self.detail_options_box, "retouch_detail_options")

    def _on_detail_strength_changed(self, value: int) -> None:
        if not self._stroke_busy:
            self.doc.set_detail_strength(value)
            self._update_brush_labels()

    def _swap_hardness(self, before: str, tool: str) -> None:
        """The Detail Brush keeps a hardness of its own."""
        if (before == "detail") != (tool == "detail"):
            self._other_hardness, hardness = self.num_hardness.value(), self._other_hardness
            self.num_hardness.setValue(hardness)
            self._on_brush_changed()

    def _recover_whole_picture(self) -> None:
        if self._action_blocked() or self._source_loading:
            return
        from dialogs._retouch_ui import _retouch_attr
        worker = _WholePictureWorker(self.doc)
        dialog = _retouch_attr("_RetouchProgressDialog", _RetouchProgressDialog)(
            trans.t("retouch_detail_all"), trans.t("retouch_detail_all_working"), worker, self, modal=True, progress_total=100)
        dialog.progress_bar.setRange(0, 0)          # moves until the first photo is read

        def show(percent):
            dialog.progress_bar.setRange(0, 100)
            dialog.progress_bar.setValue(percent)
        worker.shared.connect(show)
        status, error, cancelled = self._run_progress_task(dialog)
        if error is not None:
            QMessageBox.critical(self, trans.t("msg_error"), error)
        elif status == "committed":
            self._refresh_result_display()
            text = trans.t("retouch_detail_all_done").format(
                share=f"{max(.01, 100 * self.doc.hidden_detail.changed_share):.2g}")
            self._set_notice(text)
            self.result_canvas.flash_hud(text)
        elif status == "oversize":
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_stroke_too_large"))
        elif status == "record_limit":
            self._show_record_limit()
        elif not cancelled:
            self._say_no_detail()
        self._update_dirty_ui()
        self._update_controls()

    def _wait_for_detail(self, x: float, y: float) -> bool:
        """Take the first point of a stroke; it is painted once its detail is ready."""
        automatic = self.chk_detail_auto.isChecked()
        if not automatic:
            self.doc.detail_step = 0
        if not (self.image_contains(x, y) if automatic else self.doc.source_valid_at(x, y)):
            self._set_notice(trans.t("retouch_source_unavailable"))
            return False
        self._start_waiting(_WaitingStroke([(x, y)], automatic), None if automatic else self.doc.frame_index)
        return True

    def _wait_for_next_part(self, x: float, y: float) -> bool:
        """Hold a stroke back where its detail is not worked out yet. False when it can go on."""
        doc = self.doc
        if doc.tool != "detail" or not doc.detail_step or not doc.stroke_active or doc._stroke_failure:
            return False
        start = doc._stroke["last"]
        if doc.hidden_detail.ready(doc.detail_step, doc.hidden_detail.along(doc, start, (x, y))):
            return False
        self._start_waiting(_WaitingStroke([(x, y)], True, begun=True, notice=self._notice), None, start=start)
        return True

    def _start_waiting(self, stroke, index, **options) -> None:
        from dialogs._retouch_ui import _retouch_attr
        self._detail_request += 1
        self._waiting_stroke = stroke
        worker = _retouch_attr("_DetailWorker", _DetailWorker)(self.doc, *stroke.points[0], index, self._detail_request, **options)
        self._launch_overlay_worker(
            worker, "_detail_worker", "_detail_request", "_detail_finished_callback",
            _retouch_attr("_DETAIL_WORKERS"), self._on_detail_ready, self._on_detail_failed, self._on_detail_finished,
            self._on_detail_progress)
        self._detail_timer.start()
        self._update_controls()

    def _show_detail_wait(self) -> None:
        """Keep the message up to date until the stroke is painted."""
        if self._waiting_stroke is not None:
            text = trans.t("retouch_detail_searching") + self._waiting_stroke.checked
            self.result_canvas.flash_hud(text)
            self._set_notice(text)
            self._detail_timer.start()

    def _on_detail_progress(self, request: int, done: int, total: int) -> None:
        if not self._closing and request == self._detail_request and self._waiting_stroke is not None:
            self._waiting_stroke.checked = f" ({done}/{total})"

    def _take_waiting_stroke(self, request: int):
        if self._closing or request != self._detail_request or self._waiting_stroke is None:
            return None
        stroke, self._waiting_stroke = self._waiting_stroke, None
        self._detail_timer.stop()
        self.result_canvas.flash_hud("")
        return stroke

    def _cancel_waiting_stroke(self, *, keep_painted: bool = True) -> bool:
        """Drop what was not painted yet of a stroke. False when nothing waits."""
        if self._waiting_stroke is None:
            return False
        begun, self._waiting_stroke = self._waiting_stroke.begun, None
        self._detail_request += 1
        self._detail_timer.stop()
        self._drop_detail_worker()
        self.result_canvas._drawing = False
        self.result_canvas.flash_hud("")
        self._clear_notice()
        if begun and keep_painted:
            self.end_stroke()
        elif begun:
            self.doc.cancel_stroke()
            self._reset_after_stroke(refresh=True)
        self._update_controls()
        return True

    def _drop_detail_worker(self) -> None:
        worker, self._detail_worker = self._detail_worker, None
        if worker is not None:
            safe_disconnect(worker.ready, self._on_detail_ready)
            safe_disconnect(worker.failed, self._on_detail_failed)
            safe_disconnect(worker.progress, self._on_detail_progress)
            worker.requestInterruption()

    def _on_detail_finished(self, request: int) -> None:
        if request == self._detail_request:
            self._detail_worker = None

    def _on_detail_failed(self, request: int, error: str) -> None:
        if self._take_waiting_stroke(request) is not None:
            self._stroke_failed(error)

    def _on_detail_ready(self, request: int, found) -> None:
        stroke = self._take_waiting_stroke(request)
        if stroke is None:
            return
        self._update_controls()
        if stroke.begun:
            self._set_notice(stroke.notice)
            self._paint_waiting(stroke, stroke.points)
            return
        started = False
        if found is None:
            self._say_no_detail()
        elif not self._painting_blocked():
            index, self.doc.detail_step = found
            self._select_frame(index)
            started = self._start_stroke(*stroke.points[0])
        if not started:
            self.result_canvas._drawing = False
            return
        if stroke.automatic:
            self._set_notice(trans.t("retouch_detail_more" if self.doc.detail_step == CLEAREST else "retouch_detail_found").format(
                i=index + 1, n=self.doc.frame_count))
        self._paint_waiting(stroke, stroke.points[1:])

    def _paint_waiting(self, stroke, points) -> None:
        """Paint what was held back; the rest waits again where it reaches the next part."""
        for x, y in points:
            self.stroke_to(x, y)
        if stroke.released:
            self.end_stroke()

    def _say_no_detail(self):
        self._set_notice(trans.t("retouch_detail_none") + " " + trans.t("retouch_detail_none_hint"))
        self.result_canvas.flash_hud(trans.t("retouch_detail_none"))
