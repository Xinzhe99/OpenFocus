"""Tests for output context menus and panning on the result canvas."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QContextMenuEvent, QMouseEvent, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QListWidget, QListWidgetItem, QWidget

from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputManager, OutputRecord
from core.algorithms import get_fusion
from locales import trans
from tests._support import wait_until
from ui.image_panels import ROICoordinatesDialog, _ResultZoomBar, create_result_panel, create_source_panel
from widgets.stepper import StepperSpinBox


def _mouse(widget, kind, pos, button, buttons):
    pt = QPointF(float(pos[0]), float(pos[1]))
    QApplication.sendEvent(widget, QMouseEvent(
        kind, pt, QPointF(widget.mapToGlobal(QPoint(int(pos[0]), int(pos[1])))),
        button, buttons, Qt.KeyboardModifier.NoModifier))


def _right_click_or_drag(widget, start, end=None):
    end = start if end is None else end
    _mouse(widget, QEvent.Type.MouseButtonPress, start, Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
    if end != start:
        _mouse(widget, QEvent.Type.MouseMove, end, Qt.MouseButton.NoButton, Qt.MouseButton.RightButton)
    _mouse(widget, QEvent.Type.MouseButtonRelease, end, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton)
    pt = QPoint(int(end[0]), int(end[1]))
    QApplication.sendEvent(widget, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pt, widget.mapToGlobal(pt)))
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.ContextMenu.value)


def _pixmap(w=320, h=240):
    pix = QPixmap(w, h)
    pix.fill(QColor(40, 80, 120))
    return pix


def _menu_structure(menu):
    return [("---", True, None) if a.isSeparator() else (
        a.text(), a.isEnabled(), _menu_structure(a.menu()) if a.menu() is not None else None)
        for a in menu.actions()]


class _DummyHost(QWidget):
    def __init__(self, gallery_controller=None):
        super().__init__()
        self.panel = create_result_panel()
        self.lbl_result_img = self.panel.image_label
        self.output_list = QListWidget(self)
        self.fusion_results, self.fusion_result, self.registration_results, self.image_paths, self.settings = [], None, [], [], {}
        self.render_manager = SimpleNamespace(_render_worker_active=lambda: False)
        self.export_manager = SimpleNamespace(**{
            n: (lambda *_a, **_kw: None) for n in (
                "export_layered_psd_dialog", "export_contrast_map_dialog",
                "export_defect_map_dialog", "export_rendered_depth_dialog")})
        self.gallery_controller = gallery_controller
        self.output_manager = OutputManager(self)

    def show_retouch_dialog(self, _item=None):
        return None

    def teardown(self, qapp):
        self.panel.widget.close()
        self.panel.widget.deleteLater()
        self.close()
        self.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("create_panel", [create_source_panel, create_result_panel])
def test_primary_drag_pans_and_stationary_hold_uses_loupe(qapp, create_panel):
    panel = create_panel()
    canvas = panel.image_label
    panel.widget.resize(660, 480)
    canvas.set_display_pixmap(_pixmap())
    panel.widget.show()
    qapp.processEvents()
    try:
        canvas.set_view_zoom(2.0)
        left = Qt.MouseButton.LeftButton
        no_button = Qt.MouseButton.NoButton
        press, move, release = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
                                QEvent.Type.MouseButtonRelease)
        start, end = (200, 160), (245, 190)
        for send_move in (True, False):
            before = QPointF(canvas._pan_offset)
            _mouse(canvas, press, start, left, left)
            if send_move:
                _mouse(canvas, move, end, no_button, left)
                assert canvas._pan_offset == before + QPointF(45, 30)
            _mouse(canvas, release, end, left, no_button)
            assert canvas._pan_offset == before + QPointF(45, 30)
            assert not canvas._magnifier_active

        before = QPointF(canvas._pan_offset)
        canvas._loupe_hold_timer.setInterval(1)
        _mouse(canvas, press, start, left, left)
        wait_until(lambda: canvas._magnifier_active, qapp=qapp,
                   message="stationary press did not activate the loupe")
        _mouse(canvas, move, end, no_button, left)
        assert canvas._magnifier_active and canvas._magnifier_pos == QPointF(*end)
        assert canvas._pan_offset == before
        _mouse(canvas, release, end, left, no_button)
        assert not canvas._magnifier_active
    finally:
        panel.widget.close()
        panel.widget.deleteLater()
        qapp.processEvents()


def test_result_canvas_right_click_drag_pan_and_roi_exit(qapp):
    source_panel, result_panel = create_source_panel(), create_result_panel()
    canvas = result_panel.image_label
    try:
        assert source_panel.image_label.right_drag_pan_enabled is True
        assert result_panel.image_label.right_drag_pan_enabled is False
        assert canvas.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu

        result_panel.widget.resize(640, 520)
        canvas.set_display_pixmap(_pixmap(320, 240))
        result_panel.widget.show()
        qapp.processEvents()
        assert canvas.height() > 200

        emitted = []
        canvas.customContextMenuRequested.connect(lambda pt: emitted.append((pt.x(), pt.y())))

        _right_click_or_drag(canvas, (120, 100))
        assert canvas._is_panning is False and canvas.cursor().shape() != Qt.CursorShape.ClosedHandCursor
        assert emitted == [(120, 100)] and canvas._pan_offset == QPointF(0, 0)

        emitted.clear()
        _right_click_or_drag(canvas, (120, 100), (170, 145))
        assert canvas._is_panning is False and canvas._pan_offset == QPointF(0, 0)
        assert canvas.cursor().shape() != Qt.CursorShape.ClosedHandCursor and emitted == [(170, 145)]

        canvas.set_view_zoom(2.0)
        canvas.set_space_pressed(True)
        _mouse(canvas, QEvent.Type.MouseButtonPress, (100, 100), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        _mouse(canvas, QEvent.Type.MouseMove, (125, 118), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
        _mouse(canvas, QEvent.Type.MouseButtonRelease, (125, 118), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
        canvas.set_space_pressed(False)
        assert canvas._pan_offset.x() == pytest.approx(25.0, abs=1e-6) and canvas._pan_offset.y() == pytest.approx(18.0, abs=1e-6)

        emitted.clear()
        roi_exited = []
        canvas.roiModeExitRequested.connect(lambda: roi_exited.append(True))
        canvas.roi_mode = True
        canvas.set_roi_rect(QRectF(80, 80, 120, 100))
        _right_click_or_drag(canvas, (10, 10))
        assert roi_exited == [True] and emitted == []
    finally:
        for p in (source_panel, result_panel):
            p.widget.close()
            p.widget.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize('right_first', [False, True])
@pytest.mark.parametrize('release_right_first', [False, True])
@pytest.mark.parametrize('context_on_press', [False, True])
def test_result_canvas_pans_with_both_buttons_and_keeps_right_click_menu(
        qapp, right_first, release_right_first, context_on_press):
    panel = create_result_panel()
    canvas = panel.image_label
    panel.widget.resize(640, 520)
    canvas.set_display_pixmap(_pixmap())
    panel.widget.show()
    qapp.processEvents()
    canvas.set_view_zoom(2)
    emitted = []
    canvas.customContextMenuRequested.connect(emitted.append)
    left, right, none = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton
    first, second = (right, left) if right_first else (left, right)
    release, last = (right, left) if release_right_first else (left, right)
    press = QEvent.Type.MouseButtonPress
    lift = QEvent.Type.MouseButtonRelease
    move = QEvent.Type.MouseMove
    start = (180, 160)
    pos = QPoint(*start)

    def context(point):
        QApplication.sendEvent(canvas, QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, point, canvas.mapToGlobal(point)))

    try:
        before = canvas._map_from_base(QPointF(160, 120))
        _mouse(canvas, press, start, first, first)
        if context_on_press and first == right:
            context(pos)
        _mouse(canvas, press, start, second, left | right)
        if context_on_press and second == right:
            context(pos)
        _mouse(canvas, move, (210, 180), none, left | right)
        _mouse(canvas, lift, (220, 185), release, last)
        if not context_on_press and release == right:
            context(QPoint(220, 185))
        _mouse(canvas, move, (245, 190), none, last)
        _mouse(canvas, lift, (245, 190), last, none)
        if not context_on_press and last == right:
            context(QPoint(245, 190))
        qapp.processEvents()
        assert canvas._map_from_base(QPointF(160, 120)) - before == QPointF(40, 25)
        assert emitted == []

        _mouse(canvas, press, start, right, right)
        if context_on_press:
            context(pos)
            assert emitted == []
        _mouse(canvas, lift, start, right, none)
        if not context_on_press:
            context(pos)
        qapp.processEvents()
        assert emitted == [pos]
    finally:
        panel.widget.close()
        panel.widget.deleteLater()
        qapp.processEvents()


def test_result_canvas_context_menu_matches_output_list_gallery_and_save(qapp, monkeypatch):
    host = _DummyHost()
    om, saved = host.output_manager, []
    monkeypatch.setattr(om, "save_output_image_as", saved.append)
    try:
        assert om.build_result_canvas_context_menu() is None
        img0, img1 = np.zeros((32, 32, 3), dtype=np.uint8), np.ones((32, 32, 3), dtype=np.uint8)
        rec0 = OutputRecord.create(img0, "Stack 1",
                                   context=SimpleNamespace(source_count=2, rendered_depth=np.zeros((32, 32), dtype=np.float32)),
                                   fusion_details=SimpleNamespace(defect_repair={"repaired_sites": 3}))
        rec1 = OutputRecord.create(img1, "Stack 2")
        item0, item1 = QListWidgetItem("Stack 1"), QListWidgetItem("Stack 2")
        item0.setData(OUTPUT_RECORD_ROLE, rec0)
        item1.setData(OUTPUT_RECORD_ROLE, rec1)
        host.output_list.addItem(item0)
        host.output_list.addItem(item1)
        host.fusion_results = [img0, img1]
        host.output_list.setCurrentItem(item1)
        host.fusion_result = img0
        host.lbl_result_img.set_display_pixmap(_pixmap(32, 32))

        canvas_menu = om.build_result_canvas_context_menu()
        assert canvas_menu is not None and canvas_menu.objectName() == "result_canvas_context_menu"
        assert host.output_list.currentItem() is item0
        assert _menu_structure(canvas_menu) == _menu_structure(om._build_output_context_menu(item0))
        export_menu = next(a.menu() for a in canvas_menu.actions() if a.text() == trans.t("output_export_menu"))
        save_action = next(a for a in export_menu.actions() if a.text() == trans.t("action_save_as"))
        assert save_action.isEnabled()
        save_action.trigger()
        assert saved == [item0]
        host.lbl_result_img.roi_mode = True
        assert om.build_result_canvas_context_menu() is None
    finally:
        host.teardown(qapp)

    called = []
    class _FakeGallery:
        def __init__(self, enabled):
            self.enabled = enabled
        def append_result_context_menu_actions(self, menu):
            if self.enabled:
                menu.addSeparator()
                act = menu.addAction("Upload to Gallery")
                act.setObjectName("action_upload_to_gallery")
                act.triggered.connect(lambda: called.append(True))

    img_g = np.zeros((24, 24, 3), dtype=np.uint8)
    rec_g = OutputRecord.create(img_g, "Stack 1")
    for enabled in (False, True):
        called.clear()
        gh = _DummyHost(gallery_controller=_FakeGallery(enabled))
        try:
            it = QListWidgetItem("Stack 1")
            it.setData(OUTPUT_RECORD_ROLE, rec_g)
            gh.output_list.addItem(it)
            gh.output_list.setCurrentItem(it)
            gh.fusion_results, gh.fusion_result = [img_g], img_g
            gh.lbl_result_img.set_display_pixmap(_pixmap(24, 24))
            menu = gh.output_manager.build_result_canvas_context_menu()
            names = [a.objectName() for a in menu.actions()]
            if enabled:
                assert "action_upload_to_gallery" in names
                next(a for a in menu.actions() if a.objectName() == "action_upload_to_gallery").trigger()
                assert called == [True]
            else:
                assert "action_upload_to_gallery" not in names
        finally:
            gh.teardown(qapp)


def test_result_line_follows_history_through_zoom_compare_and_empty(qapp):
    host = _DummyHost()
    panel, manager = host.panel, host.output_manager
    host.lbl_result_info, host.result_control_bar, host.result_slider = panel.info_label, panel.control_bar, panel.slider
    host.enable_ui_icc_preview = False
    host.label_manager = SimpleNamespace(
        _labels=SimpleNamespace(any_enabled=lambda _t: False),
        display_bgr_image=lambda _t, px, *_a, **_kw: px,
    )
    shared, legacy = np.zeros((42, 86, 3), dtype=np.uint8), np.zeros((23, 61, 3), dtype=np.uint8)
    recent = OutputRecord.create(shared, "Recent", context=SimpleNamespace(algorithm="openfocus_b"))
    older = OutputRecord.create(shared, "Older", context=SimpleNamespace(algorithm="openfocus_b"))
    recent.elapsed_seconds, older.elapsed_seconds = 2.75, 8.5
    aligned = OutputRecord.create(None, "Alignment", kind="aligned")
    for label, record in (("Recent", recent), ("Older", older), ("Legacy", None), ("Alignment", aligned)):
        item = QListWidgetItem(label)
        if record is not None:
            item.setData(OUTPUT_RECORD_ROLE, record)
        host.output_list.addItem(item)
    host.fusion_results = [shared, shared, legacy, None]
    host.output_list.currentRowChanged.connect(manager.display_current_output_row)
    panel.widget.resize(650, 440)
    panel.widget.show()
    prev_lang = trans.current_lang
    try:
        host.output_list.setCurrentRow(0)
        qapp.processEvents()
        assert panel.info_label.isVisible() and panel.slider.isHidden()
        assert panel.info_label.full_text().endswith(trans.t("info_total_time").format(2.75))
        panel.image_label.set_view_zoom(2.0)
        assert trans.t("status_res_fmt").format(86, 42) in panel.info_label.full_text()

        QTest.keyClick(host.output_list, Qt.Key.Key_Down)
        assert host.output_list.currentRow() == 1 and panel.info_label.full_text().endswith(trans.t("info_total_time").format(8.5))
        assert manager._displayed_output_item() is host.output_list.item(1)
        panel.view_stack.setCurrentIndex(1)
        assert not panel.info_label.isVisible()
        panel.view_stack.setCurrentIndex(0)
        assert panel.info_label.isVisible()

        method_key = get_fusion("openfocus_b").label_key
        for lang in trans.PACK_ORDER:
            trans.current_lang = lang
            manager.refresh_result_info()
            assert panel.info_label.full_text() == " · ".join((
                trans.t("info_fusion_method").format(trans.t(method_key)),
                trans.t("status_res_fmt").format(86, 42), trans.t("info_total_time").format(8.5)))

        QTest.keyClick(host.output_list, Qt.Key.Key_Down)
        assert panel.info_label.full_text() == trans.t("status_res_fmt").format(61, 23)
        aligned.aligned_frames, aligned.aligned_names = (legacy, legacy.copy()), ("first", "second")
        for idx, fr in enumerate(aligned.aligned_frames):
            manager._remember_registration_preview(manager._registration_cache_key(idx, fr, aligned), fr, fr, True)
        panel.slider.valueChanged.connect(manager.show_registration_result)
        QTest.keyClick(host.output_list, Qt.Key.Key_Down)
        assert panel.info_label.full_text() == "1 / 2" and panel.slider.isVisible() and panel.slider.isEnabled()
        panel.slider.setValue(1)
        assert panel.info_label.full_text() == "2 / 2"

        QTest.keyClick(host.output_list, Qt.Key.Key_Up)
        assert panel.info_label.full_text() == trans.t("status_res_fmt").format(61, 23)
        host.output_list.clear()
        host.fusion_results.clear()
        manager._sync_output_selection_after_removal(0)
        assert panel.info_label.full_text() == "" and not panel.info_label.isVisible() and manager.build_result_canvas_context_menu() is None
    finally:
        trans.current_lang = prev_lang
        host.teardown(qapp)


@pytest.mark.parametrize("with_selection", [False, True])
def test_roi_inside_right_click_emits_context_menu_and_dialog_enforces_bounds(qapp, with_selection):
    source_panel, result_panel = create_source_panel(), create_result_panel()
    canvas = result_panel.image_label
    try:
        assert source_panel.control_bar.height() == result_panel.control_bar.height() == 52
        src_zoom, res_zoom = source_panel.widget.findChild(_ResultZoomBar), result_panel.widget.findChild(_ResultZoomBar)
        assert src_zoom is not None and src_zoom.isHidden() and res_zoom is not None and res_zoom.isHidden()

        result_panel.widget.resize(640, 520)
        canvas.set_display_pixmap(_pixmap(320, 240))
        result_panel.widget.show()
        qapp.processEvents()
        assert res_zoom.isVisible()

        emitted, roi_exited = [], []
        canvas.customContextMenuRequested.connect(lambda pt: emitted.append((pt.x(), pt.y())))
        canvas.roiModeExitRequested.connect(lambda: roi_exited.append(True))
        canvas.roi_mode = True
        if with_selection:
            canvas.set_roi_rect(QRectF(80, 60, 120, 100))
        inside = canvas._map_from_base(QPointF(140, 110)).toPoint()
        pos = (inside.x(), inside.y())
        _right_click_or_drag(canvas, pos)
        assert roi_exited == [] and emitted == [pos]

        dialog = ROICoordinatesDialog(320, 240, QRectF(80, 60, 120, 100))
        try:
            for spin in (dialog.spin_x, dialog.spin_y, dialog.spin_w, dialog.spin_h):
                assert isinstance(spin, StepperSpinBox) and spin.minimumWidth() == spin.maximumWidth() == 132
            assert dialog.spin_w.minimum() == 5 and dialog.spin_h.minimum() == 5
            dialog.spin_x.setValue(310)
            assert dialog.spin_w.maximum() == 10
            dialog.spin_w.setValue(1)
            assert dialog.roi_rect() == QRectF(310, 60, 5, 100)
        finally:
            dialog.close()
            dialog.deleteLater()
    finally:
        for p in (source_panel, result_panel):
            p.widget.close()
            p.widget.deleteLater()
        qapp.processEvents()
