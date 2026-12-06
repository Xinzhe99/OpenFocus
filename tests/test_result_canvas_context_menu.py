"""Tests for disabling right-drag pan and showing the output context menu on the result canvas."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QContextMenuEvent, QMouseEvent, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QListWidget, QListWidgetItem, QWidget

from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputManager, OutputRecord
from core.algorithms import get_fusion
from locales import trans
from ui.image_panels import create_result_panel, create_source_panel


def _mouse(widget, kind, pos, button, buttons):
    pt = QPointF(float(pos[0]), float(pos[1]))
    global_pt = QPointF(widget.mapToGlobal(QPoint(int(pos[0]), int(pos[1]))))
    ev = QMouseEvent(kind, pt, global_pt, button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, ev)


def _send_mouse_context_event(widget, pos):
    pt = QPoint(int(pos[0]), int(pos[1]))
    ctx = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pt, widget.mapToGlobal(pt))
    QApplication.sendEvent(widget, ctx)


def _pixmap(w=320, h=240):
    pix = QPixmap(w, h)
    pix.fill(QColor(40, 80, 120))
    return pix


def test_panel_defaults_disable_right_drag_pan_only_on_result_canvas(qapp):
    source_panel = create_source_panel()
    result_panel = create_result_panel()
    try:
        assert source_panel.image_label.right_drag_pan_enabled is True
        assert result_panel.image_label.right_drag_pan_enabled is False
        assert result_panel.image_label.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    finally:
        source_panel.widget.close()
        source_panel.widget.deleteLater()
        result_panel.widget.close()
        result_panel.widget.deleteLater()
        qapp.processEvents()


def test_result_canvas_right_click_and_drag_do_not_pan_and_emit_context_menu_once(qapp):
    panel = create_result_panel()
    canvas = panel.image_label
    # The panel's layout sizes the canvas once shown. Give the window room so
    # the canvas stays larger than the pan margin whatever fonts earlier tests set.
    panel.widget.resize(640, 520)
    canvas.set_display_pixmap(_pixmap(320, 240))
    panel.widget.show()
    qapp.processEvents()
    assert canvas.height() > 200

    emitted = []
    canvas.customContextMenuRequested.connect(lambda pt: emitted.append((pt.x(), pt.y())))

    try:
        # 1. Plain right click + trailing mouse ContextMenuEvent -> emits once, zero pan
        p0 = (120, 100)
        _mouse(canvas, QEvent.Type.MouseButtonPress, p0,
               Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
        assert canvas._is_panning is False
        assert canvas.cursor().shape() != Qt.CursorShape.ClosedHandCursor
        _mouse(canvas, QEvent.Type.MouseButtonRelease, p0,
               Qt.MouseButton.RightButton, Qt.MouseButton.NoButton)
        _send_mouse_context_event(canvas, p0)
        assert emitted == [p0]
        assert canvas._pan_offset == QPointF(0, 0)

        # 2. Right drag -> still no pan, and ContextMenuEvent fires cleanly
        emitted.clear()
        p1 = (170, 145)
        _mouse(canvas, QEvent.Type.MouseButtonPress, p0,
               Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
        _mouse(canvas, QEvent.Type.MouseMove, p1,
               Qt.MouseButton.NoButton, Qt.MouseButton.RightButton)
        assert canvas._is_panning is False
        assert canvas._pan_offset == QPointF(0, 0)
        assert canvas.cursor().shape() != Qt.CursorShape.ClosedHandCursor
        _mouse(canvas, QEvent.Type.MouseButtonRelease, p1,
               Qt.MouseButton.RightButton, Qt.MouseButton.NoButton)
        _send_mouse_context_event(canvas, p1)
        assert emitted == [p1]
        assert canvas._pan_offset == QPointF(0, 0)

        # 3. Space + left drag still pans the result canvas when zoomed
        canvas.set_view_zoom(2.0)
        canvas.set_space_pressed(True)
        _mouse(canvas, QEvent.Type.MouseButtonPress, (100, 100),
               Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
        _mouse(canvas, QEvent.Type.MouseMove, (125, 118),
               Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
        _mouse(canvas, QEvent.Type.MouseButtonRelease, (125, 118),
               Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
        canvas.set_space_pressed(False)
        assert canvas._pan_offset.x() == pytest.approx(25.0, abs=1e-6)
        assert canvas._pan_offset.y() == pytest.approx(18.0, abs=1e-6)

        # 4. ROI mode right-click outside ROI exits ROI mode without firing context menu
        emitted.clear()
        roi_exited = []
        canvas.roiModeExitRequested.connect(lambda: roi_exited.append(True))
        canvas.roi_mode = True
        canvas.set_roi_rect(QRectF(80, 80, 120, 100))
        _mouse(canvas, QEvent.Type.MouseButtonPress, (10, 10),
               Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
        _mouse(canvas, QEvent.Type.MouseButtonRelease, (10, 10),
               Qt.MouseButton.RightButton, Qt.MouseButton.NoButton)
        _send_mouse_context_event(canvas, (10, 10))
        assert roi_exited == [True]
        assert emitted == []
    finally:
        panel.widget.close()
        panel.widget.deleteLater()
        qapp.processEvents()


def _menu_structure(menu):
    items = []
    for action in menu.actions():
        if action.isSeparator():
            items.append(("---", True, None))
            continue
        sub = action.menu()
        items.append((
            action.text(),
            action.isEnabled(),
            _menu_structure(sub) if sub is not None else None,
        ))
    return items


class _DummyHost(QWidget):
    def __init__(self, gallery_controller=None):
        super().__init__()
        self.panel = create_result_panel()
        self.lbl_result_img = self.panel.image_label
        self.output_list = QListWidget(self)
        self.fusion_results = []
        self.fusion_result = None
        self.registration_results = []
        self.image_paths = []
        self.settings = {}
        self.saved_targets = []
        self.render_manager = SimpleNamespace(_render_worker_active=lambda: False)
        self.export_manager = SimpleNamespace(
            export_layered_psd_dialog=lambda *_a: None,
            export_contrast_map_dialog=lambda *_a: None,
            export_defect_map_dialog=lambda *_a: None,
            export_rendered_depth_dialog=lambda *_a, **_kw: None,
        )
        self.gallery_controller = gallery_controller
        self.output_manager = OutputManager(self)

    def show_retouch_dialog(self, _item=None):
        return None


def test_result_canvas_context_menu_matches_output_list_and_triggers_save(qapp, monkeypatch):
    host = _DummyHost()
    om = host.output_manager
    saved_targets = []
    monkeypatch.setattr(om, "save_output_image_as", lambda item: saved_targets.append(item))

    try:
        # Empty canvas -> no menu
        assert om.build_result_canvas_context_menu() is None

        img0 = np.zeros((32, 32, 3), dtype=np.uint8)
        img1 = np.ones((32, 32, 3), dtype=np.uint8)
        rec0 = OutputRecord.create(
            img0,
            "Stack 1",
            context=SimpleNamespace(
                source_count=2,
                rendered_depth=np.zeros((32, 32), dtype=np.float32),
            ),
            fusion_details=SimpleNamespace(defect_repair={"repaired_sites": 3}),
        )
        rec1 = OutputRecord.create(img1, "Stack 2")

        item0 = QListWidgetItem("Stack 1")
        item0.setData(OUTPUT_RECORD_ROLE, rec0)
        item1 = QListWidgetItem("Stack 2")
        item1.setData(OUTPUT_RECORD_ROLE, rec1)

        host.output_list.addItem(item0)
        host.output_list.addItem(item1)
        host.fusion_results = [img0, img1]

        # Display img0 while output_list selection is currently on item1 -> menu resolves item0 and selects it
        host.output_list.setCurrentItem(item1)
        host.fusion_result = img0
        host.lbl_result_img.set_display_pixmap(_pixmap(32, 32))

        canvas_menu = om.build_result_canvas_context_menu()
        assert canvas_menu is not None
        assert canvas_menu.objectName() == "result_canvas_context_menu"
        assert host.output_list.currentItem() is item0

        list_menu = om._build_output_context_menu(item0)
        assert _menu_structure(canvas_menu) == _menu_structure(list_menu)

        # Verify Save As triggers against item0
        export_menu = next(
            act.menu() for act in canvas_menu.actions()
            if act.text() == trans.t("output_export_menu")
        )
        save_action = next(
            act for act in export_menu.actions()
            if act.text() == trans.t("action_save_as")
        )
        assert save_action.isEnabled()
        save_action.trigger()
        assert saved_targets == [item0]

        # ROI mode suppresses result canvas menu
        host.lbl_result_img.roi_mode = True
        assert om.build_result_canvas_context_menu() is None
    finally:
        host.panel.widget.close()
        host.panel.widget.deleteLater()
        host.close()
        host.deleteLater()
        qapp.processEvents()


def test_result_canvas_context_menu_appends_gallery_only_when_enabled(qapp):
    called = []

    class _FakeGallery:
        def __init__(self, enabled):
            self.enabled = enabled

        def append_result_context_menu_actions(self, menu):
            if not self.enabled:
                return
            menu.addSeparator()
            act = menu.addAction("Upload to Gallery")
            act.setObjectName("action_upload_to_gallery")
            act.triggered.connect(lambda: called.append(True))

    img0 = np.zeros((24, 24, 3), dtype=np.uint8)
    rec0 = OutputRecord.create(img0, "Stack 1")

    for enabled in (False, True):
        called.clear()
        host = _DummyHost(gallery_controller=_FakeGallery(enabled))
        try:
            item0 = QListWidgetItem("Stack 1")
            item0.setData(OUTPUT_RECORD_ROLE, rec0)
            host.output_list.addItem(item0)
            host.output_list.setCurrentItem(item0)
            host.fusion_results = [img0]
            host.fusion_result = img0
            host.lbl_result_img.set_display_pixmap(_pixmap(24, 24))

            menu = host.output_manager.build_result_canvas_context_menu()
            assert menu is not None
            names = [a.objectName() for a in menu.actions()]
            if enabled:
                assert "action_upload_to_gallery" in names
                act = next(a for a in menu.actions() if a.objectName() == "action_upload_to_gallery")
                act.trigger()
                assert called == [True]
            else:
                assert "action_upload_to_gallery" not in names
        finally:
            host.panel.widget.close()
            host.panel.widget.deleteLater()
            host.close()
            host.deleteLater()
            qapp.processEvents()


def test_result_line_follows_history_through_zoom_compare_and_empty(qapp):
    host = _DummyHost()
    panel = host.panel
    manager = host.output_manager
    host.lbl_result_info = panel.info_label
    host.result_control_bar = panel.control_bar
    host.result_slider = panel.slider
    host.enable_ui_icc_preview = False
    host.label_manager = SimpleNamespace(
        _labels=SimpleNamespace(any_enabled=lambda _target: False),
        display_bgr_image=lambda _target, pixels, *_args, **_kwargs: pixels,
    )
    shared = np.zeros((42, 86, 3), dtype=np.uint8)
    recent = OutputRecord.create(shared, 'Recent', context=SimpleNamespace(algorithm='openfocus_b'))
    recent.elapsed_seconds = 2.75
    older = OutputRecord.create(shared, 'Older', context=SimpleNamespace(algorithm='openfocus_b'))
    older.elapsed_seconds = 8.5
    legacy = np.zeros((23, 61, 3), dtype=np.uint8)
    aligned = OutputRecord.create(None, 'Alignment', kind='aligned')
    for label, record in [('Recent', recent), ('Older', older), ('Legacy', None), ('Alignment', aligned)]:
        item = QListWidgetItem(label)
        if record is not None:
            item.setData(OUTPUT_RECORD_ROLE, record)
        host.output_list.addItem(item)
    host.fusion_results = [shared, shared, legacy, None]
    host.output_list.currentRowChanged.connect(manager.display_current_output_row)
    panel.widget.resize(650, 440)
    panel.widget.show()
    previous_lang = trans.current_lang

    try:
        host.output_list.setCurrentRow(0)
        qapp.processEvents()
        assert panel.info_label.isVisible()
        assert panel.slider.isHidden()
        assert panel.info_label.full_text().endswith(trans.t('info_total_time').format(2.75))
        panel.image_label.set_view_zoom(2.0)
        assert trans.t('status_res_fmt').format(86, 42) in panel.info_label.full_text()

        QTest.keyClick(host.output_list, Qt.Key.Key_Down)
        assert host.output_list.currentRow() == 1
        assert panel.info_label.full_text().endswith(trans.t('info_total_time').format(8.5))
        assert manager._displayed_output_item() is host.output_list.item(1)
        panel.view_stack.setCurrentIndex(1)
        assert not panel.info_label.isVisible()
        panel.view_stack.setCurrentIndex(0)
        assert panel.info_label.isVisible()

        method_key = get_fusion('openfocus_b').label_key
        for lang in trans.PACK_ORDER:
            trans.current_lang = lang
            manager.refresh_result_info()
            assert panel.info_label.full_text() == ' · '.join((
                trans.t('info_fusion_method').format(trans.t(method_key)),
                trans.t('status_res_fmt').format(86, 42),
                trans.t('info_total_time').format(8.5),
            ))

        QTest.keyClick(host.output_list, Qt.Key.Key_Down)
        assert panel.info_label.full_text() == trans.t('status_res_fmt').format(61, 23)
        aligned.aligned_frames = (legacy, legacy.copy())
        aligned.aligned_names = ('first', 'second')
        for index, frame in enumerate(aligned.aligned_frames):
            manager._remember_registration_preview(
                manager._registration_cache_key(index, frame, aligned), frame, frame, True)
        panel.slider.valueChanged.connect(manager.show_registration_result)
        QTest.keyClick(host.output_list, Qt.Key.Key_Down)
        assert panel.info_label.full_text() == '1 / 2'
        assert panel.slider.isVisible() and panel.slider.isEnabled()
        panel.slider.setValue(1)
        assert panel.info_label.full_text() == '2 / 2'

        QTest.keyClick(host.output_list, Qt.Key.Key_Up)
        assert panel.info_label.full_text() == trans.t('status_res_fmt').format(61, 23)
        host.output_list.clear()
        host.fusion_results.clear()
        manager._sync_output_selection_after_removal(0)
        assert panel.info_label.full_text() == ''
        assert not panel.info_label.isVisible()
        assert manager.build_result_canvas_context_menu() is None
    finally:
        trans.current_lang = previous_lang
        panel.widget.close()
        panel.widget.deleteLater()
        host.close()
        host.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize('with_selection', [False, True])
def test_roi_inside_right_click_emits_context_menu_and_dialog_enforces_bounds(qapp, with_selection):
    from ui.image_panels import ROICoordinatesDialog, _ResultZoomBar
    from widgets.stepper import StepperSpinBox

    source_panel = create_source_panel()
    result_panel = create_result_panel()
    canvas = result_panel.image_label
    try:
        assert source_panel.control_bar.height() == result_panel.control_bar.height() == 52
        src_zoom = source_panel.widget.findChild(_ResultZoomBar)
        res_zoom = result_panel.widget.findChild(_ResultZoomBar)
        assert src_zoom is not None and src_zoom.isHidden()
        assert res_zoom is not None and res_zoom.isHidden()

        result_panel.widget.resize(640, 520)
        canvas.set_display_pixmap(_pixmap(320, 240))
        result_panel.widget.show()
        qapp.processEvents()
        assert res_zoom.isVisible()

        emitted = []
        roi_exited = []
        canvas.customContextMenuRequested.connect(lambda pt: emitted.append((pt.x(), pt.y())))
        canvas.roiModeExitRequested.connect(lambda: roi_exited.append(True))

        canvas.roi_mode = True
        if with_selection:
            canvas.set_roi_rect(QRectF(80, 60, 120, 100))
        inside = canvas._map_from_base(QPointF(140, 110)).toPoint()
        pos = (inside.x(), inside.y())
        _mouse(canvas, QEvent.Type.MouseButtonPress, pos,
               Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
        _mouse(canvas, QEvent.Type.MouseButtonRelease, pos,
               Qt.MouseButton.RightButton, Qt.MouseButton.NoButton)
        _send_mouse_context_event(canvas, pos)
        assert roi_exited == []
        assert emitted == [pos]

        dialog = ROICoordinatesDialog(320, 240, QRectF(80, 60, 120, 100))
        try:
            for spin in (dialog.spin_x, dialog.spin_y, dialog.spin_w, dialog.spin_h):
                assert isinstance(spin, StepperSpinBox)
                assert spin.minimumWidth() == spin.maximumWidth() == 132
            assert dialog.spin_w.minimum() == 5
            assert dialog.spin_h.minimum() == 5
            dialog.spin_x.setValue(310)
            assert dialog.spin_w.maximum() == 10
            dialog.spin_w.setValue(1)  # clamped to min 5
            assert dialog.roi_rect() == QRectF(310, 60, 5, 100)
        finally:
            dialog.close()
            dialog.deleteLater()
    finally:
        source_panel.widget.close()
        source_panel.widget.deleteLater()
        result_panel.widget.close()
        result_panel.widget.deleteLater()
        qapp.processEvents()
