"""Consumer-visible Wipe provenance and geometry regressions."""
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel, QListWidget, QSlider

from controllers.output_manager import OutputRecord
from core.render_context import build_render_context
from main import OpenFocus
from ui import wipe_outputs
from ui.qt_image_utils import cv2_to_pixmap
from widgets.wipe_compare import WipeCompareWidget


class Records:
    def __init__(self, records):
        self.records = records

    def record_for_image(self, image):
        return next((r for r in self.records if r.image is image), None)

    def record_for_row(self, row):
        return self.records[row] if 0 <= row < len(self.records) else None


def _host(records):
    host = SimpleNamespace(
        output_manager=Records(records), fusion_results=[r.image for r in records],
        fusion_result=records[0].image, registration_results=[], current_result_index=0,
        current_display_index=0, raw_images=[], wipe_active=True,
        slider_wipe_left=QSlider(Qt.Orientation.Horizontal),
        chk_wipe_follow_left=QCheckBox(), lbl_wipe_left_index=QLabel(),
        wipe_widget=WipeCompareWidget(), output_list=QListWidget(),
        _bgr_to_pixmap=cv2_to_pixmap, pixmap_targets={},
        combo_wipe_left=QComboBox(), combo_wipe_right=QComboBox(),
    )
    host._wipe_pixmap = lambda kind, index, image, target=None: (
        host.pixmap_targets.__setitem__(kind, target) or (cv2_to_pixmap(image) if image is not None else None))
    host.combo_wipe_left.addItem("source")
    host.combo_wipe_right.addItem("selected")
    for name in ("_setup_wipe_sliders", "_setup_wipe_left_slider", "_wipe_record", "_wipe_left_index",
                 "_wipe_left_frame", "_wipe_right_index", "_wipe_right_image",
                 "_wipe_right_shows_registration", "_update_wipe_images",
                 "_on_wipe_left_slider_changed", "refresh_wipe_controls"):
        setattr(host, name, MethodType(getattr(OpenFocus, name), host))
    host.chk_wipe_follow_left.setChecked(True)
    for record in records:
        host.output_list.addItem(record.label)
    host.output_list.setCurrentRow(0)
    host._setup_wipe_sliders()
    return host


def _record(frames, result, **kwargs):
    context = build_render_context(frames, result, **kwargs)
    assert context is not None
    return OutputRecord.create(result, "result", context=context)


def _color(pixmap):
    return pixmap.toImage().pixelColor(0, 0)


def _canvas_color(grab, x, y):
    """Sample a widget grab at logical, rather than device-pixel, coordinates."""
    ratio = grab.devicePixelRatioF()
    return grab.toImage().pixelColor(int(x * ratio), int(y * ratio))


def test_wipe_uses_selected_output_sources_after_stack_and_rotation_changes(qapp):
    original = np.full((80, 40, 3), (0, 0, 200), np.uint8)
    rotated = np.full((40, 80, 3), (0, 180, 0), np.uint8)
    first = _record([original], original.copy())
    second = _record([rotated], rotated.copy())
    host = _host([second, first])
    host.raw_images = [np.full((80, 40, 3), 90, np.uint8)]
    host._update_wipe_images()
    assert host._wipe_left_frame().image is rotated
    assert _color(host.wipe_widget._left_pixmap).green() == 180
    assert host.wipe_widget._right_pixmap.width() == 80

    # Selecting an older output must select its own source despite a newer,
    # differently rotated current stack and result.
    host.fusion_result = first.image
    host.output_list.setCurrentRow(1)
    host._update_wipe_images()
    assert host._wipe_left_frame().image is original
    assert _color(host.wipe_widget._left_pixmap).red() == 200
    assert host.wipe_widget._right_pixmap.width() == 40

    host._setup_wipe_sliders()
    host.combo_wipe_right.setCurrentIndex(1)
    host._update_wipe_images()
    assert host._wipe_left_frame().image is rotated
    assert host.wipe_widget._right_pixmap.width() == 80


@pytest.mark.parametrize('theme', ['light', 'dark', 'gray'])
def test_wipe_cropped_source_uses_result_coordinates(qapp, monkeypatch, theme):
    from ui import styles
    monkeypatch.setattr(styles, 'CURRENT_THEME', theme)
    source = np.full((100, 100, 3), (0, 0, 220), np.uint8)
    result = np.full((100, 100, 3), (0, 200, 0), np.uint8)
    record = _record([source], result, roi_rect=(10, 20, 40, 20), roi_mode="paste")
    host = _host([record])
    host.wipe_widget.resize(220, 220)
    host._update_wipe_images()
    widget = host.wipe_widget
    assert widget._left_offset == (10, 20)
    assert (widget._left_pixmap.width(), widget._left_pixmap.height()) == (40, 20)
    grab = widget.grab()
    assert _canvas_color(grab, 40, 60).red() > 200
    assert _canvas_color(grab, 40, 100) == _canvas_color(grab, 5, 5)
    assert _canvas_color(grab, 160, 100).green() > 180


def test_wipe_scales_lazy_source_preview_to_result_coordinates(qapp):
    from core.source_frames import SourceFrame

    preview = np.full((20, 20, 3), (0, 0, 220), np.uint8)
    source = SourceFrame('source.png', 0, (100, 100, 3), np.dtype('uint8'),
                         preview, (0, 0))
    result = np.full((100, 100, 3), (0, 200, 0), np.uint8)
    host = _host([_record([source], result)])
    host.wipe_widget.resize(220, 220)
    host._update_wipe_images()

    assert host.wipe_widget._left_pixmap.width() == 20
    grab = host.wipe_widget.grab()
    assert _canvas_color(grab, 40, 100).red() > 200
    assert _canvas_color(grab, 160, 100).green() > 180


def test_wipe_missing_provenance_and_changed_result_size_do_not_guess(qapp):
    source = np.full((80, 40, 3), 150, np.uint8)
    record = _record([source], source.copy())
    host = _host([record])
    host.raw_images = [source]
    host._update_wipe_images()
    assert host.wipe_widget._left_pixmap is not None
    record.image = np.zeros((40, 80, 3), np.uint8)
    host.fusion_result = record.image
    host._update_wipe_images()
    assert host.wipe_widget._left_pixmap is None
    assert host.wipe_widget._right_pixmap is not None
    assert host.lbl_wipe_left_index.text() == "-"
    record.context = None
    host._update_wipe_images()
    assert host.wipe_widget._left_pixmap is None


def test_main_wipe_borrows_source_width_and_restores_normal_layout(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QPoint
    from PyQt6.QtTest import QTest

    import main as main_module
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    from utils import settings_store

    monkeypatch.setattr(OpenFocus, '_probe_stackmff_availability_async', lambda self: None)
    monkeypatch.setattr(OpenFocus, '_probe_device_kind_async', lambda self: None)
    warnings = []
    monkeypatch.setattr(main_module, 'show_warning_box', lambda *args: warnings.append(args[2]))
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    splitter = window.view_splitter
    try:
        window.resize(1440, 800)
        qapp.processEvents()
        normal = splitter.sizes()
        window.btn_wipe.click()
        assert warnings and not window.btn_wipe.isChecked()
        assert splitter.sizes() == normal and window.view_stack.currentIndex() == 0

        image = np.full((60, 80, 3), 60, np.uint8)
        record = _record([image], image)
        window.output_manager._insert_output(image, record.label, record)
        assert window.output_manager.display_specific_fusion_result(image)
        qapp.processEvents()
        normal = splitter.sizes()
        normal_canvas_width = window.lbl_result_img.width()
        main, right = window.main_splitter.sizes(), window.right_splitter.sizes()
        window.btn_wipe.click()
        qapp.processEvents()
        canvas = window.wipe_widget
        assert canvas.isVisible() and canvas.width() > normal_canvas_width
        enlarged = splitter.sizes()
        assert splitter.widget(0).minimumWidth() <= enlarged[0] < normal[0]
        assert window.main_splitter.sizes() == main and window.right_splitter.sizes() == right

        def drag(start, end, *, refresh=False):
            start, end = canvas.mapTo(window, start), canvas.mapTo(window, end)
            target = window.windowHandle()
            QTest.mousePress(target, Qt.MouseButton.LeftButton, pos=start)
            if refresh:
                QTest.mouseMove(target, start + QPoint(12, 8))
                window.refresh_wipe_controls()
            QTest.mouseMove(target, end)
            QTest.mouseRelease(target, Qt.MouseButton.LeftButton, pos=end)

        center = canvas.rect().center()
        divider = QPoint(round(canvas._divider_x()), center.y())
        moved_divider = divider + QPoint(60, 0)
        drag(divider, moved_divider)
        assert canvas._divider_x() == pytest.approx(moved_divider.x())
        before_pan = canvas._target_rect()
        drag(center - QPoint(75, 0), center + QPoint(85, 31), refresh=True)
        after_pan = canvas._target_rect()
        assert after_pan.left() - before_pan.left() == pytest.approx(160)
        assert after_pan.top() - before_pan.top() == pytest.approx(31)
        assert canvas._divider_x() == pytest.approx(moved_divider.x())

        splitter.moveSplitter(enlarged[0] + 60, 1)
        manual = splitter.sizes()
        assert manual[0] > enlarged[0]
        window.refresh_wipe_controls()
        window.set_wipe_mode(True)
        qapp.processEvents()
        assert splitter.sizes() == manual
        window.resize(1680, 800)
        qapp.processEvents()
        resized = splitter.sizes()
        assert resized[0] / sum(resized) == pytest.approx(manual[0] / sum(manual), abs=.005)
        window.btn_wipe.click()
        assert window.lbl_result_img.isVisible()
        restored = splitter.sizes()
        assert restored[0] / sum(restored) == pytest.approx(normal[0] / sum(normal), abs=.005)

        total = sum(restored)
        splitter.setSizes([total // 4, total - total // 4])
        narrow = splitter.sizes()
        window.btn_wipe.click()
        assert splitter.sizes() == narrow
        splitter.moveSplitter(narrow[0] + 60, 1)
        window.source_manager.clear_image_stack()
        assert not window.btn_wipe.isChecked() and window.lbl_result_img.isVisible()
        assert splitter.sizes() == narrow

        window.output_manager._insert_output(image, record.label, record)
        assert window.output_manager.display_specific_fusion_result(image)
        splitter.setSizes(restored)
        qapp.processEvents()
        saved_main, saved_right = window.main_splitter.saveState(), window.right_splitter.saveState()
        window.btn_wipe.click()
        assert splitter.sizes()[0] < restored[0]
        monkeypatch.setattr(window.output_manager, 'confirm_unexported_on_exit', lambda: False)
        assert not window.close()
        assert window.wipe_widget.isVisible() and splitter.sizes()[0] < restored[0]
    finally:
        _destroy_main_window(qapp, window)

    settings = settings_store.get_settings()
    assert settings.value(settings_store.MAIN_SPLITTER_KEY) == saved_main
    assert settings.value(settings_store.RIGHT_SPLITTER_KEY) == saved_right


def test_canvas_splitter_focuses_source_then_result_at_state_changes(qapp, tmp_path, monkeypatch):
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    monkeypatch.setattr(OpenFocus, '_probe_stackmff_availability_async', lambda self: None)
    monkeypatch.setattr(OpenFocus, '_probe_device_kind_async', lambda self: None)
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    splitter = window.view_splitter
    try:
        window.resize(1440, 800)
        qapp.processEvents()
        total = sum(splitter.sizes())
        assert total > 0

        window._focus_canvas_for_state(result=False)
        source, _result = splitter.sizes()
        assert source / total > 0.6

        window.render_manager.signals.render_finished.emit(True)
        qapp.processEvents()
        source, result = splitter.sizes()
        assert result / total > 0.6

        window.render_manager.signals.render_finished.emit(False)
        qapp.processEvents()
        assert splitter.sizes() == [source, result]

        window.wipe_active = True
        window._focus_canvas_for_state(result=False)
        assert splitter.sizes() == [source, result]
    finally:
        _destroy_main_window(qapp, window)


def test_wipe_remembers_the_divider_and_steps_only_while_focused(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QPoint, QSettings
    from PyQt6.QtGui import QColor, QPixmap
    from PyQt6.QtTest import QTest

    from utils import settings_store

    filename = str(tmp_path / 'wipe.ini')
    settings = QSettings(filename, QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, 'get_settings', lambda: settings)
    left, right = QPixmap(80, 60), QPixmap(80, 60)
    left.fill(QColor('red'))
    right.fill(QColor('green'))

    def setup(width):
        canvas = WipeCompareWidget()
        settings_store.bind_wipe_divider_settings(canvas)
        canvas.resize(width, 240)
        canvas.set_images(left, right)
        canvas.show()
        canvas.activateWindow()
        qapp.processEvents()
        return canvas

    first = setup(400)
    try:
        assert first._divider_x() == 200
        QTest.mousePress(first, Qt.MouseButton.LeftButton, pos=QPoint(200, 120))
        QTest.mouseMove(first, QPoint(280, 120))
        QTest.mouseRelease(first, Qt.MouseButton.LeftButton, pos=QPoint(280, 120))
        assert first.hasFocus()
        QTest.keyClick(first, Qt.Key.Key_Left)
        assert first._divider_x() == pytest.approx(279.0)
        QTest.mouseClick(first, Qt.MouseButton.LeftButton, pos=QPoint(160, 120))
        assert not first.hasFocus()
        QTest.keyClick(first, Qt.Key.Key_Right)
        assert first._divider_x() == pytest.approx(279.0)
        first.clear()
        first.set_images(left, right)
        assert first._divider_x() == pytest.approx(279.0)
        settings.sync()
    finally:
        first.close()

    settings = QSettings(filename, QSettings.Format.IniFormat)
    reopened = setup(600)
    try:
        assert reopened._divider_x() == pytest.approx(418.5)
        reopened.set_comparison_enabled(False)
        assert reopened.focusPolicy() == Qt.FocusPolicy.NoFocus
        reopened.set_comparison_enabled(True)
        assert reopened.focusPolicy() == Qt.FocusPolicy.TabFocus
        reopened.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(reopened, Qt.Key.Key_Right)
        assert reopened._divider_x() == pytest.approx(419.5)
        reopened.set_divider_ratio(0.98)
        QTest.keyClick(reopened, Qt.Key.Key_Right)
        assert reopened._divider_x() == pytest.approx(588.0)
        QTest.mouseDClick(reopened, Qt.MouseButton.LeftButton, pos=QPoint(300, 120))
        QTest.mouseRelease(reopened, Qt.MouseButton.LeftButton, pos=QPoint(300, 120))
        assert reopened._divider_x() == 300
        settings.sync()
        assert float(settings.value('ui/wipe_divider_ratio')) == 0.5
    finally:
        reopened.close()


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_wipe_does_not_stretch_different_image_dimensions(qapp, monkeypatch, theme):
    from ui import styles
    monkeypatch.setattr(styles, 'CURRENT_THEME', theme)
    from PyQt6.QtGui import QColor, QPixmap
    left, right = QPixmap(40, 80), QPixmap(80, 40)
    left.fill(QColor("red"))
    right.fill(QColor("green"))
    widget = WipeCompareWidget()
    widget.resize(220, 220)
    widget.set_images(left, right)
    grab = widget.grab()
    # Right domain is 200x100 at y=60; the left remains 100x200,
    # extending below the shorter right image rather than being squashed.
    assert _canvas_color(grab, 40, 180).red() > 200
    assert _canvas_color(grab, 160, 180) == _canvas_color(grab, 5, 5)


@pytest.mark.parametrize('theme', ['light', 'dark', 'gray'])
def test_wipe_paints_opaque_canvas_under_transparent_previews(qapp, monkeypatch, theme):
    from PyQt6.QtGui import QColor, QImage, QPixmap
    from PyQt6.QtWidgets import QWidget
    from ui import styles

    monkeypatch.setattr(styles, 'CURRENT_THEME', theme)
    parent = QWidget()
    parent.setStyleSheet(styles.build_stylesheet(theme))
    widget = WipeCompareWidget(parent)
    widget.ensurePolished()
    assert widget.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
    parent.setStyleSheet(styles.build_stylesheet(theme, font_size=12))
    assert widget.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
    widget.resize(240, 160)
    preview = QPixmap(80, 40)
    preview.fill(Qt.GlobalColor.transparent)
    widget.set_images(preview, preview, 'A', 'B')
    expected = QColor(styles.tokens()['wipeCanvas'])

    def render():
        image = QImage(widget.size(), QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        widget.render(image, flags=QWidget.RenderFlag.DrawChildren)
        return image

    comparison = render()
    assert comparison.pixelColor(0, 0) == expected
    assert comparison.pixelColor(60, 80) == expected
    assert comparison.pixelColor(180, 80) == expected
    widget.set_comparison_enabled(False)
    assert render().pixelColor(120, 80) == expected
    widget.clear()
    assert render().pixelColor(120, 80) == expected
    widget.close()


def test_alignment_history_keeps_original_sources_and_displays_crop_independently(qapp):
    from tests.test_batch_export_contract import host as output_host
    from controllers.output_manager import publish_aligned_stack
    from locales import trans

    publisher = output_host(qapp)
    publisher.registered_source_indices = [0]
    publisher.image_filenames = ['input.png']
    old_source = np.full((80, 40, 3), (0, 0, 210), np.uint8)
    old_aligned = np.full((60, 30, 3), (0, 180, 0), np.uint8)
    new_source = np.full((40, 80, 3), (200, 0, 0), np.uint8)
    new_aligned = np.full((30, 60, 3), (0, 150, 0), np.uint8)
    publish_aligned_stack(publisher, [old_aligned], filenames=["old"], icc_profile=b"",
                          source_frames=[old_source], source_indices=[0])
    publish_aligned_stack(publisher, [new_aligned], filenames=["new"], icc_profile=b"",
                          source_frames=[new_source], source_indices=[0])
    published = [publisher.output_manager.record_for_row(row)
                 for row in range(publisher.output_list.count())]
    assert published[0].aligned_source_frames[0] is new_source
    assert published[1].aligned_source_frames[0] is old_source

    host = _host(published)
    host.registration_results = [new_aligned]
    host.raw_images = [np.zeros((22, 22, 3), np.uint8)]
    host._update_wipe_images()
    assert host._wipe_left_frame().image is new_source
    assert host.wipe_widget._independent
    assert host.wipe_widget._notice == trans.t("wipe_alignment_independent")
    assert host.wipe_widget._right_pixmap.width() == 60

    host.output_list.setCurrentRow(1)
    host.registration_results = [old_aligned]
    host._update_wipe_images()
    assert host._wipe_left_frame().image is old_source
    assert _color(host.wipe_widget._left_pixmap).red() == 210
    assert host.wipe_widget._right_pixmap.width() == 30

    host._setup_wipe_sliders()
    host.combo_wipe_right.setCurrentIndex(1)
    host._update_wipe_images()
    assert host._wipe_left_frame().image is new_source
    assert host.wipe_widget._right_pixmap.width() == 60


def test_preview_uses_its_own_rendered_frames(qapp):
    historical = np.full((60, 40, 3), 20, np.uint8)
    preview_source = np.full((30, 20, 3), (0, 0, 170), np.uint8)
    previous = _record([historical], historical.copy())
    preview = _record([preview_source], preview_source.copy())
    host = _host([previous])
    host._wipe_preview_record = preview
    host.fusion_result = preview.image
    host.raw_images = [np.zeros((80, 60, 3), np.uint8)]
    host._update_wipe_images()
    assert host._wipe_left_frame().image is preview_source
    assert _color(host.wipe_widget._left_pixmap).red() == 170
    assert host.wipe_widget._right_pixmap.size() == host.wipe_widget._left_pixmap.size()


def test_historical_sources_do_not_follow_changed_stack(qapp):
    from locales import trans
    frames = [np.full((40, 40, 3), (0, 0, value), np.uint8)
              for value in (80, 200)]
    record = _record(frames, frames[0].copy(), source_revision=3,
                     source_indices=[2, 5])
    host = _host([record])
    host.source_revision = 3
    host.current_display_index = 5
    host._update_wipe_images()
    assert host.chk_wipe_follow_left.isChecked()
    assert host._wipe_left_frame().image is frames[1]

    host.source_revision = 4
    host._update_wipe_images()
    assert not host.chk_wipe_follow_left.isChecked()
    assert host.slider_wipe_left.isEnabled()
    assert host._wipe_left_frame().image is frames[0]
    assert trans.t("wipe_source_historical") in host.wipe_widget._notice
    host.slider_wipe_left.setValue(1)
    host._update_wipe_images()
    assert host._wipe_left_frame().image is frames[1]


def test_render_completion_records_preview_pixels(qapp, monkeypatch):
    from tests.test_gui_units import _render_window, _patched_render_manager
    from controllers import render_manager
    from utils import recovery

    originals = [np.full((80, 60, 3), value, np.uint8) for value in (20, 40)]
    window = _render_window(originals)
    manager, _ = _patched_render_manager(monkeypatch, window)
    monkeypatch.setattr(render_manager.QApplication, "alert", lambda *_: None)
    monkeypatch.setattr(recovery, "write_snapshot", lambda *_: None)
    manager.start_render(preview=True)
    preview_frames = [np.full((40, 30, 3), value, np.uint8) for value in (20, 40)]
    result = preview_frames[0].copy()
    manager.on_render_finished(preview_frames, result, False, 0, 1, "CPU")
    record = window._wipe_preview_record
    assert record.image is result
    assert record.context.frames[0].image is preview_frames[0]
    assert window.output_manager.displayed_image is result
    assert window.preview_result["kind"] == "fusion"
    assert window.preview_result["image"] is result
    assert window.output_list.count() == 0


def test_wipe_applies_source_annotations_only_to_matching_pixels(qapp):
    source = np.full((40, 50, 3), 30, np.uint8)
    result = source.copy()
    record = _record([source], result, source_revision=7, source_indices=[1])
    host = _host([record])
    host.source_revision = 7
    host.raw_images = [np.zeros_like(source), source]
    calls = []
    def render(kind, index, image):
        calls.append((kind, index, image))
        if kind == "left":
            return cv2_to_pixmap(np.full_like(image, 220))
        return cv2_to_pixmap(image)
    host._wipe_pixmap = render
    host._update_wipe_images()
    assert calls[0][0:2] == ("left", 1)
    assert _color(host.wipe_widget._left_pixmap).red() == 220

    host.source_revision = 8
    calls.clear()
    host._update_wipe_images()
    assert all(kind != "left" for kind, _, _ in calls)
    assert _color(host.wipe_widget._left_pixmap).red() == 30

    # Cropping yields a view with a different coordinate system even at the
    # original revision, so current input annotations must not be overlaid.
    cropped = _record([source], np.zeros((20, 25, 3), np.uint8),
                      source_revision=7, source_indices=[1])
    host.output_manager.records = [cropped]
    host.fusion_result = cropped.image
    host.source_revision = 7
    calls.clear()
    host._update_wipe_images()
    assert all(kind != "left" for kind, _, _ in calls)
    assert _color(host.wipe_widget._left_pixmap).red() == 30


def _linear_profile():
    from utils.linear_dng import LinearDNGMetadata
    return LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275),
         (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), 'Canon', 'Canon EOS R6')


def _assert_developed_color(pixmap, frame):
    from utils.image_utils import to_display_uint8
    from utils.linear_dng import develop_linear

    expected = to_display_uint8(develop_linear(frame, _linear_profile()))[0, 0, ::-1]
    color = _color(pixmap)
    assert (color.red(), color.green(), color.blue()) == tuple(expected)


def test_wipe_develops_quick_preview_result(qapp, monkeypatch):
    from utils import scalebar
    frame = np.full((64, 80, 3), [7000, 11000, 14000], np.uint16)
    previous = _record([frame], frame.copy())
    preview = _record([frame], frame.copy(), linear_dng_metadata=_linear_profile())
    host = _host([previous])
    host._wipe_preview_record = preview
    host.fusion_result = preview.image
    host.label_manager = SimpleNamespace(is_enabled_for_target=lambda _target: False, revision=0)
    host._wipe_pixmap = MethodType(OpenFocus._wipe_pixmap, host)
    monkeypatch.setattr(scalebar, 'export_cfg', lambda *args, **kwargs: None)
    host._update_wipe_images()
    _assert_developed_color(host.wipe_widget._right_pixmap, frame)


def test_wipe_reads_oriented_full_tiff_in_worker(qapp, tmp_path, monkeypatch):
    import time
    import threading
    import tifffile
    from PyQt6.QtTest import QTest
    from core import source_frames

    path = tmp_path / 'reduced.tif'
    rgb = np.zeros((600, 900, 3), np.uint8)
    rgb[::2, :, 0] = 230
    rgb[1::2, :, 2] = 190
    with tifffile.TiffWriter(path) as writer:
        writer.write(rgb, photometric='rgb', compression='deflate', rowsperstrip=16,
                     extratags=[(274, 'H', 1, 6, False)])
        writer.write(np.full((20, 30, 3), 60, np.uint8), photometric='rgb', subfiletype=1)
    frame, = source_frames.scan_source(path)
    result = np.full(frame.shape, 115, np.uint8)
    host = _host([_record([frame], result)])
    gui = threading.get_ident()
    resolve = source_frames.resolve_frame
    threads = []
    def observe(*args, **kwargs):
        threads.append(threading.get_ident())
        return resolve(*args, **kwargs)
    monkeypatch.setattr(source_frames, 'resolve_frame', observe)
    widget = host.wipe_widget
    widget.resize(220, 220)
    host._update_wipe_images()
    assert widget._left_pixmap.height() == 30 and not threads
    widget._zoom = 4.5 / widget.devicePixelRatioF()
    widget.show()
    side = widget._left_regions
    try:
        deadline = time.monotonic() + 10
        while not side.tiles and not side.error and time.monotonic() < deadline:
            QTest.qWait(10)
        assert side.tiles, side.error
        assert threads and gui not in threads
        pixmap, sampled, _ = side.tiles[0]
        x, y, w, h = sampled
        oriented = np.rot90(rgb, -1)
        assert (pixmap.width(), pixmap.height()) == (w, h)
        for col in range(4):
            assert pixmap.toImage().pixelColor(col, 0).getRgb()[:3] == tuple(oriented[y, x + col])
        # Both alternating pixel columns survive the actual paint path.
        screenshot = widget.grab()
        physical = screenshot.devicePixelRatioF()
        scanline = screenshot.toImage()
        colors = [scanline.pixelColor(round(40 * physical) + col, round(80 * physical))
                  for col in range(4)]
        assert max(color.red() for color in colors) > 200
        assert max(color.blue() for color in colors) > 160
    finally:
        worker = side.worker
        widget.clear()
        if worker is not None:
            assert worker.wait(10000)
        widget.close()
        qapp.processEvents()


@pytest.mark.parametrize('independent', [False, True])
def test_wipe_detail_tracks_geometry_and_discards_stale_replies(qapp, monkeypatch, independent):
    from PyQt6.QtCore import QEvent, QPointF
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication
    from core import source_previews
    from tests.test_label_native_preview import RegionWorker

    class Worker(RegionWorker):
        instances = []
        def request_cancel(self):
            self.cancelled = True  # Model an in-flight decode until finished is delivered.
        def isRunning(self):
            return True

    class Widget(WipeCompareWidget):
        def devicePixelRatioF(self):
            return 1.25

    from ui import source_preview_workers as _ui_sp
    monkeypatch.setattr(_ui_sp, 'SourceRegionWorker', Worker)
    widget = Widget()
    widget.resize(220, 220)
    preview = cv2_to_pixmap(np.full((10, 10, 3), 180, np.uint8))
    left = (object(), {})
    right = (object(), {})
    def select(source):
        widget.set_images(preview, preview, left_native=source, right_native=right,
                          left_size=(1000, 600), right_size=(1600, 1000),
                          left_offset=(160, 170), independent=independent)
    select(left)
    widget._zoom = 8
    widget.show()
    pending = widget.grab()
    dpr = pending.devicePixelRatioF()
    x, y = round((widget.width() - 14) * dpr), round((widget.height() - 14) * dpr)
    a, b = widget._left_regions, widget._right_regions
    old_worker, b_worker = a.worker, b.worker
    try:
        assert old_worker.frame is left[0] and b_worker.frame is right[0]
        first = a.request
        assert first is not None and b.request is not None
        assert pending.toImage().pixelColor(x, y).red() == 180
        if independent:
            # Left half is 110 DIP wide, with a 20 DIP fit margin.
            assert first[2] == pytest.approx(((720 - 110) / 1.44, (432 - 220) / 1.44,
                                              110 / .72, 220 / .72))
            assert first[3] == (138, 275)
        else:
            # Shared-space wipe requests the full unclipped visible viewport so
            # dragging the divider reuses cached tiles without re-decoding.
            assert first[2] == pytest.approx((530, 220, 220, 220))
            assert first[3] == (275, 275)
        start, move, end = QPointF(110, 110), QPointF(125, 110), QPointF(132, 110)
        left_button, no_button = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        for kind, pos, button, buttons in (
            (QEvent.Type.MouseButtonPress, start, left_button, left_button),
            (QEvent.Type.MouseMove, move, no_button, left_button),
        ):
            QApplication.sendEvent(widget, QMouseEvent(
                kind, pos, pos, button, buttons, Qt.KeyboardModifier.NoModifier))
        widget.grab()
        assert a.request == first
        QApplication.sendEvent(widget, QMouseEvent(
            QEvent.Type.MouseButtonRelease, end, end, left_button, no_button,
            Qt.KeyboardModifier.NoModifier))
        assert widget._divider_x() == pytest.approx(132)
        widget.grab()
        if not independent:
            assert a.request == first
        widget._pan = QPointF(9, -5)
        widget.grab()
        assert a.worker is old_worker and a.request != first
        assert a.request[3] == ((165, 275) if independent else (275, 275))
        old_worker.ready.emit(old_worker.key, first, np.zeros((2, 2), np.uint8), first[2])
        assert not a.tiles
        ready = a.request
        old_worker.ready.emit(old_worker.key, ready, np.full((2, 2), 255, np.uint8), ready[2])
        widget._pan += QPointF(4, 4)
        widget.grab()
        assert a._retained_tiles
        select((object(), {}))
        widget.grab()
        assert old_worker.cancelled and len(Worker.instances) == 2
        assert not a.tiles and not a._retained_tiles
        old_worker.finished.emit()
        widget.grab()
        assert a.worker is not old_worker and b.worker is b_worker
        current = a.worker
        current.failed.emit(current.key, 'decoder failure')
        current.finished.emit()
        assert widget.grab().toImage().pixelColor(x, y).red() < 180
        assert a.error and a.worker is None
        widget.set_comparison_enabled(False)
        widget.grab()
        assert a.worker is None and b.request[3] == (275, 275)
        assert widget.cancel_regions() and b_worker.cancelled
        b_worker.finished.emit()
        assert not widget.cancel_regions()
    finally:
        widget.clear()
        for side in (a, b):
            if side.worker is not None:
                side.worker.finished.emit()
        widget.close()


def test_wipe_current_source_and_output_detail_keep_decorations(qapp, monkeypatch):
    from controllers.label_manager import LabelManager
    from utils.label_model import Label
    from utils import scalebar, watermark

    pixels = np.zeros((800, 1000, 3), np.uint8)
    record = _record([pixels], pixels.copy(), source_revision=3)
    host = _host([record])
    host.raw_images = [pixels]
    host.source_revision = 3
    host.output_manager.record_for_item = lambda _item: record
    host.label_manager = LabelManager(host)
    for target in ('input', 'output'):
        host.label_manager.labels.add(Label.from_dict({
            'target': target, 'enabled': True, 'format': 'A', 'font_size': 12,
            'x_location': 10, 'y_location': 20}))
    cfg = {'px_um': 1, 'position': 'bottom-left', 'color': 'white'}
    monkeypatch.setattr(scalebar, 'export_cfg', lambda *args, **kwargs: cfg)
    mark = watermark.normalize_config({'text': 'test'}).to_dict()
    monkeypatch.setattr(watermark, 'export_cfg', lambda *args, **kwargs: mark)
    host._wipe_pixmap = MethodType(OpenFocus._wipe_pixmap, host)
    host._update_wipe_images()
    left, right = host.wipe_widget._left_regions.source, host.wipe_widget._right_regions.source
    for (image, options), original, target in [(left, pixels, 'input'), (right, record.image, 'output')]:
        assert image is original and options['target'] == target
        assert options['labels'] is not host.label_manager and options['labels'].applicable_labels(target, 0)
        assert options['scale_cfg'] == cfg and options['watermark_cfg'] == mark
    host.source_revision += 1
    record.annotations_baked = True
    host._update_wipe_images()
    left, right = host.wipe_widget._left_regions.source, host.wipe_widget._right_regions.source
    assert left[0] is pixels and all(left[1][k] is None for k in ('labels', 'scale_cfg', 'watermark_cfg'))
    assert right[1]['labels'] is None and right[1]['scale_cfg'] is None
    assert right[1]['watermark_cfg'] == mark


def _peek_widget(**options):
    from PyQt6.QtGui import QColor, QPixmap
    left, right = QPixmap(100, 100), QPixmap(100, 100)
    left.fill(QColor("red"))
    right.fill(QColor("blue"))
    widget = WipeCompareWidget()
    widget.resize(220, 220)
    widget.set_images(left, right, "A: left", "B: right", **options)
    return widget


def test_wipe_peek_flips_the_whole_view_in_place(qapp):
    from PyQt6.QtCore import QPointF
    widget = _peek_widget()
    widget._zoom, widget._pan, widget._divider_ratio = 1.5, QPointF(6, -4), 0.3
    split = widget.grab()
    assert _canvas_color(split, 40, 110).red() > 200
    assert _canvas_color(split, 180, 110).blue() > 200
    assert widget.begin_peek(QPointF(180, 110)) and widget.peek_side() == "left"
    peek = widget.grab()
    assert _canvas_color(peek, 40, 110).red() > 200 and _canvas_color(peek, 180, 110).red() > 200
    assert not widget._near_divider(QPointF(widget._divider_x(), 110))
    assert widget.end_peek() and widget.peek_side() == "" and not widget.end_peek()
    assert widget.begin_peek(QPointF(10, 110)) and widget.peek_side() == "right"
    peek = widget.grab()
    assert _canvas_color(peek, 40, 110).blue() > 200 and _canvas_color(peek, 180, 110).blue() > 200
    widget.end_peek()
    assert (widget._zoom, widget._pan, widget._divider_ratio) == (1.5, QPointF(6, -4), 0.3)
    assert widget.grab().toImage() == split.toImage()
    widget.close()


def test_wipe_peek_keeps_the_hidden_sides_detail_and_divider_keys(qapp, monkeypatch):
    from PyQt6.QtCore import QEvent, QPointF
    from PyQt6.QtGui import QKeyEvent
    widget = _peek_widget()
    released = []
    widget._right_regions.viewport = object()
    monkeypatch.setattr(widget._right_regions, "release", lambda: released.append("right"))
    widget.begin_peek(QPointF(180, 110))
    widget.grab()
    assert released == []
    monkeypatch.setattr(widget, "hasFocus", lambda: True)
    ratio = widget._divider_ratio
    widget.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
    assert widget._divider_ratio == ratio
    widget.close()


@pytest.mark.parametrize("case", ["independent", "comparison off", "one image"])
def test_wipe_peek_needs_two_images_in_one_geometry(qapp, case):
    from PyQt6.QtCore import QPointF
    widget = _peek_widget(independent=case == "independent")
    if case == "comparison off":
        widget.set_comparison_enabled(False)
    elif case == "one image":
        widget.set_images(None, widget._right_pixmap)
    assert not widget.begin_peek(QPointF(180, 110)) and widget.peek_side() == ""
    widget.close()


def test_wipe_peek_ends_when_it_no_longer_applies(qapp):
    from PyQt6.QtCore import QEvent, QPointF
    from PyQt6.QtWidgets import QApplication
    widget, source = _peek_widget(), _peek_widget()
    for end in (widget.hide, widget.clear, lambda: widget.set_comparison_enabled(True),
                lambda: widget.set_images(widget._left_pixmap, widget._right_pixmap, independent=True),
                lambda: QApplication.sendEvent(widget, QEvent(QEvent.Type.WindowDeactivate))):
        widget.set_images(source._left_pixmap, source._right_pixmap)
        widget.show()
        assert widget.begin_peek(QPointF(180, 110))
        end()
        assert widget.peek_side() == "", end
    widget.close()
    source.close()


def test_held_space_over_wipe_peeks_and_keeps_canvas_space_pan(qapp):
    from PyQt6.QtCore import QEvent
    from PyQt6.QtGui import QKeyEvent

    class Wipe(WipeCompareWidget):
        hovered = True

        def underMouse(self):
            return self.hovered

        def isVisible(self):
            return True

    class Canvas:
        space = False

        def set_space_pressed(self, pressed):
            self.space = pressed

        def isVisible(self):
            return True

        def underMouse(self):
            return not wipe.hovered

        def view_zoom_state(self):
            return 2.0, 0, 0, True

    wipe, source, canvas = Wipe(), _peek_widget(), Canvas()
    wipe.resize(220, 220)
    wipe.set_images(source._left_pixmap, source._right_pixmap)
    host = SimpleNamespace(wipe_widget=wipe, lbl_source_img=canvas, lbl_result_img=None, _space_pan_canvas=None,
                           _KEY_PRESS=QEvent.Type.KeyPress, _KEY_RELEASE=QEvent.Type.KeyRelease,
                           isActiveWindow=lambda: True, focusWidget=lambda: None)
    host._release_space_pan = MethodType(OpenFocus._release_space_pan, host)
    event_filter = MethodType(OpenFocus.eventFilter, host)

    def key(kind, repeat=False):
        return QKeyEvent(kind, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, "", repeat)

    assert event_filter(None, key(QEvent.Type.KeyPress))
    side = wipe.peek_side()
    assert side and event_filter(None, key(QEvent.Type.KeyPress, repeat=True)) and wipe.peek_side() == side
    assert event_filter(None, key(QEvent.Type.KeyRelease, repeat=True)) and wipe.peek_side() == side
    assert event_filter(None, key(QEvent.Type.KeyRelease)) and wipe.peek_side() == ""
    assert event_filter(None, key(QEvent.Type.KeyPress))
    wipe.hovered = False
    assert event_filter(None, key(QEvent.Type.KeyPress, repeat=True))
    assert not canvas.space and wipe.peek_side()
    assert event_filter(None, key(QEvent.Type.KeyRelease)) and wipe.peek_side() == "" and not canvas.space
    assert event_filter(None, key(QEvent.Type.KeyPress)) and canvas.space and host._space_pan_canvas is canvas
    assert wipe.peek_side() == ""
    assert event_filter(None, key(QEvent.Type.KeyRelease)) and not canvas.space
    wipe.hovered = True
    assert event_filter(None, key(QEvent.Type.KeyPress)) and wipe.peek_side()
    QApplication.sendEvent(wipe, QEvent(QEvent.Type.WindowDeactivate))
    assert wipe.peek_side() == ""
    wipe.close()
    source.close()


def test_main_event_filter_deactivate_ends_wipe_peek(qapp):
    from PyQt6.QtCore import QEvent, QPointF

    class Canvas:
        space = True

        def set_space_pressed(self, pressed):
            self.space = pressed

    class Wipe(WipeCompareWidget):
        def underMouse(self):
            return True

        def isVisible(self):
            return True

    source = _peek_widget()
    wipe = Wipe()
    wipe.resize(220, 220)
    wipe.set_images(source._left_pixmap, source._right_pixmap)
    canvas = Canvas()
    from PyQt6.QtCore import QEvent as _QEvent
    host = SimpleNamespace(wipe_widget=wipe, _space_pan_canvas=canvas,
                           lbl_source_img=None, lbl_result_img=None,
                           _KEY_PRESS=_QEvent.Type.KeyPress, _KEY_RELEASE=_QEvent.Type.KeyRelease)
    host._release_space_pan = MethodType(OpenFocus._release_space_pan, host)
    event_filter = MethodType(OpenFocus.eventFilter, host)
    for deactivate in (QEvent.Type.WindowDeactivate, QEvent.Type.ApplicationDeactivate):
        wipe.begin_peek(QPointF(180, 110))
        host._space_pan_canvas = canvas
        canvas.space = True
        event_filter(host, QEvent(deactivate))
        assert wipe.peek_side() == ""
        assert host._space_pan_canvas is None and canvas.space is False
    wipe.close()
    source.close()


def test_global_tones_dialog_space_peek_release_and_deactivate(qapp):
    from PyQt6.QtCore import QEvent
    from PyQt6.QtGui import QKeyEvent
    from dialogs.retouch import _ToneDialog

    class Doc:
        height = width = 32
        working = np.full((32, 32, 3), 110, np.uint8)

    def key(kind, repeat=False):
        return QKeyEvent(kind, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, "", repeat)

    dialog = _ToneDialog(Doc(), None)
    try:
        dialog.show()
        dialog.compare_box.setChecked(True)
        qapp.processEvents()
        assert dialog.compare_box.toolTip().endswith(__import__("locales").trans.t("wipe_peek_hint"))
        dialog.preview.underMouse = lambda: True

        assert dialog.preview.peek_side() == ""
        QApplication.sendEvent(dialog, key(QEvent.Type.KeyPress))
        side = dialog.preview.peek_side()
        assert side in ("left", "right")
        QApplication.sendEvent(dialog, key(QEvent.Type.KeyPress, repeat=True))
        assert dialog.preview.peek_side() == side
        QApplication.sendEvent(dialog, key(QEvent.Type.KeyRelease, repeat=True))
        assert dialog.preview.peek_side() == side
        QApplication.sendEvent(dialog, key(QEvent.Type.KeyRelease))
        assert dialog.preview.peek_side() == ""

        QApplication.sendEvent(dialog, key(QEvent.Type.KeyPress))
        assert dialog.preview.peek_side() != ""
        QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowDeactivate))
        assert dialog.preview.peek_side() == ""
        QApplication.sendEvent(dialog, key(QEvent.Type.KeyRelease))
        assert dialog.preview.peek_side() == ""
    finally:
        dialog.done(0)


def _output_host(qapp, sizes=((80, 60), (80, 60)), left_row=1):
    colours = ((0, 0, 200), (200, 0, 0), (0, 160, 0))
    records = []
    for index, (width, height) in enumerate(sizes):
        result = np.full((height, width, 3), colours[index], np.uint8)
        record = _record([result.copy()], result)
        record.label = f"render_{index}_OpenFocus{'BC'[index % 2]}"
        records.append(record)
    host = _host(records)
    _choose_left(host, left_row + 1)
    return host


def _choose_left(host, index):
    host.combo_wipe_left.setCurrentIndex(index)
    wipe_outputs.on_left_changed(host, index)


def _insert_render(host, colour=(0, 160, 0), label="newest"):
    newest = np.full((60, 80, 3), colour, np.uint8)
    record = _record([newest.copy()], newest)
    record.label = label
    host.output_manager.records.insert(0, record)
    host.fusion_results.insert(0, newest)
    host.output_list.insertItem(0, label)
    host.output_list.setCurrentRow(0)
    host.fusion_result = newest
    host.refresh_wipe_controls()
    return record


def test_wipe_side_a_lists_the_outputs_by_name(qapp):
    from locales import trans
    host = _output_host(qapp)
    combo = host.combo_wipe_left
    assert [combo.itemText(i) for i in range(combo.count())] == ["source", "render_0_OpenFocusB", "render_1_OpenFocusC"]
    assert combo.itemData(1) == host.output_manager.records[0].output_id
    controls = (host.chk_wipe_follow_left, host.slider_wipe_left, host.lbl_wipe_left_index)
    assert all(widget.isHidden() for widget in controls)
    _choose_left(host, 0)
    assert not any(widget.isHidden() for widget in controls)
    assert host.wipe_widget._left_title == "A: " + trans.t("wipe_output_source").format(n=1)


def test_wipe_side_a_can_show_another_output(qapp):
    from PyQt6.QtCore import QPointF
    host = _output_host(qapp)
    widget = host.wipe_widget
    assert host._wipe_right_index() == 0 and wipe_outputs.left_row(host) == 1
    assert host.pixmap_targets["left"] == "output"
    assert _color(widget._left_pixmap).blue() == 200 and _color(widget._right_pixmap).red() == 200
    assert widget._left_title == "A: Result 2: render_1_OpenFocusC"
    assert widget._right_title == "B: Result 1: render_0_OpenFocusB"
    assert not widget._independent and widget._notice == ""
    assert widget._left_offset == (0, 0) and widget._left_size == (80, 60)
    assert widget.begin_peek(QPointF(10, 10))
    widget.end_peek()
    _choose_left(host, 1)
    assert _color(widget._left_pixmap).red() == 200


def test_wipe_side_a_output_keeps_its_render_when_rows_shift(qapp):
    host = _output_host(qapp)
    kept = wipe_outputs.output_image(host, 1)
    _insert_render(host)
    assert host.combo_wipe_left.currentText() == "render_1_OpenFocusC" and host.combo_wipe_left.count() == 4
    assert wipe_outputs.left_row(host) == 2 and wipe_outputs.output_image(host, 2) is kept
    assert _color(host.wipe_widget._left_pixmap).blue() == 200


def test_wipe_side_a_moves_off_a_removed_output(qapp):
    host = _output_host(qapp, left_row=1)
    del host.output_manager.records[1]
    del host.fusion_results[1]
    host.output_list.takeItem(1)
    _insert_render(host)
    assert wipe_outputs.left_is_output(host) and wipe_outputs.left_row(host) == 1
    host.output_manager.records[:] = host.output_manager.records[:1]
    del host.fusion_results[1:]
    host.output_list.takeItem(1)
    host.refresh_wipe_controls()
    assert not wipe_outputs.left_is_output(host) and not host.slider_wipe_left.isHidden()


def test_wipe_side_a_output_of_another_size_is_fitted_separately(qapp):
    from locales import trans
    host = _output_host(qapp, sizes=((80, 60), (60, 80)))
    widget = host.wipe_widget
    assert widget._independent and widget._notice == trans.t("wipe_sizes_differ")
    assert not widget.begin_peek()


def test_wipe_side_a_returns_to_its_source_frame(qapp):
    from locales import trans
    host = _output_host(qapp)
    host.chk_wipe_follow_left.setChecked(False)
    host.slider_wipe_left.setValue(0)
    _choose_left(host, 0)
    assert not host.chk_wipe_follow_left.isHidden() and host._wipe_left_frame() is not None
    assert host.wipe_widget._left_title == "A: " + trans.t("wipe_output_source").format(n=1)


def test_wipe_side_b_picks_an_output_by_name_and_keeps_it(qapp):
    from locales import trans
    host = _output_host(qapp)
    combo = host.combo_wipe_right
    assert [combo.itemText(i) for i in range(combo.count())] == ["selected", "render_0_OpenFocusB", "render_1_OpenFocusC"]
    assert wipe_outputs.right_follows(host) and host.wipe_widget._right_title == "B: Result 1: render_0_OpenFocusB"
    combo.setCurrentIndex(2)
    wipe_outputs.on_right_changed(host, 2)
    assert _color(host.wipe_widget._right_pixmap).blue() == 200
    assert host.wipe_widget._right_title == "B: Result 2: render_1_OpenFocusC"
    _insert_render(host)
    assert combo.currentText() == "render_1_OpenFocusC" and host._wipe_right_index() == 2
    assert _color(host.wipe_widget._right_pixmap).blue() == 200
    combo.setCurrentIndex(0)
    wipe_outputs.on_right_changed(host, 0)
    assert _color(host.wipe_widget._right_pixmap).green() == 160
    host.fusion_result = np.zeros((60, 80, 3), np.uint8)
    assert wipe_outputs.right_title(host) == trans.t("wipe_opt_result")


def test_wipe_side_b_returns_to_the_selected_output_when_its_pick_is_removed(qapp):
    host = _output_host(qapp, left_row=0)
    host.combo_wipe_right.setCurrentIndex(2)
    wipe_outputs.on_right_changed(host, 2)
    del host.output_manager.records[1]
    del host.fusion_results[1]
    host.output_list.takeItem(1)
    host.refresh_wipe_controls()
    assert wipe_outputs.right_follows(host) and host.combo_wipe_right.count() == 2
    assert _color(host.wipe_widget._right_pixmap).red() == 200


@pytest.fixture
def output_window(qapp, tmp_path, monkeypatch):
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    monkeypatch.setattr(OpenFocus, '_probe_stackmff_availability_async', lambda self: None)
    monkeypatch.setattr(OpenFocus, '_probe_device_kind_async', lambda self: None)
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    window.resize(1440, 800)
    qapp.processEvents()
    try:
        yield window
    finally:
        _destroy_main_window(qapp, window)


def _add_output(window, name, shade=60):
    image = np.full((60, 80, 3), shade, np.uint8)
    record = _record([image], image)
    window.output_manager._insert_output(image, name, record)
    return record


def _add_batch_stack(window, folder, colours):
    import cv2
    folder.mkdir()
    files = [str(folder / f"{index}.png") for index in range(len(colours))]
    for path, colour in zip(files, colours, strict=True):
        assert cv2.imwrite(path, np.full((60, 80, 3), colour, np.uint8))
    assert window.output_manager.add_batch_aligned_stacks([{"path": str(folder), "files": files}]) == 1
    return window.output_manager.record_for_row(0)


def _select_output(window, row):
    window.output_list.setCurrentRow(row)
    window.output_manager.display_output_image_in_result_view(window.output_list.item(row))


@pytest.mark.parametrize("side", ["left", "right"])
def test_wipe_reads_a_batch_aligned_stack_from_its_files(qapp, output_window, tmp_path, side):
    from tests.test_control_channel import wait_until
    from ui.wipe_compare import resolve_wipe_right_record
    window = output_window
    _add_output(window, "fusion")
    record = _add_batch_stack(window, tmp_path / "picked", [(0, 0, 200), (200, 0, 0)])
    _add_batch_stack(window, tmp_path / "selected", [(0, 160, 0), (0, 160, 0)])
    _select_output(window, 0)
    window.show()
    window.btn_wipe.click()
    combo = getattr(window, f"combo_wipe_{side}")
    combo.setCurrentIndex(combo.findData(record.output_id))
    widget = window.wipe_widget
    regions = getattr(widget, f"_{side}_regions")
    assert getattr(widget, f"_{side}_pixmap") is not None
    frame, options = regions.source
    # The files carry their annotations already, so the picked stack's own record must apply.
    assert resolve_wipe_right_record(window, frame, "registered") is record
    assert options["labels"] is None and not options["scale_cfg"] and not options["watermark_cfg"]
    assert not record.aligned_frames
    qapp.processEvents()
    assert wait_until(lambda: bool(regions.tiles) or bool(regions.error)), "no pixels were read"
    assert regions.tiles, regions.error
    assert _color(regions.tiles[0][0]).getRgb()[:3] == (200, 0, 0)
    window.refresh_wipe_controls()
    assert regions.source[0] is frame and regions.tiles, "a refresh must not read the frame again"
    window.current_result_index = 1
    window.refresh_wipe_controls()
    assert wait_until(lambda: bool(regions.tiles) or bool(regions.error))
    assert _color(regions.tiles[0][0]).getRgb()[:3] == (0, 0, 200)
    window.btn_wipe.click()
    assert not window._wipe_stack_frames


@pytest.mark.parametrize("side", ["left", "right"])
def test_wipe_reports_a_batch_aligned_stack_it_cannot_read(output_window, tmp_path, monkeypatch, side):
    from core import source_frames
    from locales import trans
    window = output_window
    _add_output(window, "fusion")
    record = _add_batch_stack(window, tmp_path / "gone", [(0, 0, 200)])
    _select_output(window, 1)
    window.btn_wipe.click()
    (tmp_path / "gone" / "0.png").unlink()
    scans, scan = [], source_frames.scan_source

    def count_header_scans(*args, **kwargs):  # the thumbnail worker may scan the file as well
        if kwargs.get("header_only"):
            scans.append(args)
        return scan(*args, **kwargs)

    monkeypatch.setattr(source_frames, "scan_source", count_header_scans)
    combo = getattr(window, f"combo_wipe_{side}")
    combo.setCurrentIndex(combo.findData(record.output_id))
    window.refresh_wipe_controls()
    assert getattr(window.wipe_widget, f"_{side}_pixmap") is None and len(scans) == 1
    assert window.wipe_widget._notice == trans.t("msg_display_registration_failed_text")
    combo.setCurrentIndex(0)
    assert window.wipe_widget._notice == ""


def test_wipe_side_a_does_not_fall_back_to_the_aligned_stack_b_shows(output_window):
    window = output_window
    _add_output(window, "removed", 90)
    aligned = OutputRecord.create(None, "aligned", kind="aligned", exported=True)
    aligned.aligned_frames = tuple(np.full((60, 80, 3), shade, np.uint8) for shade in (100, 101, 102))
    aligned.aligned_names = ("0.png", "1.png", "2.png")
    window.output_manager._insert_output(None, "aligned", aligned)
    kept = _add_output(window, "kept")
    _select_output(window, 1)
    window.btn_wipe.click()
    window.combo_wipe_left.setCurrentIndex(3)
    assert window.combo_wipe_left.currentText() == "removed"
    window.output_manager.delete_output_image(window.output_list.item(2))
    assert window.output_list.currentRow() == 1 and wipe_outputs.right_follows(window)
    assert window.combo_wipe_left.currentData() == kept.output_id


def test_wipe_follows_an_output_rename(output_window):
    window = output_window
    _add_output(window, "old name", 90)
    _add_output(window, "top")
    _select_output(window, 0)
    window.btn_wipe.click()
    window.combo_wipe_left.setCurrentIndex(2)
    window.output_list.item(1).setText("new name")
    for combo in (window.combo_wipe_left, window.combo_wipe_right):
        assert [combo.itemText(i) for i in range(1, combo.count())] == ["top", "new name"]
    assert window.combo_wipe_left.currentIndex() == 2
    assert window.wipe_widget._left_title == "A: Result 2: new name"
