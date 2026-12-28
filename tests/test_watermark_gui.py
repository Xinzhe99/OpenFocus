"""GUI and export-path contracts for the tiled watermark."""
import os

import numpy as np
import pytest

pytest.importorskip("PyQt6")
cv2 = pytest.importorskip("cv2")

from PyQt6.QtWidgets import QDialog, QPushButton, QWidget  # noqa: E402

from controllers.output_manager import OutputManager, OutputRecord  # noqa: E402
from utils import watermark as wm  # noqa: E402
from utils.image_utils import imwrite_auto  # noqa: E402


class _Record:
    def __init__(self, image, *, baked=False, kind="fusion", context=None):
        self.output_id = f"id-{id(self)}"
        self.image = image
        self.label = "result"
        self.kind = kind
        self.context = context
        self.watermark_config = None
        self.watermark_initialized = False
        self.watermark_baked = baked
        self.annotations_baked = False
        self.linear_dng_metadata = None
        self.icc_profile = b""
        self.export_path = ""
        self.scale_bar_config = None
        self.scale_bar_initialized = True


class _Frame:
    def __init__(self, image):
        self.image = image


class _Context:
    def __init__(self, image, paths=()):
        self.frames = [_Frame(image)]
        self.source_paths = tuple(paths)
        self.source_revision = 0
        self.icc_profile = b""

    @property
    def source_count(self):
        return len(self.frames)


class _Manager:
    def __init__(self):
        self.records = []

    def record_for_row(self, row):
        return self.records[row]

    def record_for_item(self, item):
        return item if item in self.records else None


class _List:
    """List-widget subset used by OutputManager.record_for_row."""
    def __init__(self, records=None):
        self.records = list(records or ())
        self._current = 0 if self.records else -1

    def count(self):
        return len(self.records)

    def currentRow(self):
        return self._current

    def currentItem(self):
        return self.records[self._current] if self._current >= 0 else None

    def setCurrentRow(self, row):
        self._current = row

    def set_records(self, records):
        self.records = list(records)
        self._current = 0 if self.records else -1


class _DialogHost(QWidget):
    def __init__(self, records=None, source=None):
        super().__init__()
        self.raw_images = [source] if source is not None else []
        self.image_filenames = ["frame.png"] if source is not None else []
        self.registration_results = []
        self.fusion_results = [record.image for record in records or ()]
        self.fusion_result = records[0].image if records else None
        self.current_display_index = 0
        self.current_result_index = 0
        self.output_list = _List(records)
        self.output_manager = _Manager()
        self.watermark_text = ""
        self.watermark_font_family = ""
        self.watermark_size_percent = wm.DEFAULT_SIZE_PERCENT
        self.watermark_opacity = wm.DEFAULT_OPACITY
        self.watermark_color = wm.DEFAULT_COLOR
        self.watermark_angle = wm.DEFAULT_ANGLE
        self.watermark_density = wm.DEFAULT_DENSITY
        self.watermark_source_enabled = True
        self.watermark_registered_enabled = False
        self.watermark_output_enabled = True
        self.persisted = 0
        self.undone = []
        self.refreshed = 0
        for record in records or ():
            self.output_manager.records.append(record)

    def persist_settings(self):
        self.persisted += 1

    def push_watermark_undo(self, previous):
        self.undone.append(previous)

    def refresh_annotation_views(self):
        self.refreshed += 1

    def _mark_project_dirty(self):
        pass


def _image(shape=(320, 420, 3)):
    return np.full(shape, 140, np.uint8)


@pytest.fixture(autouse=True)
def _watermark_hierarchies_die_on_gui_thread(qapp, monkeypatch):
    """Destroy this test's dialog hierarchies explicitly on the GUI thread.

    Hold strong references to the _DialogHost/WatermarkDialog pairs created
    here; tests drop them without closing, leaving a Python cycle for the
    cyclic GC to reclaim on an arbitrary thread. Teardown rejects the
    dialogs, waits for their workers to exit, then deleteLater-flushes the
    survivors, skipping objects the test already destroyed.
    """
    from PyQt6 import sip
    from PyQt6.QtCore import QEvent

    from dialogs.watermark import WatermarkDialog

    hosts, dialogs = [], []

    original_host_init = _DialogHost.__init__

    def host_init(self, *args, **kwargs):
        original_host_init(self, *args, **kwargs)
        hosts.append(self)

    monkeypatch.setattr(_DialogHost, "__init__", host_init)

    original_dialog_init = WatermarkDialog.__init__

    def dialog_init(self, *args, **kwargs):
        original_dialog_init(self, *args, **kwargs)
        dialogs.append(self)

    monkeypatch.setattr(WatermarkDialog, "__init__", dialog_init)
    yield

    live_dialogs = [dialog for dialog in dialogs if not sip.isdeleted(dialog)]
    for dialog in live_dialogs:
        if not sip.isdeleted(dialog):
            dialog.reject()

    def workers_clear():
        for dialog in live_dialogs:
            if sip.isdeleted(dialog):
                continue
            for worker in (dialog._pixel_worker, dialog._region_worker):
                if worker is not None and not sip.isdeleted(worker):
                    return False
        return True

    _wait_watermark(qapp, workers_clear)
    for dialog in live_dialogs:
        if not sip.isdeleted(dialog):
            dialog.deleteLater()
            qapp.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
    for host in hosts:
        if not sip.isdeleted(host):
            host.deleteLater()
            qapp.sendPostedEvents(host, QEvent.Type.DeferredDelete)


def _wait_watermark(qapp, predicate):
    from time import monotonic
    from PyQt6.QtTest import QTest

    deadline = monotonic() + 10
    while not predicate():
        assert monotonic() < deadline, "watermark preview did not finish"
        QTest.qWait(5)


def test_watermark_preview_slider_tracks_latest_frame_and_target(qapp):
    from PyQt6.QtTest import QSignalSpy

    from dialogs.watermark import WatermarkDialog
    from locales import trans

    pixels = [_image() + value for value in (0, 16, 32, 48)]
    window = _DialogHost([_Record(pixels[0], context=_Context(pixels[0]))], source=pixels[0])
    window.raw_images = pixels * 512
    window.registration_results = pixels[:3]
    window.current_display_index, window.current_result_index = 1, 2
    dialog = WatermarkDialog(window)
    try:
        slider, spin = dialog.frame_slider, dialog.frame_index
        total = len(window.raw_images)
        layout = slider.parentWidget().layout()
        assert layout.indexOf(slider) > layout.indexOf(dialog.preview_lbl) >= 0
        assert slider.accessibleName() == trans.t("label_preview_frame")
        assert (slider.value(), spin.value(), slider.maximum()) == (2, 2, total)

        timer = QSignalSpy(dialog._preview_timer.timeout)
        slider.setSliderDown(True)
        slider.setSliderPosition(1)
        assert timer.wait(1000)
        assert dialog.preview_lbl._base_pixmap.toImage().pixelColor(0, 0).red() == 140
        assert not dialog.prev_button.isEnabled()
        for frame in range(2, total + 1):
            slider.setSliderPosition(frame)
        assert spin.value() == total and not dialog.next_button.isEnabled()
        assert dialog._pixel_key[:2] == ("source", 0)
        assert len(timer) == 1 and timer.wait(1000)
        assert dialog._pixel_key[:2] == ("source", total - 1)
        assert dialog.preview_lbl._base_pixmap.toImage().pixelColor(0, 0).red() == 188
        slider.setSliderDown(False)

        dialog.prev_button.click()
        assert spin.value() == slider.value() == total - 1
        spin.setValue(5)
        dialog.next_button.click()
        assert spin.value() == slider.value() == 6
        assert timer.wait(1000)
        assert dialog._pixel_key[:2] == ("source", 5)

        slider.setValue(7)
        target = dialog.preview_target_combo
        target.setCurrentIndex(target.findData("registered"))
        assert not dialog._preview_timer.isActive()
        assert slider.value() == spin.value() == slider.maximum() == 3
        assert dialog._pixel_key[:2] == ("registered", 2)
        slider.setValue(1)
        target.setCurrentIndex(target.findData("output"))
        assert not dialog._preview_timer.isActive()
        assert slider.isHidden() and spin.isHidden()
        assert slider.value() == spin.value() == slider.maximum() == 1
        assert not any(w.isEnabled() for w in (slider, spin, dialog.prev_button, dialog.next_button))
        assert dialog._pixel_key[0] == "output"

        window.raw_images = [pixels[1]]
        target.setCurrentIndex(target.findData("source"))
        assert not slider.isHidden() and not slider.isEnabled()
        window.registration_results = []
        target.setCurrentIndex(target.findData("registered"))
        assert slider.isHidden() and dialog._pixel_key is None
    finally:
        dialog.reject()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("target", ["source", "output"])
def test_transparent_dialog_preview_matches_export_pixels(qapp, dtype, target):
    from dialogs.watermark import WatermarkDialog
    from utils.image_utils import composite_transparent_for_display
    from ui.qt_image_utils import pixmap_to_cv2

    maximum = np.iinfo(dtype).max
    image = np.empty((320, 420, 4), dtype)
    image[..., :3] = (maximum // 5, maximum // 3, maximum // 2)
    image[:, :140, 3] = 0
    image[:, 140:280, 3] = maximum // 2
    image[:, 280:, 3] = maximum
    original = image.copy()
    record = _Record(image, context=_Context(image))
    window = _DialogHost([record], source=image)
    dialog = WatermarkDialog(window)
    dialog.preview_target_combo.setCurrentIndex(dialog.preview_target_combo.findData(target))
    dialog.text_edit.setText("Creator")
    dialog._refresh_preview()
    actual = pixmap_to_cv2(dialog.preview_lbl._base_pixmap)
    expected = composite_transparent_for_display(wm.burn(image, dialog._draft_config()))
    plain = composite_transparent_for_display(image)
    assert np.array_equal(actual[:, :140], plain[:, :140])
    assert np.any(actual[:, 140:280] != plain[:, 140:280])
    assert np.any(actual[:, 280:] != plain[:, 280:])
    assert np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))) <= 2
    assert np.array_equal(image, original)
    dialog.close()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_transparent_canvas_preview_matches_export_pixels(qapp, dtype):
    from controllers.label_manager import LabelManager
    from utils.image_utils import composite_transparent_for_display

    maximum = np.iinfo(dtype).max
    image = np.empty((320, 420, 4), dtype)
    image[..., :3] = (maximum // 5, maximum // 3, maximum // 2)
    image[:, :140, 3] = 0
    image[:, 140:280, 3] = maximum // 2
    image[:, 280:, 3] = maximum
    before = image.copy()
    manager = LabelManager(QWidget())
    cfg = wm.WatermarkConfig(text="Creator", size_percent=6.0)
    actual = manager.display_bgr_image("output", image, 0, watermark_cfg=cfg)
    expected = composite_transparent_for_display(wm.burn(image, cfg))
    plain = composite_transparent_for_display(image)
    assert np.array_equal(actual, expected)
    assert np.array_equal(actual[:, :140], plain[:, :140])
    assert np.any(actual[:, 140:280] != plain[:, 140:280])
    assert np.any(actual[:, 280:] != plain[:, 280:])
    assert np.array_equal(image, before)


def test_dialog_cancel_never_commits(qapp):
    from dialogs.watermark import WatermarkDialog

    window = _DialogHost()
    dialog = WatermarkDialog(window)
    dialog.text_edit.setText("© Should not stick")
    dialog.size_spin.setValue(7.0)
    dialog.target_checks["output"].setChecked(False)
    dialog.reject()
    assert window.watermark_text == ""
    assert wm.config_from_window(window) is None


def test_macro_text_previews_its_expansion(qapp):
    from dialogs.watermark import WatermarkDialog

    dialog = WatermarkDialog(_DialogHost(source=_image()))
    dialog.text_edit.setText("Creator {iso}")
    dialog._refresh_preview()
    assert not dialog.macro_preview_label.isHidden()
    assert "Creator" in dialog.macro_preview_label.text()
    dialog.close()


def test_copyright_controls_update_preview_and_commit(qapp):
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    image = _image()
    window = _DialogHost(source=image)
    dialog = WatermarkDialog(window)
    assert dialog.copyright_check.isChecked()
    assert dialog.copyright_position_combo.currentData() == "prefix"
    assert "©" not in dialog.text_edit.placeholderText()
    assert dialog.copyright_check.accessibleName()
    assert dialog.copyright_position_combo.accessibleName()
    dialog.text_edit.setText("Creator")
    dialog._refresh_preview()
    prefix = pixmap_to_cv2(dialog.preview_lbl._base_pixmap)
    expected = wm.burn(image, wm.normalize_config({"text": "© Creator"}))
    assert np.array_equal(prefix, expected)

    dialog.copyright_position_combo.setCurrentIndex(
        dialog.copyright_position_combo.findData("suffix"))
    assert dialog._preview_timer.isActive()
    dialog._refresh_preview()
    suffix = pixmap_to_cv2(dialog.preview_lbl._base_pixmap)
    expected = wm.burn(image, wm.normalize_config({"text": "Creator ©"}))
    assert np.array_equal(suffix, expected)
    assert dialog.text_edit.text() == "Creator"
    dialog.target_checks["source"].setChecked(True)
    dialog._save_and_accept()
    cfg = wm.config_for_target(window, "source")
    assert cfg.text == "Creator"
    assert cfg.copyright_enabled and cfg.copyright_position == "suffix"


def test_legacy_copyright_text_and_cancel_remain_unchanged(qapp):
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    image = _image()
    window = _DialogHost(source=image)
    legacy = {"text": "© Legacy", "opacity": 0.25}
    window.watermark_source_config = dict(legacy)
    dialog = WatermarkDialog(window)
    assert dialog.text_edit.text() == legacy["text"]
    assert not dialog.copyright_check.isChecked()
    assert not dialog.copyright_position_combo.isEnabled()
    dialog._refresh_preview()
    assert np.array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap),
                          wm.burn(image, wm.normalize_config(legacy)))
    dialog.copyright_check.setChecked(True)
    assert dialog.copyright_position_combo.isEnabled()
    assert dialog._preview_timer.isActive()
    dialog.copyright_position_combo.setCurrentIndex(
        dialog.copyright_position_combo.findData("suffix"))
    dialog.reject()
    assert window.watermark_source_config == legacy
    assert not window.undone
    reopened = WatermarkDialog(window)
    assert reopened.text_edit.text() == "© Legacy"
    assert not reopened.copyright_check.isChecked()
    assert reopened.copyright_position_combo.currentData() == "prefix"


def test_copyright_state_follows_output_style_and_survives_reset(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    record = _Record(image, context=_Context(image))
    record.watermark_config = wm.WatermarkConfig(
        text="Output", copyright_enabled=True, copyright_position="suffix").to_dict()
    record.watermark_initialized = True
    window = _DialogHost([record], source=image)
    window.watermark_source_config = {"text": "© Source"}
    dialog = WatermarkDialog(window)
    assert not dialog.copyright_check.isChecked()
    dialog.preview_target_combo.setCurrentIndex(
        dialog.preview_target_combo.findData("output"))
    assert dialog.text_edit.text() == "Output"
    assert dialog.copyright_check.isChecked()
    assert dialog.copyright_position_combo.currentData() == "suffix"
    dialog.size_spin.setValue(8)
    dialog.opacity_spin.setValue(65)
    dialog.angle_spin.setValue(40)
    dialog._reset_defaults()
    assert dialog.size_slider.value() == round(wm.DEFAULT_SIZE_PERCENT * 10)
    assert dialog.opacity_slider.value() == round(wm.DEFAULT_OPACITY * 100)
    assert dialog.angle_slider.value() == round(wm.DEFAULT_ANGLE)
    assert dialog._draft_config().size_percent == wm.DEFAULT_SIZE_PERCENT
    assert dialog._draft_config().opacity == wm.DEFAULT_OPACITY
    assert dialog._draft_config().angle == wm.DEFAULT_ANGLE
    assert dialog.text_edit.text() == "Output"
    assert dialog.copyright_check.isChecked()
    assert dialog.copyright_position_combo.currentData() == "suffix"
    dialog.copyright_check.setChecked(False)
    assert not dialog.copyright_position_combo.isEnabled()
    assert dialog._draft_config().copyright_position == "suffix"
    assert not dialog._draft_config().copyright_enabled


def test_dialog_apply_commits_scope_and_one_undo_step(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    record = _Record(image, context=_Context(image))
    window = _DialogHost([record], source=image)
    dialog = WatermarkDialog(window)
    assert [key for key, check in dialog.target_checks.items() if check.isChecked()] == ["output"]
    dialog.text_edit.setText("© Creator")
    dialog.target_checks["source"].setChecked(True)
    dialog.target_checks["registered"].setChecked(False)
    dialog.target_checks["output"].setChecked(True)
    dialog._save_and_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert window.watermark_text == "© Creator"
    assert window.watermark_source_enabled and window.watermark_output_enabled
    assert window.watermark_registered_enabled is False
    assert len(window.undone) == 1
    assert window.persisted == 1 and window.refreshed == 1
    assert wm.record_export_cfg(record)["text"] == "© Creator"


def test_dialog_switching_preview_does_not_change_scope(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    window = _DialogHost([_Record(image, context=_Context(image))], source=image)
    dialog = WatermarkDialog(window)
    dialog.target_checks["source"].setChecked(True)
    dialog.target_checks["output"].setChecked(False)
    before = {key: check.isChecked() for key, check in dialog.target_checks.items()}
    dialog.preview_target_combo.setCurrentIndex(
        dialog.preview_target_combo.findData("registered"))
    dialog.preview_target_combo.setCurrentIndex(
        dialog.preview_target_combo.findData("source"))
    assert {key: check.isChecked() for key, check in dialog.target_checks.items()} == before


def test_dialog_frame_browsing_survives_style_edits(qapp):
    from dialogs.watermark import WatermarkDialog

    window = _DialogHost(source=_image())
    window.raw_images.append(_image())
    dialog = WatermarkDialog(window)
    assert dialog.preview_target_combo.currentData() == "source"
    dialog.frame_index.setValue(2)
    dialog.text_edit.setText("© Browse")
    dialog._refresh_preview()
    assert dialog.frame_index.value() == 2


def test_dialog_unchecking_removes_source_and_leaves_checked_output(qapp):
    from dialogs.watermark import WatermarkDialog

    window = _DialogHost(source=_image())
    window.watermark_source_config = wm.WatermarkConfig(text="SOURCE").to_dict()
    window.watermark_output_config = wm.WatermarkConfig(text="OUTPUT").to_dict()
    window.watermark_source_enabled = True
    window.watermark_output_enabled = True
    window.watermark_text = "SOURCE"
    dialog = WatermarkDialog(window)
    assert dialog.text_edit.text() == "SOURCE"
    dialog.target_checks["source"].setChecked(False)
    dialog.target_checks["output"].setChecked(True)
    dialog.text_edit.setText("OUTPUT 2")
    dialog._save_and_accept()
    assert wm.export_cfg(window, "source") is None
    assert wm.config_for_target(window, "output").text == "OUTPUT 2"
    assert not window.watermark_source_enabled
    assert len(window.undone) == 1


def test_dialog_all_unchecked_can_remove_without_valid_text(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    record = _Record(image, context=_Context(image))
    window = _DialogHost([record], source=image)
    dialog = WatermarkDialog(window)
    dialog.text_edit.setText("Creator")
    dialog._save_and_accept()
    assert wm.export_cfg(window, "source") is None
    assert wm.export_cfg(window, "output", record)["text"] == "Creator"

    dialog = WatermarkDialog(window)
    assert dialog.target_checks["output"].isChecked()
    dialog.target_checks["output"].setChecked(False)
    dialog.reject()
    assert wm.export_cfg(window, "output", record)["text"] == "Creator"

    dialog = WatermarkDialog(window)
    dialog.target_checks["output"].setChecked(False)
    dialog.text_edit.clear()
    dialog._refresh_preview()
    assert dialog._ok_button.isEnabled()
    dialog._ok_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert wm.export_cfg(window, "output", record) is None
    assert wm.export_cfg(window, "output") is None
    assert len(window.undone) == 2
    reopened = WatermarkDialog(window)
    assert not any(check.isChecked() for check in reopened.target_checks.values())
    reopened.reject()
    wm.restore_state(window, window.undone[-1])
    assert wm.export_cfg(window, "output", record)["text"] == "Creator"


def test_unchecking_historical_watermark_leaves_current_outputs(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    selected = _Record(_image())
    current = _Record(image, context=_Context(image))
    window = _DialogHost([selected, current], source=image)
    wm.set_target_config(window, "output", wm.WatermarkConfig(text="Current"))
    wm.set_record_config(current, wm.WatermarkConfig(text="Current result"))
    wm.set_record_config(selected, wm.WatermarkConfig(text="Historical"))
    dialog = WatermarkDialog(window)
    assert dialog.target_checks["output"].isChecked()
    dialog.target_checks["output"].setChecked(False)
    dialog._save_and_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert wm.export_cfg(window, "output", selected) is None
    assert wm.export_cfg(window, "output", current)["text"] == "Current result"
    assert wm.export_cfg(window, "output")["text"] == "Current"


def test_historical_output_applies_even_when_preview_stays_on_source(qapp):
    from dialogs.watermark import WatermarkDialog

    source = _image()
    record = _Record(_image(), context=_Context(_image(), paths=["/other/stack.png"]))
    window = _DialogHost([record], source=source)
    window.image_source_paths = ["/current/stack.png"]
    dialog = WatermarkDialog(window)
    assert dialog.preview_target_combo.currentData() == "source"
    assert dialog._apply_record is record
    dialog.target_checks["source"].setChecked(True)
    dialog.target_checks["output"].setChecked(True)
    dialog.text_edit.setText("HISTORICAL")
    dialog._save_and_accept()
    assert wm.record_export_cfg(record)["text"] == "HISTORICAL"


def test_ultrawide_target_is_not_rejected_by_a_square_probe(qapp):
    from dialogs.watermark import WatermarkDialog

    window = _DialogHost(source=np.full((500, 10000, 3), 100, np.uint8))
    dialog = WatermarkDialog(window)
    dialog.target_checks["source"].setChecked(True)
    dialog.target_checks["output"].setChecked(False)
    dialog.text_edit.setText("M" * 80)
    dialog.size_spin.setValue(12.0)
    dialog._refresh_preview()
    _wait_watermark(qapp, lambda: dialog._pixel_worker is None)
    assert dialog._ok_button.isEnabled(), dialog._error.text()
    assert not dialog._error.text()
    dialog.close()


def test_watermark_text_is_never_a_global_preference(qapp):
    from utils.settings_store import (
        get_settings, load_window_settings, save_window_settings)

    class _W:
        pass

    window = _W()
    window.watermark_text = "SECRET"
    settings = get_settings()
    settings.setValue("export/watermark_text", "OLD")
    save_window_settings(window)
    assert not settings.contains("export/watermark_text")
    settings.setValue("export/watermark_text", "OLD")
    load_window_settings(window)
    assert not getattr(window, "watermark_text", "")
    assert not settings.contains("export/watermark_text")


def test_switching_preview_to_an_output_loads_its_own_style(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    record = _Record(image, context=_Context(image))
    record.watermark_config = wm.WatermarkConfig(text="OUTPUT B").to_dict()
    record.watermark_initialized = True
    window = _DialogHost([record], source=_image())
    window.watermark_source_config = wm.WatermarkConfig(text="SOURCE A").to_dict()
    window.watermark_output_config = wm.WatermarkConfig(text="STACK B").to_dict()
    window.watermark_source_enabled = True
    window.watermark_output_enabled = True
    window.watermark_text = "SOURCE A"
    dialog = WatermarkDialog(window)
    assert dialog.text_edit.text() == "SOURCE A"
    dialog.preview_target_combo.setCurrentIndex(
        dialog.preview_target_combo.findData("output"))
    assert dialog.text_edit.text() == "OUTPUT B"


@pytest.mark.parametrize("theme", ["light", "dark", "gray"])
@pytest.mark.parametrize("font_delta", [0, 2])
def test_numeric_controls_reserve_suffix_width(qapp, theme, font_delta):
    from PyQt6.QtGui import QFont
    from PyQt6.QtWidgets import QLineEdit
    from dialogs.watermark import WatermarkDialog
    from ui import styles

    old_style, old_font, old_palette = qapp.styleSheet(), QFont(qapp.font()), qapp.palette()
    old_theme = styles.CURRENT_THEME
    dialog = None
    try:
        qapp.processEvents()
        font = QFont(old_font)
        font.setPointSizeF(max(1, font.pointSizeF() + font_delta))
        qapp.setFont(font)
        styles.set_current_theme(theme)
        qapp.setStyleSheet(styles.get_theme_style(theme))
        dialog = WatermarkDialog(_DialogHost(source=_image()))
        dialog.show()
        dialog.editor_tabs.setCurrentIndex(1)
        qapp.processEvents()
        for spin, slider, scale in ((dialog.size_spin, dialog.size_slider, 10),
                                    (dialog.opacity_spin, dialog.opacity_slider, 1),
                                    (dialog.angle_spin, dialog.angle_slider, 1)):
            editor = spin.findChild(QLineEdit)
            assert editor is not None and editor.isVisible()
            for value in (spin.minimum(), spin.maximum()):
                spin.setValue(value)
                qapp.processEvents()
                assert slider.value() == round(value * scale)
                assert editor.text().endswith(spin.suffix())
                margins = editor.textMargins()
                available = editor.contentsRect().width() - margins.left() - margins.right()
                assert editor.fontMetrics().horizontalAdvance(editor.text()) <= available
            slider.setValue(slider.minimum())
            assert spin.value() == pytest.approx(slider.value() / scale)
    finally:
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()
        styles.set_current_theme(old_theme)
        qapp.setStyleSheet(old_style)
        qapp.setFont(old_font)
        qapp.setPalette(old_palette)
        qapp.processEvents()


def test_programmatic_text_updates_preview_and_apply(qapp):
    from PyQt6.QtTest import QTest
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    image = _image()
    window = _DialogHost(source=image)
    dialog = WatermarkDialog(window)
    assert not dialog._ok_button.isEnabled()

    dialog.text_edit.setText("Creator")
    QTest.qWait(150)
    assert dialog._ok_button.isEnabled(), dialog._error.text()
    expected = wm.burn(image, wm.normalize_config({"text": "© Creator"}))
    assert np.array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap), expected)

    dialog.text_edit.clear()
    QTest.qWait(150)
    assert not dialog._ok_button.isEnabled()
    dialog.close()


def test_watermark_scope_keeps_its_own_page_and_primary_apply(qapp):
    from dialogs.watermark import WatermarkDialog
    from locales import trans

    window = _DialogHost(source=_image())
    dialog = WatermarkDialog(window)
    try:
        dialog.show()
        qapp.processEvents()
        titles = [dialog.editor_tabs.tabText(i) for i in range(dialog.editor_tabs.count())]
        assert titles == [trans.t("label_group_text"), trans.t("label_group_look"),
                          trans.t("watermark_section_targets")]
        dialog.text_edit.setText("Creator")
        for check in dialog.target_checks.values():
            check.setChecked(False)
        dialog._refresh_preview()
        assert dialog.editor_tabs.currentIndex() == 2
        assert not dialog._ok_button.isEnabled()
        assert dialog.scope_summary.text() == "—"
        dialog.target_checks["output"].setChecked(True)
        dialog._refresh_preview()
        assert dialog._ok_button.isEnabled()
        assert dialog.scope_summary.text() == dialog.target_checks["output"].text()
        assert dialog._ok_button.isDefault() and not any(
            button.objectName() == "secondaryButton" and button.isDefault()
            for button in dialog.findChildren(QPushButton))
    finally:
        dialog.close()


def test_new_watermark_without_a_target_explains_why_apply_is_disabled(qapp):
    from dialogs.watermark import WatermarkDialog
    from locales import trans

    window = _DialogHost(source=_image())
    dialog = WatermarkDialog(window)
    try:
        dialog.text_edit.setText('Creator')
        for check in dialog.target_checks.values():
            check.setChecked(False)
        dialog._refresh_preview()
        assert not dialog._ok_button.isEnabled()
        assert dialog._error.text() == trans.t('watermark_choose_target')
        dialog.target_checks['source'].setChecked(True)
        dialog._refresh_preview()
        assert dialog._ok_button.isEnabled() and not dialog._error.text()
    finally:
        dialog.close()


def test_empty_text_keeps_apply_disabled(qapp):
    from dialogs.watermark import WatermarkDialog

    window = _DialogHost(source=_image())
    dialog = WatermarkDialog(window)
    assert not dialog._ok_button.isEnabled()
    dialog.text_edit.setText("   ")
    dialog._refresh_preview()
    assert not dialog._ok_button.isEnabled()


def test_multipage_tiff_pages_carry_the_watermark(tmp_path, qapp):
    import tifffile
    from controllers.export_manager import _write_lazy_multipage_tiff

    frames = [np.full((120, 160, 3), 5000, np.uint16),
              np.full((120, 160, 3), 30000, np.uint16)]
    cfg = wm.normalize_config({"text": "© TIFF", "size_percent": 9.0}).to_dict()
    path = str(tmp_path / "pages.tif")
    assert _write_lazy_multipage_tiff(path, frames, None, "input", None,
                                      watermark_cfg=cfg)
    with tifffile.TiffFile(path) as tif:
        pages = [page.asarray() for page in tif.pages]
    assert pages[0].dtype == np.uint16 and pages[0].shape == frames[0].shape
    assert np.any(pages[0] != frames[0])
    assert np.any(pages[1] != frames[1])


def test_layered_export_is_blocked_while_watermark_is_active(tmp_path, qapp, monkeypatch):
    from controllers.export_manager import ExportManager

    image = _image((20, 30, 3))
    record = OutputRecord.create(image, "retouch", kind="retouch")
    record.context = _Context(image)

    class Host(QWidget):
        def __init__(self):
            super().__init__()
            self.image_source_paths = []
            self.image_loader = None

    window = Host()
    window.watermark_text = "active"
    window.output_manager = OutputManager(window)
    window.output_list = _List()
    window.output_manager.record_for_item = lambda item: record
    manager = ExportManager(window)
    warnings = []
    monkeypatch.setattr("controllers.export_manager.show_warning_box",
                        lambda *args: warnings.append(args))
    manager.export_layered_tiff(record, record, str(tmp_path / "layer.tif"))
    assert warnings and manager.layered_worker is None


def test_baked_aligned_directory_gets_a_missing_watermark(tmp_path, qapp):
    from controllers.export_manager import ExportManager

    source_dir = tmp_path / "baked-source"
    source_dir.mkdir()
    images = [np.full((120, 160, 3), value, np.uint8) for value in (70, 170)]
    for index, image in enumerate(images):
        assert imwrite_auto(str(source_dir / f"f{index}.png"), image)
    cfg = wm.normalize_config({"text": "© Baked", "size_percent": 9.0})

    class _Status:
        def showMessage(self, *args, **kwargs):
            pass

    window = _DialogHost()
    window.statusBar = lambda: _Status()
    manager = ExportManager(window)

    record = _Record(images[0], context=_Context(images[0]))
    record.annotations_baked = True
    record.watermark_config = cfg.to_dict()
    record.watermark_initialized = True
    out = manager._save_frames_as(
        [str(source_dir / "f0.png"), str(source_dir / "f1.png")],
        ["f0.png", "f1.png"], "registered", "stack", baked=True,
        destination=str(tmp_path), record=record)
    assert out
    written = cv2.imread(os.path.join(out, "f0.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(written, wm.burn(images[0], cfg))
    assert np.any(written != images[0])

    baked = _Record(images[0], context=_Context(images[0]), baked=True)
    out2 = manager._save_frames_as(
        [str(source_dir / "f0.png")], ["f0.png"], "registered", "stack",
        baked=True, destination=str(tmp_path / "copy"), record=baked)
    assert out2
    copied = open(os.path.join(out2, "f0.png"), "rb").read()
    assert copied == open(source_dir / "f0.png", "rb").read()


def test_frame_folder_export_burns_the_watermark(tmp_path, qapp):
    from controllers.export_manager import ExportManager

    image = _image((120, 160, 3))
    cfg = wm.normalize_config({"text": "© Frames", "size_percent": 9.0})
    record = _Record(image, context=_Context(image))
    record.watermark_config = cfg.to_dict()
    record.watermark_initialized = True

    class _Labels:
        def snapshot(self):
            return self

        def prepare_bgr_image(self, target, image, index, **kwargs):
            return image

    class _Status:
        def showMessage(self, *args, **kwargs):
            pass

    window = _DialogHost()
    window.label_manager = _Labels()
    window.image_loader = None
    window.statusBar = lambda: _Status()
    manager = ExportManager(window)
    folder = manager._save_frames_as(
        [image, image], ["a.png", "b.png"], "registered", "stack",
        destination=str(tmp_path), extension="png", record=record,
        labels_snapshot=_Labels())
    assert folder
    for name in ("a.png", "b.png"):
        written = cv2.imread(os.path.join(folder, name), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(written, wm.burn(image, cfg))


def test_wipe_uses_the_selected_aligned_record(qapp):
    from types import SimpleNamespace
    from main import OpenFocus

    aligned = _Record(None, kind="aligned")
    window = SimpleNamespace(
        output_manager=SimpleNamespace(
            record_for_image=lambda image: None,
            record_for_item=lambda item: aligned),
        output_list=SimpleNamespace(currentItem=lambda: object()))
    image = _image()
    assert OpenFocus._wipe_right_record(window, image, "registered") is aligned


def test_aligned_drag_stages_a_watermarked_copy(tmp_path, qapp):
    from PyQt6.QtWidgets import QListWidgetItem
    from controllers.output_manager import ALIGNED_DIR_ROLE
    from widgets.output_list import OutputListWidget

    source_dir = tmp_path / "aligned"
    source_dir.mkdir()
    assert imwrite_auto(str(source_dir / "f0.png"), _image((60, 80, 3)))
    original = (source_dir / "f0.png").read_bytes()

    class _Exporter:
        def __init__(self):
            self.calls = []

        def save_aligned_stack_as(self, path, label, *, destination=None, record=None,
                                  progress=None, show_status=True):
            assert not show_status
            self.calls.append((path, destination, record))
            out = os.path.join(destination, "stack_aligned")
            os.makedirs(out)
            assert imwrite_auto(os.path.join(out, "f0.png"), _image((60, 80, 3)))
            return out

    class _Host:
        def __init__(self):
            self.export_manager = _Exporter()

    window = _Host()
    widget = OutputListWidget()
    widget.set_window(window)
    item = QListWidgetItem("aligned")
    item.setData(ALIGNED_DIR_ROLE, str(source_dir))
    record = _Record(None, kind="aligned")
    record.export_path = str(source_dir)
    record.watermark_config = wm.normalize_config({"text": "© Drag"}).to_dict()
    record.watermark_initialized = True
    folder = widget._aligned_drag_folder(item.data(ALIGNED_DIR_ROLE), record)
    assert folder and os.path.realpath(folder) != os.path.realpath(str(source_dir))
    assert window.export_manager.calls and window.export_manager.calls[0][2] is record
    assert widget._temp_dirs
    stage = widget._temp_dirs[0]
    assert (source_dir / "f0.png").read_bytes() == original
    widget.cleanup_temp_files()
    assert not os.path.exists(stage)

    baked = _Record(None, kind="aligned", baked=True)
    baked.export_path = str(source_dir)
    item2 = QListWidgetItem("baked")
    item2.setData(ALIGNED_DIR_ROLE, str(source_dir))
    before = len(window.export_manager.calls)
    assert widget._aligned_drag_folder(item2.data(ALIGNED_DIR_ROLE), baked) == str(source_dir)
    assert len(window.export_manager.calls) == before


def test_drag_out_pixmap_includes_the_watermark(tmp_path, qapp):
    from widgets.output_list import OutputListWidget

    image = _image((120, 160, 3))
    cfg = wm.normalize_config({"text": "© Drag", "size_percent": 9.0})
    record = _Record(image, context=_Context(image))
    record.watermark_config = cfg.to_dict()
    record.watermark_initialized = True
    window = _DialogHost([record])

    class _Labels:
        def snapshot(self):
            return self

        def prepare_bgr_image(self, target, image, index, **kwargs):
            return image

    window.label_manager = _Labels()
    widget = OutputListWidget(window)
    widget.set_window(window)
    image_out = widget._get_output_image_for_row(0)
    assert np.array_equal(image_out, wm.burn(image, cfg))


def test_watermark_registered_fit_replays_crop_without_full_decode(qapp, monkeypatch):
    from core.source_frames import ProcessedFrame, crop_frame
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    image = np.full((150, 220, 3), 35, np.uint8)
    image[50:80, 110:140] = 210
    frame = crop_frame(image, 40, 30, 160, 100)
    def unexpected_decode(*args, **kwargs):
        raise AssertionError("known registered geometry should use bounded pixels at Fit")
    monkeypatch.setattr(ProcessedFrame, "full_resolution", unexpected_decode)
    window = _DialogHost()
    window.registration_results = [frame]
    dialog = WatermarkDialog(window)
    try:
        _wait_watermark(qapp, lambda: dialog._pixel_worker is None)
        assert dialog.preview_target_combo.currentData() == "registered"
        np.testing.assert_array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap),
                                      image[30:130, 40:200])
        assert dialog._region_worker is None
    finally:
        dialog.reject()
        _wait_watermark(qapp, lambda: dialog._pixel_worker is None and dialog._region_worker is None)
        window.deleteLater()


def test_watermark_close_drains_inflight_fit(qapp):
    import threading
    from core.source_frames import ProcessedFrame
    from dialogs.watermark import WatermarkDialog

    started, release = threading.Event(), threading.Event()
    image = _image()
    def process(pixels):
        started.set()
        assert release.wait(10)
        return pixels.copy()
    window = _DialogHost(source=ProcessedFrame(image, process, image.shape, image.dtype))
    dialog = WatermarkDialog(window)
    dialog.show()
    try:
        _wait_watermark(qapp, started.is_set)
        dialog.accept()
        assert dialog._pixel_worker is not None and dialog.isVisible()
        release.set()
        _wait_watermark(qapp, lambda: dialog._pixel_worker is None)
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert not dialog.isVisible()
    finally:
        release.set()
        dialog.reject()
        _wait_watermark(qapp, lambda: dialog._pixel_worker is None)
        window.deleteLater()


def test_watermark_native_tiff_blank_draft_and_baked(qapp, tmp_path, monkeypatch):
    import threading
    import tifffile
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from core import source_frames
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    grid = (np.indices((900, 1500)).sum(axis=0) % 2 * 140 + 15).astype(np.uint8)
    source = np.repeat(grid[..., None], 3, axis=2)
    path = tmp_path / "reduced-ifd.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(source, photometric="rgb")
        writer.write(np.full((60, 100, 3), 80, np.uint8), photometric="rgb", subfiletype=1)
    frame, = source_frames.scan_source(path)
    baked = np.full_like(source, 32)
    registered = np.bitwise_not(source)
    record = _Record(baked, baked=True)
    host = _DialogHost([record], source=frame)
    host.registration_results = [source, registered]
    threads = []
    full_resolution = source_frames.SourceFrame.full_resolution

    def track_resolution(self, **kwargs):
        threads.append(threading.get_ident())
        return full_resolution(self, **kwargs)

    monkeypatch.setattr(source_frames.SourceFrame, "full_resolution", track_resolution)
    dialog = WatermarkDialog(host)
    label = dialog.preview_lbl
    label.setFixedSize(340, 256)
    dialog.show()

    def assert_native(kind, expected):
        _wait_watermark(qapp, lambda: kind in label._source_regions)
        tile, rect = label._source_regions[kind]
        x, y, w, h = map(round, (rect.x(), rect.y(), rect.width(), rect.height()))
        np.testing.assert_array_equal(pixmap_to_cv2(tile), expected[y:y + h, x:x + w])

    try:
        _wait_watermark(qapp, lambda: label._base_pixmap is not None)
        assert label._base_pixmap.width() == 100
        assert label._source_size.width() == source.shape[1]
        assert not threads and dialog._region_worker is None
        dialog._actual_size()
        assert label._get_layout_params()[0] * label.devicePixelRatioF() == pytest.approx(1)
        assert_native("view", source)
        assert threads and threading.get_ident() not in threads
        label.set_magnifier_settings(size=128, zoom=1)
        QTest.mousePress(label, Qt.MouseButton.LeftButton, pos=label.rect().center())
        assert_native("loupe", source)
        dialog.text_edit.setText("Creator")
        dialog._refresh_preview()
        marked = wm.burn(source, dialog._draft_config())
        assert np.any(marked != source)
        assert_native("loupe", marked)
        dialog.text_edit.clear()
        dialog._refresh_preview()
        assert_native("loupe", source)

        dialog.preview_target_combo.setCurrentIndex(dialog.preview_target_combo.findData("registered"))
        dialog.frame_index.setValue(2)
        dialog._refresh_preview()
        assert_native("loupe", registered)
        dialog.preview_target_combo.setCurrentIndex(dialog.preview_target_combo.findData("output"))
        dialog.text_edit.setText("Skip this draft")
        dialog._refresh_preview()
        assert_native("loupe", baked)
    finally:
        dialog.reject()
        _wait_watermark(qapp, lambda: dialog._pixel_worker is None and dialog._region_worker is None)
        host.deleteLater()


def test_watermark_native_alpha_stays_live_during_fusion(qapp):
    import threading
    from core.resource_policy import heavy_job
    from dialogs.watermark import WatermarkDialog
    from utils.image_utils import composite_transparent_for_display
    from ui.qt_image_utils import pixmap_to_cv2

    image = np.full((300, 1400, 4), 70, np.uint8)
    image[:, ::3, 3] = 0
    window = _DialogHost(source=image)
    held, release = threading.Event(), threading.Event()

    def render():
        with heavy_job():
            held.set()
            release.wait()

    owner = threading.Thread(target=render)
    owner.start()
    dialog = None
    try:
        assert held.wait(2)
        dialog = WatermarkDialog(window)
        dialog.text_edit.setText("Creator")
        dialog._refresh_preview()
        _wait_watermark(qapp, lambda: dialog.preview_lbl._base_pixmap is not None)
        assert dialog._ok_button.isEnabled()
        dialog._actual_size()
        _wait_watermark(qapp, lambda: "view" in dialog.preview_lbl._source_regions)
        tile, rect = dialog.preview_lbl._source_regions["view"]
        x, y, w, h = map(round, (rect.x(), rect.y(), rect.width(), rect.height()))
        expected = composite_transparent_for_display(wm.burn(image, dialog._draft_config()))
        np.testing.assert_array_equal(pixmap_to_cv2(tile), expected[y:y + h, x:x + w])
    finally:
        release.set()
        owner.join(2)
        if dialog is not None:
            dialog.reject()
            _wait_watermark(qapp, lambda: dialog._region_worker is None and dialog._pixel_worker is None)
        window.deleteLater()


def test_watermark_native_interleaved_selection_and_close(qapp, monkeypatch):
    import threading
    from ui.source_preview_workers import SourceRegionWorker
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    first = np.full((450, 1400, 3), 30, np.uint8)
    second = np.full_like(first, 210)
    host = _DialogHost(source=first)
    host.raw_images.append(second)
    started, release = threading.Event(), threading.Event()
    decorate = SourceRegionWorker._decorate

    def delayed(worker, tile, rect, frame):
        if frame is first:
            started.set()
            assert release.wait(10)
        return decorate(worker, tile, rect, frame)

    monkeypatch.setattr(SourceRegionWorker, '_decorate', delayed)
    dialog = WatermarkDialog(host)
    try:
        _wait_watermark(qapp, lambda: dialog.preview_lbl._base_pixmap is not None)
        dialog._actual_size()
        _wait_watermark(qapp, started.is_set)
        stale = dialog._region_worker
        dialog.frame_index.setValue(2)
        dialog.text_edit.setText("Obsolete")
        dialog.text_edit.clear()
        dialog._refresh_preview()
        assert stale.cancelled and dialog._region_worker is stale
        assert not dialog.preview_lbl._source_regions
        release.set()
        _wait_watermark(qapp, lambda: "view" in dialog.preview_lbl._source_regions)
        tile, _ = dialog.preview_lbl._source_regions["view"]
        assert np.all(pixmap_to_cv2(tile) == 210)
        started.clear()
        release.clear()
        dialog.frame_index.setValue(1)
        dialog._refresh_preview()
        _wait_watermark(qapp, started.is_set)
        dialog.close()
        assert dialog._region_worker.cancelled
        assert dialog._region_source is None
    finally:
        release.set()
        dialog.reject()
        _wait_watermark(qapp, lambda: dialog._region_worker is None and dialog._pixel_worker is None)
        host.deleteLater()


def test_source_region_worker_uses_full_canvas_coordinates(qapp):
    from ui.source_preview_workers import SourceRegionWorker

    full = np.full((300, 400, 3), 130, np.uint8)
    rect = (100, 60, 160, 120)
    tile = full[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]].copy()
    cfg = wm.normalize_config({"text": "© Region", "size_percent": 7.0}).to_dict()
    worker = SourceRegionWorker(None, "region", watermark_cfg=cfg)
    decorated = worker._decorate(tile, rect, full)
    expected = wm.burn(full, cfg)[rect[1]:rect[1] + rect[3],
                                  rect[0]:rect[0] + rect[2]]
    assert np.array_equal(decorated, expected)


def test_linear_dng_watermark_keeps_unpainted_raw_pixels(tmp_path, qapp):
    import tifffile
    from types import SimpleNamespace
    from tests.test_linear_desktop_integration import _metadata
    from utils.linear_dng import develop_linear

    image = np.full((160, 160, 3), 8000, np.uint16)
    metadata = _metadata(neutral=(0.5, 1.0, 0.7))
    record = OutputRecord.create(image, "result", context=SimpleNamespace(
        linear_dng_metadata=metadata, source_paths=()))
    window = SimpleNamespace()
    manager = OutputManager(window)
    cfg = wm.normalize_config({"text": "W", "size_percent": 10.0,
                               "opacity": 0.7}).to_dict()
    labels = SimpleNamespace(
        prepare_bgr_image=lambda target, img, index, **kwargs: img)
    path = str(tmp_path / "watermarked.dng")
    manager._write_record_pixels(
        record, path, labels, None, None,
        {"labels": None, "scale": None, "watermark": cfg})
    raw = tifffile.imread(path)
    assert raw.dtype == np.uint16 and raw.shape == image.shape
    assert np.any(raw != image)
    display = develop_linear(image, metadata)
    painted = wm.burn(display, cfg)
    changed = np.any(painted != display, axis=2)
    assert np.any(changed) and np.any(~changed)
    assert np.array_equal(raw[~changed], image[~changed])


def test_gif_worker_burns_the_frozen_watermark(tmp_path, qapp):
    from PIL import Image
    from ui.workers import GifSaverWorker

    frames = [np.full((120, 160, 3), 90, np.uint8) for _ in range(2)]
    plain = str(tmp_path / "plain.gif")
    marked = str(tmp_path / "marked.gif")
    cfg = wm.normalize_config({"text": "© GIF", "size_percent": 10.0}).to_dict()
    for path, config in ((plain, None), (marked, cfg)):
        worker = GifSaverWorker(frames, path, 0.1, None, "raw",
                                watermark_cfg=config)
        result = []
        worker.finished_signal.connect(lambda ok, message: result.append((ok, message)))
        worker.run()
        assert result and result[0][0], result
    with Image.open(plain) as image:
        plain_first = np.asarray(image.convert("RGB"))
    with Image.open(marked) as image:
        marked_first = np.asarray(image.convert("RGB"))
    assert np.array_equal(plain_first, frames[0])
    assert marked_first.shape == plain_first.shape
    assert np.any(marked_first != plain_first)


def _write_stack(path, size=(120, 160), count=2):
    os.makedirs(path, exist_ok=True)
    paths = []
    for index in range(count):
        target = os.path.join(path, f"f{index}.png")
        assert imwrite_auto(target, np.full((*size, 3), 60 + index * 40, np.uint8))
        paths.append(target)
    return paths


def test_batch_aligned_stack_freezes_watermark_and_marks_artifacts(tmp_path):
    from tests.test_batch_export_contract import run_batch

    source = str(tmp_path / "src")
    _write_stack(source)
    destination = tmp_path / "out"
    destination.mkdir()
    cfg = wm.normalize_config({"text": "© Batch", "size_percent": 8.0}).to_dict()
    cfg["targets"] = ["registered"]
    worker, result = run_batch([source], destination,
                               watermark=cfg, save_aligned=True)
    artifacts = result["aligned_stacks"]
    assert artifacts and artifacts[0]["watermark_baked"]
    path = artifacts[0]["files"][0]
    page = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    plain = np.full(page.shape, page[0, 0], np.uint8)
    assert page is not None and np.any(page != plain)


def test_batch_output_reports_burned_watermark(tmp_path):
    from tests.test_batch_export_contract import run_batch

    source = str(tmp_path / "src")
    _write_stack(source)
    destination = tmp_path / "out"
    destination.mkdir()
    cfg = wm.normalize_config({"text": "© Batch", "size_percent": 8.0}).to_dict()
    cfg["targets"] = ["output"]
    worker, result = run_batch([source], destination,
                               watermark=cfg, fusion_method="guided_filter",
                               save_aligned=False)
    assert result["watermark_outputs"] is True
    assert result["outputs"]
    page = cv2.imread(result["outputs"][0], cv2.IMREAD_UNCHANGED)
    assert page is not None and page.shape[0] == 120
    # The frozen watermark changed pixels beyond the plain gradient source.
    assert page.dtype == np.uint8 and page.min() < 80


def _stack_record(image, *, lineage, kind="fusion", paths=(), initialized=True):
    record = _Record(image, kind=kind, context=_Context(image, paths=paths))
    record.watermark_initialized = initialized
    record.stack_lineage = lineage
    return record


def test_same_stack_output_scope_survives_non_load_mutations(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    record = _stack_record(image, lineage=0)
    window = _DialogHost([record], source=image)
    record.stack_lineage = wm.stack_lineage(window)
    # Rotate/flip/resize/exclusion bump the content revision; the result was
    # still fused from this loaded stack and must remain in its output scope.
    window.source_revision = 7
    foreign = _stack_record(_image(), lineage=wm.stack_lineage(window) + 1000,
                            paths=["/other/stack.png"])
    foreign.watermark_config = wm.normalize_config({"text": "FOREIGN"}).to_dict()
    window.output_list.records.append(foreign)
    window.output_manager.records.append(foreign)

    dialog = WatermarkDialog(window)
    assert dialog._apply_record is record
    dialog.target_checks["source"].setChecked(False)
    dialog.target_checks["registered"].setChecked(False)
    dialog.target_checks["output"].setChecked(True)
    dialog.text_edit.setText("© Same stack")
    dialog._save_and_accept()

    assert dialog.result() == QDialog.DialogCode.Accepted
    assert wm.record_export_cfg(record)["text"] == "© Same stack"
    assert wm.config_for_target(window, "output").text == "© Same stack"
    # A foreign history entry keeps its own configuration.
    assert wm.record_export_cfg(foreign)["text"] == "FOREIGN"
    # The next fusion of this stack inherits the edited output scope.
    future = _stack_record(_image(), lineage=wm.stack_lineage(window),
                           initialized=False)
    assert wm.export_cfg(window, "output", future)["text"] == "© Same stack"


def test_same_path_reload_starts_a_new_stack_lineage(qapp):
    image = _image()
    window = _DialogHost(source=image)
    window.image_filenames = ["frame.png"]
    window.source_revision = 4
    old = _Record(None, kind="aligned")
    old.aligned_names = ("frame.png",)
    old.aligned_source_revision = 4
    old.watermark_initialized = True
    old.stack_lineage = wm.stack_lineage(window)
    window.output_list.records = [old]
    window.output_manager.records = [old]
    assert wm.record_belongs_to_current_stack(window, old)

    snapshot = wm.capture_state(window)
    old_frames = list(window.raw_images)
    # Reloading the same folder (identical names, paths and revision) is a
    # new load, not an in-stack edit: the old aligned stack stays foreign.
    wm.reset_for_new_stack(window)
    window.raw_images = [np.full_like(image, 200)]
    assert wm.stack_lineage(window) != old.stack_lineage
    assert not wm.record_belongs_to_current_stack(window, old)
    changed = wm.apply_to_records(
        window, wm.normalize_config({"text": "NEW"}), ("registered",))
    assert changed == 0
    assert wm.record_export_cfg(old) is None

    # A watermark-only undo that crosses the reload keeps the loaded stack's
    # identity; only the committed configuration is restored.
    crossed = wm.stack_lineage(window)
    wm.restore_state(window, snapshot)
    assert wm.stack_lineage(window) == crossed
    assert not wm.record_belongs_to_current_stack(window, old)

    # Undoing the stack state itself restores its frames first, so the
    # snapshotted lineage travels back with the stack.
    window.raw_images = old_frames
    wm.restore_state(window, snapshot)
    assert wm.stack_lineage(window) == old.stack_lineage
    assert wm.record_belongs_to_current_stack(window, old)


def test_selected_aligned_record_gets_the_registered_scope(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    aligned = _Record(None, kind="aligned")
    aligned.watermark_initialized = True
    window = _DialogHost([aligned], source=image)
    window.registration_results = [image]
    foreign = _stack_record(_image(), lineage=wm.stack_lineage(window) + 1000,
                            kind="aligned", paths=["/foreign/stack.png"])
    foreign.watermark_config = wm.normalize_config({"text": "FOREIGN"}).to_dict()
    window.output_list.records.append(foreign)
    window.output_manager.records.append(foreign)

    dialog = WatermarkDialog(window)
    assert dialog._apply_record is aligned
    dialog.target_checks["source"].setChecked(False)
    dialog.target_checks["output"].setChecked(False)
    dialog.target_checks["registered"].setChecked(True)
    dialog.text_edit.setText("© Registered")
    dialog._save_and_accept()

    assert dialog.result() == QDialog.DialogCode.Accepted
    assert wm.record_export_cfg(aligned)["text"] == "© Registered"
    assert wm.config_for_target(window, "registered").text == "© Registered"
    # Unrelated foreign entries are not rewritten by the selected record.
    assert wm.record_export_cfg(foreign)["text"] == "FOREIGN"
    assert len(window.undone) == 1


def test_mode_switch_toggles_rows_and_remembers_angles(qapp):
    from dialogs.watermark import WatermarkDialog

    window = _DialogHost(source=_image())
    dialog = WatermarkDialog(window)
    assert dialog.editor_tabs.count() == 3
    assert dialog.mode_combo.currentData() == "tiled"
    assert dialog._appearance_form.isRowVisible(dialog.density_combo)
    assert not dialog._appearance_form.isRowVisible(dialog.position_combo)
    assert dialog.angle_spin.value() == pytest.approx(wm.DEFAULT_ANGLE)

    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("single"))
    assert dialog.angle_spin.value() == 0.0
    assert dialog.angle_slider.value() == 0
    assert not dialog._appearance_form.isRowVisible(dialog.density_combo)
    assert dialog._appearance_form.isRowVisible(dialog.position_combo)

    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("tiled"))
    assert dialog.angle_spin.value() == pytest.approx(wm.DEFAULT_ANGLE)

    # Each mode remembers its own angle across switches.
    dialog.angle_spin.setValue(12)
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("single"))
    assert dialog.angle_spin.value() == 0.0
    dialog.angle_spin.setValue(-40)
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("tiled"))
    assert dialog.angle_spin.value() == pytest.approx(12)
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("single"))
    assert dialog.angle_spin.value() == pytest.approx(-40)


def test_mode_and_position_combo_contents(qapp):
    from dialogs.watermark import WatermarkDialog
    from locales import trans

    window = _DialogHost(source=_image())
    dialog = WatermarkDialog(window)
    assert [dialog.mode_combo.itemData(i) for i in range(dialog.mode_combo.count())] == list(wm.MODES)
    positions = [dialog.position_combo.itemData(i) for i in range(dialog.position_combo.count())]
    assert positions == list(wm.POSITIONS)
    assert dialog.mode_combo.itemText(0) == trans.t("watermark_mode_tiled")
    assert dialog.mode_combo.itemText(1) == trans.t("watermark_mode_single")
    assert dialog.position_combo.itemText(0) == trans.t("scalebar_pos_br")
    assert dialog.position_combo.itemText(4) == trans.t("watermark_pos_center")
    assert dialog.position_combo.itemText(5) == trans.t("scalebar_pos_custom")
    assert dialog.position_combo.currentData() == wm.DEFAULT_POSITION


def test_single_mode_preview_and_commit_honour_position(qapp):
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    image = _image()
    window = _DialogHost(source=image)
    dialog = WatermarkDialog(window)
    dialog.text_edit.setText("Sign")
    dialog.target_checks["source"].setChecked(True)
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("single"))
    dialog.position_combo.setCurrentIndex(dialog.position_combo.findData("center"))
    cfg = dialog._draft_config()
    assert (cfg.mode, cfg.position) == ("single", "center")
    dialog._refresh_preview()
    assert np.array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap), wm.burn(image, cfg))

    dialog.position_combo.setCurrentIndex(dialog.position_combo.findData("bottom_left"))
    dialog._refresh_preview()
    moved = dialog._draft_config()
    assert moved.position == "bottom_left"
    assert np.array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap), wm.burn(image, moved))

    dialog._save_and_accept()
    committed = wm.config_for_target(window, "source")
    assert committed is not None
    assert (committed.mode, committed.position) == ("single", "bottom_left")
    assert window.watermark_mode == "single"
    reopened = WatermarkDialog(window)
    assert reopened.mode_combo.currentData() == "single"
    assert reopened.position_combo.currentData() == "bottom_left"
    assert not reopened._appearance_form.isRowVisible(reopened.density_combo)
    assert reopened._appearance_form.isRowVisible(reopened.position_combo)


def test_wheel_over_preview_resizes_font_in_both_modes(qapp):
    from dialogs.watermark import WatermarkDialog

    image = _image()
    window = _DialogHost(source=image)
    dialog = WatermarkDialog(window)
    dialog.text_edit.setText("Sign")
    dialog.target_checks["source"].setChecked(True)
    dialog._refresh_preview()

    # Tiled: the visible tile grid feeds the wheel resize, no stamp is draggable.
    assert dialog.preview_lbl._overlay_boxes
    assert not dialog.preview_lbl._overlay_draggable
    assert dialog.preview_lbl._overlay_wheel_resize
    start = dialog.size_spin.value()
    dialog.preview_lbl.overlayWheelResized.emit(1)
    assert dialog.size_spin.value() == pytest.approx(start + 0.5)
    dialog.preview_lbl.overlayWheelResized.emit(-1)
    assert dialog.size_spin.value() == pytest.approx(start)

    # The size clamps at both ends of the allowed range.
    dialog.size_spin.setValue(wm.MAX_SIZE_PERCENT)
    dialog.preview_lbl.overlayWheelResized.emit(1)
    assert dialog.size_spin.value() == pytest.approx(wm.MAX_SIZE_PERCENT)
    dialog.size_spin.setValue(wm.MIN_SIZE_PERCENT)
    dialog.preview_lbl.overlayWheelResized.emit(-1)
    assert dialog.size_spin.value() == pytest.approx(wm.MIN_SIZE_PERCENT)

    # Single: the signature box itself accepts the same wheel resize.
    dialog.size_spin.setValue(6.0)
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("single"))
    dialog._refresh_preview()
    assert len(dialog.preview_lbl._overlay_boxes) == 1
    assert dialog.preview_lbl._overlay_wheel_resize
    dialog.preview_lbl.overlayWheelResized.emit(1)
    assert dialog.size_spin.value() == pytest.approx(6.5)


def test_drag_in_single_mode_selects_custom_position(qapp):
    from dialogs.watermark import WatermarkDialog
    from ui.qt_image_utils import pixmap_to_cv2

    image = _image()
    window = _DialogHost(source=image)
    dialog = WatermarkDialog(window)
    dialog.text_edit.setText("Sign")
    dialog.target_checks["source"].setChecked(True)
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("single"))
    dialog._refresh_preview()
    assert len(dialog.preview_lbl._overlay_boxes) == 1
    assert dialog.preview_lbl._overlay_draggable

    canvas_w, canvas_h, stamp_w, stamp_h = dialog._overlay_layout_dims
    left = 0.5 * (canvas_w - stamp_w)
    top = 0.25 * (canvas_h - stamp_h)
    dialog.preview_lbl.overlayDragged.emit(left, top)
    assert dialog.position_combo.currentData() == "custom"
    assert dialog._custom_x == pytest.approx(0.5)
    assert dialog._custom_y == pytest.approx(0.25)
    cfg = dialog._draft_config()
    assert (cfg.mode, cfg.position) == ("single", "custom")
    layout = wm.plan(cfg, canvas_w, canvas_h)
    (cx, cy), = layout.cells
    assert cx == pytest.approx(left + stamp_w / 2.0)
    assert cy == pytest.approx(top + stamp_h / 2.0)
    # The live preview re-rendered at the dragged location.
    assert np.array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap), wm.burn(image, cfg))

    # Out-of-range drags clamp to the canvas edges.
    dialog.preview_lbl.overlayDragged.emit(-100.0, 1e6)
    assert dialog._custom_x == 0.0
    assert dialog._custom_y == 1.0

    # Tiled mode ignores drag signals entirely.
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("tiled"))
    dialog._refresh_preview()
    assert len(dialog.preview_lbl._overlay_boxes) > 1
    assert not dialog.preview_lbl._overlay_draggable
    before = (dialog._custom_x, dialog._custom_y, dialog.position_combo.currentData())
    dialog.preview_lbl.overlayDragged.emit(30.0, 40.0)
    assert (dialog._custom_x, dialog._custom_y, dialog.position_combo.currentData()) == before


def _send_label_mouse(label, etype, pos, buttons):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication
    QApplication.sendEvent(label, QMouseEvent(
        etype, QPointF(pos), QPointF(label.mapToGlobal(pos)),
        Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier))


def _label_press_point_outside_overlay(label):
    """Widget-local point that misses every interactive annotation box."""
    from PyQt6.QtCore import QPointF
    rect = label.rect()
    assert rect.width() > 40 and rect.height() > 40, "preview label lacks geometry"
    for row in range(9):
        for col in range(9):
            point = QPointF(2 + (rect.width() - 5) * col / 8.0,
                            2 + (rect.height() - 5) * row / 8.0)
            if not label._hit_test_overlay(point):
                return point.toPoint()
    pytest.fail("no press point outside the annotation boxes")


def test_watermark_preview_left_drag_pans_and_hold_opens_loupe_in_both_modes(qapp):
    """Watermark preview mirrors the main window: drag pans, hold opens the loupe."""
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    from dialogs.watermark import WatermarkDialog

    image = _image()
    window = _DialogHost(source=image)
    dialog = WatermarkDialog(window)
    dialog.text_edit.setText("Sign")
    dialog.target_checks["source"].setChecked(True)
    dialog.preview_lbl.setFixedSize(360, 260)
    dialog.show()
    for mode in ("single", "tiled"):
        dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData(mode))
        dialog._refresh_preview()
        _wait_watermark(qapp, lambda: dialog.preview_lbl._base_pixmap is not None)
        label = dialog.preview_lbl
        assert label._loupe_hold_timer is not None
        # Same hold delay the main window's MagnifierLabel uses (0.5 s by default).
        assert label._loupe_hold_timer.interval() == QApplication.startDragTime()
        assert label._overlay_boxes
        assert label._overlay_draggable == (mode == "single")
        press = _label_press_point_outside_overlay(label)

        # Left press away from the stamp arms the hold timer without opening the loupe.
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonPress, press, Qt.MouseButton.LeftButton)
        assert label._loupe_hold_timer.isActive()
        assert not label._magnifier_active and not label._is_panning

        # Moving past the drag distance cancels the hold and pans instead.
        moved = press + QPoint(QApplication.startDragDistance() + 4, 0)
        _send_label_mouse(label, QMouseEvent.Type.MouseMove, moved, Qt.MouseButton.LeftButton)
        assert not label._loupe_hold_timer.isActive()
        assert label._is_panning and not label._magnifier_active
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonRelease, moved, Qt.MouseButton.NoButton)
        assert not label._is_panning

        # Pressing again and holding past the timer opens the loupe; release closes it.
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonPress, press, Qt.MouseButton.LeftButton)
        assert label._loupe_hold_timer.isActive() and not label._magnifier_active
        import time

        deadline = time.monotonic() + (label._loupe_hold_timer.interval() / 1000.0) + 2.0
        while not label._magnifier_active and time.monotonic() < deadline:
            QTest.qWait(25)
        assert label._magnifier_active
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonRelease, press, Qt.MouseButton.NoButton)
        assert not label._magnifier_active
