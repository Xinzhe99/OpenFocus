"""Behavioral regressions for label drafts, identity and native rendering."""
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QWidget

from controllers.label_manager import LabelManager
from locales import trans
from utils.label_model import Label, LabelSet
from utils.validators import LabelAdder, LabelConfig, parse_label_range


@pytest.fixture
def manager(qapp, monkeypatch):
    from utils import recovery
    monkeypatch.setattr(recovery, "write_snapshot", lambda window: None)
    window = QWidget()
    window.raw_images = [np.zeros((180, 240, 3), np.uint16) for _ in range(3)]
    window.stack_images = []
    window.registration_results = []
    window.image_filenames = ["a.tif", "b.tif", "c.tif"]
    window.image_source_paths = ["/stack/" + name for name in window.image_filenames]
    window.current_display_index = -1
    window.fusion_result = np.ones((180, 240, 3), np.uint16)
    window.undo = []
    window.dirty = 0
    window.refreshes = 0
    window.push_label_undo = window.undo.append
    window._mark_project_dirty = lambda: setattr(window, "dirty", window.dirty + 1)
    window.refresh_annotation_views = lambda: setattr(window, "refreshes", window.refreshes + 1)
    window.statusBar = lambda: SimpleNamespace(showMessage=lambda *args: None)
    return LabelManager(window)


def caption(target="input", text="A"):
    config = LabelConfig()
    config.target = target
    config.format = text
    config.font_size = 24
    config.x_location = 8
    config.y_location = 40
    return Label(config)

@pytest.mark.parametrize("transparent", [False, True])
def test_display_orders_label_scale_and_watermark(manager, transparent):
    from utils import scalebar, watermark
    from utils.image_utils import composite_transparent_for_display

    image = np.full((180, 240, 3), 100, np.uint8)
    if transparent:
        image = np.dstack((image, np.full(image.shape[:2], 128, np.uint8)))
        image[:, :80, 3] = 0
    manager.labels.add(caption(target="output", text="Label"))
    scale = {"px_um": 0.5, "position": "bottom-right", "color": "auto"}
    mark = watermark.WatermarkConfig(text="Creator", size_percent=6.0)
    labelled = manager.prepare_bgr_image("output", image[..., :3], 0)
    labelled = scalebar.burn(labelled, scale)
    if transparent:
        decorated = image.copy()
        decorated[..., :3] = labelled
    else:
        decorated = labelled
    expected = watermark.burn(decorated, mark)
    if transparent:
        expected = composite_transparent_for_display(expected)
    actual = manager.display_bgr_image(
        "output", image, 0, scale_cfg=scale, watermark_cfg=mark)
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize('alpha,dpr', [(False, 1.0), (True, 1.0), (False, 2.0)])
def test_unannotated_source_preview_preserves_pixel_geometry(manager, alpha, dpr):
    from PyQt6.QtGui import QColor, QImage, QPixmap
    from ui.qt_image_utils import cv2_to_pixmap, pixmap_to_cv2

    if alpha:
        pixmap = QPixmap(37, 19)
        pixmap.fill(QColor(32, 84, 165, 128))
    else:
        image = np.arange(19 * 37 * 3, dtype=np.uint8).reshape(19, 37, 3)
        pixmap = cv2_to_pixmap(image)
    pixmap.setDevicePixelRatio(dpr)
    expected = cv2_to_pixmap(pixmap_to_cv2(pixmap))
    actual = manager.apply_labels_to_source_pixmap(pixmap, 0)
    assert actual.deviceIndependentSize() == expected.deviceIndependentSize()
    fmt = QImage.Format.Format_RGBA8888
    assert actual.toImage().convertToFormat(fmt) == expected.toImage().convertToFormat(fmt)


def edit_dialog(monkeypatch, manager, callback):
    def execute(dialog):
        callback(dialog)
        return dialog.result()
    monkeypatch.setattr(QDialog, "exec", execute)
    manager.show_add_label_dialog()


def test_label_preview_slider_links_controls_and_coalesces_scrubs(manager, monkeypatch):
    from PyQt6.QtTest import QSignalSpy, QTest

    window = manager.window
    pixels = [np.full((120, 180, 3), value, np.uint8) for value in (24, 64, 128, 192)]
    window.raw_images = pixels * 512
    window.image_filenames = [f"frame-{i}.tif" for i in range(len(window.raw_images))]
    window.image_source_paths = [f"/stack/{name}" for name in window.image_filenames]
    window.current_display_index = 1
    window.registration_results = pixels[:3]
    window.current_result_index = 2
    record = SimpleNamespace(output_id="output", image=pixels[0], label="Output", kind="fusion")
    window.output_manager = SimpleNamespace(record_for_item=lambda item: item)
    window.output_list = SimpleNamespace(currentItem=lambda: record)
    manager.labels.add(caption())

    def edit(dialog):
        slider, spin = manager._preview_slider, manager._preview_index
        total = len(window.raw_images)
        layout = slider.parentWidget().layout()
        assert layout.indexOf(slider) > layout.indexOf(manager.preview.parentWidget()) >= 0
        assert slider.accessibleName() == trans.t("label_preview_frame")
        assert (slider.value(), spin.value(), slider.maximum()) == (2, 2, total)
        assert manager._preview_total.text() == f"/ {total}"

        manager._range_mode.setCurrentIndex(manager._range_mode.findData("custom"))
        manager.range_edit.setText(f"2-{total}")
        rendered = []
        set_preview = manager.preview.set_preview

        def capture(frame, config, index, **kwargs):
            rendered.append((kwargs["target"], index))
            return set_preview(frame, config, index, **kwargs)

        monkeypatch.setattr(manager.preview, "set_preview", capture)
        timer = QSignalSpy(manager._preview_scrub_timer.timeout)
        slider.setSliderDown(True)
        slider.setSliderPosition(1)
        assert spin.value() == 1 and not manager._preview_prev.isEnabled()
        assert timer.wait(1000)
        assert rendered == [("input", 0)]
        assert manager.preview._rendered.toImage().pixelColor(0, 0).red() == 24
        for frame in range(2, total + 1):
            slider.setSliderPosition(frame)
        assert spin.value() == total and not manager._preview_next.isEnabled()
        assert rendered == [("input", 0)]
        assert timer.wait(1000)
        assert rendered == [("input", 0), ("input", total - 1)]
        assert manager.preview._rendered.toImage().pixelColor(0, 0).red() == 192
        slider.setSliderDown(False)

        manager._preview_prev.click()
        assert slider.value() == spin.value() == total - 1
        spin.setValue(9)
        manager._preview_next.click()
        assert slider.value() == spin.value() == 10
        assert rendered[-1] == ("input", 9)

        slider.setValue(11)
        manager.target_stack_combo.setCurrentIndex(manager.target_stack_combo.findData("registered"))
        assert slider.value() == spin.value() == slider.maximum() == 3
        assert manager._preview_total.text() == "/ 3"
        assert rendered[-1] == ("registered", 2)
        slider.setValue(1)
        manager.target_stack_combo.setCurrentIndex(manager.target_stack_combo.findData("output"))
        assert slider.value() == spin.value() == slider.maximum() == 1
        assert manager._preview_total.text() == "/ 1"
        assert not any(w.isEnabled() for w in (slider, spin, manager._preview_prev, manager._preview_next))
        assert rendered[-1] == ("output", 0)
        window.output_list.currentItem = lambda: None
        manager._on_target_changed()
        assert manager._preview_total.text() == "/ 0"
        assert manager.preview._source is None
        assert not manager._preview_scrub_timer.isActive()

        manager.target_stack_combo.setCurrentIndex(manager.target_stack_combo.findData("input"))
        slider.setValue(11)
        assert manager._preview_scrub_timer.isActive()
        dialog.reject()

    edit_dialog(monkeypatch, manager, edit)
    QTest.qWait(40)
    assert manager._preview_slider is None


def test_apply_commits_all_edits_once_before_closing(manager, monkeypatch):
    first = caption(text="first")
    manager.labels.add(first)

    def edit(dialog):
        manager.format_edit.setText("edited first")
        manager._dialog_add_label()
        manager.format_edit.setText("second")
        manager._dialog_list.setCurrentRow(0)
        assert manager.format_edit.text() == "edited first"
        assert manager.labels.get(first.label_id).config.format == "first"
        manager._ok_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted

    edit_dialog(monkeypatch, manager, edit)
    assert [label.config.format for label in manager.labels] == ["edited first", "second"]
    assert manager.labels.get(first.label_id) is not None
    assert len(manager.window.undo) == 1
    assert manager.window.undo[0]["labels_v2"][0]["format"] == "first"
    assert manager.window.dirty == 1
    assert manager.window.refreshes == 1


def test_cancel_does_not_change_model_undo_dirty_or_revision(manager, monkeypatch):
    manager.labels.add(caption())
    before = manager.export_state()
    revision = manager.revision

    def edit(dialog):
        manager.format_edit.setText("discard")
        manager._dialog_add_label()
        manager._dialog_delete_label()
        dialog.reject()

    edit_dialog(monkeypatch, manager, edit)
    assert manager.export_state() == before
    assert manager.revision == revision
    assert manager.window.undo == []
    assert manager.window.dirty == 0


def test_transparent_background_disables_swatch_but_keeps_color(manager, monkeypatch):
    label = caption()
    label.config.transparent_bg = True
    label.config.bg_color = (12, 34, 56)
    manager.labels.add(label)

    def edit(dialog):
        assert manager.transparent_bg_checkbox.isChecked()
        assert not manager.bg_color_button.isEnabled()
        assert manager._dialog_config()["bg_color"] == (12, 34, 56)
        manager.transparent_bg_checkbox.setChecked(False)
        assert manager.bg_color_button.isEnabled()
        assert manager._dialog_config()["bg_color"] == (12, 34, 56)
        manager.transparent_bg_checkbox.setChecked(True)
        assert not manager.bg_color_button.isEnabled()
        assert manager._dialog_config()["bg_color"] == (12, 34, 56)
        dialog.reject()

    edit_dialog(monkeypatch, manager, edit)


def test_deleting_last_label_commits_empty_set(manager, monkeypatch):
    manager.labels.add(caption())

    def edit(dialog):
        manager._dialog_delete_label()
        assert len(manager._draft) == 0
        manager._ok_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted

    edit_dialog(monkeypatch, manager, edit)
    assert len(manager.labels) == 0
    assert len(manager.window.undo) == 1


@pytest.mark.parametrize('keep_other_labels', [False, True])
def test_unchecking_label_removes_it_on_apply(manager, monkeypatch, keep_other_labels):
    removed = caption(text='remove')
    manager.labels.add(removed)
    if keep_other_labels:
        # No registered images are available, but this existing label needs no edit.
        kept = caption(target='registered', text='keep')
        legacy = caption(text='legacy')
        legacy.enabled = False
        legacy.config.text = 'legacy text'
        legacy.config.format = ''
        manager.labels.add(kept)
        manager.labels.add(legacy)
    before = manager.export_state()

    def edit(dialog):
        item = manager._dialog_list.item(0)
        item.setCheckState(Qt.CheckState.Unchecked)
        assert not manager._draft.get(removed.label_id).enabled
        assert manager.preview_status.text() == trans.t('label_preview_remove_on_apply')
        assert manager.export_state() == before
        if keep_other_labels:
            manager._dialog_list.setCurrentRow(2)
            manager._dialog_list.setCurrentRow(1)
        assert manager._ok_button.isEnabled()
        manager._ok_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted

    edit_dialog(monkeypatch, manager, edit)
    assert manager.labels.to_dict() == before['labels_v2'][1:]
    assert manager.window.undo == [before]
    assert manager.window.dirty == manager.window.refreshes == 1


@pytest.mark.parametrize('apply', [False, True])
def test_label_uncheck_can_be_discarded(manager, monkeypatch, apply):
    manager.labels.add(caption())
    before = manager.export_state()

    def edit(dialog):
        item = manager._dialog_list.item(0)
        item.setCheckState(Qt.CheckState.Unchecked)
        if apply:
            item.setCheckState(Qt.CheckState.Checked)
            manager._ok_button.click()
            assert dialog.result() == QDialog.DialogCode.Accepted
        else:
            dialog.reject()

    edit_dialog(monkeypatch, manager, edit)
    assert manager.export_state() == before
    assert manager.window.undo == []
    assert manager.window.dirty == manager.window.refreshes == 0


@pytest.mark.parametrize("invalid", ["1-2,x", "0", "4", "2-8"])
def test_invalid_range_keeps_dialog_open(manager, monkeypatch, invalid):
    manager.labels.add(caption())

    def edit(dialog):
        manager._range_mode.setCurrentIndex(2)
        manager.range_edit.setText(invalid)
        assert not manager._ok_button.isEnabled()
        assert not manager._commit_dialog()
        assert dialog.result() != QDialog.DialogCode.Accepted
        manager.range_edit.setText("3-2")
        assert manager._ok_button.isEnabled()
        manager._ok_button.click()

    edit_dialog(monkeypatch, manager, edit)
    assert len(manager.window.undo) == 1
    assert manager.labels.all()[0].config.frame_ids == manager.frame_ids("input")[1:]


def test_unselected_invalid_draft_is_still_validated(manager, monkeypatch):
    manager.labels.add(caption())

    def edit(dialog):
        manager._range_mode.setCurrentIndex(2)
        manager.range_edit.setText("x")
        manager._dialog_add_label()
        manager._editor_tabs.setCurrentIndex(0)
        assert not manager._commit_dialog()
        assert manager._editor_tabs.currentWidget().isAncestorOf(manager.range_edit)
        assert manager.range_edit.text() == "x"
        dialog.reject()

    edit_dialog(monkeypatch, manager, edit)
    assert not manager.window.undo


def test_output_identity_and_numbering_ignore_history_row(manager, monkeypatch):
    label = caption("output", "Fig {value}")
    label.config.output_id = "chosen"
    label.config.starting_value = 10
    label.config.interval = 2
    manager.labels.add(label)
    calls = []

    def draw(self, image, index):
        calls.append((self.config.output_id, index))
        return image
    monkeypatch.setattr(LabelAdder, "add_label_to_image", draw)
    image = manager.window.raw_images[0]
    manager.prepare_bgr_image("output", image, 7, output_id="other")
    assert calls == []
    manager.prepare_bgr_image("output", image, 7, output_id="chosen")
    manager.prepare_bgr_image("output", image, 0, output_id="chosen")
    assert calls == [("chosen", 0), ("chosen", 0)]


def test_bound_range_survives_reorder_and_snapshot_freezes_membership(manager, monkeypatch):
    label = caption(text="Frame {value}")
    label.config.range = "2"
    label.config.frame_ids = [manager.frame_ids("input")[1]]
    manager.labels.add(label)
    frozen = manager.snapshot()
    calls = []
    monkeypatch.setattr(LabelAdder, "add_label_to_image",
                        lambda self, image, index: calls.append(index) or image)
    manager.window.image_filenames.reverse()
    manager.window.image_source_paths.reverse()
    manager.window.image_filenames = manager.window.image_filenames[1:] + manager.window.image_filenames[:1]
    manager.window.image_source_paths = manager.window.image_source_paths[1:] + manager.window.image_source_paths[:1]
    image = manager.window.raw_images[0]
    manager.prepare_bgr_image("input", image, 0)
    manager.prepare_bgr_image("input", image, 1)
    frozen.prepare_bgr_image("input", image, 1)
    assert calls == [0, 1]


def test_failed_export_is_not_silently_successful_and_error_clears(manager, monkeypatch):
    manager.labels.add(caption())

    def fail(self, image, index):
        self.last_error = "font_unavailable"
        return image
    monkeypatch.setattr(LabelAdder, "add_label_to_image", fail)
    with pytest.raises(ValueError, match="font_unavailable"):
        manager.prepare_bgr_image("input", manager.window.raw_images[0], 0)
    assert manager.draw_error_for("input")
    monkeypatch.setattr(LabelAdder, "add_label_to_image", lambda self, image, index: image)
    manager.prepare_bgr_image("input", manager.window.raw_images[0], 0)
    assert not manager.draw_error_for("input")


@pytest.mark.parametrize("gray", [False, True])
def test_native_uint16_label_preserves_uncovered_pixels_and_color(gray):
    image = np.full((120, 180) if gray else (120, 180, 3), 12345, np.uint16)
    adder = LabelAdder()
    adder.config.update_config(dict(format="A", font_size=28, x_location=10,
                                   y_location=50, font_color=(0, 0, 255)))
    out = adder.add_label_to_image(image, 0)
    assert not adder.last_error
    assert out.dtype == np.uint16 and out.shape == image.shape
    assert np.array_equal(out[70:], image[70:])
    assert np.any(out != image)
    if not gray:
        changed = np.any(out != image, axis=2)
        assert np.all(out[changed, 2] > out[changed, 0])
    assert np.all(image == 12345)


def test_restoring_labels_is_not_a_new_edit(manager):
    legacy = {"registered": {"enabled": True, "config": {"format": "", "text": "legacy"}}}
    manager.import_state(legacy)
    assert [label.target for label in manager.labels] == ["registered", "output"]
    assert len({label.label_id for label in manager.labels}) == 2
    assert all(label.config.format == "legacy" for label in manager.labels)
    assert manager.window.dirty == 0 and not manager.window.undo


def test_enabling_target_restores_disabled_labels():
    label = caption()
    label.enabled = False
    labels = LabelSet([label])
    labels.set_enabled("input", True)
    assert label.enabled


def test_range_bounds_rejected_before_expansion():
    assert not parse_label_range("1-999999999999", 12).valid
    assert parse_label_range("5-3", 12).frames == (3, 4, 5)


def test_preview_uses_selected_output_and_never_newest_fallback(manager):
    older = SimpleNamespace(output_id="older", label="older", image=np.full((20, 30, 3), 7, np.uint8))
    newest = SimpleNamespace(output_id="newest", label="newest", image=np.full((20, 30, 3), 9, np.uint8))
    selected = object()
    manager.window.output_list = SimpleNamespace(currentItem=lambda: selected, count=lambda: 2)
    manager.window.output_manager = SimpleNamespace(
        record_for_item=lambda item: older if item is selected else None,
        record_for_row=lambda row: [newest, older][row])
    assert manager._collect_frames("output")["images"][0] is older.image
    assert manager._collect_frames("output", "missing")["images"] == []
    manager.window.output_list.currentItem = lambda: None
    assert manager._collect_frames("output")["images"] == []


def test_label_preview_develops_linear_pixels_before_drawing(qapp):
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8
    from ui.qt_image_utils import pixmap_to_cv2
    from widgets.label_preview import LabelPreview

    metadata = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.5, 1.0, 0.7), "Maker", "Camera")
    frame = np.full((180, 240, 3), 7000, np.uint16)
    preview = LabelPreview()
    preview.set_preview(frame, vars(caption().config), 0,
                        linear_dng_metadata=metadata)
    rendered = pixmap_to_cv2(preview._rendered)
    expected = to_display_uint8(develop_linear(frame, metadata))
    np.testing.assert_array_equal(rendered[170, 200], expected[170, 200])

    # Without metadata the ordinary 16-bit display path is unchanged.
    preview.set_preview(frame, vars(caption().config), 0)
    rendered = pixmap_to_cv2(preview._rendered)
    np.testing.assert_array_equal(rendered[170, 200],
                                  to_display_uint8(frame)[170, 200])
    preview.deleteLater()


def _wire_output(window, record, *, selected=True):
    item = object()
    state = [item if selected else None]
    window.output_list = SimpleNamespace(currentItem=lambda: state[0], count=lambda: 1)
    window.output_manager = SimpleNamespace(
        record_for_item=lambda value: record if value is item else None,
        record_for_row=lambda _row: record,
    )
    return item, state


def _visible_preview_rgb(preview):
    pixmap = preview.pixmap()
    assert pixmap is not None and not pixmap.isNull()
    image = pixmap.toImage()
    colour = image.pixelColor(image.width() // 2, image.height() // 2)
    return (colour.red(), colour.green(), colour.blue())


def _rgb_at(image, y, x):
    return tuple(int(value) for value in image[y, x][::-1])


def test_label_manager_preview_uses_each_sources_linear_metadata(manager, qapp,
                                                                 monkeypatch):
    from controllers.output_manager import OutputRecord
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8

    stack_meta = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.5, 1.0, 0.7), "Maker", "Current")
    record_meta = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.8, 1.0, 0.6), "Maker", "Historical")
    stack_image = np.full((240, 320, 3), 7000, np.uint16)
    record_image = np.full((240, 320, 3), 7000, np.uint16)
    manager.window.raw_images = [stack_image]
    manager.window.image_filenames = ["stack.dng"]
    manager.window.linear_dng_metadata = stack_meta
    record = OutputRecord.create(
        record_image, "historical",
        context=SimpleNamespace(linear_dng_metadata=record_meta,
                                source_paths=()))
    _wire_output(manager.window, record)
    colors = {}

    def edit(_dialog):
        input_index = manager.target_stack_combo.findData("input")
        manager.target_stack_combo.setCurrentIndex(input_index)
        qapp.processEvents()
        colors["stack"] = _visible_preview_rgb(manager.preview)
        manager.target_stack_combo.setCurrentIndex(
            manager.target_stack_combo.findData("output"))
        qapp.processEvents()
        colors["record"] = _visible_preview_rgb(manager.preview)
        manager.target_stack_combo.setCurrentIndex(input_index)
        qapp.processEvents()
        colors["back"] = _visible_preview_rgb(manager.preview)

    edit_dialog(monkeypatch, manager, edit)
    expected_stack = _rgb_at(
        to_display_uint8(develop_linear(stack_image, stack_meta)), 120, 160)
    expected_record = _rgb_at(
        to_display_uint8(develop_linear(record_image, record_meta)), 120, 160)
    assert colors["stack"] == expected_stack
    assert colors["record"] == expected_record
    assert colors["back"] == expected_stack
    assert colors["stack"] != colors["record"]


@pytest.mark.parametrize("mode", ["record", "context", "normal", "baked"])
def test_registered_preview_tracks_selected_history(manager, qapp, monkeypatch, mode):
    from controllers.output_manager import OutputRecord
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8

    matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    stack_meta = LinearDNGMetadata(matrix, (0.5, 1.0, 0.7), "Maker", "Current")
    record_meta = LinearDNGMetadata(matrix, (0.8, 1.0, 0.6), "Maker", "Historical")
    stack_image = np.full((240, 320, 3), 7000, np.uint16)
    historical = np.full((240, 320, 3), 7000, np.uint16)
    manager.window.raw_images = [stack_image]
    manager.window.image_filenames = ["current-input.dng"]
    manager.window.linear_dng_metadata = stack_meta
    manager.window.registration_results = [stack_image]
    manager.window.registration_filenames = ["current-aligned.dng"]
    context = SimpleNamespace(linear_dng_metadata=(None if mode == "normal" else record_meta),
                              source_paths=())
    record = OutputRecord.create(historical, "historical", context=context, kind="aligned")
    if mode == "context":
        record.linear_dng_metadata = None
    record.annotations_baked = mode == "baked"
    item, selected = _wire_output(manager.window, record, selected=False)
    colors = {}

    def edit(_dialog):
        registered = manager.target_stack_combo.findData("registered")
        input_index = manager.target_stack_combo.findData("input")
        manager.target_stack_combo.setCurrentIndex(registered)
        qapp.processEvents()
        colors["current"] = _visible_preview_rgb(manager.preview)
        assert manager._collect_frames("registered")["names"] == ["current-aligned.dng"]

        selected[0] = item
        manager.window.registration_results = [historical]
        manager.window.registration_filenames = ["historical-aligned.tif"]
        manager.target_stack_combo.setCurrentIndex(input_index)
        manager.target_stack_combo.setCurrentIndex(registered)
        qapp.processEvents()
        colors["historical"] = _visible_preview_rgb(manager.preview)
        assert manager._collect_frames("registered")["names"] == ["historical-aligned.tif"]

        selected[0] = None
        manager.window.registration_results = [stack_image]
        manager.window.registration_filenames = ["current-aligned.dng"]
        manager.target_stack_combo.setCurrentIndex(input_index)
        manager.target_stack_combo.setCurrentIndex(registered)
        qapp.processEvents()
        colors["back"] = _visible_preview_rgb(manager.preview)

    edit_dialog(monkeypatch, manager, edit)
    expected_current = _rgb_at(to_display_uint8(develop_linear(stack_image, stack_meta)), 120, 160)
    expected_historical = (develop_linear(historical, record_meta)
                           if mode in ("record", "context") else historical)
    assert colors["current"] == expected_current
    assert colors["historical"] == _rgb_at(to_display_uint8(expected_historical), 120, 160)
    assert colors["historical"] != expected_current
    assert colors["back"] == expected_current


def test_label_manager_preview_does_not_develop_baked_output(manager, qapp,
                                                              monkeypatch):
    from controllers.output_manager import OutputRecord
    from utils.linear_dng import LinearDNGMetadata

    metadata = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.5, 1.0, 0.7), "Maker", "Historical")
    display = np.full((240, 320, 3), (10, 120, 240), np.uint8)
    record = OutputRecord.create(
        display, "baked",
        context=SimpleNamespace(linear_dng_metadata=metadata,
                                source_paths=()))
    record.annotations_baked = True
    _wire_output(manager.window, record)
    colors = {}

    def edit(_dialog):
        manager.target_stack_combo.setCurrentIndex(
            manager.target_stack_combo.findData("output"))
        qapp.processEvents()
        colors["baked"] = _visible_preview_rgb(manager.preview)

    edit_dialog(monkeypatch, manager, edit)
    assert colors["baked"] == _rgb_at(display, 120, 160)


def test_preview_resize_and_zoom_do_not_rerender_or_mutate_frame(qapp, monkeypatch):
    from widgets.label_preview import LabelPreview
    from PyQt6.QtCore import QSize
    from PyQt6.QtGui import QResizeEvent

    preview = LabelPreview()
    frame = np.full((180, 240, 3), 12345, np.uint16)
    preview.set_preview(frame, vars(caption().config), 0)
    monkeypatch.setattr(preview._adder, "add_label_to_image",
                        lambda *args: pytest.fail("view-only changes must reuse rendered pixels"))
    preview.set_zoom_mode("actual")
    preview.resizeEvent(QResizeEvent(QSize(400, 300), QSize(280, 190)))
    preview.set_zoom_mode("fit")
    assert np.all(frame == 12345)
    assert not preview.pixmap().isNull()
    preview.deleteLater()


def test_wheel_over_label_box_resizes_font_size_spin(manager, monkeypatch):
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtWidgets import QApplication

    manager.labels.add(caption())

    def send_wheel(preview, pos, delta_y):
        event = QWheelEvent(
            pos, pos, QPoint(0, 0), QPoint(0, delta_y), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        )
        event.ignore()
        QApplication.sendEvent(preview, event)
        return event

    def inspect(_dialog):
        preview = manager.preview
        spin = manager.font_size_spin
        assert spin.value() == 24
        inside = outside = None
        for y in range(0, preview.height(), 3):
            for x in range(0, preview.width(), 3):
                pos = QPointF(x, y)
                if preview._fit_geometry(pos) is None:
                    outside = pos
                else:
                    inside = pos
                if inside is not None and outside is not None:
                    break
            if inside is not None and outside is not None:
                break
        assert inside is not None and outside is not None
        event = send_wheel(preview, inside, 120)
        assert event.isAccepted() and spin.value() == 25
        event = send_wheel(preview, inside, -120)
        assert event.isAccepted() and spin.value() == 24
        event = send_wheel(preview, outside, 120)
        # Outside the label box the wheel zooms the fit view instead of the font.
        assert spin.value() == 24 and preview._fit_zoom != 1.0

    edit_dialog(monkeypatch, manager, inspect)


def test_draw_error_resets_after_position_is_corrected():
    adder = LabelAdder()
    adder.config.update_config(dict(format="A", font_size=24, x_location=9999, y_location=40))
    frame = np.zeros((120, 160, 3), np.uint8)
    assert adder.add_label_to_image(frame, 0) is frame
    assert adder.last_error == "label_outside_image"
    adder.config.x_location = 10
    assert np.any(adder.add_label_to_image(frame, 0))
    assert not adder.last_error
    assert adder.last_bounds[0] == 10


def test_unbounded_range_matching_does_not_expand_all_frame_numbers():
    parsed = parse_label_range("1-999999999999")
    assert parsed.matches(999999999998)
    assert not parsed.matches(999999999999)
    assert not parsed.matches(-1)


def test_stack_resize_scales_labels_without_touching_historic_output(manager):
    source, registered, output = [caption(target) for target in ("input", "registered", "output")]
    manager._labels = LabelSet([source, registered, output])
    manager.scale_stack_labels(0.5, 0.5)
    assert (source.config.x_location, source.config.y_location, source.config.font_size) == (4, 20, 12)
    assert registered.config.font_size == 12
    assert (output.config.x_location, output.config.y_location, output.config.font_size) == (8, 40, 24)
    assert not manager.window.undo


@pytest.mark.parametrize("target, method, action_name", [
    ("input", "delete_input_labels", "del_input_label_action"),
    ("registered", "delete_registered_labels", "del_reg_label_action"),
    ("output", "delete_output_labels", "del_output_label_action"),
])
def test_quick_clear_removes_only_its_target_and_restores_with_undo(
        manager, target, method, action_name):
    from PyQt6.QtGui import QAction

    actions = {
        "input": "del_input_label_action",
        "registered": "del_reg_label_action",
        "output": "del_output_label_action",
    }
    for own_target, name in actions.items():
        label = caption(own_target)
        label.enabled = False
        manager.labels.add(label)
        setattr(manager.window, name, QAction(manager.window))
    manager.window.del_all_labels_action = QAction(manager.window)
    manager._sync_delete_actions()
    before = manager.export_state()
    action = getattr(manager.window, action_name)
    action.triggered.connect(getattr(manager, method))
    assert action.isEnabled()
    action.trigger()
    assert {label.target for label in manager.labels} == set(actions) - {target}
    assert not action.isEnabled()
    assert all(getattr(manager.window, name).isEnabled()
               for own_target, name in actions.items() if own_target != target)
    assert manager.window.del_all_labels_action.isEnabled()
    assert manager.window.undo == [before]
    manager.import_state(manager.window.undo[0])
    assert manager.export_state() == before
    assert all(getattr(manager.window, name).isEnabled() for name in actions.values())


@pytest.mark.parametrize('transparent', [True, False])
@pytest.mark.parametrize('rect', [(45, 45, 45, 38), (65, 50, 90, 50), (0, 0, 40, 40)])
def test_source_caption_tiles_match_full_native_render(manager, transparent, rect):
    label = caption(text='Frame {n}')
    label.config.x_location = 50
    label.config.y_location = 80
    label.config.font_size = 28
    label.config.transparent_bg = transparent
    label.config.frame_ids = [manager.frame_ids('input')[1]]
    manager.labels.add(label)
    image = np.full((180, 240, 3), 17000, np.uint16)
    full, _ = manager._draw_for(image, 'input', 1)
    x, y, width, height = rect
    tile, _ = manager.snapshot()._draw_for(image[y:y + height, x:x + width], 'input', 1,
                                          source_rect=rect)
    np.testing.assert_array_equal(tile, full[y:y + height, x:x + width])


@pytest.mark.parametrize('rect', [(100, 100, 140, 80), (150, 145, 60, 30), (0, 0, 70, 60)])
@pytest.mark.parametrize('color', ['white', 'auto'])
def test_source_region_worker_preserves_caption_and_scale_calibration(manager, rect, color):
    from core.source_previews import render_source_region
    from ui.source_preview_workers import SourceRegionWorker
    from utils.image_utils import to_display_uint8
    from utils import scalebar
    label = caption(text='Source')
    label.config.x_location = 145
    label.config.y_location = 150
    manager.labels.add(label)
    # A gradient makes auto-color sample the full source motif, not each crop.
    image = np.repeat(np.linspace(0, 65535, 240, dtype=np.uint16)[None, :, None], 180, axis=0)
    image = np.repeat(image, 3, axis=2)
    cfg = {'px_um': 0.5, 'position': 'bottom-right', 'color': color, 'font_size': 12}
    full, _ = manager._draw_for(to_display_uint8(image), 'input', 1)
    full = scalebar.burn(full, cfg)
    worker = SourceRegionWorker(image, 'source', labels=manager.snapshot(), index=1, scale_cfg=cfg)
    tile, sampled = render_source_region(image, rect, (rect[2], rect[3]))
    actual = worker._decorate(tile, sampled, image)
    x, y, width, height = rect
    np.testing.assert_array_equal(actual, full[y:y + height, x:x + width])


@pytest.mark.parametrize('stored_range', ['All', 'all', '', '  ALL  '])
def test_large_label_values_survive_unchanged_dialog(manager, monkeypatch, stored_range):
    class LargeFrame:
        shape = (120, 24000, 3)
        dtype = np.dtype('uint8')

    manager.window.raw_images = [LargeFrame()]
    label = caption(text='wide')
    label.config.x_location = 22000
    label.config.font_size = 600
    label.config.range = stored_range
    manager.labels.add(label)
    before = manager.labels.to_dict()
    monkeypatch.setattr(manager, '_refresh_preview', manager._save_editor_to_draft)
    monkeypatch.setattr(manager, '_configuration_error', lambda *args: '')

    def inspect(dialog):
        assert manager.x_location_spin.value() == 22000
        assert manager.font_size_spin.value() == 600
        assert manager._draft.get(label.label_id).config.x_location == 22000
        manager._ok_button.click()

    edit_dialog(monkeypatch, manager, inspect)
    assert manager.labels.to_dict() == before
    assert manager.window.undo == []
    assert manager.window.dirty == 0

def test_unavailable_font_survives_other_edits_until_changed(manager, monkeypatch):
    label = caption(text='original')
    label.config.font_family = 'OpenFocus Missing Font 12345'
    manager.labels.add(label)
    monkeypatch.setattr(manager, '_refresh_preview', manager._save_editor_to_draft)
    monkeypatch.setattr(manager, '_configuration_error', lambda *args: '')

    def inspect(dialog):
        manager.format_edit.setText('edited')
        assert manager._draft.get(label.label_id).config.font_family == label.config.font_family
        combo = manager.font_family_combo
        # Qt may display a fallback while currentFont() retains the missing family.
        family = 'Times New Roman' if combo.currentText() == 'Arial' else 'Arial'
        combo.setEditText(family)
        assert combo.currentFont().family() == family
        manager._ok_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert manager.labels.get(label.label_id).config.font_family == family

    edit_dialog(monkeypatch, manager, inspect)


def test_pending_label_fit_uses_latest_edit_during_fusion(manager, qapp, monkeypatch):
    import threading
    from PyQt6.QtTest import QSignalSpy
    from core.resource_policy import heavy_job
    from core.source_frames import crop_frame

    pixels = np.full((460, 1240, 3), 95, np.uint8)
    frame = crop_frame(pixels, 20, 10, 1200, 440)
    manager.window.registration_results = [frame]
    label = caption(target="registered", text="original")
    manager.labels.add(label)
    held, release = threading.Event(), threading.Event()

    def render():
        with heavy_job():
            held.set()
            release.wait()

    def inspect(dialog):
        ready = QSignalSpy(manager.preview.fit_changed)
        manager.format_edit.setText('latest')
        assert manager._draft.get(label.label_id).config.format == 'latest'
        assert ready.wait(3000)
        assert _visible_preview_rgb(manager.preview) == (95, 95, 95)
        assert manager.preview._adder.config.format == 'latest'
        assert manager.preview.placement_available()
        assert manager._ok_button.isEnabled()
        dialog.reject()

    owner = threading.Thread(target=render)
    owner.start()
    try:
        assert held.wait(2)
        edit_dialog(monkeypatch, manager, inspect)
    finally:
        release.set()
        owner.join(2)
    assert manager.labels.get(label.label_id).config.format == 'original'


@pytest.mark.parametrize("spec, idx, expected", [
    ("All", 0, True), ("All", 99, True), ("", 5, True), (None, 5, True), ("all", 3, True),
    ("3-7", 2, True), ("3-7", 6, True), ("3-7", 1, False), ("3-7", 7, False),
    ("7-3", 2, True), ("7-3", 6, True), ("7-3", 1, False),
    ("1,4,9", 0, True), ("1,4,9", 3, True), ("1,4,9", 8, True), ("1,4,9", 1, False),
    ("1-3,7", 0, True), ("1-3,7", 6, True), ("1-3,7", 3, False),
    ("abc", 5, False), ("x,y", 5, False),
    ("2", 1, True), ("2", 0, False), ("2", 2, False),
])
def test_label_range_matching(spec, idx, expected):
    assert bool(LabelAdder._index_in_range(spec, idx)) is expected


def test_label_range_validation_and_all_flags():
    parsed = parse_label_range("3-5,x")
    assert not parsed.valid
    assert parsed.error == "range_not_a_number"
    assert not parsed.matches(2)
    for spec in ("0", "-2", "1-0", "1,,3"):
        assert not parse_label_range(spec).valid, spec
    for spec in ("All", "", "all"):
        assert parse_label_range(spec).all_frames


def _preview_with_label(qapp):
    from widgets.label_preview import LabelPreview

    preview = LabelPreview()
    preview.resize(280, 190)
    preview.set_preview(np.full((180, 240, 3), 120, np.uint8), vars(caption().config), 0)
    assert not preview._rendered.isNull()
    return preview


def _mouse_event(event_type, pos, button, buttons):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QMouseEvent

    return QMouseEvent(event_type, pos, QPointF(), button, buttons, Qt.KeyboardModifier.NoModifier)


def test_preview_drag_outside_label_box_pans_immediately(qapp):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication

    preview = _preview_with_label(qapp)
    left = Qt.MouseButton.LeftButton
    pos = QPointF(4, 4)
    assert preview._fit_geometry(pos) is None
    preview.mousePressEvent(_mouse_event(QMouseEvent.Type.MouseButtonPress, pos, left, left))
    assert preview._press_pos == pos and preview._loupe_hold_timer.isActive()
    assert not preview._loupe_active
    shift = QApplication.startDragDistance() + 4
    moved = pos + QPointF(shift, 0)
    preview.mouseMoveEvent(_mouse_event(QMouseEvent.Type.MouseMove, moved,
                                        Qt.MouseButton.NoButton, left))
    assert not preview._loupe_hold_timer.isActive() and not preview._loupe_active
    assert preview._drag_start == moved
    assert preview._fit_pan == QPointF(shift, 0)
    preview.mouseReleaseEvent(_mouse_event(QMouseEvent.Type.MouseButtonRelease, moved,
                                           left, Qt.MouseButton.NoButton))
    assert preview._drag_start is None and preview._press_pos is None
    assert not preview._loupe_active
    preview.deleteLater()


def test_preview_hold_outside_label_box_opens_loupe_and_release_closes(qapp):
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QMouseEvent, QWheelEvent
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    from widgets.label_preview import DEFAULT_MAGNIFIER_SIZE, DEFAULT_MAGNIFIER_ZOOM

    preview = _preview_with_label(qapp)
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    pos = QPointF(4, 4)
    preview._loupe_hold_timer.setInterval(1)
    preview.mousePressEvent(_mouse_event(QMouseEvent.Type.MouseButtonPress, pos, left, left))
    assert preview._press_pos == pos and preview._loupe_hold_timer.isActive()
    for _ in range(200):
        if preview._loupe_active:
            break
        QTest.qWait(2)
    assert preview._loupe_active
    moved = QPointF(140, 95)
    preview.mouseMoveEvent(_mouse_event(QMouseEvent.Type.MouseMove, moved, none, left))
    assert preview._loupe_pos == moved and preview._drag_start is None

    def send_wheel(angle, ctrl=False):
        event = QWheelEvent(moved, moved, QPoint(0, 0), QPoint(0, angle), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(preview, event)
        return event

    event = send_wheel(120)
    assert event.isAccepted() and preview._loupe_zoom == pytest.approx(DEFAULT_MAGNIFIER_ZOOM * 1.2)
    event = send_wheel(120, ctrl=True)
    assert event.isAccepted() and preview._loupe_size == pytest.approx(DEFAULT_MAGNIFIER_SIZE * 1.1)
    preview.show()
    qapp.processEvents()
    assert not preview.grab().isNull()
    preview.mouseReleaseEvent(_mouse_event(QMouseEvent.Type.MouseButtonRelease, moved,
                                           left, none))
    assert not preview._loupe_active and preview._press_pos is None
    assert not preview._loupe_hold_timer.isActive()
    preview.deleteLater()


def test_preview_press_inside_label_box_drags_label_without_loupe(qapp):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QMouseEvent

    preview = _preview_with_label(qapp)
    inside = None
    for y in range(0, preview.height(), 3):
        for x in range(0, preview.width(), 3):
            pos = QPointF(x, y)
            if preview._fit_geometry(pos) is not None:
                inside = pos
                break
        if inside is not None:
            break
    assert inside is not None
    emitted = []
    preview.position_changed.connect(lambda x, y: emitted.append((x, y)))
    left = Qt.MouseButton.LeftButton
    preview.mousePressEvent(_mouse_event(QMouseEvent.Type.MouseButtonPress, inside, left, left))
    assert preview._placement_drag is not None
    assert not preview._loupe_hold_timer.isActive() and preview._press_pos is None
    moved = inside + QPointF(12, 0)
    preview.mouseMoveEvent(_mouse_event(QMouseEvent.Type.MouseMove, moved,
                                        Qt.MouseButton.NoButton, left))
    # The label follows the drag: 12px on a 240px-wide source image is 12 source px.
    assert emitted == [(20, 40)]
    preview.mouseReleaseEvent(_mouse_event(QMouseEvent.Type.MouseButtonRelease, moved,
                                           left, Qt.MouseButton.NoButton))
    assert preview._placement_drag is None
    preview.deleteLater()
