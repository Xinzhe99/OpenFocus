"""Output list drag exports, history identity, selection binding, defect map, and sharpening."""
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageCms
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QItemSelectionModel, QModelIndex, QSignalBlocker, Qt, QTimer
from PyQt6.QtWidgets import QAbstractItemView, QLineEdit, QListWidget, QListWidgetItem, QMenu, QWidget

from controllers.output_manager import ALIGNED_DIR_ROLE, OUTPUT_RECORD_ROLE, OutputManager, OutputRecord, workspace_fusions
from core.render_context import FusionDetails, RenderContext, SourceFrame, new_context_id
from locales import trans
from ui.right_panel import bind_right_panel, create_right_panel
from utils.image_utils import quantize_fuse_output
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, MAX_SHARPEN_STRENGTH, sharpen_output, validate_sharpen_strength
from widgets.output_list import OutputListWidget


def _sharpen_scene() -> np.ndarray:
    image = np.full((64, 80, 3), 60, np.float32)
    image[16:48, 20:60] = (120, 160, 200)
    return cv2.GaussianBlur(image, (0, 0), 1.5)


@pytest.mark.parametrize("extension", [".jpg", ".png"])
def test_drag_selected_outputs_use_their_own_profiles(qapp, tmp_path, monkeypatch, extension):
    from utils import scalebar
    import widgets.output_list as output_list

    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    other_profile = profile[:-1] + bytes([profile[-1] ^ 1])
    image = np.full((12, 15, 3), 120, np.uint8)
    baked_path = tmp_path / "baked.png"
    Image.fromarray(image).save(baked_path, icc_profile=other_profile)

    ctx_rec = OutputRecord.create(image, "context", context=SimpleNamespace(icc_profile=profile))
    ctx_rec.icc_profile = other_profile
    rec_prof = OutputRecord.create(image, "record")
    rec_prof.icc_profile = other_profile
    untagged = OutputRecord.create(image, "untagged", context=SimpleNamespace(icc_profile=b""))
    untagged.icc_profile = profile
    baked = OutputRecord.create(image, "baked", context=SimpleNamespace(icc_profile=profile))
    baked.annotations_baked, baked.export_path = True, str(baked_path)
    records = [ctx_rec, rec_prof, untagged, baked, None]

    labels = SimpleNamespace(prepare_bgr_image=lambda _target, pixels, _index, **kwargs: pixels)
    widget = OutputListWidget()
    widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    for name in ("context", "record", "untagged", "baked", "unknown"):
        widget.addItem(name)
    widget.set_window(SimpleNamespace(
        output_manager=SimpleNamespace(record_for_item=lambda item: records[widget.row(item)],
                                       record_for_row=lambda row: records[row]),
        fusion_results=[image] * len(records), fusion_result=image,
        image_loader=SimpleNamespace(source_icc_profile=other_profile),
        label_manager=SimpleNamespace(snapshot=lambda: labels), drag_export_format=extension,
    ))
    monkeypatch.setattr(scalebar, "export_cfg", lambda *args, **kwargs: None)
    paths: list[str] = []

    class Drag:
        def __init__(self, _widget):
            pass

        def setMimeData(self, mime):
            paths.extend(url.toLocalFile() for url in mime.urls())

        def exec(self, _actions):
            pass

    monkeypatch.setattr(output_list, "QDrag", Drag)
    for row in range(widget.count()):
        widget.item(row).setSelected(True)
    try:
        widget.startDrag(Qt.DropAction.CopyAction)
        assert len(paths) == len(records)
        for path, expected in zip(paths, [profile, other_profile, None, other_profile, None]):
            with Image.open(path) as saved:
                assert saved.info.get("icc_profile") == expected
    finally:
        widget.cleanup_temp_files()


def test_drag_native_raw_exports_the_developed_colors(qapp, tmp_path, monkeypatch):
    import rawpy
    from utils import scalebar
    from utils.linear_dng import LinearDNGMetadata, write_linear_dng

    image = np.full((128, 128, 3), [7000, 11000, 14000], np.uint16)
    metadata = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275), (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), "Canon", "Canon EOS R6",
    )
    source = tmp_path / "reference.dng"
    write_linear_dng(source, image, metadata)
    with rawpy.imread(str(source)) as raw:
        expected = raw.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=16, gamma=(2.4, 12.92))

    record = OutputRecord.create(image, "linear")
    record.linear_dng_metadata = metadata
    labels = SimpleNamespace(prepare_bgr_image=lambda _target, pixels, _index, **kw: pixels)
    widget = OutputListWidget()
    widget.set_window(SimpleNamespace(
        fusion_results=[image], fusion_result=image,
        output_manager=SimpleNamespace(record_for_row=lambda _row: record),
        label_manager=SimpleNamespace(snapshot=lambda: labels), drag_export_format=".png",
    ))
    monkeypatch.setattr(scalebar, "export_cfg", lambda *args, **kwargs: None)
    path = widget._write_temp_jpg(widget._get_output_image_for_row(0), "linear", record)
    try:
        saved = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert saved.dtype == np.uint16 and saved.shape == expected.shape
        diff = np.abs(saved[4:-4, 4:-4, ::-1].astype(np.int32) - expected[4:-4, 4:-4].astype(np.int32))
        assert diff.mean() < 100 and diff.max() < 512
    finally:
        os.remove(path)


def test_output_history_rename_and_move_preserve_record_identity(qapp, tmp_path, monkeypatch):
    from PyQt6.QtTest import QTest
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.show()
        qapp.processEvents()
        widget, manager = window.output_list, window.output_manager
        frame = np.full((24, 32, 3), 31, np.uint8)
        context = RenderContext(new_context_id(), "openfocus_a", ("none",), 32, 24,
                                frame.dtype, (SourceFrame("frame", "frame.png", frame),))
        parent = OutputRecord.create(frame, "stack.png", context=context)
        parent.export_path, parent.exported, parent.exported_image = str(tmp_path / parent.label), True, frame
        derived_label = manager.next_retouch_label(parent.label)
        derived = OutputRecord.create(frame.copy(), derived_label, context=context, kind="retouch", parent_id=parent.output_id)
        aligned = OutputRecord.create(None, "Aligned", kind="aligned")
        aligned.aligned_frames = (frame,)
        historical = OutputRecord.create(frame.copy(), "Older pass", context=context)

        with QSignalBlocker(widget):
            parent_item = manager._insert_output(parent.image, parent.label, parent)
            derived_item = manager._insert_output(derived.image, derived.label, derived)
            aligned_item = manager._insert_output(aligned.image, aligned.label, aligned)
            aligned_item.setData(ALIGNED_DIR_ROLE, str(tmp_path / "aligned"))
            historical_item = manager._insert_output(historical.image, historical.label, historical)

        widget.setCurrentItem(parent_item, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        widget.setFocus()

        def commit_name(text, key=Qt.Key.Key_Return):
            qapp.processEvents()
            editors = [child for child in widget.findChildren(QLineEdit) if child.isVisible()]
            assert len(editors) == 1
            editor = editors[0]
            editor.setText(text)
            QTest.keyClick(editor, key)
            qapp.processEvents()

        def rename(text, key=Qt.Key.Key_Return):
            edit_key = Qt.Key.Key_Return if sys.platform == 'darwin' else Qt.Key.Key_F2
            QTest.keyClick(widget, edit_key)
            commit_name(text, key)

        rename("  Preferred result  ")
        assert parent_item.text() == "Preferred result"
        assert parent_item.toolTip().splitlines()[0] == "Preferred result"
        assert parent_item.toolTip().splitlines()[-1] == parent.export_path
        assert window.export_manager.selected_output()[1] == "stack.png"
        rename("Discard me", Qt.Key.Key_Escape)
        assert parent_item.text() == "Preferred result"
        rename(" ")
        assert parent_item.text() == "stack.png"
        rename("Preferred result")

        def click_rename_action():
            menu = qapp.activePopupWidget()
            if not isinstance(menu, QMenu):
                return
            for action in menu.actions():
                if action.text() == trans.t("action_rename_output"):
                    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())
                    return
            menu.close()

        QTimer.singleShot(0, click_rename_action)
        manager.show_output_context_menu(widget.visualItemRect(derived_item).center())
        commit_name("局部 [2] & detail")
        assert derived_item.text() == "局部 [2] & detail" and parent_item.text() == "Preferred result"
        assert manager.next_retouch_label(parent.label) != derived_label
        parent_item.setSelected(True)
        selection = {derived.output_id, parent.output_id}
        window.slider_wipe_right.setRange(0, 3)
        window.chk_wipe_follow_right.setChecked(False)
        window.slider_wipe_right.setValue(widget.row(aligned_item))

        model, root = widget.model(), QModelIndex()
        assert model.moveRows(root, 2, 2, root, 0)
        new_records = (derived, parent, historical, aligned)
        assert tuple(manager.record_for_row(i).output_id for i in range(4)) == tuple(r.output_id for r in new_records)
        assert all(pixel is record.image for pixel, record in zip(window.fusion_results, new_records))
        assert {manager.record_for_item(item).output_id for item in widget.selectedItems()} == selection
        assert widget.currentItem() is derived_item and window.fusion_result is derived.image
        assert manager.stacked_source(derived) is parent and window._wipe_right_image() is frame
        assert window.slider_wipe_right.value() == widget.row(aligned_item)
        assert aligned_item.data(ALIGNED_DIR_ROLE) == str(tmp_path / "aligned")
        assert [r.output_id for r in workspace_fusions(window)] == [historical.output_id, parent.output_id]

        manager.MAX_HISTORY = 4
        newest = OutputRecord.create(frame.copy(), "New result")
        with QSignalBlocker(widget):
            manager._insert_output(newest.image, newest.label, newest)
        assert widget.count() == 4 and manager.record_for_image(parent.image) is None
        assert widget.row(historical_item) == 2 and widget.row(aligned_item) == 3
    finally:
        _destroy_main_window(qapp, window)


def test_bound_output_selection_ignores_repeated_clicks(qapp):
    calls: list[object] = []

    class Window(QWidget):
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    window = Window()
    components = create_right_panel()
    output = components.output_list
    window.output_manager = SimpleNamespace(
        show_output_context_menu=lambda *args: None, sync_output_slider_from_list=lambda row: None,
        display_current_output_row=lambda row: calls.append(row) if row >= 0 else None,
        display_output_image_in_result_view=lambda item: calls.append("clicked"),
        delete_selected_output_images=lambda: None,
    )
    window.source_manager = SimpleNamespace(**{
        name: lambda *args: None for name in (
            "bind_source_actions", "show_source_context_menu", "sync_slider_from_list",
            "on_item_changed", "apply_list_order", "delete_selected_source_images",
        )
    })
    window.render_manager = SimpleNamespace(start_render=lambda: None)
    bind_right_panel(window, components)
    output.addItems(["A", "B"])
    output.setCurrentRow(0)
    calls.clear()
    output.setCurrentRow(1)
    output.itemClicked.emit(output.item(1))
    output.itemClicked.emit(output.item(1))
    assert calls == [1]
    output.setCurrentRow(0)
    assert calls == [1, 0]


def test_defect_map_export_follows_clicked_output(qapp, tmp_path, monkeypatch):
    from controllers import export_manager
    from ui import output_share
    from utils import settings_store
    from utils.sensor_cleanup import DefectRepairReport

    window = QWidget()
    window.output_list = QListWidget(window)
    window.output_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
    window.export_manager = export_manager.ExportManager(window)
    manager = OutputManager(window)
    original_source = tmp_path / "old_source.png"
    original_source.write_bytes(b"original input")
    image = np.zeros((8, 8), dtype=np.uint8)
    nonempty = DefectRepairReport(24, 20, 1, site_indices=np.array([7 * 24 + 6], dtype=np.intp).tobytes())
    empty = DefectRepairReport(24, 20, 0)
    records = []
    for label, report in [("clicked", nonempty), ("other", empty), ("legacy", None)]:
        details = FusionDetails("unknown", (8, 8), (), (("auto_defect_repair", True),), defect_repair=report)
        record = OutputRecord.create(image, label, fusion_details=details)
        records.append(record)
        item = QListWidgetItem(label, window.output_list)
        item.setData(OUTPUT_RECORD_ROLE, record)
        manager._refresh_output_tooltip(window.output_list.row(item))
    clicked, other, legacy = (window.output_list.item(row) for row in range(3))
    records[0].source_paths = (str(original_source),)
    name, state, count = trans.t("chk_auto_defect_repair"), trans.t("output_fusion_on"), trans.t("output_defect_repair_count")
    assert f"{name} {count.format(state=state, count=1)}" in clicked.toolTip().splitlines()
    assert f"{name} {count.format(state=state, count=0)}" in other.toolTip().splitlines()
    assert f"{name} {state}" in legacy.toolTip().splitlines()

    window.output_list.setCurrentItem(other, QItemSelectionModel.SelectionFlag.NoUpdate)
    clicked.setSelected(True)
    other.setSelected(True)
    action_name = trans.t("action_export_defect_map")
    menu = manager._build_output_context_menu(clicked)
    exports = next(a.menu() for a in menu.actions() if a.text() == trans.t("output_export_menu"))
    assert all(a.text() != action_name for a in menu.actions())
    action = next(a for a in exports.actions() if a.text() == action_name)
    assert action.toolTip().splitlines() == [trans.t("action_export_defect_map_hint"), trans.t("export_without_watermark")]
    for item, offered in [(other, True), (legacy, False), (None, False)]:
        c_menu = manager._build_output_context_menu(item)
        c_exports = next(a.menu() for a in c_menu.actions() if a.text() == trans.t("output_export_menu"))
        assert any(c.text() == action_name for c in c_exports.actions()) == offered

    window.image_source_paths = (str(tmp_path / "new_source.png"),)
    destination = tmp_path / "defects"
    chosen = iter([str(original_source), str(destination)])
    defaults, remembered, saved, errors = [], [], [], []
    monkeypatch.setattr(export_manager.FileDialog, "getSaveFileName", lambda _w, _t, default, _f: (defaults.append(default), (next(chosen), ""))[1])
    monkeypatch.setattr(settings_store, "image_save_default", lambda n: n)
    monkeypatch.setattr(settings_store, "remember_image_save", remembered.append)
    monkeypatch.setattr(output_share, "notify_saved_path", lambda _w, path, **kw: saved.append(path))
    monkeypatch.setattr(export_manager, "show_error_box", lambda *args: errors.append(args[-1]))
    action.trigger()
    assert len(errors) == 1 and str(original_source) in errors[0] and original_source.read_bytes() == b"original input"
    action.trigger()

    written = destination.with_suffix(".png")
    assert saved == remembered == [str(written)] and defaults == ["clicked_defects.png"] * 2
    pixels = cv2.imdecode(np.frombuffer(written.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert pixels.shape == (20, 24) and pixels.dtype == np.uint8
    assert pixels[7, 6] == 255 and np.count_nonzero(pixels == 255) == 1
    assert any(0 < value < 255 for value in np.unique(pixels))
    assert all(not r.exported and not r.export_path for r in records)


def test_sharpen_core_edge_alpha_16bit_and_zero_strength(monkeypatch):
    from core import resource_policy
    image = _sharpen_scene()
    result = sharpen_output(image)
    assert result[32, 20, 1] > image[32, 20, 1] and result[32, 19, 1] < image[32, 19, 1]
    np.testing.assert_allclose(result[2, 2], image[2, 2], atol=1e-4)
    np.testing.assert_array_equal(image, _sharpen_scene())

    legacy = cv2.addWeighted(image, 1.5, cv2.GaussianBlur(image, (0, 0), 1.0), -0.5, 0)
    np.testing.assert_array_equal(result, legacy)
    low, high = sharpen_output(image, strength=50), sharpen_output(image, strength=MAX_SHARPEN_STRENGTH)
    assert image[32, 20, 1] < low[32, 20, 1] < legacy[32, 20, 1] < high[32, 20, 1]

    alpha = np.broadcast_to(np.arange(80, dtype=np.float32), (64, 80))
    rgba_res = sharpen_output(np.dstack((image + 0.013, alpha)), strength=175)
    np.testing.assert_array_equal(rgba_res[..., 3], alpha)
    out16 = quantize_fuse_output(rgba_res, True)
    assert out16.dtype == np.uint16 and np.any(out16[..., :3] % 257 != 0)

    monkeypatch.setattr(resource_policy, "require_memory", lambda *a, **k: pytest.fail("unexpected memory check"))
    monkeypatch.setattr(cv2, "GaussianBlur", lambda *a, **k: pytest.fail("unexpected blur"))
    assert sharpen_output(image, strength=0) is image


@pytest.mark.parametrize("strength", [False, True, -1, 201, 10.0, "10", None])
def test_sharpen_strength_requires_an_integer_in_range(strength):
    with pytest.raises(ValueError, match="sharpen_strength"):
        validate_sharpen_strength(strength)


def test_sharpen_cancellation_and_cli_help(capsys, monkeypatch):
    from core.cli import build_parser
    from core.registration import RegistrationCancelled

    with pytest.raises(RegistrationCancelled):
        sharpen_output(_sharpen_scene(), lambda: True)
    cancelled = iter((False, True))
    monkeypatch.setattr(cv2, "addWeighted", lambda *a, **k: pytest.fail("weighted combination ran after cancellation"))
    with pytest.raises(RegistrationCancelled):
        sharpen_output(_sharpen_scene(), lambda: next(cancelled), strength=175)

    parser = build_parser()
    help_text = parser.format_help()
    assert "--sharpen-strength PERCENT" in help_text and f"0–{MAX_SHARPEN_STRENGTH} percent" in help_text
    args = ["-i", "x", "-o", "x.png"]
    assert parser.parse_args(args).sharpen_strength == DEFAULT_SHARPEN_STRENGTH
    for invalid in ("-1", "201", "12.0"):
        with pytest.raises(SystemExit) as error:
            parser.parse_args([*args, "--sharpen-strength", invalid])
        assert error.value.code == 2 and "--sharpen-strength" in capsys.readouterr().err


def test_cli_render_and_compare_use_same_opt_in_strength(qapp):
    from core.cli import _fuse_stack, build_parser
    from ui.compare_worker import PreviewWorker
    from ui.workers import RenderWorker

    parser = build_parser()
    argv = ["-i", "x", "-o", "x.png", "-m", "guided_filter", "--align", "none",
            "--cpu", "--no-exposure-match", "--threads", "1", "--no-tile-enabled"]
    image = (_sharpen_scene() * 257).round().astype(np.uint16)
    frames = [image, image.copy()]
    plain = _fuse_stack(frames, parser.parse_args(argv))
    args = parser.parse_args([*argv, "--sharpen-strength", "175"])
    assert args.sharpen_output is False
    np.testing.assert_array_equal(_fuse_stack(frames, args), plain)
    args.sharpen_output = True
    sharp = _fuse_stack(frames, args)
    args.sharpen_strength = 0
    np.testing.assert_array_equal(_fuse_stack(frames, args), plain)
    assert plain.dtype == sharp.dtype == np.uint16 and not np.array_equal(plain, sharp)

    results, errors = [], []
    worker = RenderWorker(frames, algorithm="guided_filter", alignment="none", exposure_match=False,
                          tile_enabled=False, use_gpu=False, thread_count=1, sharpen_output=True, sharpen_strength=175)
    worker.finished_signal.connect(lambda _frames, result, *_: results.append(result))
    worker.error_signal.connect(errors.append)
    worker.run()
    assert not errors
    np.testing.assert_array_equal(results[0], sharp)

    comparison = PreviewWorker(frames, ("guided_filter",), {},
        {"tile_enabled": False, "thread_count": 1, "sharpen_output": True, "sharpen_strength": 175}, None, roi_only=False)
    results.clear()
    comparison.result_ready.connect(lambda _method, result, _bounds: results.append(result))
    comparison.method_failed.connect(lambda _method, error: errors.append(error))
    comparison.run()
    assert not errors
    np.testing.assert_array_equal(results[0], sharp)


@pytest.mark.parametrize("group_size", [0, 2])
def test_batch_sharpening_changes_only_final_fused_output(qapp, tmp_path, monkeypatch, group_size):
    from ui.workers import BatchWorker
    from utils import output_sharpen

    calls = []
    def record_strength(image, should_cancel=None, *, strength=DEFAULT_SHARPEN_STRENGTH, thread_count=None):
        calls.append((strength, thread_count))
        return sharpen_output(image, should_cancel, strength=strength, thread_count=thread_count)

    monkeypatch.setattr(output_sharpen, "sharpen_output", record_strength)
    source = tmp_path / "stack"
    source.mkdir()
    image = (_sharpen_scene() * 257).round().astype(np.uint16)
    for index in range(4):
        assert cv2.imwrite(str(source / f"{index}.png"), image)
    outputs = []
    for enabled, strength in ((False, 175), (True, 0), (True, 175)):
        settings = {"format": "png", "fusion_method": "guided_filter", "reg_methods": [], "fusion_params": {},
                    "group_size": group_size, "runtime_settings": {
                        "exposure_match": False, "sharpen_output": enabled, "sharpen_strength": strength}}
        worker = BatchWorker([str(source)], "custom", str(tmp_path / f"{enabled}-{strength}"),
                             settings, use_gpu=False, thread_count=1)
        result = {}
        worker.finished.connect(result.update)
        worker.run()
        assert result["success"] == 1
        outputs.append(cv2.imread(result["outputs"][0], cv2.IMREAD_UNCHANGED))
    assert all(out.dtype == np.uint16 for out in outputs)
    np.testing.assert_array_equal(outputs[0], outputs[1])
    assert not np.array_equal(outputs[0], outputs[2])
    assert calls == ([(175, 1)] if group_size else [(0, 1), (175, 1)])


def test_sharpening_cache_and_render_parameters_base_order():
    from controllers.render_manager import RenderManager
    win1 = SimpleNamespace(
        raw_images=[_sharpen_scene(), _sharpen_scene()], source_revision=0,
        current_fusion_method=lambda: "guided_filter", current_alignment_method=lambda: "none",
        registration_parameters_for=lambda m: {}, fusion_parameters_for=lambda m: {},
        brightness_option_for=lambda o, m: False,
    )
    mgr = RenderManager(win1)
    before = mgr._alignment_key([0, 1])
    win1.sharpen_output = True
    assert mgr._alignment_key([0, 1]) == before
    assert mgr._processing_parameters("guided_filter")["sharpen_output"] is True


@pytest.mark.parametrize("method,expected", [
    ("openfocus_a", "first"), ("openfocus_b", "first"), ("openfocus_c", "first"), ("guided_filter", "last"),
])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_render_parameters_choose_base_in_processing_order(method, expected, enabled, reverse):
    from controllers.render_manager import RenderManager
    window = SimpleNamespace(
        current_alignment_method=lambda: "none",
        registration_parameters_for=lambda alignment: {}, fusion_parameters_for=lambda selected: {},
        brightness_option_for=lambda option, selected: enabled if option == "base_correct" else False,
        stack_reverse_order=reverse,
    )
    settings = RenderManager(window)._processing_parameters(method)
    assert settings["base_frame"] == (expected if enabled else "none")
    assert settings["sort_mode"] == ("desc" if reverse else "asc")
