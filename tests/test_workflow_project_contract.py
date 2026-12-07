"""Behavioral regressions for source identity, ROI and project restoration."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
cv2 = pytest.importorskip("cv2")

from controllers.source_manager import LoadOptions, SourceManager
from controllers.render_manager import RenderManager
from utils import project_file, recovery
from tests.test_project_file import _window, _make_stack


def test_excluding_last_frame_is_allowed_and_invalidates_alignment(qapp):
    from PyQt6.QtCore import Qt
    from tests.test_gui_units import _source_window
    window = _source_window(["a.png", "b.png"])
    window.raw_images = [np.zeros((4, 4, 3), np.uint8) for _ in range(2)]
    window.excluded_frames = set()
    window.aligned_images = list(window.raw_images)
    window.is_images_aligned = True
    manager = SourceManager(window)
    manager.decorate_source_items()
    for index in range(2):
        item = window.file_list.item(index)
        item.setCheckState(Qt.CheckState.Unchecked)
        manager.on_item_changed(item)
    assert window.excluded_frames == {0, 1}
    assert window.aligned_images == []
    assert window.is_images_aligned is False
    assert window.source_revision == 2


@pytest.mark.parametrize('excluded,removed,remaining,reference,new_reference', [
    ({0, 2, 4}, [3, 0, 3], {1, 2}, 4, 2),
    ({0, 2, 4}, [3, 0, 3], {1, 2}, 3, None),
    (set(range(2400)), list(range(1, 2400, 3)), set(range(1600)), None, None),
])
def test_delete_remaps_source_rows(excluded, removed, remaining, reference, new_reference):
    window = SimpleNamespace(excluded_frames=excluded, exposure_reference_index=reference)
    SourceManager(window).remap_source_rows_after_delete(removed)
    assert window.excluded_frames == remaining
    assert window.exposure_reference_index == new_reference


def test_append_preserves_labels_exclusions_and_base_resolution(qapp):
    from tests.test_gui_units import _source_window
    window = _source_window(["a.png", "b.png"])
    window.current_scale_factor = 0.5
    window.base_scale_factor = 1.0
    window.raw_images = [np.zeros((4, 4, 3), np.uint8) for _ in range(2)]
    window.base_images = [np.zeros((8, 8, 3), np.uint8) for _ in range(2)]
    window.excluded_frames = {1}
    window.exposure_reference_index = 1
    new = np.ones((4, 4, 3), np.uint8)
    SourceManager(window)._apply_load_options(LoadOptions(0.5, ["c.png"], [new], [new]), append=True)
    assert window.excluded_frames == {1}
    assert window.exposure_reference_index == 1
    assert window.label_manager.resets == 0
    assert window.base_scale_factor == 0.5
    assert [frame.shape[:2] for frame in window.base_images] == [(4, 4)] * 3


def test_alignment_identity_changes_with_equal_count_selection_and_parameters():
    images = [np.full((4, 4, 3), i, np.uint8) for i in range(3)]
    window = SimpleNamespace(raw_images=images, source_revision=4,
                             current_fusion_method=lambda: "guided_filter",
                             current_alignment_method=lambda: "ecc",
                             reg_downscale_width=1024, exposure_match=True,
                             registration_parameters_for=lambda method: {})
    manager = RenderManager(window)
    initial = manager._alignment_key([0, 1])
    assert manager._alignment_key([0, 2]) != initial
    window.reg_downscale_width = 512
    assert manager._alignment_key([0, 1]) != initial
    window.reg_downscale_width = 1024
    window.raw_images[0] = images[0].copy()
    assert manager._alignment_key([0, 1]) != initial


def test_roi_base_preview_uses_included_snapshot_and_actual_dimensions(qapp):
    from dialogs.roi import ROIRenderOptionsDialog
    frames = [np.zeros((12, 18, 3), np.uint8), np.full((24, 32, 3), 255, np.uint8)]
    dialog = ROIRenderOptionsDialog(2, frame_names=["first.png", "fourth.png"],
                                    frame_indices=[0, 3], frames=frames, roi_size=(5, 6))
    dialog.show()
    qapp.processEvents()
    crop_height = dialog.height()
    assert dialog.frame_container.isHidden()
    dialog.rb_paste.setChecked(True)
    qapp.processEvents()
    assert dialog.height() > crop_height
    dialog.combo_frames.setCurrentIndex(1)
    assert not dialog.frame_container.isHidden()
    dialog.rb_crop.setChecked(True)
    qapp.processEvents()
    assert dialog.height() == crop_height
    assert dialog.frame_container.isHidden()
    dialog.rb_paste.setChecked(True)
    assert dialog.combo_frames.currentIndex() == 1
    assert "fourth.png" in dialog.combo_frames.currentText()
    assert "4" in dialog.combo_frames.currentText()
    assert dialog.lbl_preview.pixmap().toImage().pixelColor(0, 0).red() == 255
    assert "32" in dialog.lbl_output.text() and "24" in dialog.lbl_output.text()
    dialog.accept()
    assert dialog.base_frame_index == 1
    assert dialog.mode == "paste"


def test_roi_base_preview_develops_native_raw(qapp):
    from PyQt6.QtWidgets import QWidget
    from dialogs.roi import ROIRenderOptionsDialog
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8

    parent = QWidget()
    parent.linear_dng_metadata = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275),
         (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), 'Canon', 'Canon EOS R6')
    frame = np.full((64, 80, 3), [7000, 11000, 14000], np.uint16)
    dialog = ROIRenderOptionsDialog(1, parent, frames=[frame])
    dialog.rb_paste.setChecked(True)
    color = dialog.lbl_preview.pixmap().toImage().pixelColor(0, 0)
    expected = to_display_uint8(develop_linear(frame, parent.linear_dng_metadata))[0, 0, ::-1]
    assert (color.red(), color.green(), color.blue()) == tuple(expected)


def test_registration_preview_develops_native_raw(qapp, monkeypatch):
    from tests.test_gui_units import _render_window, _patched_render_manager
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8

    frame = np.full((64, 80, 3), [7000, 11000, 14000], np.uint16)
    window = _render_window([frame, frame.copy()])
    window.linear_dng_metadata = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275),
         (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), 'Canon', 'Canon EOS R6')
    window.set_fusion_method('none')
    window.set_alignment_method('ecc')
    manager, _ = _patched_render_manager(monkeypatch, window)
    assert manager.start_render(interactive=False, preview=True) == 'started'
    manager.on_render_finished([frame, frame.copy()], None, True, 0.1, 0, 'CPU')
    color = window.lbl_result_img.pixmaps[-1].toImage().pixelColor(0, 0)
    expected = to_display_uint8(develop_linear(frame, window.linear_dng_metadata))[0, 0, ::-1]
    assert (color.red(), color.green(), color.blue()) == tuple(expected)


def test_project_preserves_reordered_and_removed_tiff_pages(tmp_path):
    container = tmp_path / "stack.tif"
    container.write_bytes(b"reference")
    window = _window([str(container)] * 2, str(tmp_path))
    window.image_filenames = ["stack_page_003.tif", "stack_page_001.tif"]
    window.excluded_frames = {1}
    state = project_file._collect_state(window)
    assert state["sources"] == [str(container)]
    pages = [np.full((4, 6, 3), i, np.uint16) for i in range(3)]
    names = [f"stack_page_{i + 1:03d}.tif" for i in range(3)]
    restored = _window([str(container)] * 3, str(tmp_path))
    restored.image_loader = SimpleNamespace(image_paths=[str(container)] * 3)
    options = project_file._prepare_project_load(
        restored, state, LoadOptions(1.0, names, list(pages), list(pages)))
    assert options.filenames == window.image_filenames
    assert [int(frame[0, 0, 0]) for frame in options.working_images] == [2, 0]
    assert len(restored.image_loader.image_paths) == 2


def test_project_missing_decoded_page_keeps_current_stack(tmp_path):
    source = tmp_path / "stack.tif"
    source.write_bytes(b"reference")
    window = _window([str(source)], str(tmp_path))
    current = window.raw_images
    window.image_loader = SimpleNamespace(image_paths=[str(source)])
    state = {"sources": [str(source)], "frame_order": [{"source": 0, "name": "stack_page_002.tif"}]}
    options = LoadOptions(1.0, ["stack_page_001.tif"], current, current)
    with pytest.raises(ValueError, match="could not be decoded"):
        project_file._prepare_project_load(window, state, options)
    assert window.raw_images is current


def test_project_replays_rotate_and_flip_and_preserves_zero_coordinates(tmp_path):
    paths = _make_stack(str(tmp_path / "source"), 1)
    window = _window(paths, str(tmp_path))
    window.source_transforms = [{"operation": "rotate", "code": cv2.ROTATE_90_CLOCKWISE},
                                {"operation": "flip", "code": 1}]
    window.scale_bar_custom_x = window.scale_bar_custom_y = 0.0
    state = project_file._collect_state(window)
    source = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    window.image_loader = SimpleNamespace(image_paths=paths)
    options = project_file._prepare_project_load(window, state,
        LoadOptions(1.0, window.image_filenames, [source], [source]))
    np.testing.assert_array_equal(options.working_images[0], cv2.flip(cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE), 1))
    seen = []
    window.update_source_view = seen.append
    project_file._apply_after_load(window, state)
    assert window.scale_bar_custom_x == window.scale_bar_custom_y == 0.0
    assert seen == [0]


def test_project_roundtrips_per_method_parameters(tmp_path):
    paths = _make_stack(str(tmp_path / "source"), 1)
    window = _window(paths, str(tmp_path))
    window._brightness_by_method = {("base_correct", "openfocus_b"): True,
                                    ("exposure_match", "openfocus_b"): False}
    window.set_fusion_parameters("openfocus_c", {"smoothing": 3.5})
    window.set_fusion_parameters("dct", {"kernel_size": 11})
    window.set_registration_parameters("openfocus", {"max_shift_ratio": .12, "failure_policy": "fail", "reference_frame": 2})
    state = project_file._collect_state(window)
    restored = _window(paths, str(tmp_path))
    project_file._apply_after_load(restored, state)
    assert restored._brightness_by_method[("base_correct", "openfocus_b")] is True
    assert restored._brightness_by_method[("exposure_match", "openfocus_b")] is False
    assert restored.fusion_parameters_for("openfocus_c") == {"smoothing": 3.5}
    assert restored.fusion_parameters_for("dct") == {"kernel_size": 11}
    assert restored.registration_parameters_for("openfocus") == {
        "max_shift_x_ratio": .12, "max_shift_y_ratio": .12,
        "rotation": 0., "magnification": 5.,
        "auto_crop": True, "interpolation": "lanczos",
        "failure_policy": "fail", "reference_frame": 2,
    }


@pytest.mark.parametrize(('saved_policy', 'expected_policy'), [
    ('continue', 'continue'), ('fail', 'fail'), (None, 'fail'),
])
def test_project_restores_alignment_failure_policy(tmp_path, saved_policy, expected_policy):
    from main import OpenFocus
    paths = _make_stack(str(tmp_path / 'source'), 2)
    state = project_file._collect_state(_window(paths, str(tmp_path)))
    registration = state['settings']['registration_parameters']['openfocus']
    registration['reference_frame'] = 2
    if saved_policy is None:
        registration.pop('failure_policy')
    else:
        registration['failure_policy'] = saved_policy
    restored = _window(paths, str(tmp_path))
    restored.registration_parameters_for = OpenFocus.registration_parameters_for.__get__(restored)
    project_file._apply_after_load(restored, state)
    parameters = restored.registration_parameters_for('openfocus')
    assert parameters['failure_policy'] == expected_policy and parameters['reference_frame'] == 2
    assert project_file._collect_state(restored)['settings']['registration_parameters']['openfocus'] == parameters


def test_project_does_not_rebind_missing_absolute_source_to_same_basename(tmp_path):
    paths = _make_stack(str(tmp_path), 1)
    state = {"sources": [str(tmp_path / "missing" / "f0.png")]}
    assert project_file._resolve_sources(state, str(tmp_path)) is None
    assert project_file._resolve_sources({"sources": ["f0.png"]}, str(tmp_path)) == paths


def test_unreconstructable_source_changes_do_not_claim_project_saved(tmp_path):
    paths = _make_stack(str(tmp_path / "source"), 1)
    window = _window(paths, str(tmp_path))
    window.unrecoverable_source_changes = ["White-field corrected pixels"]
    target = tmp_path / "session.ofproj"
    ok, error = project_file.save_project(window, str(target))
    assert not ok and "Export" in error
    assert not target.exists()


def test_update_restore_targets_current_snapshot_not_saved_project(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "recovery_dir", lambda: str(tmp_path))
    monkeypatch.setattr(recovery, "write_snapshot", lambda window: True)
    # An empty workspace has no snapshot to restore, so it leaves no marker.
    assert recovery.mark_pending_restore(SimpleNamespace(project_path="older.ofproj"))
    assert recovery.pending_restore() is None


def test_update_restore_snapshot_failure_does_not_publish_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "recovery_dir", lambda: str(tmp_path))
    monkeypatch.setattr(recovery, "write_snapshot", lambda window: False)
    assert recovery.mark_pending_restore(SimpleNamespace()) is False
    assert recovery.pending_restore() is None


def test_render_with_exclusions_publishes_matching_names(qapp, monkeypatch):
    from tests.test_gui_units import _render_window, _patched_render_manager, _finish_alignment
    window = _render_window([np.full((4, 4, 3), i, np.uint8) for i in range(3)])
    window.excluded_frames = {1}
    window.effective_stack = lambda: ([window.raw_images[i] for i in (0, 2)],
                                      [window.image_filenames[i] for i in (0, 2)], [0, 2])
    manager, saved = _patched_render_manager(monkeypatch, window)
    published = []
    manager._publish_aligned_stack = lambda _window, frames: published.append(frames)
    manager.start_render()
    processed = _finish_alignment(manager, window, manager.worker.args[0])
    assert published == [processed]
    assert window.registration_filenames == ["f0.png", "f2.png"]
    assert window.registered_source_indices == [0, 2]
    assert saved == []


def test_restoring_checked_frames_reuses_ecc_across_fusion_methods(qapp, monkeypatch):
    from PyQt6.QtCore import Qt
    from main import OpenFocus
    from tests.test_gui_units import _render_window, _patched_render_manager, _finish_alignment

    window = _render_window([np.full((12, 18, 3), i, np.uint8) for i in range(3)])
    window.legacy_features = True
    window.effective_stack = OpenFocus.effective_stack.__get__(window)
    window.set_alignment_method('ecc')
    manager, _ = _patched_render_manager(monkeypatch, window, ai_available=True)
    sources = SourceManager(window)
    sources.decorate_source_items()
    window.file_list.itemChanged.connect(sources.on_item_changed)
    manager._publish_aligned_stack = lambda *_: None
    manager.start_render()
    first_context = manager._render_context
    aligned = _finish_alignment(manager, window, manager.worker.args[0])

    item = window.file_list.item(1)
    item.setCheckState(Qt.CheckState.Unchecked)
    window.set_fusion_method('stackmffv2')
    manager.start_render(force_algorithm='stackmffv2')
    assert manager.worker.args[2] is False
    assert [int(frame[0, 0, 0]) for frame in manager.worker.args[0]] == [0, 2]
    manager.on_render_error('CANCELLED: test')

    item.setCheckState(Qt.CheckState.Checked)
    assert manager._stack_changed_since(first_context)
    manager.start_render(force_algorithm='stackmffv2')
    assert manager.worker.args[2] is True
    assert manager.worker.args[1] is aligned
    assert [int(frame[0, 0, 0]) for frame in manager.worker.args[1]] == [7, 8, 9]


def test_preview_reuses_only_matching_alignment_pixels(qapp, monkeypatch):
    from tests.test_gui_units import _render_window, _patched_render_manager
    window = _render_window([np.zeros((20, 30, 3), np.uint8) for _ in range(2)])
    window.set_alignment_method("ecc")
    manager, _ = _patched_render_manager(monkeypatch, window)
    window.is_images_aligned = True
    window.aligned_images = [np.full((20, 30, 3), 77, np.uint8) for _ in range(2)]
    window.alignment_request_key = manager._alignment_key([0, 1])
    manager.start_render(preview=True)
    assert int(manager.worker.args[0][0][0, 0, 0]) == 77
    assert manager.worker.kwargs["alignment"] == "none"


def test_preview_completion_is_discarded_after_source_revision_change(qapp, monkeypatch):
    from tests.test_gui_units import _render_window, _patched_render_manager
    window = _render_window([np.zeros((20, 30, 3), np.uint8) for _ in range(2)])
    manager, _ = _patched_render_manager(monkeypatch, window)
    manager.start_render(preview=True)
    handed = manager.worker.args[0]
    window.source_revision = 1
    manager.on_render_finished(handed, np.ones((20, 30, 3), np.uint8), False, 0, 1, "CPU")
    assert window.fusion_result is None
    assert window.output_list.count() == 0


def test_cancelled_render_does_not_publish_late_success(qapp, monkeypatch):
    from tests.test_gui_units import _render_window, _patched_render_manager
    window = _render_window([np.zeros((20, 30, 3), np.uint8) for _ in range(2)])
    manager, _ = _patched_render_manager(monkeypatch, window)
    manager.start_render()
    manager.worker.is_cancelled = True
    manager.on_render_finished(window.raw_images, np.ones((20, 30, 3), np.uint8), False, 0, 1, "CPU")
    assert window.fusion_result is None
    assert window.output_list.count() == 0


def test_recovery_marker_retains_only_nonempty_document_association(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "recovery_dir", lambda: str(tmp_path))
    monkeypatch.setattr(recovery, "write_snapshot",
                        lambda window: (tmp_path / recovery.SESSION_FILE).write_text("s") > 0)
    assert recovery.mark_pending_restore(SimpleNamespace(project_path="saved.ofproj", raw_images=[object()]))
    assert recovery.pending_restore() == "saved.ofproj"
    # An empty workspace removes the marker instead of writing one.
    assert recovery.mark_pending_restore(SimpleNamespace(project_path="saved.ofproj", raw_images=[]))
    assert recovery.pending_restore() is None


def test_relocation_preserves_relative_folders_and_requires_confirmation(qapp, tmp_path, monkeypatch):
    import json
    import os
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    old = tmp_path / "old"
    new = tmp_path / "new"
    paths = [str(old / "a" / "same.png"), str(old / "b" / "same.png")]
    for folder in (new / "a", new / "b"):
        folder.mkdir(parents=True)
        (folder / "same.png").write_bytes(b"source")
    identity = os.path.normcase(os.path.abspath(paths[1])) + "::same.png"
    data = {"openfocus_project": 2, "sources": paths, "settings": {},
            "labels": {"version": 2, "labels_v2": [{"target": "input", "frame_ids": [identity]}]}}
    project = tmp_path / "moved.ofproj"
    project.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(FileDialog, "getExistingDirectory", lambda *args: str(new))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: next(
        button for button in self.buttons() if self.buttonRole(button) == QMessageBox.ButtonRole.RejectRole))
    assert project_file.validate_project_for_open(None, str(project)) == (False, "", {})
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: next(
        button for button in self.buttons() if self.buttonRole(button) == QMessageBox.ButtonRole.AcceptRole))
    ok, error, state = project_file.validate_project_for_open(None, str(project))
    assert ok, error
    assert state["resolved_sources"] == [str(new / "a" / "same.png"), str(new / "b" / "same.png")]
    assert state["labels"]["labels_v2"][0]["frame_ids"] == [
        os.path.normcase(os.path.abspath(new / "b" / "same.png")) + "::same.png"]
    assert state["sources_relocated"] is True
    assert json.loads(project.read_text(encoding="utf-8"))["sources"] == paths


def test_failed_load_preserves_stack_and_reports_async_error(qapp, monkeypatch):
    from controllers import source_manager as module
    from tests.test_gui_units import _StubSignal, _StubStatusBar
    class Worker:
        def __init__(self, *args, **kwargs):
            self.progress = _StubSignal()
            self.finished_load = _StubSignal()
            self.finished = _StubSignal()
            self.disposed = False
        def start(self):
            pass
        def deleteLater(self):
            self.disposed = True
    monkeypatch.setattr(module, "StackLoadWorker", Worker)
    status = _StubStatusBar()
    original = [np.zeros((4, 4, 3), np.uint8)]
    window = SimpleNamespace(raw_images=original, current_folder_path="old",
                             image_loader=object(), statusBar=lambda: status)
    manager = SourceManager(window)
    manager._show_load_status = lambda: None
    errors = []
    manager._start_load_worker(folder="new", on_error=errors.append)
    worker = manager._load_worker
    worker.finished_load.slot(False, "decode failed", [], [])
    assert window.raw_images is original
    assert window.current_folder_path == "old"
    assert errors == ["decode failed"]
    assert manager._load_worker is worker and not worker.disposed
    worker.finished.slot()
    assert manager._load_worker is None and worker.disposed


def test_resize_scales_metadata_and_labels_using_actual_pixels(qapp, monkeypatch):
    from controllers import transform_manager as module
    from tests.test_gui_units import _resize_window, _StubResizeDialog
    window = _resize_window((10, 14, 3), 1.0, 0.5)
    window.source_px_um = 2.0
    input_config = SimpleNamespace(x_location=3, y_location=2, font_size=9)
    output_config = SimpleNamespace(x_location=4, y_location=3, font_size=10)
    revisions = []
    window.label_manager = SimpleNamespace(
        _labels=[SimpleNamespace(target='input', config=input_config),
                 SimpleNamespace(target='output', config=output_config)],
        _bump_revision=lambda: revisions.append(True))
    monkeypatch.setattr(module, "DownsampleDialog", _StubResizeDialog(1.0))
    monkeypatch.setattr(module, "show_success_box", lambda *args, **kwargs: None)
    window.transform_manager.resize_all_images()
    assert (input_config.x_location, input_config.y_location, input_config.font_size) == (6, 4, 18)
    assert (output_config.x_location, output_config.y_location, output_config.font_size) == (4, 3, 10)
    assert revisions == [True]
    assert window.raw_images[0].shape[:2] == (10, 14)
    assert window.source_px_um == 1.0


def test_worker_reference_survives_result_until_thread_finishes(qapp):
    from tests.test_gui_units import _StubSignal
    class Worker:
        def __init__(self):
            self.running = True
            self.finished = _StubSignal()
            self.disposals = 0
        def isRunning(self):
            return self.running
        def deleteLater(self):
            self.disposals += 1
    manager = RenderManager(SimpleNamespace())
    worker = manager.worker = Worker()
    manager._dispose_worker()
    assert worker in manager._retiring_workers
    assert worker.disposals == 0
    worker.running = False
    worker.finished.slot()
    assert worker.disposals == 1
    assert not manager._retiring_workers


@pytest.mark.parametrize("denoise", [False, True])
def test_sensor_cleanup_project_roundtrip_and_changed_mask_rejected(tmp_path, denoise):
    paths = _make_stack(str(tmp_path / 'source'), 2)
    mask_path = tmp_path / 'defects.png'
    mask = np.zeros((8, 8), np.uint8)
    mask[2, 3] = 255
    assert cv2.imwrite(str(mask_path), mask)
    window = _window(paths, str(tmp_path / 'source'))
    window.defect_mask_path = str(mask_path)
    window.sensor_denoise = denoise
    project = str(tmp_path / 'session.ofproj')
    ok, error = project_file.save_project(window, project)
    assert ok, error
    ok, error, state = project_file.validate_project(project)
    assert ok, error
    restored = _window(paths, str(tmp_path / 'source'))
    project_file._apply_after_load(restored, state)
    assert restored.defect_mask_path == str(mask_path)
    assert restored.sensor_denoise is denoise

    mask[2, 3] = 0
    mask[3, 4] = 255
    assert cv2.imwrite(str(mask_path), mask)
    ok, error, _ = project_file.validate_project(project)
    assert not ok
    assert 'sensor defect mask has changed' in error


def test_project_checks_mask_size_before_decoding(tmp_path, monkeypatch):
    paths = _make_stack(str(tmp_path / 'source'), 1)
    mask = tmp_path / 'defects.png'
    assert cv2.imwrite(str(mask), np.zeros((8, 8), np.uint8))
    window = _window(paths, str(tmp_path / 'source'))
    window.defect_mask_path = str(mask)
    project = str(tmp_path / 'session.ofproj')
    assert project_file.save_project(window, project)[0]

    monkeypatch.setattr(project_file, '_PROJECT_MASK_LIMIT', mask.stat().st_size - 1)
    ok, error, _ = project_file.validate_project(project)
    assert not ok and 'byte limit' in error


def test_sensor_controls_inspect_mask_and_reject_source_frame(qapp, tmp_path):
    from locales import trans
    from ui.sensor_cleanup import SensorCleanupControls, _INSPECTIONS

    source = tmp_path / 'source.png'
    mask = np.zeros((8, 8), np.uint8)
    mask[1, 1] = 255
    assert cv2.imwrite(str(source), mask)
    controls = SensorCleanupControls(str(source), True)
    jobs = list(_INSPECTIONS)
    assert jobs
    for job in jobs:
        assert job.wait(5000)
    qapp.processEvents()
    assert controls.mask is not None
    assert '8' in controls.extent.text()
    window = SimpleNamespace(image_source_paths=[str(source)],
                             raw_images=[np.zeros((8, 8, 3), np.uint8)],
                             current_scale_factor=1.0)
    assert controls.validate(window) == trans.t('sensor_mask_in_stack')
    window.image_source_paths = []
    assert controls.validate(window) == ''
    window.current_scale_factor = 0.5
    assert controls.validate(window) == trans.t('sensor_mask_size_error')
    controls.close()


def test_sensor_controls_retains_finished_result_and_coalesces_requests(qapp, monkeypatch):
    import weakref
    import ui.sensor_cleanup as sensor
    monkeypatch.setattr(sensor._Inspection, 'start', lambda self: None)
    controls = sensor.SensorCleanupControls('A')
    first = controls._worker
    mask = SimpleNamespace(width=8, height=8, coverage=1 / 64)
    controls.path.setText('B')
    controls._inspection_finished(first.serial, mask, '')
    assert controls.mask is None
    sensor._retire(weakref.ref(controls), first)
    controls.path.setText('A')
    assert controls.validate() == ''
    assert controls.mask is mask and '8' in controls.extent.text()
    controls.path.setText('B')
    controls._inspect()
    active = controls._worker
    for path in ('C', 'D'):
        controls.path.setText(path)
        controls._inspect()
    assert controls._worker is active and controls._queued[1] == 'D'
    sensor._retire(weakref.ref(controls), active)
    last = controls._worker
    assert last.path == 'D'
    controls._inspection_finished(last.serial, None, 'bad mask')
    assert 'bad mask' in controls.validate()
    controls.path.clear()
    assert controls.validate() == '' and controls.mask is None
    controls._inspection_finished(last.serial, mask, '')
    assert controls.mask is None
    controls.stop_inspection()
    sensor._retire(weakref.ref(controls), last)
    assert not sensor._INSPECTIONS
    controls.close()


@pytest.mark.parametrize('queued', [False, True])
def test_sensor_controls_destroyed_during_real_worker(qapp, monkeypatch, queued):
    import gc
    import threading
    from PyQt6 import sip
    from PyQt6.QtWidgets import QWidget
    import ui.sensor_cleanup as sensor
    import utils.sensor_cleanup as cleanup

    entered, release = threading.Event(), threading.Event()
    calls = []
    def decode(path, cancel_callback=None):
        calls.append(path)
        entered.set()
        if not release.wait(5):
            raise RuntimeError('test worker was not released')
        return SimpleNamespace(width=8, height=8, coverage=1 / 64)

    monkeypatch.setattr(cleanup, 'load_sensor_defect_mask', decode)
    parent = QWidget()
    controls = sensor.SensorCleanupControls('A', parent=parent)
    worker = controls._worker
    try:
        assert entered.wait(5)
        if queued:
            controls.path.setText('B')
            controls._inspect()
        sip.delete(parent)
        assert sip.isdeleted(controls)
        assert worker.isInterruptionRequested()
        del controls, parent
        gc.collect()
    finally:
        release.set()
        assert worker.wait(5000)
        qapp.processEvents()
    assert calls == ['A']
    assert worker not in sensor._INSPECTIONS
    assert worker not in sensor._RETIREMENTS
    gc.collect()
    qapp.processEvents()


@pytest.mark.parametrize('changed', ['source', 'method', 'parameters', 'brightness'])
def test_roi_startup_rejects_stale_results(qapp, monkeypatch, changed):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QPushButton, QSlider, QWidget
    import main
    from tests.test_gui_units import _StubSignal

    class Worker:
        def __init__(self, frames, **kwargs):
            self.frames = list(frames)
            self.finished_signal = _StubSignal()
            self.error_signal = _StubSignal()
            self.finished = _StubSignal()
        def isRunning(self): return False
        def start(self): pass

    monkeypatch.setattr(main, 'ROIAlignmentWorker', Worker)
    monkeypatch.setattr(main, 'show_message_box', lambda *args: None)
    original = [np.full((12, 16, 3), 1000, np.uint16) for _ in range(2)]
    replacement = [np.full((12, 16, 3), 60000, np.uint16) for _ in range(2)]
    settings = {'method': 'ecc', 'failure_policy': 'continue', 'brightness': False}
    window = SimpleNamespace(
        raw_images=original, image_filenames=['first.tif', 'second.tif'],
        source_revision=0, roi_aligned_images=[], roi_mode_active=False,
        use_gpu=False,
        is_crop_only_selected=lambda: False,
        auto_defect_repair=False,
        reg_downscale_width=1024, thread_count=1, resource_preference='balanced',
        result_slider=QSlider(), result_control_bar=QWidget(),
        btn_fusion_mask=QPushButton(checkable=True),
        btn_preview_roi=QPushButton(), label_manager=SimpleNamespace(
            frame_ids=lambda target: ['first', 'second']))
    from controllers.render_manager import RenderManager
    window.current_alignment_method = lambda: settings['method']
    window.current_fusion_method = lambda: 'guided_filter'
    window.registration_parameters_for = lambda method: {'failure_policy': settings['failure_policy']}
    window.brightness_option_for = lambda option, method=None: settings['brightness']
    window.render_manager = RenderManager(window)
    window.effective_stack = lambda: (list(window.raw_images), list(window.image_filenames), [0, 1])
    displayed = []
    window._display_roi_aligned_image = displayed.append
    window._show_status_message = lambda *args: None
    window._on_roi_alignment_finished = main.OpenFocus._on_roi_alignment_finished.__get__(window)
    window._on_roi_alignment_error = main.OpenFocus._on_roi_alignment_error.__get__(window)
    window._release_roi_worker = main.OpenFocus._release_roi_worker.__get__(window)

    def replace():
        if changed == 'source':
            window.raw_images = replacement
            window.source_revision += 1
        elif changed == 'method':
            settings['method'] = 'homography'
        elif changed == 'parameters':
            settings['failure_policy'] = 'fail'
        else:
            settings['brightness'] = True

    QTimer.singleShot(0, replace)
    main.OpenFocus.toggle_roi_mode(window, True)
    qapp.processEvents()
    window._on_roi_alignment_finished(window.roi_alignment_worker.frames, 0.1)

    if changed == 'source':
        assert window.raw_images is replacement
    assert not window.roi_mode_active
    assert window.roi_aligned_images == []
    assert displayed == []
