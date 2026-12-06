"""Offscreen GUI tests: settings persistence round-trip and the wipe widget."""
import os
import tempfile

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")


@pytest.fixture()
def clean_settings(tmp_path, monkeypatch):
    from utils.settings_store import reset_settings_singleton
    reset_settings_singleton()
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    yield
    reset_settings_singleton()


def test_settings_round_trip(qapp, clean_settings):
    from utils.settings_store import (add_recent_file, load_window_settings,
                                      reset_settings_singleton, save_window_settings)

    class FakeWindow:
        thread_count = 4
        tile_enabled = True
        tile_block_size = 1024
        tile_threshold = 2048
        reg_downscale_width = 1024
        ai_batch_size = 2
        use_gpu = True
        recent_files = []

    w = FakeWindow()
    load_window_settings(w)  # defaults on empty store
    assert w.thread_count == 4 and w.use_gpu is True
    assert (w.tile_block_size, w.tile_overlap) == (1024, 128)
    assert w.sharpen_output is False
    assert w.sharpen_strength == 100
    assert w.output_name_prefix == ""

    w.thread_count = 11
    w.use_gpu = False
    w.tile_block_size = 640
    w.tile_overlap = 256
    w.sharpen_output = True
    w.sharpen_strength = 0
    w.output_name_prefix = "sample_12"
    demo = r"C:\stacks\demo"
    add_recent_file(w, demo)
    add_recent_file(w, demo)  # dedupe
    save_window_settings(w)
    reset_settings_singleton()

    w2 = FakeWindow()
    load_window_settings(w2)
    assert w2.thread_count == 11
    assert w2.use_gpu is False
    assert w2.tile_block_size == 640
    assert w2.tile_overlap == 256
    assert w2.sharpen_output is True
    assert w2.sharpen_strength == 0
    assert w2.output_name_prefix == "sample_12"
    # add_recent_file stores the abspath (form differs across platforms)
    assert w2.recent_files == [os.path.abspath(demo)]


@pytest.mark.parametrize('raw', ['201', '75.5', True])
def test_invalid_sharpen_strength_preference_uses_default(qapp, clean_settings, raw):
    from types import SimpleNamespace
    from utils.settings_store import get_settings, load_window_settings

    get_settings().setValue('fusion/sharpen_strength', raw)
    window = SimpleNamespace()
    load_window_settings(window)
    assert window.sharpen_strength == 100


@pytest.mark.parametrize("saved_threads", [None, 4, 11, 0])
def test_thread_default_migration_preserves_saved_caps(qapp, clean_settings, saved_threads):
    from types import SimpleNamespace
    from utils.settings_store import get_settings, load_window_settings
    if saved_threads is not None:
        get_settings().setValue("rendering/thread_count", saved_threads)
    window = SimpleNamespace(thread_count=0)
    load_window_settings(window)
    assert window.thread_count == (0 if saved_threads is None else saved_threads)


@pytest.mark.parametrize("saved", [0, 1, 63, "0"])
def test_saved_tile_size_below_minimum_uses_default(qapp, clean_settings, saved):
    from types import SimpleNamespace
    from constants import TILE_BLOCK_MIN, TILE_BLOCK_SIZE
    from utils.settings_store import get_settings, load_window_settings
    get_settings().setValue("rendering/tile_block_size", saved)
    window = SimpleNamespace()
    load_window_settings(window)
    assert window.tile_block_size == TILE_BLOCK_SIZE
    get_settings().setValue("rendering/tile_block_size", TILE_BLOCK_MIN)
    load_window_settings(window)
    assert window.tile_block_size == TILE_BLOCK_MIN


def test_recent_files_cap(qapp, clean_settings):
    from utils.settings_store import load_window_settings, add_recent_file, MAX_RECENT_FILES

    class FakeWindow:
        recent_files = []

    w = FakeWindow()
    load_window_settings(w)
    for i in range(MAX_RECENT_FILES + 3):
        add_recent_file(w, rf"C:\stacks\s{i}")
    assert len(w.recent_files) == MAX_RECENT_FILES


def test_recent_frame_menu_reopens_selected_files(qapp, clean_settings, tmp_path, monkeypatch):
    from controllers import source_manager
    from locales import trans
    from main import OpenFocus
    from tests.test_control_channel import wait_until
    from utils import recovery, settings_store
    from utils.file_dialogs import FileDialog

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    first = str(tmp_path / "frame2.png")
    last = str(other_dir / "frame10.png")
    sibling = str(tmp_path / "sibling.png")
    video = str(tmp_path / "recording.mp4")
    (tmp_path / "recording.mp4").touch()
    for path in (first, last, sibling):
        assert cv2.imwrite(path, np.zeros((24, 32, 3), dtype=np.uint8))

    settings = settings_store.get_settings()
    settings.setValue(settings_store.RECENT_FILES_KEY, [sibling, str(other_dir), video])
    settings.setValue("ui/ask_load_scale", False)
    settings.setValue("ui/load_scale_default", 0.5)
    settings.setValue("ui/first_run_done", True)
    settings.setValue("usage/enabled", False)
    monkeypatch.setattr(recovery, "_base_dir", lambda: str(tmp_path / "recovery"))
    monkeypatch.setattr(FileDialog, "getOpenFileNames", lambda *args: ([last, first], ""))
    window = OpenFocus()
    manager = window.source_manager
    warnings = []
    monkeypatch.setattr(source_manager, "show_warning_box", lambda *args: warnings.append(args[1:]))
    menu = window.ui_objs["menu_recent"]

    def open_recent(index):
        indexed = [action for action in menu.actions() if action.text().startswith(f"&{index + 1}  ")]
        indexed[0].trigger()

    window.show()
    try:
        dispatches = []
        with monkeypatch.context() as patch:
            patch.setattr(manager, "load_image_stack", lambda path: dispatches.append(("folder", path)))
            patch.setattr(manager, "load_video_stack", lambda path: dispatches.append(("video", path)))
            open_recent(1)
            open_recent(2)
        assert dispatches == [("folder", str(other_dir)), ("video", video)]

        window.ui_objs["action_open_frames"].trigger()
        assert wait_until(lambda: manager._load_worker is None)
        assert window.image_source_paths == [first, last]
        assert not warnings
        snapshot = settings_store.load_last_stack()
        settings.sync()
        settings_store.reset_settings_singleton()
        settings_store.load_window_settings(window)
        assert window.recent_files[1:] == [sibling, str(other_dir), video]
        window.rebuild_recent_menu()

        open_recent(1)
        assert wait_until(lambda: manager._load_worker is None)
        assert window.image_source_paths == [sibling]
        assert window.image_filenames == ["sibling.png"]
        monkeypatch.setattr(manager, "_choose_raw_import_mode", lambda *args, **kwargs: pytest.fail("Mode prompted on replay"))
        open_recent(1)
        assert wait_until(lambda: manager._load_worker is None)
        assert window.image_source_paths == [first, last]
        assert not warnings

        open_recent(1)
        assert wait_until(lambda: manager._load_worker is None)
        assert window.image_source_paths == [sibling]
        old_stack = window.raw_images
        os.remove(last)
        open_recent(1)
        assert manager._load_worker is None
        assert window.raw_images is old_stack
        assert warnings[-1] == (trans.t("msg_recent_missing_title"),
                                trans.t("msg_recent_frame_set_unavailable"), last)

        # An existing file can still fail to decode. A replay must never publish
        # the subset that happened to load or replace the recorded selection.
        with open(last, "wb") as broken:
            broken.write(b"invalid PNG data")
        open_recent(1)
        assert wait_until(lambda: manager._load_worker is None)
        assert window.raw_images is old_stack
        assert window.recent_files[1]["paths"] == [first, last]
        assert warnings[-1] == (trans.t("msg_load_failed"),
                                trans.t("msg_recent_frame_set_unavailable"), last)
        # Legacy entries should also survive a failed reopening.
        old_recent = list(window.recent_files)
        os.remove(last)
        os.rmdir(other_dir)
        monkeypatch.setattr("main.show_warning_box", lambda *args: warnings.append(args[1:]))
        open_recent(2)
        assert manager._load_worker is None
        assert window.raw_images is old_stack
        assert window.recent_files == old_recent
        settings_store.load_window_settings(window)
        assert window.recent_files == old_recent
        menu.actions()[-1].trigger()
        settings_store.load_window_settings(window)
        assert window.recent_files == []
        other_dir.mkdir()
        assert cv2.imwrite(last, np.zeros((24, 32, 3), dtype=np.uint8))
        settings_store.get_settings().setValue(settings_store.LAST_STACK_KEY, snapshot)
        window.load_scale_default = 1.0
        restore = window.ui_objs["action_restore_last_stack_now"]
        menu.aboutToShow.emit()
        assert restore.isEnabled() and not window.restore_last_stack
        restore.trigger()
        assert wait_until(lambda: manager._load_worker is None)
        assert window.image_source_paths == [first, last]
        assert window.current_scale_factor == 0.5

        manager.load_frame_files([first, last, first], linear_raw=False)
        assert wait_until(lambda: manager._load_worker is None)
        assert settings_store.load_last_stack()["paths"] == [first, last, first]
    finally:
        window._force_quit = True
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_wipe_widget_paint_and_interactions(qapp):
    from PyQt6.QtGui import QColor, QPixmap
    from widgets.wipe_compare import WipeCompareWidget

    widget = WipeCompareWidget()
    widget.resize(200, 100)

    left = QPixmap(120, 60)
    left.fill(QColor(200, 30, 30))
    right = QPixmap(120, 60)
    right.fill(QColor(30, 30, 200))
    widget.set_images(left, right, "A", "B")
    assert widget.has_images()

    widget.grab()  # must not raise

    # Divider drag: press on the divider (x=100 of a 200px widget), drag far
    # right; the ratio must clamp to 0.98
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtCore import QEvent
    press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(100, 50),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)
    widget.mousePressEvent(press)
    move = QMouseEvent(QEvent.Type.MouseMove, QPointF(500, 50),
                       Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier)
    widget.mouseMoveEvent(move)
    release = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(500, 50),
                          Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                          Qt.KeyboardModifier.NoModifier)
    widget.mouseReleaseEvent(release)
    assert widget._divider_ratio == pytest.approx(0.98)

    widget.reset_view()
    assert widget._divider_ratio == 0.5 and widget._zoom == 1.0
    widget.clear()
    assert not widget.has_images()


def test_every_language_defines_every_key(qapp):
    """Non-English packs must cover every English key, not fall back silently.

    The self-update strings added in v1.22-v1.24 shipped English-only, so
    zh/ja/es users saw raw buttons in the update dialog.
    """
    from locales import trans

    english = set(trans.translations['en'])
    assert english, "English translation table is empty"

    for lang, table in trans.translations.items():
        if lang == 'en':
            continue
        missing = english - set(table)
        assert not missing, f"{lang} is missing {len(missing)} keys: {sorted(missing)}"




# ---------------------------------------------------------------------------
# Controller regressions (release audit)
#
# ui.styles is imported first on purpose: dialogs <-> ui is a cycle that only
# resolves when the ui package is loaded before the dialogs package.
# ---------------------------------------------------------------------------
import ui.styles  # noqa: E402  (import order, see above)

from PyQt6.QtCore import QRectF  # noqa: E402
from PyQt6.QtGui import QAction  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QComboBox, QLabel, QListWidget, QPushButton, QRadioButton, QSlider, QWidget,
)

from locales import trans  # noqa: E402


class _RecordingBox:
    """Stands in for QMessageBox: records instead of blocking on exec()."""

    def __init__(self):
        self.warnings = []

    def warning(self, parent, title, text, *args, **kwargs):
        self.warnings.append((title, text))
        return 0


class _StubStatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, text, timeout=0):
        self.messages.append(str(text))

    def clearMessage(self):
        self.messages.append("")


class _StubOutputManager:
    def show_fusion_result(self):
        pass
    def display_specific_fusion_result(self, image):
        self.displayed_image = image
        return True


    def update_output_list_for_fusion(self, label, **metadata):
        pass

    def update_output_count(self):
        pass


class _FakeTransformManager:
    """Only what the source controller calls."""

    def __init__(self):
        self.invalidated = []
        self.reloaded = []

    def invalidate_processing_results(self, clear_output_view=False, preserve_outputs=False):
        self.invalidated.append((clear_output_view, preserve_outputs))

    def reload_image_stack(self, initial_index=0):
        self.reloaded.append(initial_index)

    def reset_roi_selection(self):
        pass


class _StubLabelManager:
    def __init__(self):
        self.resets = 0

    def reset_labels(self):
        self.resets += 1


def _source_window(filenames):
    from core.image_loader import ImageStackLoader

    class FakeWindow:
        def push_undo(self):
            pass

        def included_indices(self):
            return list(range(len(self.raw_images)))

        def effective_stack(self):
            imgs = self.raw_images
            return imgs, list(getattr(self, 'image_filenames', [])), list(range(len(imgs)))

        pass

    w = FakeWindow()
    w.image_loader = ImageStackLoader()
    w.file_list = QListWidget()
    for name in filenames:
        w.file_list.addItem(name)
    w.image_filenames = list(filenames)
    w.raw_images = []
    w.base_images = []
    w.image_source_paths = []
    w.current_display_index = 0
    w.current_scale_factor = 1.0
    w.current_folder_path = ""
    w.transform_manager = _FakeTransformManager()
    w.label_manager = _StubLabelManager()
    return w


def _render_window(frames):
    class FakeWindow:
        def push_undo(self):
            pass

        def included_indices(self):
            return list(range(len(self.raw_images)))

        def effective_stack(self):
            imgs = self.raw_images
            return imgs, list(getattr(self, 'image_filenames', [])), list(range(len(imgs)))

        pass

    w = FakeWindow()
    w.experimental_features = True
    w.raw_images = list(frames)
    w.base_images = list(frames)
    w.image_filenames = [f"f{i}.png" for i in range(len(frames))]
    w.image_source_paths = []
    # mirror the real window's per-frame exclusion API
    w.excluded_frames = set()

    def included_indices(self=None):
        excluded = w.excluded_frames
        return [i for i in range(len(w.raw_images)) if i not in excluded]

    def effective_stack(self=None):
        idx = included_indices()
        return w.raw_images, list(w.image_filenames), idx

    import types
    w.included_indices = types.MethodType(included_indices, w)
    w.effective_stack = types.MethodType(effective_stack, w)
    w.file_list = QListWidget()
    for name in w.image_filenames:
        w.file_list.addItem(name)
    w.aligned_images = []
    w.is_images_aligned = False
    w.last_alignment_options = None
    w.registration_results = []
    w.fusion_result = None
    w.current_result_index = -1
    w.roi_aligned_images = []
    w.roi_mode_active = False
    w.align_cache_enabled = True
    w.current_folder_path = os.path.join(tempfile.gettempdir(), "of-render-stack")
    w.current_scale_factor = 1.0
    w.reg_downscale_width = 1024
    w.thread_count = 2
    w.use_gpu = False
    w.tile_enabled = False
    w.wipe_active = False
    w.btn_render = QPushButton("Render")
    w.btn_reset = QPushButton("Reset")
    # 下拉单选的融合/对齐选择 + 统一读取助手（与真实窗口同契约）
    from ui.right_panel import fusion_items, alignment_items

    w.combo_fusion = QComboBox()
    for code, _key, _hint in fusion_items():
        w.combo_fusion.addItem(code, code)
    # These tests exercise the classical/AI-agnostic paths; pin a classical
    # method instead of relying on whichever entry the product defaults to.
    w.combo_fusion.setCurrentIndex(
        max(0, w.combo_fusion.findData("guided_filter")))
    w.combo_align = QComboBox()
    for code, _key, _hint in alignment_items():
        w.combo_align.addItem(code, code)
    # 桩默认 none（等价旧测试里三个对齐框全不勾），对齐路径走“无配准”分支
    w.combo_align.setCurrentIndex(
        max(0, w.combo_align.findData("none")))
    w.current_fusion_method = lambda: w.combo_fusion.currentData()
    w.current_alignment_method = lambda: w.combo_align.currentData()
    w.set_fusion_method = lambda code: w.combo_fusion.setCurrentIndex(
        max(0, w.combo_fusion.findData(code)))
    w.set_alignment_method = lambda code: w.combo_align.setCurrentIndex(
        max(0, w.combo_align.findData(code)))
    from core.algorithms import fusion_defaults, registration_defaults, get_fusion
    w.fusion_parameters_for = lambda method, depth=False: (
        {} if method == "none" else fusion_defaults(method, depth=depth))
    w.registration_parameters_for = lambda method: (
        {} if method == "none" else registration_defaults(method))
    w.brightness_option_for = lambda option, method=None: (
        (option == "exposure_match") if (method or w.current_fusion_method()) == "none"
        else getattr(get_fusion(method or w.current_fusion_method()),
                     "default_exposure_match" if option == "exposure_match"
                     else "default_base_correct"))
    w.fusion_parameter_panel = QWidget()
    w.registration_parameter_panel = QWidget()
    w.result_slider = QSlider()
    w.result_control_bar = QWidget()
    w.lbl_result_info = QLabel()
    w.add_label_action = QAction()
    w.output_list = QListWidget()
    w.lbl_result_img = _StubResultView()
    w.output_manager = _StubOutputManager()
    w.transform_manager = _FakeTransformManager()
    w.label_manager = _StubLabelManager()
    w.status = _StubStatusBar()
    w.views_shown = []
    w.statusBar = lambda: w.status
    w.update_result_view = lambda index: w.views_shown.append(index)
    return w


def _fake_worker_class():
    class FakeRenderWorker:
        """Stands in for RenderWorker: records the constructor, no thread."""

        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.is_cancelled = False
            self._running = True
            self.started = 0
            self.finished_signal = _StubSignal()
            self.error_signal = _StubSignal()
            self.progress_signal = _StubSignal()
            self.stage_signal = _StubSignal()
            self.cpu_fallback_signal = _StubSignal()

        def isRunning(self):
            return self._running

        def start(self):
            self.started += 1

    return FakeRenderWorker


class _StubSignal:
    def __init__(self):
        self.slot = None

    def connect(self, slot):
        self.slot = slot


def _patched_render_manager(monkeypatch, window, ai_available=False):
    """RenderManager with a scripted worker and no dialogs: returns (manager,
    the recorded save_aligned calls, the recorded worker stack)."""
    from controllers import render_manager as render_module
    from utils import align_cache
    from core import frame_storage

    # These unit tests exercise the render pipeline with a non-QObject window.
    # The asynchronous storage probe is covered by the preflight tests.
    monkeypatch.setattr(frame_storage, "automatic_preflight_may_block", lambda: False)

    monkeypatch.setattr(render_module, "RenderProcessWorker", _fake_worker_class())
    monkeypatch.setattr(render_module, "is_ai_fusion_available", lambda: ai_available)
    for name in ("show_message_box", "show_warning_box"):
        monkeypatch.setattr(render_module, name, lambda *a, **k: None)

    saved = []
    monkeypatch.setattr(
        align_cache, "save_aligned",
        lambda folder, names, images, options, width, scale, shape: saved.append(
            {"filenames": list(names), "images": images, "options": options, "shape": shape}))

    return render_module.RenderManager(window), saved

@pytest.mark.parametrize('history,operation', [
    ({'operation': 'flip', 'code': 1}, lambda image: cv2.flip(image, 1)),
    ({'operation': 'rotate', 'code': cv2.ROTATE_90_CLOCKWISE},
     lambda image: cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)),
    ({'operation': 'flat_field'}, lambda image: image // 2),
])
@pytest.mark.parametrize('mask,denoise', [('mask.png', False), ('', True)])
def test_sensor_cleanup_rejects_transformed_square_stack(qapp, monkeypatch, history, operation, mask, denoise):
    from controllers import render_manager as render_module
    from locales import trans

    original = np.zeros((16, 16, 3), np.uint8)
    original[2, 4] = 255
    window = _render_window([operation(original), operation(original)])
    window.source_transforms = [history]
    window.defect_mask_path = mask
    window.sensor_denoise = denoise
    manager, _ = _patched_render_manager(monkeypatch, window)
    warnings = []
    monkeypatch.setattr(render_module, 'show_warning_box', lambda *args: warnings.append(args))

    assert manager.start_render() == 'sensor_history_unsupported'
    assert warnings[0][2] == trans.t('sensor_history_unsupported')
    assert manager.worker is None
    assert window.btn_render.isEnabled() and window.combo_fusion.isEnabled()
    window.defect_mask_path = ''
    window.sensor_denoise = False
    assert manager.start_render() == 'started'


@pytest.mark.parametrize('history,roi', [(['modified pixels'], False), ([], True)])
def test_sensor_cleanup_rejection_restores_controls(qapp, monkeypatch, history, roi):
    from controllers import render_manager as render_module
    from locales import trans

    frames = [np.zeros((16, 16, 3), np.uint8) for _ in range(2)]
    window = _render_window(frames)
    window.unrecoverable_source_changes = history
    window.roi_mode_active = roi
    window.roi_aligned_images = frames if roi else []
    window.sensor_denoise = True
    manager, _ = _patched_render_manager(monkeypatch, window)
    manager._compare_mode = True
    manager._compare_queue = ['dct']
    window.btn_render.setEnabled(False)
    window.combo_fusion.setEnabled(False)
    warnings = []
    monkeypatch.setattr(render_module, 'show_warning_box', lambda *args: warnings.append(args))

    status = 'sensor_roi_unsupported' if roi else 'sensor_history_unsupported'
    assert manager.start_render() == status
    assert warnings[0][2] == trans.t(status)
    assert manager.worker is None and not manager._compare_mode
    assert window.btn_render.isEnabled() and window.combo_fusion.isEnabled()


def _finish_alignment(manager, window, stack):
    """Registration-only result: same count, different (aligned) frames."""
    processed = [frame + 7 for frame in stack]
    manager.on_render_finished(processed, None, True, 1.0, 0.0, "CPU")
    return processed


@pytest.mark.parametrize('reference, expected_reference', [(1, None), (3, 2)])
def test_deleting_a_middle_frame_keeps_names_aligned_with_images(
        qapp, reference, expected_reference):
    """_build_load_options aliased the name list into the frame list and reset
    scale_factor to 1.0, so one delete dropped two frames and desynced names
    from images."""
    from controllers.source_manager import SourceManager

    folder = os.path.join(tempfile.gettempdir(), "of-stack")
    names = ["f0.png", "f1.png", "f2.png", "f3.png"]
    frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(4)]

    w = _source_window(names)
    w.image_loader.source_exifs = (b"exif0", b"exif1", b"exif2", b"exif3")
    sm = SourceManager(w)
    sm._load_source = (folder, None, None)
    sm._apply_load_options(sm._build_load_options(frames, names, 0.5))

    assert w.current_scale_factor == 0.5
    assert w.raw_images is not w.base_images
    assert [id(x) for x in w.raw_images] == [id(x) for x in w.base_images]
    assert w.image_source_paths == [os.path.join(folder, n) for n in names]
    assert w.image_source_exifs == [b"exif0", b"exif1", b"exif2", b"exif3"]
    w.excluded_frames = {1, 2}
    w.exposure_reference_index = reference
    strokes = ((False, 0.1, 1.0, ((0.3, 0.4),)),)
    w.fusion_masks = {1: strokes, 3: strokes}

    sm.delete_source_image(w.file_list.item(1))  # delete a middle frame

    assert w.image_filenames == ["f0.png", "f2.png", "f3.png"]
    assert [int(img[0, 0, 0]) for img in w.raw_images] == [0, 2, 3]
    assert [int(img[0, 0, 0]) for img in w.base_images] == [0, 2, 3]
    assert w.image_source_paths == [os.path.join(folder, n)
                                    for n in ("f0.png", "f2.png", "f3.png")]
    assert w.image_source_exifs == [b"exif0", b"exif2", b"exif3"]
    assert w.excluded_frames == {1}
    assert w.exposure_reference_index == expected_reference
    assert w.fusion_masks == {2: strokes}
    assert w.transform_manager.reloaded[-1] == 1
    assert len(w.image_filenames) == len(w.raw_images) == len(w.base_images)


def test_quick_preview_render_does_not_publish_its_draft(qapp, monkeypatch):
    frames = [np.zeros((60, 1400, 3), dtype=np.uint8) + i for i in range(3)]
    w = _render_window(frames)
    rm, saved = _patched_render_manager(monkeypatch, w)
    rm.start_render(preview=True)

    _finish_alignment(rm, w, rm.worker.args[0])

    assert w.aligned_images == []
    assert w.is_images_aligned is False
    assert saved == []
    assert rm._preview_mode is False


def test_render_request_captures_sharpening_settings(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), np.uint8) for _ in range(2)]
    window = _render_window(frames)
    window.sharpen_output = True
    window.sharpen_strength = 150
    manager, _ = _patched_render_manager(monkeypatch, window)
    assert manager.start_render() == 'started'
    assert manager.worker.kwargs['sharpen_output'] is True
    assert manager.worker.kwargs['sharpen_strength'] == 150
    context = manager._render_context
    assert context['parameters']['sharpen_strength'] == 150
    window.sharpen_strength = 65
    assert manager._stack_changed_since(context)
    manager.on_render_error('CANCELLED: test')


def test_reused_alignment_preview_displays_and_owns_draft(qapp, monkeypatch):
    from core.render_context import RegistrationDetails, RegistrationDispatch

    frames = [np.full((60, 140, 3), i, np.uint8) for i in range(2)]
    window = _render_window(frames)
    window.set_fusion_method("none")
    window.set_alignment_method("ecc")
    manager, _ = _patched_render_manager(monkeypatch, window)
    finished = []
    manager.signals.render_finished.connect(finished.append)
    assert manager.start_render() == "started"
    dispatch = (RegistrationDispatch('ecc', 'CPU', 'CPU'),)
    manager.worker.registration_details = RegistrationDetails(dispatch)
    aligned = _finish_alignment(manager, window, manager.worker.args[0])
    window.output_list.addItem("old output")
    window.output_list.setCurrentRow(0)
    assert manager.start_render(preview=True) == "started"
    assert manager._render_context["aligned"]
    assert manager.worker.kwargs["alignment"] == "none"
    draft = [image[::2, ::2].copy() for image in aligned]
    manager.on_render_finished(draft, None, False, 0.0, 0.0, "CPU")
    assert finished == [True, False]
    assert manager.last_state == "done"
    assert manager.last_result["preview"] and manager.last_result["registration_performed"]
    assert window.preview_result["kind"] == "registration"
    assert window.alignment_registration_dispatch == dispatch
    assert trans.t('output_registration_reuse_session') in window.status.messages[-1]
    assert trans.t('output_registration_original_device').format('CPU') in window.status.messages[-1]
    assert window.preview_result["image"] is draft[0]
    assert window.output_list.currentItem() is None
    assert window.aligned_images is aligned



@pytest.mark.parametrize("stale", [False, True])
def test_context_copy_delays_publication_and_honors_cancel(qapp, monkeypatch, stale):
    from core import workers
    frames = [np.zeros((30, 40, 3), np.uint8) for _ in range(2)]
    window = _render_window(frames)
    manager, _ = _patched_render_manager(monkeypatch, window)
    assert manager.start_render() == "started"
    manager._render_context.update(roi=True, roi_rect=(1, 2, 10, 10), roi_mode="crop")
    class ContextWorker:
        def __init__(self, *args, **kwargs):
            self.ready, self.failed, self.finished = _StubSignal(), _StubSignal(), _StubSignal()
            self.is_cancelled = False
        def start(self):
            pass
        def cancel(self):
            self.is_cancelled = True
        def deleteLater(self):
            pass
    monkeypatch.setattr(workers, "RenderContextWorker", ContextWorker)
    manager.on_render_finished(frames, np.zeros((10, 10, 3), np.uint8), False, 0, 1, "CPU")
    context_worker = manager.context_worker
    assert context_worker is not None and window.output_list.count() == 0
    if stale:
        window.source_revision = getattr(window, "source_revision", 0) + 1
    else:
        context_worker.cancel()
        manager.refresh_action_labels()
        assert not window.btn_render.isEnabled()
        assert window.btn_render.text() == trans.t('depth_cancelling')
    context_worker.ready.slot(object())
    assert manager.last_state == ("discarded" if stale else "cancelled")
    assert window.output_list.count() == 0
    context_worker.finished.slot()


def test_cancel_pending_start_prevents_worker_dispatch(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), np.uint8) for _ in range(2)]
    window = _render_window(frames)
    manager, _ = _patched_render_manager(monkeypatch, window)
    monkeypatch.setattr(manager, "_ai_confirmation_needed", lambda *args: True)
    def confirm(*args):
        manager.cancel_pending_start()
        return True
    monkeypatch.setattr(manager, "_confirm_cpu_ai_render", confirm)
    assert manager.start_render() == "cancelled"
    assert manager.last_state == "cancelled" and manager.worker is None

def test_alignment_published_when_the_stack_is_untouched(qapp, monkeypatch):
    """Align-only publishes one in-memory stack without a duplicate disk cache."""
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) + i for i in range(3)]
    w = _render_window(frames)
    rm, saved = _patched_render_manager(monkeypatch, w)
    rm.start_render()

    handed = rm.worker.args[0]
    assert handed is w.raw_images

    processed = _finish_alignment(rm, w, handed)

    assert w.aligned_images == processed
    assert w.is_images_aligned is True
    assert w.last_alignment_options == ((), {})
    assert saved == []


def test_alignment_dropped_when_a_frame_is_deleted_mid_render(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) + i for i in range(3)]
    w = _render_window(frames)
    rm, saved = _patched_render_manager(monkeypatch, w)
    assert rm.start_render() == 'started'
    handed = tuple(rm.worker.args[0])
    assert len(handed) == 3

    from controllers.source_manager import SourceManager
    SourceManager(w).delete_source_image(w.file_list.item(1))
    assert len(w.raw_images) == 2
    assert w.image_filenames == ['f0.png', 'f2.png']
    assert w.transform_manager.reloaded[-1] == 1

    _finish_alignment(rm, w, handed)  # the worker still returns 3 frames

    assert rm.last_state == 'discarded'
    assert w.status.messages[-1] == trans.t('msg_render_stack_changed')
    assert w.aligned_images == []
    assert w.is_images_aligned is False
    assert saved == []


def test_render_started_while_a_render_runs_cancels_it(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(2)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)
    rm.start_render()
    first = rm.worker
    # The thread may already have exited while its terminal signal is queued.
    monkeypatch.setattr(first, 'isRunning', lambda: False)

    rm.start_render()  # a second click while the first is running cancels it

    assert first.is_cancelled is True
    assert rm.worker is first          # and starts no second thread
    assert w.btn_render.text() == trans.t("depth_cancelling")
    rm.refresh_action_labels()
    assert not w.btn_render.isEnabled()
    assert w.btn_render.text() == trans.t('depth_cancelling')


def test_cancelled_render_clears_preview_mode(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(2)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)
    rm.start_render(preview=True)

    rm.on_render_error("CANCELLED: user requested")

    assert rm._preview_mode is False
    assert rm._render_context is None
    assert rm.worker is None
    assert w.btn_render.isEnabled()
    assert w.status.messages[-1] == trans.t("msg_render_cancelled")


def test_render_all_queues_only_stable_methods_without_opt_in(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(3)]
    window = _render_window(frames)
    window.experimental_features = False
    window.set_alignment_method('ecc')
    manager, _ = _patched_render_manager(monkeypatch, window, ai_available=True)
    started = []

    def start_render(*, force_algorithm):
        started.append(force_algorithm)
        return 'started'

    monkeypatch.setattr(manager, 'start_render', start_render)
    manager.start_compare_all()
    assert started == ['openfocus_a']
    assert manager._compare_queue == [
        'openfocus_b', 'guided_filter', 'gfgfgf', 'openfocus_c', 'dct', 'dtcwt'
    ]


def test_compare_all_second_click_cancels_the_run(qapp, monkeypatch):
    """The compare button stayed enabled while btn_render (the only cancel
    affordance) was disabled, so a compare-all could not be stopped."""
    from ui.status_bar import WorkspaceStatusBar
    from ui import algorithm_combo

    monkeypatch.setattr(algorithm_combo, '_package_available', lambda name: name != 'dtcwt')
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(3)]
    w = _render_window(frames)
    w.status = WorkspaceStatusBar()
    rm, _saved = _patched_render_manager(monkeypatch, w)

    rm.start_compare_all()
    assert rm._compare_mode is True
    assert rm._compare_queue == ['openfocus_b', 'guided_filter', 'gfgfgf', 'openfocus_c', 'dct']
    assert rm._compare_current == "openfocus_a"
    assert not w.btn_render.isEnabled()
    assert not w.combo_align.isEnabled()

    running = rm.worker
    rm.start_compare_all()  # second click cancels

    assert rm._compare_mode is False
    assert rm._compare_queue == []
    assert rm._compare_current is None
    assert running.is_cancelled is True
    assert rm._status_bar_label.text() == trans.t('depth_cancelling')
    assert w.status.currentMessage() != trans.t('depth_cancelling')
    w.status.deleteLater()


def test_compare_all_cancel_between_renders_unlocks_the_ui(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(3)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)
    rm.start_compare_all()
    rm.worker._running = False
    rm.on_render_error('This comparison method is unavailable')
    assert rm.worker is None and rm._compare_chain_timer.isActive()

    rm.start_compare_all()

    assert rm._compare_queue == [] and rm._compare_mode is False
    assert w.btn_render.isEnabled()
    assert w.combo_align.isEnabled() and w.fusion_parameter_panel.isEnabled()


def test_compare_button_is_the_cancel_affordance_and_restores(qapp, monkeypatch):
    """A running comparison's only stop control is Compare-all.

    It used to keep saying "Render all methods…" while the disabled Render
    button was relabelled "Cancel render": neither button told the truth.
    """
    from PyQt6.QtWidgets import QPushButton
    from locales import trans

    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(3)]
    w = _render_window(frames)
    w.btn_compare_all = QPushButton(trans.t('btn_compare_all'))
    rm, _saved = _patched_render_manager(monkeypatch, w)

    rm.start_compare_all()
    assert rm._compare_mode is True
    assert w.btn_compare_all.isEnabled()
    assert w.btn_compare_all.text() == trans.t('compare_cancel')
    assert w.btn_compare_all.toolTip() == trans.t('btn_cancel_render')
    assert not w.btn_render.isEnabled()
    assert w.btn_render.text() == trans.t('btn_render_processing')

    running = rm.worker
    rm.start_compare_all()  # cancel while the first method renders
    assert running.is_cancelled is True
    assert not w.btn_compare_all.isEnabled()
    assert w.btn_compare_all.text() == trans.t('depth_cancelling')
    assert not w.btn_render.isEnabled()
    assert w.btn_render.text() == trans.t('depth_cancelling')

    rm.on_render_error("CANCELLED: user requested")

    assert rm._compare_cancelling is False
    assert w.btn_compare_all.isEnabled()
    assert w.btn_compare_all.text() == trans.t('btn_compare_all')
    assert w.btn_render.isEnabled()
    assert w.btn_render.text() == trans.t('btn_render')


def test_compare_all_is_disabled_during_a_single_render(qapp, monkeypatch):
    """Clicking Compare-all during an ordinary render used to return silently."""
    from PyQt6.QtWidgets import QPushButton
    from locales import trans

    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(3)]
    w = _render_window(frames)
    w.btn_compare_all = QPushButton(trans.t('btn_compare_all'))
    rm, _saved = _patched_render_manager(monkeypatch, w)

    rm.start_render()
    assert not w.btn_compare_all.isEnabled()
    assert w.btn_render.isEnabled()
    assert w.btn_render.text() == trans.t('btn_cancel_render')

    rm.on_render_error("CANCELLED: user requested")
    assert w.btn_compare_all.isEnabled()
    assert w.btn_compare_all.text() == trans.t('btn_compare_all')
    assert w.btn_render.text() == trans.t('btn_render')


def test_roi_reset_clears_rect_button_and_state(qapp):
    """The half-reset dropped roi_aligned_images but kept the rectangle, so the
    next render cropped the new stack with the previous stack's ROI."""
    from controllers.transform_manager import TransformManager

    class FakeWindow:
        def push_undo(self):
            pass

        def included_indices(self):
            return list(range(len(self.raw_images)))

        def effective_stack(self):
            imgs = self.raw_images
            return imgs, list(getattr(self, 'image_filenames', [])), list(range(len(imgs)))

        pass

    w = FakeWindow()
    w.roi_aligned_images = [np.zeros((8, 8, 3), dtype=np.uint8)]
    w.roi_aligned_raw_count = 3
    w.roi_mode_active = True
    w.lbl_result_img = _StubResultView()
    w.lbl_result_img.roi_mode = True
    w.lbl_result_img.set_roi_rect(QRectF(1, 1, 4, 4))
    w.btn_preview_roi = QPushButton("ROI")
    w.btn_preview_roi.setCheckable(True)
    w.btn_preview_roi.setChecked(True)
    toggled = []
    w.btn_preview_roi.toggled.connect(toggled.append)

    tm = TransformManager(w)
    tm.reset_roi_selection()

    assert w.roi_aligned_images == []
    assert w.roi_aligned_raw_count == 0
    assert w.roi_mode_active is False
    assert w.lbl_result_img.roi_mode is False
    assert w.lbl_result_img.get_roi_rect() is None
    assert w.btn_preview_roi.isChecked() is False
    assert toggled == []  # signals blocked: no re-entry into the ROI handler

    tm.reset_roi_selection()  # idempotent: called on every stack mutation
    assert w.roi_aligned_images == [] and toggled == []


class _StubResultView:
    """What the ROI code of TransformManager / RenderManager expects."""

    def __init__(self):
        self._roi_rect = None
        self.roi_mode = False
        self.pixmaps = []
        self.cleared = 0

    def get_roi_rect(self):
        return self._roi_rect

    def set_roi_rect(self, rect):
        self._roi_rect = rect

    def set_display_pixmap(self, pixmap):
        self.pixmaps.append(pixmap)

    def clear(self):
        self.cleared += 1
        self.pixmaps = []


def test_sharpness_curve_follows_the_applied_theme(qapp, monkeypatch):
    """The dark theme is a QSS skin: palette-based detection reported light and
    drew light grey text on a dark background."""
    from ui import styles
    from widgets.sharpness_curve import SharpnessCurveWidget

    curve = SharpnessCurveWidget()
    curve.resize(200, 40)
    # The trap this test exists for: under the dark QSS the palette still says light
    assert curve.palette().color(curve.backgroundRole()).lightness() > 128

    monkeypatch.setattr(styles, "CURRENT_THEME", "dark", raising=False)
    dark = curve._theme_colors()
    monkeypatch.setattr(styles, "CURRENT_THEME", "light", raising=False)
    light = curve._theme_colors()

    assert light[2] != dark[2]
    assert dark[2].lightness() > light[2].lightness()  # text brighter on dark
    assert dark[0].lightness() > light[0].lightness()  # curve stays visible
    assert dark[3].lightness() > light[3].lightness()  # out-of-focus marker stays visible
    assert dark[3].name().lower() != styles.palette("dark")["danger"].lower()
    assert light[3].name().lower() != styles.palette("light")["danger"].lower()
    # the axis keeps the opposite sense: a faint grey rule on white, a mid
    # grey one on the dark background
    assert light[1].lightness() > dark[1].lightness()

    for theme in ("dark", "light"):
        monkeypatch.setattr(styles, "CURRENT_THEME", theme, raising=False)
        curve.set_data([1.0, 0.9, 0.2, 0.8])
        curve.grab()  # must paint in both themes


def test_batch_dialog_checks_the_output_target_before_starting(qapp, monkeypatch, tmp_path):
    """An unwritable target used to fail inside the worker, after the dialog
    had already closed."""
    import PyQt6.QtWidgets as qt_widgets
    from dialogs.batch import BatchProcessingDialog

    box = _RecordingBox()
    monkeypatch.setattr(qt_widgets, "QMessageBox", box)

    stack = tmp_path / "stack"
    stack.mkdir()
    src = tmp_path / "src"
    src.mkdir()
    import cv2
    for i in range(3):
        assert cv2.imwrite(str(src / f"f{i}.png"), np.zeros((20, 20, 3), np.uint8))

    dlg = BatchProcessingDialog()
    dlg.rb_multiple_folders.setChecked(True)
    dlg.folder_paths = [str(src)]
    dlg.rb_subfolder.setChecked(True)
    dlg.subfolder_name.setText("")

    dlg.start_batch_processing()
    assert box.warnings, "a blank subfolder name must be rejected"
    assert dlg.result() != 1

    dlg.subfolder_name.setText("OpenFocus_Output")
    dlg.folder_paths = [str(tmp_path / "deleted")]
    dlg.start_batch_processing()
    assert len(box.warnings) == 2, "a missing source folder must be rejected"

    dlg.folder_paths = [str(src)]
    dlg.rb_custom_folder.setChecked(True)
    dlg.custom_folder_path.setText(str(tmp_path / "nowhere" / "out"))
    dlg.start_batch_processing()
    assert len(box.warnings) == 3, "a custom path under a missing parent must be rejected"

    dlg.custom_folder_path.setText(str(tmp_path / "out"))
    dlg.start_batch_processing()
    assert len(box.warnings) == 3, "a writable custom target must start"
    assert dlg.result() == 1


class _StubResizeDialog:
    """Stands in for DownsampleDialog and records what it was offered."""

    def __init__(self, chosen):
        self.chosen = chosen
        self.offered = []

    def __call__(self, parent=None, initial_scale=1.0, max_scale=1.0, **kwargs):
        self.offered.append((initial_scale, max_scale))
        dialog = self

        def exec():
            return 1

        dialog.exec = exec
        dialog.get_scale_factor = lambda: self.chosen
        return dialog


def _resize_window(base_shape, base_scale, current_scale):
    class FakeWindow:
        def push_undo(self):
            pass

        def included_indices(self):
            return list(range(len(self.raw_images)))

        def effective_stack(self):
            imgs = self.raw_images
            return imgs, list(getattr(self, 'image_filenames', [])), list(range(len(imgs)))

        pass

    w = FakeWindow()
    w.base_images = [np.zeros(base_shape, dtype=np.uint8) for _ in range(3)]
    for i, img in enumerate(w.base_images):
        img[:, :] = i
    w.raw_images = [cv2.resize(img, (base_shape[1] // 2, base_shape[0] // 2),
                               interpolation=cv2.INTER_AREA) for img in w.base_images]
    w.base_scale_factor = base_scale
    w.current_scale_factor = current_scale
    w.image_filenames = ["f0.png", "f1.png", "f2.png"]
    w.reload_calls = 0
    from controllers.transform_manager import TransformManager
    w.transform_manager = TransformManager(w)
    w.transform_manager._invalidate_processing_results = lambda **kw: None
    def reload_stack(*args, **kwargs):
        w.reload_calls += 1
        w.reloaded_index = kwargs.get("initial_index")
        return True
    w.transform_manager.reload_image_stack = reload_stack
    return w


def test_resizing_starts_from_the_loaded_base_and_cannot_exceed_it(qapp, monkeypatch):
    """The old code sized and resized from the *current* frames, so a stack
    loaded at 50% and reduced to 25% ended up at 12.5% of the original, and
    asking for 100% silently kept the 50% decode while reporting 100%."""
    from controllers import transform_manager as tm

    # originals were 400x200; base_images hold the 50% decode (200x100)
    w = _resize_window((100, 200, 3), 0.5, 0.5)
    stub = _StubResizeDialog(0.25)
    monkeypatch.setattr(tm, "DownsampleDialog", stub)
    monkeypatch.setattr(tm, "show_success_box", lambda *a, **kw: None)

    w.transform_manager.resize_all_images()

    assert stub.offered == [(0.5, 0.5)], "dialog must offer the base scale as its ceiling"
    assert [img.shape[:2] for img in w.raw_images] == [(50, 100)] * 3
    assert w.current_scale_factor == 0.25
    assert w.reload_calls == 1

    # asking for the ceiling must hand back the base frames, not an upscale
    w2 = _resize_window((100, 200, 3), 0.5, 0.25)
    stub2 = _StubResizeDialog(0.5)
    monkeypatch.setattr(tm, "DownsampleDialog", stub2)
    w2.transform_manager.resize_all_images()
    assert [img.shape[:2] for img in w2.raw_images] == [(100, 200)] * 3
    assert [int(img[0, 0, 0]) for img in w2.raw_images] == [0, 1, 2]


def test_resize_applies_preset_near_base_scale(qapp, monkeypatch):
    from controllers import transform_manager as tm

    window = _resize_window((16, 2049, 3), 1.0, 1.0)
    window.raw_images = list(window.base_images)
    monkeypatch.setattr(tm, 'DownsampleDialog', _StubResizeDialog(2048 / 2049))
    messages = []
    monkeypatch.setattr(tm, 'show_success_box', lambda *args, **kwargs: messages.append(args))
    window.transform_manager.resize_all_images()
    assert all(image.shape[1] == 2048 for image in window.raw_images)
    assert window.current_scale_factor == 2048 / 2049
    assert '99.951196' in messages[0][2]


@pytest.mark.parametrize("operation", ["rotate", "flip"])
@pytest.mark.parametrize("failure_call", [1, 3, 4, 6])
def test_geometry_transform_staging_failure_is_atomic(monkeypatch, operation, failure_call):
    from controllers import transform_manager as tm
    window = _resize_window((8, 12, 3), 1.0, 1.0)
    raw, base = window.raw_images, window.base_images
    window.source_transforms = []
    window.current_display_index = 2
    window.dirty = False
    window.redo = ["previous"]
    window.push_undo = lambda: (setattr(window, "dirty", True), window.redo.clear())
    calls = []
    def transform(image, *args, **kwargs):
        calls.append(image)
        if len(calls) == failure_call:
            raise OSError("scratch unavailable")
        return image.copy()
    errors = []
    monkeypatch.setattr(tm, "transform_frame", transform)
    monkeypatch.setattr(tm, "show_error_box", lambda *args: errors.append(args))
    getattr(window.transform_manager, operation + "_stack")(0)
    assert window.raw_images is raw and window.base_images is base
    assert window.source_transforms == [] and not window.dirty
    assert window.redo == ["previous"] and window.reload_calls == 0
    assert errors and "scratch unavailable" in errors[0][-1]


def test_resize_failure_preserves_undo_and_view(monkeypatch):
    from controllers import transform_manager as tm
    window = _resize_window((8, 12, 3), 1.0, 1.0)
    raw = window.raw_images
    window.current_display_index, window.current_img_index = 2, 0
    window.dirty, window.redo = False, ["previous"]
    window.push_undo = lambda: (setattr(window, "dirty", True), window.redo.clear())
    monkeypatch.setattr(tm, "DownsampleDialog", _StubResizeDialog(0.5))
    monkeypatch.setattr(tm, "transform_frame", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(tm, "show_error_box", lambda *a: None)
    window.transform_manager.resize_all_images()
    assert window.raw_images is raw and not window.dirty and window.redo == ["previous"]
    assert window.reload_calls == 0


def test_resize_preserves_displayed_index(monkeypatch):
    from controllers import transform_manager as tm
    window = _resize_window((8, 12, 3), 1.0, 1.0)
    window.current_display_index, window.current_img_index = 2, 0
    monkeypatch.setattr(tm, "DownsampleDialog", _StubResizeDialog(0.5))
    monkeypatch.setattr(tm, "show_success_box", lambda *a: None)
    window.transform_manager.resize_all_images()
    assert window.reloaded_index == 2

def test_downsample_dialog_respects_max_scale(qapp):
    from dialogs.settings import DownsampleDialog

    dlg = DownsampleDialog(initial_scale=0.25, max_scale=0.5)
    assert dlg.slider.maximum() == 50
    assert dlg.spinbox.maximum() == 50
    assert dlg.get_scale_factor() == 0.25

    over = DownsampleDialog(initial_scale=0.9, max_scale=0.4)
    assert over.get_scale_factor() == 0.4


def test_algorithm_parameters_survive_method_switches(qapp):
    """Editing one method cannot change another method's render parameters."""
    from types import SimpleNamespace, MethodType
    from main import OpenFocus
    from ui.algorithm_parameters import AlgorithmParameterPanel

    host = SimpleNamespace(method="guided_filter", _fusion_parameters_by_method={})
    host.current_fusion_method = lambda: host.method
    host.persist_settings = lambda: None
    host._mark_project_setting_changed = lambda: None
    host._sync_brightness_checkboxes = lambda *_: None
    host.fusion_parameter_panel = AlgorithmParameterPanel()
    for name in ("fusion_parameters_for", "set_fusion_parameters",
                 "_set_fusion_option_available", "refresh_algorithm_parameters"):
        setattr(host, name, MethodType(getattr(OpenFocus, name), host))
    host.fusion_parameter_panel.valuesChanged.connect(
        lambda values: host.set_fusion_parameters(host.method, values))
    host.refresh_algorithm_parameters()
    host.fusion_parameter_panel.editors["kernel_size"].setValue(21)
    host.method = "dct"
    host.refresh_algorithm_parameters()
    host.fusion_parameter_panel.editors["kernel_size"].setValue(9)
    host.method = "guided_filter"
    host.refresh_algorithm_parameters()
    assert host.fusion_parameter_panel.values()["kernel_size"] == 21
    assert host.fusion_parameters_for("dct")["kernel_size"] == 9
    host.fusion_parameter_panel.deleteLater()


def test_load_scale_prompt_can_be_skipped(monkeypatch):
    """'Don't ask again' stores the scale and later imports skip the prompt."""
    import controllers.source_manager as sm_mod

    shown = []

    class Dlg:
        def __init__(self, *a, **k):
            shown.append(k.get("show_dont_ask"))

        def exec(self):
            return True

        def get_scale_factor(self):
            return 0.5

        def dont_ask_again(self):
            return True

    monkeypatch.setattr(sm_mod, "DownsampleDialog", Dlg)

    class Win:
        current_scale_factor = 1.0
        ui_objs = {}
        persisted = 0

        def persist_settings(self):
            Win.persisted += 1

    mgr = sm_mod.SourceManager.__new__(sm_mod.SourceManager)
    mgr.window = Win()
    assert mgr._ask_load_scale() == 0.5
    assert shown == [True]
    assert mgr.window.ask_load_scale is False and Win.persisted == 1
    assert mgr._ask_load_scale() == 0.5
    assert len(shown) == 1, "second import must not prompt"

def test_last_confirmed_import_scale_is_used_when_prompt_is_disabled(monkeypatch):
    from types import SimpleNamespace

    import controllers.source_manager as sm_mod

    class Dialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return True

        def get_scale_factor(self):
            return 0.75

        def dont_ask_again(self):
            return False

    monkeypatch.setattr(sm_mod, "DownsampleDialog", Dialog)
    window = SimpleNamespace(ask_load_scale=True, load_scale_default=0.25,
                             current_scale_factor=1.0, persist_settings=lambda: None)
    manager = sm_mod.SourceManager.__new__(sm_mod.SourceManager)
    manager.window = window
    assert manager._ask_load_scale() == 0.75
    window.ask_load_scale = False
    assert manager._ask_load_scale() == 0.75



def test_new_output_is_the_only_selected_item(qapp):
    from PyQt6.QtWidgets import QAbstractItemView, QLabel, QListWidget
    from controllers.output_manager import OutputManager

    class W:
        pass

    w = W()
    w.output_list = QListWidget()
    w.output_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    w.output_label = QLabel()
    w.fusion_results = []
    w.fusion_result = None

    mgr = OutputManager(w)
    mgr.update_output_list_for_fusion("first")
    mgr.update_output_list_for_fusion("second")
    assert len(w.output_list.selectedItems()) == 1
    assert w.output_list.currentRow() == 0


def test_stack_change_during_compare_unlocks_controls(qapp, monkeypatch):
    """A discarded compare render used to leave _compare_mode/queue intact:
    the render button stayed disabled with a stale "-1/0" progress label and
    no next method was ever chained."""
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) + i for i in range(2)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)

    rm._compare_mode = True
    rm._compare_total = 3
    rm._compare_queue = ["dct", "dtcwt"]
    rm._compare_current = "dct"
    # source_ref differs -> the finished result belongs to another stack
    rm._render_context = {
        "source": list(w.raw_images),
        "source_ref": object(),
        "alignment_options": (),
        "preview": False,
        "roi": False,
        "filenames": list(w.image_filenames),
        "included": [0, 1],
    }
    w.btn_render.setEnabled(False)

    rm.on_render_finished([], None, False, 0.0, 0.0, "CPU")

    assert rm._compare_mode is False
    assert rm._compare_queue == []
    assert rm._compare_current is None
    assert rm.worker is None
    assert w.btn_render.isEnabled()
    assert "处理中" not in w.btn_render.text()


def test_output_history_is_capped(qapp):
    from PyQt6.QtWidgets import QLabel, QListWidget
    from controllers.output_manager import OutputManager

    class W:
        pass

    w = W()
    w.output_list = QListWidget()
    w.output_label = QLabel()
    w.fusion_results = []
    w.fusion_result = None

    mgr = OutputManager(w)
    mgr.MAX_HISTORY = 3
    for i in range(6):
        w.fusion_result = np.full((4, 4, 3), i, np.uint8)
        mgr.update_output_list_for_fusion(f"output {i}")

    assert len(w.fusion_results) == 3
    assert w.output_list.count() == 3


def test_keyboard_output_navigation_shows_the_selected_result(qapp):
    """Up/Down changes the current row without a click; the result view must
    follow it instead of keeping the previously clicked output."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QLabel, QListWidget, QSlider
    from controllers.output_manager import OutputManager

    shown = []

    class ResultView:
        def set_display_pixmap(self, pixmap):
            pass

        def setText(self, text):
            pass

        def clear(self):
            pass

        def width(self):
            return 100

        def height(self):
            return 100

    class W:
        pass

    w = W()
    w.output_list = QListWidget()
    w.output_label = QLabel()
    w.result_slider = QSlider()
    w.result_control_bar = QLabel()
    w.lbl_result_img = ResultView()
    w.fusion_results = []
    w.fusion_result = None
    w.registration_results = []
    w.current_result_index = 0
    w.wipe_active = False
    w.refresh_annotation_views = lambda: None

    mgr = OutputManager(w)
    w.output_manager = mgr

    def track(image):
        shown.append(int(image[0, 0, 0]))
        return True

    mgr.display_specific_fusion_result = track
    w.output_list.currentRowChanged.connect(mgr.display_current_output_row)
    for value in (10, 20, 30):
        w.fusion_result = np.full((4, 4, 3), value, np.uint8)
        mgr.update_output_list_for_fusion(f"output {value}")
    w.output_list.setCurrentRow(0)
    shown.clear()
    w.output_list.setFocus()
    QTest.keyClick(w.output_list, Qt.Key.Key_Down)
    qapp.processEvents()
    assert w.output_list.currentRow() == 1
    assert shown == [20]
    QTest.keyClick(w.output_list, Qt.Key.Key_Up)
    qapp.processEvents()
    assert w.output_list.currentRow() == 0
    assert shown == [20, 30]


def test_undo_snapshot_keeps_references_and_restores_scale(qapp):
    """Snapshots used to copy every frame twice (raw + base); they now hold
    references because mutations replace arrays. Resize must undo its scale
    factor too, or the Resize dialog opens with the wrong percentage."""
    import main as main_module

    class W:
        _capture_scalebar_state = main_module.OpenFocus._capture_scalebar_state
        _mark_project_dirty = main_module.OpenFocus._mark_project_dirty

        def _update_project_title(self):
            pass

        def _capture_parameter_state(self):
            return {}

    w = W()
    img = np.zeros((4, 4, 3), np.uint8)
    w.raw_images = [img]
    w.image_filenames = ["a.png"]
    w.image_source_paths = []
    w.base_images = [img]
    w.excluded_frames = {1}
    w.current_img_index = 0
    w.current_scale_factor = 0.5
    w.base_scale_factor = 1.0
    w.transform_manager = _FakeTransformManager()
    w._project_dirty = False

    state = main_module.OpenFocus._capture_stack_state(w)
    assert state["raw"][0] is img, "snapshot must not duplicate pixels"

    w.raw_images = [np.ones((4, 4, 3), np.uint8)]
    main_module.OpenFocus._restore_stack_state(w, state)

    assert w.raw_images[0] is img
    assert w.current_scale_factor == 0.5
    assert w.base_scale_factor == 1.0
    assert w.excluded_frames == {1}
    assert w._project_dirty


def test_shutdown_worker_never_terminates(monkeypatch):
    import main as main_module

    class Worker:
        def __init__(self):
            self.cancelled = False
            self.terminated = False

        def cancel(self):
            self.cancelled = True

        def isRunning(self):
            return True

        def quit(self):
            pass

        def wait(self, _ms):
            return False

        def terminate(self):
            self.terminated = True

    worker = Worker()
    orphan = []
    monkeypatch.setattr(main_module, "_ORPHAN_THREADS", orphan)
    main_module._shutdown_worker(worker, timeout_ms=0)

    assert worker.cancelled
    assert worker.terminated is False
    assert orphan == [worker]


def _retouch_shutdown_window(monkeypatch, force):
    """Exercise the real closeEvent without starting unrelated app services."""
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QMainWindow
    import main as main_module
    from utils import recovery

    calls = {"output": 0, "project": 0, "shutdown": 0, "closed": []}

    def record(name):
        calls[name] += 1
        return True

    class Window(main_module.OpenFocus):
        def __init__(self):
            QMainWindow.__init__(self)
            self._force_quit = force
            self._project_dirty = True
            self.output_manager = SimpleNamespace(
                confirm_unexported_on_exit=lambda: record("output"),
                protected_records=lambda: (),
            )
            self.render_manager = SimpleNamespace(cancel_pending_start=lambda: None, worker=None)
            self.usage_analytics = SimpleNamespace(shutdown=lambda: record("shutdown"))

        def _confirm_discard_project_changes(self, *_args):
            return record("project")

        def _has_work_in_flight(self):
            return False

        def persist_settings(self):
            pass

        def resizeEvent(self, event):
            QMainWindow.resizeEvent(self, event)

        def closeEvent(self, event):
            super().closeEvent(event)
            calls["closed"].append(event.isAccepted())

    monkeypatch.setattr(main_module, "save_window_layout", lambda *_: None)
    monkeypatch.setattr(recovery, "write_snapshot", lambda *_: None)
    monkeypatch.setattr(recovery, "mark_clean_exit", lambda: None)
    return Window(), calls


@pytest.mark.parametrize("operation_name", ["export", "checkpoint", "background"])
@pytest.mark.parametrize("force", [False, True])
def test_retouch_shutdown_retains_modal_owner_until_native_work_stops(
        qapp, tmp_path, monkeypatch, operation_name, force):
    import threading
    from PyQt6 import sip
    from PyQt6.QtCore import QTimer
    from PyQt6.QtTest import QTest
    from core.background_fill import MissingData
    from dialogs.retouch import _AutoBackgroundDialog, _CheckpointDialog
    from dialogs.retouch_export import MissingDataExportDialog
    from tests.test_retouch import _dialog
    from utils import image_utils

    window, calls = _retouch_shutdown_window(monkeypatch, force)
    owner, published = _dialog(qapp)
    owner.setParent(window, owner.windowFlags())
    owner.show()
    entered, release = threading.Event(), threading.Event()
    targets = []

    def pause():
        entered.set()
        if not release.wait(8):
            raise TimeoutError("shutdown regression did not release native work")

    if operation_name == "export":
        mask = np.zeros(owner.doc.working.shape[:2], np.uint8)
        missing = MissingData(*(mask.copy() for _ in range(4)))
        targets = [tmp_path / f"map-{i}.png" for i in range(5)]
        for target in targets:
            target.write_bytes(b"previous export")
        writer = image_utils.imwrite_auto

        def write(*args, **kwargs):
            pause()
            return writer(*args, **kwargs)

        monkeypatch.setattr(image_utils, "imwrite_auto", write)
        operation = MissingDataExportDialog(owner.doc.working, missing, targets, owner)
        attribute = "_edit_dialog"
    elif operation_name == "checkpoint":
        def save(_path, cancelled):
            pause()
            if cancelled():
                raise ValueError("Retouch checkpoint saving cancelled")
            raise AssertionError("checkpoint was not cancelled")

        monkeypatch.setattr(owner.doc, "save_checkpoint", save)
        operation = _CheckpointDialog(owner.doc, str(tmp_path / "save.ofretouch"),
                                      owner, operation="save")
        attribute = "_checkpoint_dialog"
    else:
        def replace(_preset, _clean, cancelled, _progress, **_kwargs):
            pause()
            return "cancelled" if cancelled() else "committed"

        monkeypatch.setattr(owner.doc, "auto_background", replace)
        operation = _AutoBackgroundDialog(owner.doc, owner)
        operation._run()
        attribute = "_edit_dialog"

    setattr(owner, attribute, operation)
    observations = []
    polling = QTimer()
    held = QTimer()
    held.setSingleShot(True)
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(release.set)

    def inspect_then_release():
        worker = operation.worker
        observations.append((not sip.isdeleted(owner), not sip.isdeleted(worker),
                             worker.isRunning(), worker.isInterruptionRequested(),
                             calls["shutdown"], tuple(calls["closed"])))
        release.set()

    def request_quit():
        if entered.is_set():
            polling.stop()
            window.close()
            # Exceed the previous 1500-ms orphan timeout while processing GUI events.
            held.start(1700)

    held.timeout.connect(inspect_then_release)
    polling.timeout.connect(request_quit)
    polling.start(1)
    watchdog.start(7000)
    try:
        if operation_name == "checkpoint":
            operation.start()
        else:
            operation.exec()
        # Match the real RetouchDialog caller's finally block after exec unwinds.
        worker = operation.worker
        assert not worker or not worker.isRunning()
        setattr(owner, attribute, None)
        operation.deleteLater()
        for _ in range(200):
            if calls["shutdown"]:
                break
            QTest.qWait(10)
        assert len(observations) == 1
        alive, worker_alive, running, interrupted, shutdowns, closes = observations[0]
        assert alive and worker_alive and running and interrupted
        assert shutdowns == 0 and closes and not any(closes)
        assert calls["shutdown"] == 1 and calls["closed"][-1]
        assert calls["output"] == calls["project"] == (0 if force else 1)
        assert not published
        assert all(target.read_bytes() == b"previous export" for target in targets)
        assert not list(tmp_path.glob(".openfocus-map-*"))
    finally:
        release.set()
        polling.stop()
        held.stop()
        watchdog.stop()
        if not sip.isdeleted(operation):
            worker = operation.worker
            if worker is not None and not sip.isdeleted(worker):
                worker.requestInterruption()
                worker.wait(5000)
        if not sip.isdeleted(owner):
            setattr(owner, attribute, None)
            owner._allow_close = True
            owner.close()
        window.deleteLater()




def test_retouch_shutdown_cancels_export_before_startup(qapp, tmp_path, monkeypatch):
    from PyQt6 import sip
    from PyQt6.QtTest import QTest
    from core.background_fill import MissingData
    from dialogs.retouch_export import MissingDataExportDialog
    from tests.test_retouch import _dialog

    window, calls = _retouch_shutdown_window(monkeypatch, force=True)
    owner, _ = _dialog(qapp)
    owner.setParent(window, owner.windowFlags())
    mask = np.zeros(owner.doc.working.shape[:2], np.uint8)
    missing = MissingData(*(mask.copy() for _ in range(4)))
    targets = [tmp_path / f"map-{i}.png" for i in range(5)]
    operation = MissingDataExportDialog(owner.doc.working, missing, targets, owner)
    owner._edit_dialog = operation
    try:
        assert not window.close()
        assert operation._cancel_requested and not operation.worker.isRunning()
        operation.exec()
        assert not operation.worker.isRunning()
        owner._edit_dialog = None
        operation.deleteLater()
        for _ in range(200):
            if calls["shutdown"]:
                break
            QTest.qWait(10)
        assert calls["shutdown"] == 1 and calls["closed"][-1]
        assert all(not path.exists() for path in targets)
    finally:
        if not sip.isdeleted(owner):
            owner._edit_dialog = None
            owner._allow_close = True
            owner.close()
        window.deleteLater()


@pytest.mark.parametrize("refused", ["output", "project"])
def test_retouch_shutdown_discard_refusal_preserves_operation(
        qapp, tmp_path, monkeypatch, refused):
    from PyQt6 import sip
    from core.background_fill import MissingData
    from dialogs.retouch_export import MissingDataExportDialog
    from tests.test_retouch import _dialog

    window, calls = _retouch_shutdown_window(monkeypatch, force=False)
    owner, _ = _dialog(qapp)
    owner.setParent(window, owner.windowFlags())
    mask = np.zeros(owner.doc.working.shape[:2], np.uint8)
    missing = MissingData(*(mask.copy() for _ in range(4)))
    operation = MissingDataExportDialog(
        owner.doc.working, missing, [tmp_path / f"map-{i}.png" for i in range(5)], owner)
    owner._edit_dialog = operation
    if refused == "output":
        window.output_manager.confirm_unexported_on_exit = lambda: False
    else:
        window._confirm_discard_project_changes = lambda *_: False
    try:
        assert not window.close()
        assert owner.isEnabled() and not operation._cancel_requested
        assert not getattr(window, "_shutting_down", False) and not calls["shutdown"]
    finally:
        operation.reject()
        if not sip.isdeleted(owner):
            owner._edit_dialog = None
            owner._allow_close = True
            owner.close()
        window.deleteLater()


class TestCpuAiWarning:
    """A CPU-only AI render warns once, and the opt-out sticks."""

    def _manager(self, algorithm="stackmffv3", use_gpu=True, dismissed=False,
                 answer_accept=True, check_dont_show=False):
        from controllers.render_manager import RenderManager
        from utils.settings_store import AI_CPU_WARNING_DISMISSED_KEY

        class Window:
            pass

        window = Window()
        window.use_gpu = use_gpu
        window.current_fusion_method = lambda: algorithm

        manager = RenderManager(window)
        shown = {}

        class FakeSettings:
            def value(self, key, default=None, type=None):
                assert key == AI_CPU_WARNING_DISMISSED_KEY
                return dismissed

            def setValue(self, key, value):
                shown["dismissed"] = (key, value)

            def sync(self):
                pass

        box = {"accept": answer_accept, "checked": check_dont_show}


        # Patch the two Qt pieces the method touches.
        import PyQt6.QtWidgets as W
        real_box, real_check = W.QMessageBox, W.QCheckBox

        class StubBox:
            Icon = real_box.Icon
            ButtonRole = real_box.ButtonRole

            def __init__(self, *a, **k):
                shown["dialog"] = True
                self._clicked = None
            def setIcon(self, *_a): pass
            def setWindowTitle(self, *_a): pass
            def setText(self, *_a): pass
            def setCheckBox(self, box_): self._box = box_
            def addButton(self, text, role):
                if role == real_box.ButtonRole.AcceptRole:
                    self._accept = text
                    return text
                self._reject = text
                return text
            def setDefaultButton(self, *_a): pass
            def exec(self): pass
            def clickedButton(self):
                return self._accept if box["accept"] else self._reject

        class StubCheck(real_check):
            def __init__(self, *a, **k):
                super().__init__(*a)
                self._forced = box["checked"]

            def isChecked(self):
                return self._forced

        import controllers.render_manager as rm
        old_box = rm.QMessageBox if hasattr(rm, "QMessageBox") else None
        try:
            monkeypatch_targets = []
            W.QMessageBox = StubBox
            W.QCheckBox = StubCheck
            import sys as _sys
            mod = _sys.modules["controllers.render_manager"]
            # settings lookup happens inside the method
            import utils.settings_store as ss
            old_get = ss.get_settings
            ss.get_settings = lambda: FakeSettings()
            try:
                result = manager._confirm_cpu_ai_render()
            finally:
                ss.get_settings = old_get
        finally:
            W.QMessageBox = real_box
            W.QCheckBox = real_check
        return result, shown

    def test_warns_when_no_accelerator(self, qapp, monkeypatch):
        import core.multi_focus_fusion as mff
        monkeypatch.setattr(mff, "is_ai_fusion_available", lambda: True)
        monkeypatch.setattr(mff, "neural_device_kind", lambda: "N/A")
        result, shown = self._manager(answer_accept=True)
        assert shown.get("dialog") is True
        assert result is True

    @pytest.mark.parametrize("provider", ["DIRECTML", "COREML"])
    def test_stays_silent_with_an_accelerator(self, qapp, monkeypatch, provider):
        import core.multi_focus_fusion as mff
        monkeypatch.setattr(mff, "is_ai_fusion_available", lambda: True)
        monkeypatch.setattr(mff, "neural_device_kind", lambda: provider)
        result, shown = self._manager()
        assert result is True
        assert "dialog" not in shown
        assert "dismissed" not in shown

    def test_stays_silent_for_classical_methods(self, qapp, monkeypatch):
        import core.multi_focus_fusion as mff
        monkeypatch.setattr(mff, "neural_device_kind", lambda: "N/A")
        result, shown = self._manager(algorithm="guided_filter")
        assert result is True
        assert "dismissed" not in shown

    def test_opt_out_is_remembered(self, qapp, monkeypatch):
        import core.multi_focus_fusion as mff
        monkeypatch.setattr(mff, "is_ai_fusion_available", lambda: True)
        monkeypatch.setattr(mff, "neural_device_kind", lambda: "N/A")
        result, shown = self._manager(dismissed=True)
        assert result is True
        assert "dismissed" not in shown  # never asked, never re-saved

    def test_opt_out_is_saved(self, qapp, monkeypatch):
        import core.multi_focus_fusion as mff
        from utils.settings_store import AI_CPU_WARNING_DISMISSED_KEY
        monkeypatch.setattr(mff, "is_ai_fusion_available", lambda: True)
        monkeypatch.setattr(mff, "neural_device_kind", lambda: "N/A")
        result, shown = self._manager(check_dont_show=True)
        assert result is True
        assert shown["dialog"] is True
        assert shown["dismissed"] == (AI_CPU_WARNING_DISMISSED_KEY, True)

    def test_cancel_stops_the_render(self, qapp, monkeypatch):
        import core.multi_focus_fusion as mff
        monkeypatch.setattr(mff, "is_ai_fusion_available", lambda: True)
        monkeypatch.setattr(mff, "neural_device_kind", lambda: "N/A")
        result, _shown = self._manager(answer_accept=False)
        assert result is False


def test_export_extension_follows_the_chosen_filter():
    """Picking TIFF and typing a bare name must not write a PNG."""
    from controllers.export_manager import extension_from_filter

    assert extension_from_filter("TIFF Files (*.tif *.tiff)") == ".tif"
    assert extension_from_filter("JPG Files (*.jpg)") == ".jpg"
    assert extension_from_filter("All Files (*)") == ""


def test_directory_export_does_not_overwrite_existing_files(tmp_path):
    """A protective export must pick a free name on disk, not just in-batch."""
    from utils.export_paths import unique_path

    first = unique_path(str(tmp_path / 'result.png'))
    assert first.endswith("result.png")
    (tmp_path / "result.png").write_bytes(b"x")
    second = unique_path(str(tmp_path / 'result.png'))
    assert second.endswith("result_2.png"), second


def test_stack_load_progress_status_and_cancel(qapp, monkeypatch):
    from PyQt6.QtCore import QObject, Qt, pyqtSignal
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QLabel, QMainWindow
    from ui.progress import is_waiting
    from controllers import source_manager
    from locales import trans
    from ui.status_bar import WorkspaceStatusBar

    class Worker(QObject):
        progress = pyqtSignal(int, int)
        finished_load = pyqtSignal(bool, str, object, object)
        finished = pyqtSignal()

        def __init__(self, loader, **kwargs):
            super().__init__()
            self.video = kwargs['video']
            self.is_cancelled = False

        def start(self):
            pass

        def isRunning(self):
            return True

        def request_cancel(self):
            self.is_cancelled = True

    monkeypatch.setattr(source_manager, 'StackLoadWorker', Worker)
    window = QMainWindow()
    status = WorkspaceStatusBar(window)
    window.setStatusBar(status)
    window.resize(960, 300)
    window.show()
    window.image_loader = object()
    manager = source_manager.SourceManager(window)
    manager._start_load_worker(filepaths=['a', 'b', 'c'])
    worker = manager._load_worker
    bar = manager._load_progress_bar
    assert is_waiting(bar)
    worker.progress.emit(1, 3)
    assert (bar.maximum(), bar.value()) == (3, 1)
    assert manager._load_status_label.text() == f"{trans.t('msg_loading_stack')} (1/3)"
    qapp.processEvents()
    assert [label for label in status.findChildren(QLabel)
            if '(1/3)' in label.text() and label.isVisible()] == [manager._load_status_label]
    status.showMessage('Background notice', 5000)
    worker.progress.emit(2, 0)
    assert is_waiting(bar)
    assert manager._load_status_label.text().endswith('(2)')
    assert manager._load_cancel_button.isVisible()
    QTest.mouseClick(manager._load_cancel_button, Qt.MouseButton.LeftButton)
    assert worker.is_cancelled
    worker.progress.emit(3, 3)
    assert manager._load_status_label.text() == trans.t('depth_cancelling')
    assert not manager._load_cancel_button.isEnabled()
    worker.finished_load.emit(False, 'CANCELLED', [], [])
    worker.finished.emit()
    assert not bar.isVisible()
    assert status.currentMessage() == 'Background notice'
    manager._start_load_worker(video='clip.mp4')
    video_worker = manager._load_worker
    assert is_waiting(bar)
    assert manager._load_cancel_button.isEnabled()
    assert manager._load_status_label.text() == trans.t('msg_loading_stack')
    video_worker.progress.emit(1, 10)
    assert (bar.maximum(), bar.value()) == (10, 1)
    assert manager._load_status_label.text() == f"{trans.t('msg_loading_stack')} (1/10)"
    worker.progress.emit(3, 3)
    assert (bar.maximum(), bar.value()) == (10, 1)
    QTest.mouseClick(manager._load_cancel_button, Qt.MouseButton.LeftButton)
    video_worker.finished_load.emit(False, 'CANCELLED', [], [])
    video_worker.finished.emit()
    assert not bar.isVisible()
    window.close()


def test_compare_failure_after_a_stack_change_stops_the_run(qapp, monkeypatch):
    """A failing method must not chain the next one onto a different stack."""
    from PyQt6.QtCore import QTimer
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(2)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)
    rm._compare_mode = True
    rm._compare_total = 3
    rm._compare_queue = ["dct"]
    rm._compare_failures = []
    rm._compare_current = "stackmffv2"
    rm._render_context = {"source_ref": object(), "included": [0, 1], "filenames": []}
    chained = []
    monkeypatch.setattr(QTimer, "start", lambda self, ms=0: chained.append(ms))
    rm.on_render_error("Insufficient memory")
    assert not chained
    assert rm._compare_mode is False and rm._compare_queue == []
    assert rm.last_state == "discarded"


def test_compare_run_skips_a_failing_method_and_reports_it(qapp, monkeypatch):
    """One method that cannot run (e.g. not enough memory for a whole-frame
    network) is skipped; the run goes on and lists it once at the end."""
    from PyQt6.QtCore import QTimer
    import controllers.render_manager as rmod
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(2)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)
    shown = []
    monkeypatch.setattr(rmod, "show_message_box", lambda *a, **k: shown.append(a))
    rm._compare_mode = True
    rm._compare_total = 3
    rm._compare_queue = ["dct"]
    rm._compare_failures = []
    rm._compare_current = "stackmffv2"
    chained = []
    monkeypatch.setattr(QTimer, "start", lambda self, ms=0: chained.append(ms))
    rm.on_render_error("Insufficient memory: need 117708 MB of new allocations")
    assert rm._compare_mode is True and chained          # the next method is queued
    assert rm._compare_failures == [("stackmffv2", "Insufficient memory: need 117708 MB of new allocations")]
    assert not shown                                      # no dialog mid-run
    rm._compare_queue = []
    rm._compare_current = "dct"
    rm.on_render_error("model file missing")
    assert rm._compare_mode is False
    assert rm.last_state == "error" and rm.last_result is None
    assert len(shown) == 1 and "StackMFF" in shown[0][3] and "model file missing" in shown[0][3]


def test_comparison_stops_if_stack_changes_between_methods(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(2)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)
    rm.start_compare_all()
    rm.on_render_error("Insufficient memory")
    assert rm._compare_mode
    w.raw_images = list(w.raw_images)
    rm._start_next_compare()
    assert not rm._compare_mode and not rm._compare_queue
    assert rm.worker is None
    assert w.btn_render.isEnabled()
    assert w.status.messages[-1] == trans.t("msg_render_stack_changed")


def test_old_comparison_timer_cannot_cancel_a_restarted_run(qapp, monkeypatch):
    frames = [np.zeros((30, 40, 3), dtype=np.uint8) for _ in range(2)]
    w = _render_window(frames)
    rm, _saved = _patched_render_manager(monkeypatch, w)
    rm.start_compare_all()
    rm.on_render_error("model unavailable")
    old_timer = rm._compare_chain_timer
    rm.start_compare_all()  # cancel the pending next method
    rm.start_compare_all()  # start a new run before the old event is delivered
    current = rm.worker
    try:
        old_timer.timeout.emit()
        assert rm.worker is current and current.isRunning()
        assert not current.is_cancelled
        assert rm._compare_mode
    finally:
        rm.on_render_error("CANCELLED: test cleanup")


def test_styles_status_bar_buttons_spinbox_padding_and_panel_caption_font(qapp, monkeypatch):
    from ui import styles
    from ui.image_panels import _panel_qss
    from ui.right_panel import _MethodHelpButton
    from utils.design_tokens import ui_font_sizes

    for theme in ("light", "dark", "gray"):
        qss = styles.get_theme_style(theme)
        assert "QStatusBar QPushButton {" in qss
        assert "padding: 0 2px 0 6px;" in qss

    monkeypatch.setattr(styles, "CURRENT_FONT_SIZE", 13)
    expected_caption = ui_font_sizes(13)["caption"]
    panel_qss = _panel_qss("dark")
    assert f"font-size: {expected_caption}pt;" in panel_qss
    assert "font-size: 9pt;" not in panel_qss

    help_btn = _MethodHelpButton(None, "help_method_title")
    try:
        assert help_btn.objectName() == "helpButton"
        assert help_btn.styleSheet() == ""
    finally:
        help_btn.deleteLater()


def test_crop_only_guards_substacks_compare_and_depth_map_in_main_window(qapp, monkeypatch):
    from core.algorithms import CROP_ONLY_ALIGNMENT
    from main import OpenFocus

    window = OpenFocus()
    try:
        window.raw_images = [np.zeros((24, 32, 3), dtype=np.uint8) for _ in range(5)]
        window.image_filenames = [f"f{i}.png" for i in range(5)]
        window.image_source_paths = [f"f{i}.png" for i in range(5)]
        window._sync_crop_only_actions()

        assert window.ui_objs["action_render_substacks"].isEnabled()
        assert window.ui_objs["action_method_compare"].isEnabled()
        assert window.ui_objs["menu_depth_map"].isEnabled()

        window.set_alignment_method(CROP_ONLY_ALIGNMENT)
        assert window.is_crop_only_selected()
        assert not window.ui_objs["action_render_substacks"].isEnabled()
        assert not window.ui_objs["action_method_compare"].isEnabled()
        assert not window.ui_objs["menu_depth_map"].isEnabled()

        warnings = []
        monkeypatch.setattr("main.show_warning_box", lambda *a, **k: warnings.append(a))
        window.show_render_substacks_dialog()
        assert len(warnings) == 1

        # Compare and Depth Map refuse to launch while Crop-Only is selected.
        from dialogs.compare import CompareDialog
        from dialogs.depthmap import DepthMapDialog

        opened = []
        monkeypatch.setattr(CompareDialog, "exec", lambda self: opened.append("compare"))
        monkeypatch.setattr(DepthMapDialog, "exec", lambda self: opened.append("depth"))
        window.show_compare_dialog()
        window.show_depth_map_dialog()
        assert opened == []

        # ROI context menu disables numeric editing while render pipeline is busy.
        window.set_alignment_method("none")
        assert window.ui_objs["action_render_substacks"].isEnabled()
        assert window.ui_objs["action_method_compare"].isEnabled()
        assert window.ui_objs["menu_depth_map"].isEnabled()

        window.roi_aligned_images = [np.zeros((24, 32, 3), dtype=np.uint8)]
        window.roi_mode_active = True
        window.lbl_result_img.roi_mode = True
        monkeypatch.setattr(window.render_manager, "is_pipeline_busy", lambda: True)
        menu = window.build_roi_context_menu()
        assert menu is not None
        try:
            action = next(a for a in menu.actions() if a.objectName() == "action_edit_roi_coordinates")
            assert not action.isEnabled()
        finally:
            menu.deleteLater()
        assert window.show_roi_coordinates_dialog() is False
    finally:
        window._force_quit = True
        window.close()
        window.deleteLater()
        qapp.processEvents()
