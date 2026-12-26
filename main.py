import errno
import os
import sys
import threading
import weakref
from contextlib import contextmanager

from constants import CLI_SUBCOMMANDS, app_display_version, RESOURCE_PREFERENCE_DEFAULT

# Must precede numpy/torch imports so MKL and torch OpenMP runtimes coexist.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Windowed PyInstaller builds may set streams to None even with inherited handles.
def _is_cli_invocation(argv):
    if argv and argv[0] in CLI_SUBCOMMANDS:
        return True
    skip_value = False
    for arg in argv:
        if skip_value:
            skip_value = False
        elif arg == "--control-socket":
            skip_value = True
        elif arg.startswith("-") and arg not in {"--control", "--restore-session", "--ai-runtime", "--new-window"}:
            return True
    return False


def _output_stream(stream, standard_handle):
    if stream is not None and not getattr(stream, "closed", False):
        return stream
    if getattr(sys, "frozen", False) and _is_cli_invocation(sys.argv[1:]):
        if sys.platform != "win32":
            try:
                return os.fdopen(os.dup(1 if standard_handle == -11 else 2), "w",
                                 encoding="utf-8", errors="replace", buffering=1)
            except OSError:
                return open(os.devnull, "w", encoding="utf-8")
        try:
            import ctypes
            import msvcrt
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetStdHandle.argtypes, kernel.GetStdHandle.restype = [wintypes.DWORD], wintypes.HANDLE
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            kernel.DuplicateHandle.argtypes = [
                wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE,
                ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD, wintypes.BOOL, wintypes.DWORD,
            ]
            kernel.DuplicateHandle.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.GetStdHandle(standard_handle & 0xFFFFFFFF)
            duplicate, process = wintypes.HANDLE(), kernel.GetCurrentProcess()
            if handle and handle != ctypes.c_void_p(-1).value and kernel.DuplicateHandle(
                    process, handle, process, ctypes.byref(duplicate), 0, False, 2):
                try:
                    fd = msvcrt.open_osfhandle(duplicate.value, os.O_WRONLY | os.O_BINARY)
                except OSError:
                    kernel.CloseHandle(duplicate)
                    raise
                return os.fdopen(fd, "w", encoding="utf-8", errors="replace", buffering=1)
        except (OSError, ValueError):
            pass
    return open(os.devnull, "w", encoding="utf-8")


sys.stdout = _output_stream(sys.stdout, -11)
sys.stderr = _output_stream(sys.stderr, -12)

if __name__ == "__main__":
    if sys.argv[1:] in (['--version'], ['-V']):
        sys.stdout.write(app_display_version() + "\n")
        sys.exit(0)
    if sys.argv[1:] in (['--help'], ['-h']):
        from core.cli import _ensure_utf8_stdio
        from core.cli_i18n import selected_language
        from core._cli.spec import build_parser
        _ensure_utf8_stdio()
        build_parser(selected_language(sys.argv[1:])).print_help()
        sys.exit(0)
    import multiprocessing
    multiprocessing.freeze_support()
    if sys.platform == "win32" and "--shell-server" in sys.argv[1:]:
        from core.windows_shell import run_drop_target
        try:
            run_drop_target()
        except Exception as exc:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(exc), "OpenFocus", 0x10)
            sys.exit(1)
        sys.exit(0)

if __name__ == "__main__":
    if "--native-gui" in sys.argv[1:]:
        sys.exit(__import__("core.native_gui", fromlist=["launch_native_gui"]).launch_native_gui([arg for arg in sys.argv[1:] if arg != "--native-gui"]))
    from utils.logging_setup import setup_logging, log_session_start, log_action
    from utils.diagnostics import install_exception_hooks
    setup_logging()
    log_session_start()
    install_exception_hooks(claim_inherited_faulthandler=True)
    log_action("startup", args=sys.argv[1:])
    _shell_request = _shell_paths = None
    if sys.platform == "win32" and len(sys.argv) == 3 and sys.argv[1] == "--shell-import":
        import json as _shell_json
        from core.windows_shell import is_request_file
        _shell_request = sys.argv[2]
        try:
            if not is_request_file(_shell_request):
                raise ValueError("Invalid Explorer import request file")
            with open(_shell_request, encoding="utf-8") as _stream:
                _shell_paths = _shell_json.load(_stream)
            if (not isinstance(_shell_paths, list) or not _shell_paths or not all(isinstance(p, str) for p in _shell_paths)):
                raise ValueError("Invalid Explorer import request")
        except (OSError, ValueError) as _exc:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(_exc), "OpenFocus", 0x10)
            sys.exit(1)
        sys.argv = [sys.argv[0]]
    _argv = [arg for arg in sys.argv[1:] if arg != "--restore-session"]
    _restore_flag = len(_argv) != len(sys.argv[1:])
    if _argv and (_argv[0] in CLI_SUBCOMMANDS or _argv[0] in ('--version', '-V', '--describe')):
        from core.cli import run_cli
        sys.exit(run_cli(_argv))
    _ai_runtime_flag = '--ai-runtime' in _argv
    _new_window_flag = '--new-window' in _argv
    _argv = [arg for arg in _argv if arg not in ('--ai-runtime', '--new-window', '--control')]
    _control_socket = None
    if "--control-socket" in _argv:
        _index = _argv.index("--control-socket")
        if _index + 1 >= len(_argv):
            sys.exit("error: --control-socket requires a name")
        _control_socket = _argv[_index + 1]
        del _argv[_index:_index + 2]
    sys.argv = [sys.argv[0], *_argv]
    if any(arg.startswith("-") for arg in _argv):
        from core.cli import run_cli
        sys.exit(run_cli(_argv))

    try:
        from ui.app import OpenFocusApplication
        from ui.app_bootstrap import acquire_single_instance
    except ImportError as exc:
        if not exc.name or exc.name.split(".")[0] != "PyQt6":
            raise
        sys.exit(__import__("core.native_gui", fromlist=["launch_native_gui"]).launch_native_gui(sys.argv[1:]))
    app = OpenFocusApplication(sys.argv)
    _single_server, _instance_lock = acquire_single_instance(
        app, shell_paths=_shell_paths, shell_request=_shell_request,
        ai_runtime_flag=_ai_runtime_flag, new_window_flag=_new_window_flag,
    )

from typing import TYPE_CHECKING
from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QDesktopServices,  # noqa: F401 - re-exported for update-flow monkeypatches
    QDragEnterEvent, QDropEvent, QFont, QIcon, QKeySequence, QPixmap, QShortcut, QWheelEvent,
)
from PyQt6.QtWidgets import QApplication, QMainWindow, QMessageBox, QSplitter, QWidget
from constants import (
    AI_BATCH_SIZE, ALIGN_DEFAULT, REG_DOWNSCALE_WIDTH, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD, WINDOW_HEIGHT, WINDOW_WIDTH,
)
from core.algorithms import (
    ALIGN_CROP_ALIGNMENT, CROP_ONLY_ALIGNMENT, FUSION_DEFAULT, STACK_CROP_ALIGNMENTS,
    desktop_registration_parameters, fusion_algorithms, fusion_defaults,
    get_fusion, get_fusion_or_none, get_registration, registration_algorithms,
    registration_parameter_specs, resolve_fusion_parameters,
)
from core.experimental import (
    alignment_is_experimental, alignment_is_legacy, experimental_enabled, fusion_is_legacy, legacy_enabled,
)
from locales import trans
from ui._main_hooks import (
    ask_choice_box as _ask_choice_box,  # noqa: F401
    log_suppressed as _log_suppressed,
    open_modal_dialog as _open_modal_dialog,  # noqa: F401
    push_undo_entry as _push_undo_entry,
    raise_and_focus as _raise_and_focus,  # noqa: F401
    reject_if_rgba as _reject_if_rgba,  # noqa: F401
    set_checked_quiet as _set_checked_quiet,
    wire_region_worker as _wire_region_worker,  # noqa: F401
)
from ui._qt_builders import make_hbox, make_vbox
from ui.account_bridge import AccountBridgeMixin
from ui.algorithm_combo import desktop_alignment_lock_reason, desktop_fusion_lock_reason, fill_alignment_combo, retranslate_fusion_combo
from ui.project_session import ProjectSessionMixin
from ui.queue_batch_bridge import QueueBatchBridgeMixin
from ui.roi_alignment import RoiAlignmentMixin
from ui.source_preview import SourcePreviewMixin
from ui.tool_dialogs import ToolDialogsMixin
from ui.update_ui import UpdateUIMixin
from ui.window_shutdown import WindowShutdownMixin, shutdown_worker as _shutdown_worker  # noqa: F401
from ui import wipe_outputs as _wipe_outputs
from ui.wipe_compare import (
    WipeCompareMixin,
    resolve_wipe_right_record as _resolve_wipe_right_record,  # noqa: F401
    wipe_fit_pixels as _wipe_fit_pixels,  # noqa: F401
    wipe_fit_pixmap as _wipe_fit_pixmap,  # noqa: F401
)
from ui.workspace_appearance import (
    WorkspaceAppearanceMixin,
    apply_application_appearance as _apply_application_appearance,
    apply_font_family as _apply_font_family,  # noqa: F401
)
from ui.qt_runtime import install_qt_bridges
install_qt_bridges()
from ui.ui_utils import (  # noqa: E402, F401
    ask_confirmation, show_error_box, show_message_box, show_warning_box, style_message_box,
)
from utils import get_default_font, recovery, resource_path  # noqa: E402, F401
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.settings_store import (
    bind_magnifier_settings, bind_wipe_divider_settings, get_saved_language,
    get_settings, load_drag_export_format, load_window_settings, restore_window_layout,
    save_window_layout, save_window_settings,  # noqa: F401
)

if TYPE_CHECKING:
    from controllers.batch_manager import BatchManager
    from controllers.update_manager import UpdateManager

_LAZY_IMPORTS = {
    'cv2': ('cv2', None), 'ImageStackLoader': ('core', 'ImageStackLoader'),
    'is_ai_fusion_available': ('core', 'is_ai_fusion_available'),
    'RenderManager': ('controllers.render_manager', 'RenderManager'), 'BatchManager': ('controllers.batch_manager', 'BatchManager'),
    'UpdateManager': ('controllers.update_manager', 'UpdateManager'), 'ExportManager': ('controllers.export_manager', 'ExportManager'),
    'LabelManager': ('controllers.label_manager', 'LabelManager'), 'OutputManager': ('controllers.output_manager', 'OutputManager'),
    'SourceManager': ('controllers.source_manager', 'SourceManager'), 'TransformManager': ('controllers.transform_manager', 'TransformManager'),
    'STATE_DOWNLOADING': ('controllers.update_manager', 'STATE_DOWNLOADING'), 'STATE_FAILED': ('controllers.update_manager', 'STATE_FAILED'),
    'STATE_READY': ('controllers.update_manager', 'STATE_READY'), 'STATE_STAGING': ('controllers.update_manager', 'STATE_STAGING'),
    'STATE_CANCELLING': ('controllers.update_manager', 'STATE_CANCELLING'), 'STATE_CANCELLED': ('controllers.update_manager', 'STATE_CANCELLED'),
}


def _resolve_lazy(name: str):
    if (value := globals().get(name)) is not None:
        return value
    module_name, attr = _LAZY_IMPORTS[name]
    mod = __import__(module_name, fromlist=[attr] if attr else [])
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value
    return value


def _get_roi_alignment_worker():
    if (worker_cls := globals().get('ROIAlignmentWorker')) is None:
        from ui.workers import ROIAlignmentWorker as worker_cls
        globals()['ROIAlignmentWorker'] = worker_cls
    return worker_cls


def __getattr__(name: str):
    if name == 'ROIAlignmentWorker':
        return _get_roi_alignment_worker()
    if name in _LAZY_IMPORTS:
        return _resolve_lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Keep running shutdown QThreads alive at module scope instead of calling terminate().
_ORPHAN_THREADS: list = []

_SOURCE_PANEL_ATTRS = (
    ("lbl_source_title", "title"), ("lbl_source_img", "image_label"), "exposure_reference_badge",
    ("source_control_bar", "control_bar"), ("stack_slider", "slider"), ("lbl_stack_info", "info_label"),
    ("btn_preview_roi", "roi_btn"), ("btn_align_area", "align_area_btn"),
    ("btn_clear_align_area", "clear_align_area_btn"), ("btn_show_aligned", "show_aligned_btn"),
    ("btn_fusion_mask", "fusion_mask_btn"), "fusion_mask_editor", "sharpness_curve",
)
_RESULT_PANEL_ATTRS = (
    ("lbl_result_title", "title"), ("lbl_result_img", "image_label"),
    ("result_control_bar", "control_bar"), ("result_slider", "slider"), "live_preview_page",
    ("lbl_result_info", "info_label"), "view_stack", "wipe_widget", "wipe_bar",
    "chk_wipe_follow_left", "slider_wipe_left", "lbl_wipe_left_index",
    "combo_wipe_left", "combo_wipe_right", "btn_wipe",
)
_RIGHT_PANEL_ATTRS = (
    ("right_splitter", "splitter"), "btn_reset", "btn_render", "btn_live_preview", "btn_enqueue",
    "btn_render_queue", "btn_render_more", ("btn_compare_all", "btn_compare"),
    "btn_find_command", "btn_context_help", "combo_fusion", "combo_align", "chk_base_correct",
    "chk_exposure_match", "chk_exposure_match_rgb", "chk_auto_defect_repair", "chk_sharpen_output",
    "chk_reverse_order", "fusion_parameter_panel", "registration_parameter_panel",
    "lbl_reg_align_area", "btn_reg_align_area", "btn_reg_clear_align_area", "source_images_label",
    "file_list", "output_label", "output_list", "lbl_status_loaded", "lbl_status_resolution",
    "lbl_status_gpu", "lbl_status_memory",
)
_CONTROL_ID_ATTRS = (
    ("lbl_source_img", "view_source"), ("lbl_result_img", "view_result"), ("wipe_widget", "wipe_compare"),
    ("wipe_bar", "wipe_bar"), ("view_stack", "result_view_stack"), ("stack_slider", "slider_source"),
    ("result_slider", "slider_result"), ("btn_preview_roi", "btn_roi"), ("btn_wipe", "btn_wipe"),
    ("main_splitter", "splitter_main"), ("view_splitter", "splitter_view"), ("right_splitter", "splitter_right"),
)
_STACK_LIST_ATTRS = (
    ("raw", "raw_images"), ("filenames", "image_filenames"), ("source_paths", "image_source_paths"),
    ("source_exifs", "image_source_exifs"), ("icc_profiles", "image_icc_profiles"),
    ("base", "base_images"), ("source_transforms", "source_transforms"),
)


def _copy_panel_attrs(host, panel, specs) -> None:
    for spec in specs:
        win_attr, panel_attr = spec if isinstance(spec, tuple) else (spec, spec)
        setattr(host, win_attr, getattr(panel, panel_attr))


def _step_undo_redo(host, from_attr: str, to_attr: str, status_key: str) -> None:
    src = getattr(host, from_attr)
    if not src:
        return
    host._undo_guard = True
    try:
        state = src.pop()
        getattr(host, to_attr).append(host._undo_counterpart(state))
        host._restore_stack_state(state)
    finally:
        host._undo_guard = False
    host._refresh_undo_actions()
    host._show_status_message(trans.t(status_key), 3000)


def _start_daemon_poller(
    host, timer_attr: str, interval_ms: int, target, poll_fn,
    *, thread_name: str, thread_attr: str | None = None,
) -> None:
    thread = threading.Thread(target=target, daemon=True, name=thread_name)
    if thread_attr:
        setattr(host, thread_attr, thread)
    thread.start()
    if (timer := getattr(host, timer_attr, None)) is None:
        timer = QTimer(host)
        timer.setInterval(interval_ms)
        timer.timeout.connect(poll_fn)
        setattr(host, timer_attr, timer)
    timer.start()


def _stop_poller_timer(host, timer_attr: str) -> None:
    if (timer := getattr(host, timer_attr, None)) is not None:
        timer.stop()
        timer.deleteLater()
        setattr(host, timer_attr, None)


def _capture_label_state(host):
    """Label set as plain data for an undo snapshot (None when absent)."""
    manager = getattr(host, "label_manager", None)
    if manager is None or not hasattr(manager, "export_state"):
        return None
    try:
        return manager.export_state()
    except Exception:
        _log_suppressed("label export_state")
        return None


def _restore_scalebar_state(host, saved) -> None:
    if isinstance(saved, dict) and saved and (restore := getattr(host, "_restore_scalebar_state", None)):
        restore(saved)


def _restore_watermark_state(host, saved) -> None:
    if not isinstance(saved, dict) or not saved:
        return
    if (restore := getattr(host, "_restore_watermark_state", None)) is not None:
        restore(saved)
        return
    from utils import watermark
    watermark.restore_state(host, saved)


def _capture_watermark_snapshot(host) -> dict:
    from utils import watermark
    try:
        return watermark.capture_state(host)
    except Exception:
        _log_suppressed("watermark capture_state")
        return {}


def _restore_label_state(host, label_state) -> None:
    if label_state is None:
        return
    manager = getattr(host, "label_manager", None)
    if manager is None or not hasattr(manager, "import_state"):
        return
    try:
        manager.import_state(label_state)
    except Exception:
        _log_suppressed("label import_state")


def update_manager_for(window) -> 'UpdateManager':
    """Return (creating on first use) the window's update manager."""
    if (manager := getattr(window, 'update_manager', None)) is None:
        manager = _resolve_lazy('UpdateManager')(window)
        window.update_manager = manager
    return manager


def _peek_lazy_attr(window, attr: str, private_attr: str):
    if getattr(type(window), attr, None) is getattr(OpenFocus, attr, None):
        return window.__dict__.get(private_attr)
    return getattr(window, attr, getattr(window, private_attr, None))


def _lazy_fn(module_name: str, attr: str):
    def _call(*args, **kwargs):
        fn = getattr(__import__(module_name, fromlist=[attr]), attr)
        globals()[attr] = fn
        return fn(*args, **kwargs)
    return _call

cv2_to_pixmap = _lazy_fn('ui.qt_image_utils', 'cv2_to_pixmap')
record_feature_event = _lazy_fn('utils.feature_telemetry', 'record_feature_event')
configure_storage_directory = _lazy_fn('core.frame_storage', 'configure_storage_directory')


def _restore_storage_directory(window):
    from core.frame_storage import restore_storage_directory
    try:
        configure_storage_directory(window.storage_directory)
    except OSError as exc:
        import tempfile
        path = window.storage_directory
        restore_storage_directory(path)
        if exc.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', -1)):
            return trans.t("advanced_storage_invalid").format(error=str(exc))
        return trans.t("advanced_storage_fallback").format(path=path, error=str(exc), fallback=tempfile.gettempdir())
    return None


class OpenFocus(
    WindowShutdownMixin,
    UpdateUIMixin,
    RoiAlignmentMixin,
    WipeCompareMixin,
    SourcePreviewMixin,
    ToolDialogsMixin,
    QueueBatchBridgeMixin,
    AccountBridgeMixin,
    ProjectSessionMixin,
    WorkspaceAppearanceMixin,
    QMainWindow,
):
    storage_fallback_notice = pyqtSignal(str, str, str)
    account_session_loaded = pyqtSignal(object, object)
    account_session_changed = pyqtSignal(object)
    _account_session_verified = pyqtSignal(object, bool)
    _developer_grant_revalidated = pyqtSignal(object)
    source_revision_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        from utils.logging_setup import setup_logging, log_session_start
        setup_logging()
        log_session_start()
        self.setWindowTitle("OpenFocus")
        self._close_confirmation_active = False
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)
        if os.path.exists(icon_path := resource_path("assets", "OpenFocus.ico")):
            self.setWindowIcon(QIcon(icon_path))

        for attr in ("stack_images", "image_filenames", "raw_images", "base_images", "image_source_paths",
                     "image_source_exifs", "image_icc_profiles", "fusion_results", "registration_results",
                     "aligned_images", "roi_aligned_images", "_undo_stack", "_redo_stack"):
            setattr(self, attr, [])
        self.fusion_masks, self._aligned_preview_pixmaps, self.excluded_frames = {}, {}, set()
        self.current_img_index = self.current_result_index = self.current_display_index = -1
        self.exposure_reference_index: int | None = None
        self.linear_dng_metadata = self.fusion_result = self.last_alignment_options = None
        self.base_scale_factor = self.current_scale_factor = 1.0
        self.is_images_aligned = self.roi_mode_active = self._show_aligned_active = False
        self.roi_aligned_raw_count = self.thread_count = 0
        for attr in ("roi_defect_repair", "roi_alignment_worker", "roi_alignment_key", "_roi_restore_waiting",
                     "_roi_align_restore", "alignment_roi", "_aligned_preview_worker", "_aligned_preview_cache",
                     "_aligned_preview_timer", "_batch_manager_instance", "_update_manager_instance",
                     "_render_queue_dialog", "_account_verify_thread", "_image_loader", "_gallery_controller"):
            setattr(self, attr, None)
        self.tile_enabled = self.use_gpu = self.exposure_match = self.enable_ui_icc_preview = True
        self.tile_block_size, self.tile_overlap, self.tile_threshold = TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
        self.reg_downscale_width, self.resource_preference, self.ai_batch_size = REG_DOWNSCALE_WIDTH, RESOURCE_PREFERENCE_DEFAULT, AI_BATCH_SIZE
        for attr in ("_gpu_pending_enable", "base_frame_correct", "exposure_match_rgb", "auto_defect_repair",
                     "_alignment_choice_explicit", "_applying_alignment_default", "profile_performance",
                     "strip_exif_on_export", "legacy_features", "_undo_guard",
                     "_update_manager_signals_connected", "_mouse_in_source_preview", "_mouse_in_result_preview"):
            setattr(self, attr, False)
        self.current_folder_path = ""
        load_window_settings(self)
        self._fusion_parameters_by_method = {}
        settings = get_settings()
        if not settings.contains('ui/legacy_features') and fusion_is_legacy(getattr(self, '_preferred_fusion_method', None)):
            self.legacy_features = True
            settings.setValue('ui/legacy_features', True)
        self.ui_theme = self._resolved_theme()
        saved_alignment = getattr(self, '_preferred_alignment_method', None)
        self._alignment_choice_explicit = bool(saved_alignment is not None and (
            experimental_enabled(self) or not alignment_is_experimental(saved_alignment)))
        load_drag_export_format(self)
        if saved_lang := get_saved_language():
            trans.set_language(saved_lang)
        from utils.design_tokens import UI_FONT_PRESETS
        _apply_application_appearance(self.ui_theme, UI_FONT_PRESETS.get(self.font_size_mode, self.custom_font_size))

        from ui.status_bar import WorkspaceStatusBar
        from ui.desktop_access import DesktopAccess
        self.setStatusBar(WorkspaceStatusBar(self))
        self._desktop_access = DesktopAccess(self)
        self._account_session_verified.connect(self._on_account_session_verified, Qt.ConnectionType.QueuedConnection)
        self._start_account_load()
        storage_warning = _restore_storage_directory(self)
        from core import scratch_registry
        scratch_registry.sweep_in_background([self.storage_directory] if self.storage_directory else [])
        self.recent_files = getattr(self, 'recent_files', [])
        self.recent_projects = getattr(self, 'recent_projects', [])

        self.render_manager = _resolve_lazy('RenderManager')(self)
        self.render_manager.signals.render_finished.connect(
            lambda produced: self._focus_canvas_for_state(result=True) if produced else None)
        from ui.render_queue_manager import RenderQueueManager
        from controllers.render_queue_store import RenderQueueStore
        from utils.app_paths import user_data_dir
        self.render_queue = RenderQueueManager(
            runner=self.render_manager.start_queued_render, cancel_runner=self.render_manager.cancel_queued_render,
            is_pipeline_busy=self.render_manager.is_pipeline_busy,
            parent=self)
        self.render_queue.queue_changed.connect(self._refresh_render_queue_badge)
        self.render_queue.all_jobs_finished.connect(self._on_render_queue_all_finished)
        from ui.app_bootstrap import is_secondary_instance
        self._is_secondary_instance = is_secondary_instance()
        self._render_queue_store = RenderQueueStore(
            self.render_queue, user_data_dir() / 'render-queue.json', persist=not self._is_secondary_instance)

        self.output_manager, self.source_manager = _resolve_lazy('OutputManager')(self), _resolve_lazy('SourceManager')(self)
        self.label_manager, self.export_manager = _resolve_lazy('LabelManager')(self), _resolve_lazy('ExportManager')(self)
        self.transform_manager = _resolve_lazy('TransformManager')(self)
        from ui.usage_analytics import UsageAnalytics
        self.usage_analytics = UsageAnalytics(self)
        analytics_ref = weakref.ref(self.usage_analytics)
        QTimer.singleShot(1500, lambda: (a := analytics_ref()) is not None and not sip.isdeleted(a) and a.start())
        QTimer.singleShot(2000, lambda: (a := analytics_ref()) is not None and not sip.isdeleted(a) and a.start_heartbeat())
        self._feature_telemetry_timer = QTimer(self)
        self._feature_telemetry_timer.setInterval(60_000)
        self._feature_telemetry_timer.timeout.connect(self._flush_pending_feature_telemetry)
        self._feature_telemetry_timer.start()
        self._developer_grant_revalidated.connect(self._on_developer_grant_revalidated, Qt.ConnectionType.QueuedConnection)
        self._gallery_start_timer = QTimer(self)
        self._gallery_start_timer.setSingleShot(True)
        self._gallery_start_timer.timeout.connect(lambda: not getattr(self, "_shutting_down", False) and self.gallery_controller.start())
        from core.developer_options import is_community_enabled, load_developer_grant
        if is_community_enabled():
            self._gallery_start_timer.start(1500)
        if load_developer_grant() is not None:
            QTimer.singleShot(250, self._start_developer_grant_revalidation)

        self.setAcceptDrops(True)
        with self._restore_scope():
            self.init_ui()
            self.refresh_method_availability()
            self._apply_appearance(self.ui_theme, application_ready=True)
        QApplication.instance().styleHints().colorSchemeChanged.connect(self._system_theme_changed)
        self._refresh_account_action()
        from ui.activity import install_activity_logging
        install_activity_logging(self)
        self.storage_fallback_notice.connect(self._show_storage_fallback)
        window_ref = weakref.ref(self)
        from core.frame_storage import set_storage_fallback_notifier
        set_storage_fallback_notifier(lambda path, err, fb: (w := window_ref()) and w.storage_fallback_notice.emit(path, err, fb))
        if storage_warning is not None:
            self._storage_warning_timer = QTimer(self)
            self._storage_warning_timer.setSingleShot(True)
            self._storage_warning_timer.timeout.connect(
                lambda: not getattr(self, "_shutting_down", False) and QMessageBox.warning(self, trans.t("msg_warning"), storage_warning))
            self._storage_warning_timer.start(0)
        self._space_pan_canvas = None
        QApplication.instance().installEventFilter(self)
        trans.languageChanged.connect(self.update_ui_text)
        self._right_splitter_restored = restore_window_layout(self)
        if getattr(self, "restore_last_stack", False):
            QTimer.singleShot(1500, lambda: not getattr(self, "_shutting_down", False) and self.source_manager.restore_last_stack())

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._enable_dark_title_bar(dark=self.ui_theme != "light")
        from ui.display_profiles import watch_display_profile
        watch_display_profile(self, self._screen_profile_changed)
        if self._right_splitter_restored is not None:
            self.right_panel_components.fit_configuration(restored=self._right_splitter_restored)
            self._right_splitter_restored = None

    def _mount_context_help_beacon(self):
        """Dock the command-finder and help pills in the menu bar top-right corner when non-native."""
        beacon = getattr(self, "btn_context_help", None)
        finder = getattr(self, "btn_find_command", None)
        menubar = self.menuBar() if hasattr(self, "menuBar") else None
        if beacon is None or menubar is None or menubar.isNativeMenuBar():
            return
        corner_host = QWidget(menubar)
        corner_host.setObjectName("menuBarHelpCorner")
        corner_layout = make_hbox(corner_host, margins=(4, 0, 8, 0), spacing=6)
        for pill in (finder, beacon):
            if pill is not None:
                corner_layout.addWidget(pill, 0, Qt.AlignmentFlag.AlignVCenter)
                pill.show()
        menubar.setCornerWidget(corner_host, Qt.Corner.TopRightCorner)
        corner_host.show()
        self._menubar_help_corner = corner_host
        host = getattr(getattr(self, "right_panel_components", None), "context_help_host", None)
        if host is not None and not sip.isdeleted(host):
            host.hide()

    def _show_storage_fallback(self, path, error, fallback):
        if not getattr(self, '_shutting_down', False):
            msg = trans.t('advanced_storage_fallback').format(path=path, error=error, fallback=fallback).replace('\n', ' ')
            self.statusBar().showMessage(msg, 15000)

    def init_ui(self):
        from ui.image_panels import create_result_panel, create_source_panel
        from ui.menus import setup_menus
        from ui.right_panel import bind_right_panel, create_right_panel
        setup_menus(self)
        self.rebuild_recent_menu()
        self.ui_objs['menu_recent'].aboutToShow.connect(self._refresh_last_stack_action)
        self.rebuild_recent_projects_menu()

        main_container, image_display_container = QWidget(), QWidget()
        self.setCentralWidget(main_container)
        main_layout = make_vbox(main_container, margins=0, spacing=0)
        image_display_layout = make_vbox(image_display_container, margins=0, spacing=0)
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.view_splitter = QSplitter(Qt.Orientation.Horizontal)

        source_panel, result_panel = create_source_panel(), create_result_panel()
        self._panel_widgets = [source_panel.widget, result_panel.widget]
        _copy_panel_attrs(self, source_panel, _SOURCE_PANEL_ATTRS)
        _copy_panel_attrs(self, result_panel, _RESULT_PANEL_ATTRS)
        bind_magnifier_settings(self.lbl_source_img, 'source')
        bind_magnifier_settings(self.lbl_result_img, 'result')
        bind_wipe_divider_settings(self.wipe_widget)
        self.lbl_source_img.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.sharpness_curve.set_tooltip_base(trans.t('sharpness_curve_tooltip'))
        self.wipe_active, self._live_preview_dialog = False, None
        self._wipe_normal_sizes: list[int] | None = None

        self.view_splitter.addWidget(source_panel.widget)
        self.view_splitter.addWidget(result_panel.widget)
        image_display_layout.addWidget(self.view_splitter)
        self.main_splitter.addWidget(image_display_container)

        right_panel_components = self.right_panel_components = create_right_panel(window=self)
        _copy_panel_attrs(self, right_panel_components, _RIGHT_PANEL_ATTRS)
        for combo, attr in ((self.combo_fusion, "_preferred_fusion_method"),
                            (self.combo_align, "_preferred_alignment_method")):
            saved = getattr(self, attr, None)
            locked = combo is self.combo_align and not experimental_enabled(self) and alignment_is_experimental(saved)
            if saved is not None and not locked and (index := combo.findData(saved)) >= 0:
                combo.setCurrentIndex(index)
        self.chk_exposure_match_rgb.setChecked(self.exposure_match_rgb)
        self.chk_auto_defect_repair.setChecked(self.auto_defect_repair)
        self.source_manager.bind_preview_stepping()
        for attr, control_id in _CONTROL_ID_ATTRS:
            if (widget := getattr(self, attr, None)) is not None:
                widget.setProperty("controlId", control_id)
        self.main_splitter.addWidget(right_panel_components.widget)
        bind_right_panel(self, right_panel_components)

        for sig, slot in (
            (self.lbl_source_img.customContextMenuRequested, self.source_manager.show_canvas_context_menu),
            (self.stack_slider.valueChanged, self.source_manager.sync_list_from_slider),
            (self.stack_slider.sliderReleased, self._finish_source_slider_drag),
            (self.btn_preview_roi.toggled, self.toggle_roi_mode),
            (self.btn_align_area.toggled, self.toggle_alignment_area_mode),
            (self.btn_clear_align_area.clicked, lambda _=False: self.clear_alignment_roi()),
            (self.btn_show_aligned.toggled, self.toggle_show_aligned),
            (self.btn_fusion_mask.toggled, self._toggle_fusion_mask),
            (self.fusion_mask_editor.strokesChanged, self._commit_fusion_mask),
            (self.fusion_mask_editor.undoRequested, self.undo), (self.fusion_mask_editor.redoRequested, self.redo),
            (self.lbl_source_img.alignRoiChanged, self._on_alignment_roi_changed),
            (self.lbl_source_img.alignRoiCleared, self.clear_alignment_roi),
            (self.lbl_source_img.alignRoiModeExitRequested, self._on_alignment_area_mode_exit_requested),
            (self.sharpness_curve.frame_clicked, self.source_manager.show_preview_row),
            (self.lbl_result_img.roiChanged, self._on_roi_rectangle_changed),
            (self.lbl_result_img.roiDeleted, self._on_roi_rectangle_changed),
            (self.result_slider.actionTriggered, self.render_manager.inspect_previous_output),
            (self.lbl_result_img.roiModeExitRequested, self._on_roi_mode_exit_requested),
            (self.lbl_result_img.customContextMenuRequested, self._show_result_canvas_context_menu),
            (self.result_slider.valueChanged, self.update_result_view),
            (self.btn_wipe.toggled, self.set_wipe_mode),
            (self.chk_wipe_follow_left.toggled, self._on_wipe_follow_left_toggled),
            (self.slider_wipe_left.valueChanged, self._on_wipe_left_slider_changed),
            (self.combo_wipe_left.currentIndexChanged, lambda index: _wipe_outputs.on_left_changed(self, index)),
            (self.combo_wipe_right.currentIndexChanged, lambda index: _wipe_outputs.on_right_changed(self, index)),
            (self.lbl_source_img.enterPreview, self._on_enter_source_preview),
            (self.lbl_source_img.leavePreview, self._on_leave_source_preview),
            (self.lbl_result_img.enterPreview, self._on_enter_result_preview),
            (self.lbl_result_img.leavePreview, self._on_leave_result_preview),
            (self.view_splitter.splitterMoved, self.on_splitter_moved),
            (self.btn_compare_all.clicked, self.render_manager.start_compare_all),
            (self.output_list.currentRowChanged, self.render_manager.inspect_previous_output),
            (self.output_list.itemClicked, self.render_manager.inspect_previous_output),
            (self.source_revision_changed, self._refresh_live_preview_availability),
            (self.combo_align.currentIndexChanged, self._remember_alignment_choice),
            (self.combo_fusion.currentIndexChanged, self._maybe_probe_device_kind),
            (self.combo_fusion.currentIndexChanged, self.source_manager.schedule_v4_prewarm),
            (self.combo_align.activated, self._remember_alignment_choice),
        ):
            sig.connect(slot)
        for combo in (self.combo_fusion, self.combo_align):
            combo.currentIndexChanged.connect(lambda *_: self._mark_project_setting_changed())

        from ui.context_help import ContextHelpManager
        self._context_help_manager = ContextHelpManager(self)
        if getattr(self, "btn_context_help", None) is not None:
            self._context_help_manager.attach_beacon(self.btn_context_help)
            self._mount_context_help_beacon()
        self._refresh_live_preview_availability()
        self._sync_brightness_checkboxes()
        _set_checked_quiet(self.chk_reverse_order, getattr(self, "stack_reverse_order", False))
        _set_checked_quiet(self.chk_sharpen_output, getattr(self, "sharpen_output", False))

        self._build_update_banner()
        self._build_update_indicator()
        QTimer.singleShot(0, self._probe_stackmff_availability_async)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._update_dynamic_status)
        self.status_timer.start(2000)

        for keys, handler in (
            ("Ctrl+R", lambda: self.render_manager.start_render()),
            ("Ctrl+Shift+R", lambda: self.render_manager.start_compare_all()),
            ("Ctrl+Shift+B", lambda: self.show_batch_processing_dialog()),
            ("Ctrl+M", lambda: self.show_depth_map_dialog()),
            ("Ctrl+E", lambda: self.btn_wipe.toggle()),
            ("Ctrl+=", lambda: self._zoom_active_canvas(1)), ("Ctrl++", lambda: self._zoom_active_canvas(1)),
            ("Ctrl+-", lambda: self._zoom_active_canvas(-1)), ("Ctrl+0", lambda: self._zoom_active_canvas(0)),
        ):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(handler)

        def set_splitter_properties():
            for splitter in (self.view_splitter, self.right_splitter, self.main_splitter):
                for idx in range(splitter.count()):
                    splitter.setCollapsible(idx, False)

        splitter_timer = QTimer(self)
        splitter_timer.setSingleShot(True)
        splitter_timer.timeout.connect(set_splitter_properties)
        splitter_timer.start(100)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([int(self.width() * 0.75), int(self.width() * 0.25)])

        main_layout.addWidget(self.update_banner)
        from controllers.client_governance import ClientGovernance
        self._client_governance = ClientGovernance(self)
        main_layout.addWidget(self._client_governance.release_banner)
        main_layout.addWidget(self._client_governance.terms_banner)
        main_layout.addWidget(self._client_governance.announcements)
        main_layout.addWidget(self._client_governance.runtime_announcements)
        main_layout.addWidget(self.main_splitter, 1)

    def _zoom_active_canvas(self, direction: int) -> None:
        if getattr(self, "wipe_active", False):
            wipe = getattr(self, "wipe_widget", None)
            if wipe is not None and wipe.isVisible():
                if direction == 0:
                    wipe.reset_view()
                else:
                    center = wipe.rect().center()
                    QApplication.sendEvent(wipe, QWheelEvent(
                        QPointF(center), QPointF(wipe.mapToGlobal(center)), QPoint(),
                        QPoint(0, 120 if direction > 0 else -120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False))
            return
        source, result = getattr(self, "lbl_source_img", None), getattr(self, "lbl_result_img", None)
        target = next((w for w in (source, result) if w is not None and w.isVisible() and w.underMouse()), None)
        if target is None:
            target = next((w for w in (result, source) if w is not None and w.isVisible() and w.view_zoom_state()[3]), None)
        if target is not None:
            target.reset_view() if direction == 0 else target.zoom_view(direction > 0)

    _KEY_PRESS, _KEY_RELEASE = QEvent.Type.KeyPress, QEvent.Type.KeyRelease

    def _release_space_pan(self):
        if (canvas := self._space_pan_canvas) is not None:
            self._space_pan_canvas = None
            canvas.set_space_pressed(False)

    def eventFilter(self, obj, event):
        etype = event.type()
        if (etype == QEvent.Type.WindowDeactivate and obj is self) or etype == QEvent.Type.ApplicationDeactivate:
            self._release_space_pan(); (wipe := getattr(self, "wipe_widget", None)) and wipe.end_peek()
        if etype not in (self._KEY_PRESS, self._KEY_RELEASE):
            return False
        key, wipe = event.key(), getattr(self, "wipe_widget", None)
        # A held Space belongs to the canvas pan or the Wipe peek it started, wherever the pointer goes.
        if key == Qt.Key.Key_Space and (self._space_pan_canvas is not None or (wipe is not None and wipe.peek_side())):
            if etype == self._KEY_RELEASE and not event.isAutoRepeat():
                self._release_space_pan() if self._space_pan_canvas is not None else wipe.end_peek()
            return True
        if etype == self._KEY_RELEASE:
            return False
        if (key not in (Qt.Key.Key_Space, Qt.Key.Key_Delete, Qt.Key.Key_Backspace)
                or not self.isActiveWindow() or QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None):
            return False
        focus = self.focusWidget()
        if focus is not None:
            from PyQt6.QtWidgets import QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit
            if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                return False
        src_lbl = getattr(self, 'lbl_source_img', None)
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if src_lbl and src_lbl.isVisible() and src_lbl.underMouse() and src_lbl.get_roi_rect() is not None:
                src_lbl.set_roi_rect(None)
                src_lbl.roiDeleted.emit()
                return True
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            for lbl in (src_lbl, getattr(self, "lbl_result_img", None)):
                if lbl and lbl.isVisible() and lbl.underMouse() and lbl.view_zoom_state()[3]:
                    self._space_pan_canvas = lbl
                    lbl.set_space_pressed(True)
                    return True
        return bool(key == Qt.Key.Key_Space and not event.isAutoRepeat() and wipe is not None and wipe.peek_from_pointer())

    def update_loaded_status(self):
        count = len(self.stack_images)
        if count > 0:
            loaded_text, res_text = trans.t('status_loaded').format(count), trans.t('status_res').format('-')
            if self.raw_images:
                try:
                    avg_mb = (sum(img.nbytes for img in self.raw_images) / count) / (1024 * 1024)
                    h, w = self.raw_images[0].shape[:2]
                    loaded_text = trans.t('status_loaded_fmt').format(count, avg_mb)
                    res_text = trans.t('status_res_fmt').format(w, h)
                except (AttributeError, TypeError, ValueError, IndexError, ZeroDivisionError):
                    pass
            self.lbl_status_loaded.setText(loaded_text)
            self.lbl_status_resolution.setText(res_text)
        else:
            self.lbl_status_loaded.setText(trans.t('status_loaded').format(0))
            self._sync_fusion_mask_frame(-1)
            self.lbl_status_resolution.setText(trans.t('status_res').format('-'))
        if callable(sync_align := getattr(self, '_sync_alignment_preview_controls', None)):
            sync_align()
        self._refresh_live_preview_availability()
        self._sync_substack_actions()
        self.source_revision_changed.emit()

    def _refresh_live_preview_availability(self) -> None:
        reason = desktop_alignment_lock_reason(self, self.current_alignment_method())
        available = not reason and not self.is_stack_crop_selected() and len(self.included_indices()) >= 2
        if (btn := getattr(self, "btn_live_preview", None)) is not None:
            btn.setEnabled(available)
            btn.setToolTip(f"{trans.t('btn_live_preview')}\n{reason or trans.t('btn_live_preview_hint')}")
        if (action := getattr(self, "ui_objs", {}).get("action_live_preview")) is not None:
            action.setEnabled(available)

    def _update_dynamic_status(self):
        from utils import memory
        available, total = memory.available_memory_bytes(), memory.total_memory_bytes()
        self.lbl_status_memory.setText(
            trans.t('status_ram_fmt').format((total - available) / (1024**3), total / (1024**3))
            if (total > 0 and 0 < available <= total) else trans.t('status_ram').format('N/A'))
        from core._startup_probes import cached_status_probes
        neural_device_kind, openfocus_gpu_available, openfocus_gpu_name, short_render_device_name, neural_runtime = cached_status_probes()
        try:
            capability, opencl = neural_device_kind(), openfocus_gpu_available()
            self._maybe_probe_device_kind()
            opencl_name = openfocus_gpu_name() or 'OpenCL'
            method = self.combo_fusion.currentData()
            if (spec := get_fusion_or_none(method)) is not None and spec.linear_neural:
                capability = neural_runtime.prefer_v4_device(capability)
            result = self.render_manager.last_result if self.render_manager.last_state == 'done' else None
            unadmitted, capability = neural_runtime.unadmitted_accelerator(), neural_runtime.admitted_kind(capability)
            state, device = 'selected', 'CPU'
            if getattr(self, 'use_gpu', True):
                if result and result.get('method') == method:
                    device, state = result['device'], 'actual'
                elif method not in (None, 'none') and get_fusion(method).opencl:
                    device, state = (opencl_name, 'ready') if opencl else (('…', 'pending') if opencl is None else (device, state))
                elif self._ai_method_selected():
                    if neural_runtime.is_accelerator(capability):
                        device, state = neural_runtime.display_name(capability), 'ready'
                    elif capability is None:
                        device, state = '…', 'pending'
            kind = short_render_device_name(device).removeprefix('NVIDIA GeForce ')
            detail = trans.t({'ready': 'neural_provider_ready', 'actual': 'info_proc_unit'}.get(state, 'status_gpu')).format(device)
            self.lbl_status_gpu.setText(trans.t('status_gpu').format(kind))
            diagnostics = neural_runtime.device_diagnostics()
            hardware = '\n'.join(f'{name} (DXGI {index})' for index, name, *_ in diagnostics['hardware'])
            accel_line = (
                f"{trans.t('env_gpu_accel')}: {neural_runtime.display_name(capability)}"
                if neural_runtime.is_accelerator(capability)
                else trans.t('env_gpu_memory_unknown').format(device=neural_runtime.display_name(unadmitted))
                if unadmitted else 'ONNX Runtime: CPU')
            self.lbl_status_gpu.setToolTip('\n'.join(filter(None, (
                detail, hardware, 'ONNX Runtime: ' + ', '.join(diagnostics['providers']),
                'OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT & DTCWT: '
                + (opencl_name if opencl else 'CPU' if opencl is False else '…'),
                accel_line, trans.t('msg_gpu_accel_hint'), '\n'.join(diagnostics['probe_errors']),
            ))))
        except Exception:
            self.lbl_status_gpu.setText(trans.t('status_gpu').format('Err'))
        self._refresh_gpu_action()

    def _ai_method_selected(self) -> bool:
        try:
            method = self.combo_fusion.currentData()
            return method != "none" and get_fusion(method).neural
        except Exception:
            _log_suppressed("current fusion neural check")
            return False

    UNDO_LIMIT = 20

    def _capture_stack_state(self) -> dict:
        """Snapshot stack membership for undo by reference (never mutate arrays in place)."""
        state = {k: list(getattr(self, attr, [])) for k, attr in _STACK_LIST_ATTRS}
        state.update({
            "linear_dng_metadata": getattr(self, "linear_dng_metadata", None),
            "stack_baseline": getattr(getattr(self, "source_manager", None), "_stack_baseline", None),
            "folder": getattr(self, "current_folder_path", ""),
            "excluded": set(getattr(self, "excluded_frames", set())),
            "fusion_masks": dict(getattr(self, "fusion_masks", {})),
            "exposure_reference_index": getattr(self, "exposure_reference_index", None),
            "roi_selection": OpenFocus.capture_roi_selection(self),
            "current": getattr(self, "current_display_index", getattr(self, "current_img_index", 0)),
            "scale": float(getattr(self, "current_scale_factor", 1.0) or 1.0),
            "base_scale": float(getattr(self, "base_scale_factor", 1.0) or 1.0),
            "source_px_um": getattr(self, "source_px_um", None),
            "unrecoverable_source_changes": list(getattr(self, "unrecoverable_source_changes", []) or []),
            "scalebar": self._capture_scalebar_state(),
            "watermark": _capture_watermark_snapshot(self),
            "labels": _capture_label_state(self),
            "parameters": self._capture_parameter_state(),
        })
        return state

    def _capture_scalebar_state(self) -> dict:
        from utils.scalebar import capture_state
        return capture_state(self)

    def _capture_watermark_state(self) -> dict:
        from utils import watermark
        return watermark.capture_state(self)

    def push_watermark_undo(self, previous: dict) -> None:
        if not getattr(self, "_undo_guard", False):
            state = self._capture_stack_state()
            state.update(watermark=dict(previous or {}), annotations_only=True)
            _push_undo_entry(self, state)

    def _restore_watermark_state(self, saved) -> None:
        if not isinstance(saved, dict) or not saved:
            return
        from utils import watermark
        before = watermark.capture_state(self)
        watermark.restore_state(self, saved)
        if watermark.capture_state(self) != before:
            try:
                recovery.write_snapshot(self)
            except Exception:
                _log_suppressed("recovery write_snapshot")

    def _capture_label_state(self):
        return _capture_label_state(self)

    def prepare_scalebar_undo(self, previous: dict) -> dict:
        state = self._capture_stack_state()
        state.update(scalebar=dict(previous or {}), annotations_only=True)
        return state

    def push_scalebar_undo(self, previous: dict, *, prepared=None) -> None:
        if not getattr(self, "_undo_guard", False):
            _push_undo_entry(self, prepared if prepared is not None else self.prepare_scalebar_undo(previous))

    def _restore_scalebar_state(self, saved) -> None:
        from utils.scalebar import restore_state
        restore_state(self, saved)

    def push_label_undo(self, previous) -> None:
        if not getattr(self, "_undo_guard", False):
            state = self._capture_stack_state()
            if previous is not None:
                state["labels"] = previous
            state["annotations_only"] = True
            _push_undo_entry(self, state)

    def _capture_parameter_state(self) -> dict:
        return {
            "method": self.current_fusion_method(), "alignment": self.combo_align.currentData(),
            "stack_reverse_order": self.stack_reverse_order,
            "exposure_match_rgb": getattr(self, "exposure_match_rgb", False),
            "auto_defect_repair": getattr(self, "auto_defect_repair", False),
            "fusion_parameters": {s.id: self.fusion_parameters_for(s.id) for s in fusion_algorithms()},
            "registration_parameters": {s.id: self.registration_parameters_for(s.id) for s in registration_algorithms()},
            "brightness": dict(getattr(self, "_brightness_by_method", {})),
        }

    def push_parameter_undo(self, previous: dict) -> None:
        _push_undo_entry(self, {"parameters": previous, "parameters_only": True})

    def _restore_parameter_state(self, saved: dict) -> None:
        with self._restore_scope():
            self._fusion_parameters_by_method = {m: resolve_fusion_parameters(m, v) for m, v in saved["fusion_parameters"].items()}
            self._registration_parameters_by_method = {
                m: desktop_registration_parameters(m, v) for m, v in saved["registration_parameters"].items()}
            self._brightness_by_method = dict(saved["brightness"])
            self.set_fusion_method(saved["method"])
            self.set_alignment_method(saved["alignment"])
            self.chk_reverse_order.setChecked(saved["stack_reverse_order"])
            self.chk_exposure_match_rgb.setChecked(saved.get("exposure_match_rgb", False))
            self.chk_auto_defect_repair.setChecked(saved.get("auto_defect_repair", False))
            self.refresh_algorithm_parameters()
            self.refresh_registration_parameters()
        self.persist_settings()

    def invalidate_annotation_caches(self) -> None:
        if (cache := getattr(self, "_wipe_pix_cache", None)) is not None:
            cache.clear()
        pixmap_cache = getattr(self, "get_or_create_source_pixmap", None)
        if callable(getattr(pixmap_cache, "cache_clear", None)):
            pixmap_cache.cache_clear()

    def push_undo(self) -> None:
        if not getattr(self, "_undo_guard", False):
            _push_undo_entry(self, self._capture_stack_state())

    def _restore_stack_state(self, state: dict) -> None:
        if "fusion_mask_edit" in state:
            row, strokes = state["fusion_mask_edit"]
            self._set_fusion_mask(row, strokes)
            if self.btn_fusion_mask.isChecked() and 0 <= row < len(self.raw_images):
                self.source_manager.show_preview_row(row)
            return
        if state.get("parameters_only"):
            before = self._capture_parameter_state()
            self._restore_parameter_state(state["parameters"])
            if self._capture_parameter_state() != before:
                self._mark_project_dirty()
            return
        if state.get("annotations_only"):
            before = (self._capture_label_state(), self._capture_scalebar_state(), self._capture_watermark_state())
            _restore_label_state(self, state.get("labels"))
            _restore_scalebar_state(self, state.get("scalebar"))
            _restore_watermark_state(self, state.get("watermark"))
            self.refresh_annotation_views()
            if (self._capture_label_state(), self._capture_scalebar_state(), self._capture_watermark_state()) != before:
                self._mark_project_dirty()
            return
        if (manager := getattr(self, "source_manager", None)) is not None:
            manager._stack_baseline = state.get("stack_baseline")
        for k, attr in _STACK_LIST_ATTRS:
            if k in state or attr not in ("image_source_exifs", "image_icc_profiles", "source_transforms"):
                setattr(self, attr, list(state.get(k, [])))
        self.linear_dng_metadata = state.get("linear_dng_metadata")
        if "folder" in state:
            self.current_folder_path = state["folder"]
        self.excluded_frames = set(state["excluded"])
        self.fusion_masks = dict(state.get("fusion_masks", {}))
        self.exposure_reference_index = state.get("exposure_reference_index")
        self.current_img_index = state["current"]
        self.current_scale_factor = float(state.get("scale", 1.0) or 1.0)
        self.base_scale_factor = float(state.get("base_scale", 1.0) or 1.0)
        self.source_px_um = state.get("source_px_um")
        self.unrecoverable_source_changes = list(state.get("unrecoverable_source_changes", []) or [])
        self._mark_project_dirty()
        _restore_label_state(self, state.get("labels"))
        _restore_scalebar_state(self, state.get("scalebar"))
        _restore_watermark_state(self, state.get("watermark"))
        self.transform_manager.invalidate_processing_results(clear_output_view=False, preserve_outputs=True)
        self.transform_manager.reload_image_stack(
            initial_index=max(0, min(state["current"], len(self.raw_images) - 1)))
        if (roi := state.get("roi_selection")) and roi["active"]:
            self.restore_roi_selection(roi)
        if hasattr(self, "file_list"):
            self.source_manager.decorate_source_items()

    def _undo_counterpart(self, state):
        if "fusion_mask_edit" in state:
            row, _ = state["fusion_mask_edit"]
            return {"fusion_mask_edit": (row, self.fusion_masks.get(row, ()))}
        current = self._capture_stack_state()
        current["annotations_only"] = state.get("annotations_only", False)
        current["parameters_only"] = state.get("parameters_only", False)
        return current

    def undo(self) -> None:
        _step_undo_redo(self, "_undo_stack", "_redo_stack", "msg_undo_done")

    def redo(self) -> None:
        _step_undo_redo(self, "_redo_stack", "_undo_stack", "msg_redo_done")

    def _refresh_undo_actions(self) -> None:
        ui = getattr(self, "ui_objs", {})
        for key, stack in (("action_undo", self._undo_stack), ("action_redo", self._redo_stack)):
            if (act := ui.get(key)) is not None:
                act.setEnabled(bool(stack))
        if (editor := getattr(self, "fusion_mask_editor", None)) is not None:
            editor.set_undo_state(bool(self._undo_stack and "fusion_mask_edit" in self._undo_stack[-1]),
                                  bool(self._redo_stack and "fusion_mask_edit" in self._redo_stack[-1]))

    def included_indices(self) -> list:
        excluded = getattr(self, "excluded_frames", set())
        return [i for i in range(len(self.raw_images)) if i not in excluded]

    def effective_stack(self):
        idx, all_names = self.included_indices(), list(self.image_filenames or [])
        if len(idx) == len(self.raw_images):
            return self.raw_images, all_names, idx
        return ([self.raw_images[i] for i in idx],
                [all_names[i] if i < len(all_names) else f"frame_{i + 1}" for i in idx], idx)

    def reset_to_default(self):
        with self._restore_scope():
            self.exposure_reference_index = None
            self.set_fusion_method(FUSION_DEFAULT)
            self.set_alignment_method(ALIGN_DEFAULT)
            self._preferred_fusion_method, self._preferred_alignment_method = FUSION_DEFAULT, ALIGN_DEFAULT
            self._alignment_choice_explicit = False
            for chk in (self.chk_base_correct, self.chk_reverse_order, self.chk_sharpen_output,
                        self.chk_exposure_match_rgb, self.chk_auto_defect_repair):
                chk.setChecked(False)
            self.sharpen_strength, self.defect_mask_path, self.sensor_denoise = DEFAULT_SHARPEN_STRENGTH, "", False
            self.reset_parameter_memories()
            self.base_frame_correct = False
            self.source_manager.refresh_exposure_reference_badge()
            self.refresh_algorithm_parameters()
            self.refresh_registration_parameters()
        self._mark_project_dirty()
        self.persist_settings()
        self.lbl_source_img.reset_view()
        self.lbl_result_img.reset_view()
        if hasattr(self, 'stack_images') and not self.stack_images:
            self.lbl_source_img.setText(trans.t('drag_hint'))
            self.lbl_source_img.setFont(QFont(get_default_font(), 16))

    def _configure_fusion_method_availability(self) -> None:
        self._stackmff_available = bool(_resolve_lazy('is_ai_fusion_available')())
        self.refresh_method_availability()

    def _probe_device_kind_async(self, *, include_neural=True) -> None:
        if getattr(self, "_shutting_down", False):
            return
        from core._startup_probes import cached_device_probes, fast_ai_fusion_available
        neural_device_kind, openfocus_gpu_available = cached_device_probes()
        include_neural = include_neural and fast_ai_fusion_available()
        if getattr(self, '_device_probe_thread', None) is not None:
            if include_neural:
                self._device_probe_neural_requested = True
            return
        probe_opencl = openfocus_gpu_available() is None
        probe_neural = include_neural and neural_device_kind() is None
        if not probe_opencl and not probe_neural:
            return
        self._device_probe_neural_requested = False

        def worker():
            from core.multi_focus_fusion import ensure_neural_device_kind, ensure_openfocus_gpu_available
            if probe_opencl:
                ensure_openfocus_gpu_available()
            if probe_neural:
                ensure_neural_device_kind()

        _start_daemon_poller(
            self, "_device_probe_timer", 100, worker, self._poll_device_probe,
            thread_name="render-device-probe", thread_attr="_device_probe_thread",
        )
        self._poll_device_probe()

    def _poll_device_probe(self) -> None:
        if getattr(self, "_shutting_down", False):
            return
        if (thread := getattr(self, '_device_probe_thread', None)) is None or thread.is_alive():
            return
        self._device_probe_thread = None
        from core._startup_probes import cached_device_probes
        kind = cached_device_probes()[0]()
        _stop_poller_timer(self, "_device_probe_timer")
        if self._device_probe_neural_requested and kind is None:
            self._probe_device_kind_async()
        self._apply_device_probe_kind(kind)

    def _probe_stackmff_availability_async(self) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_stackmff_probe_started", False):
            return
        self._stackmff_probe_started = True
        done = self._stackmff_probe_event = threading.Event()

        def worker():
            from core._startup_probes import fast_ai_fusion_available
            try:
                self._stackmff_probe_result = fast_ai_fusion_available()
            except Exception:
                _log_suppressed("ai fusion availability probe")
            finally:
                done.set()

        _start_daemon_poller(
            self, "_stackmff_probe_timer", 50, worker, self._poll_stackmff_probe,
            thread_name="stackmff-probe", thread_attr="_stackmff_probe_thread",
        )
        self._maybe_probe_device_kind()

    def _poll_stackmff_probe(self) -> None:
        if getattr(self, "_shutting_down", False):
            return
        event = getattr(self, "_stackmff_probe_event", None)
        if event is None or not event.is_set():
            return
        try:
            mod = sys.modules.get("core.multi_focus_fusion")
            available = bool(mod.is_ai_fusion_available() if mod is not None else getattr(self, "_stackmff_probe_result", None))
        except Exception:
            available = False
        _stop_poller_timer(self, "_stackmff_probe_timer")
        self._stackmff_probe_event = None
        self._apply_stackmff_availability(available)

    def _maybe_probe_device_kind(self) -> None:
        if not getattr(self, 'use_gpu', True) or not self.isVisible():
            return
        from core._startup_probes import cached_device_probes
        neural_device_kind, openfocus_gpu_available = cached_device_probes()
        method = self.combo_fusion.currentData()
        if method not in (None, 'none') and get_fusion(method).opencl and openfocus_gpu_available() is None:
            self._probe_device_kind_async(include_neural=False)
        elif self._ai_method_selected() and neural_device_kind() is None:
            self._probe_device_kind_async()

    def _apply_stackmff_availability(self, available: bool) -> None:
        self._stackmff_available = bool(available)
        self.refresh_method_availability()
        self._update_dynamic_status()

    def _apply_device_probe_kind(self, _kind: str = "N/A") -> None:
        from fusion_methods import neural_runtime
        from core.multi_focus_fusion import is_ai_fusion_available, openfocus_gpu_available
        opencl = openfocus_gpu_available()
        if (getattr(self, '_gpu_pending_enable', False) and opencl is not None
                and (opencl or _kind is not None or not is_ai_fusion_available())):
            if not opencl and not neural_runtime.is_accelerator(_kind):
                self.use_gpu = False
                self.persist_settings()
            self._gpu_pending_enable = False
        self._update_dynamic_status()

    def _refresh_gpu_action(self) -> None:
        if (action := getattr(self, 'ui_objs', {}).get('action_gpu_accel')) is None:
            return
        from core._startup_probes import cached_status_probes, fast_ai_fusion_available as is_ai_fusion_available
        neural_device_kind, openfocus_gpu_available, _, _, neural_runtime = cached_status_probes()
        kind, opencl = neural_device_kind(), openfocus_gpu_available()
        enabled = (neural_runtime.is_accelerator(kind) or opencl is True
                   or opencl is None or (kind is None and is_ai_fusion_available()))
        action.setEnabled(enabled)
        action.setChecked(bool(enabled and getattr(self, 'use_gpu', True)))
        tooltip = trans.t('msg_gpu_accel_hint' if enabled else 'msg_gpu_accel_unavailable')
        if kind is not None and kind == neural_runtime.unadmitted_accelerator():
            tooltip = f"{trans.t('env_gpu_memory_unknown').format(device=neural_runtime.display_name(kind))}\n{tooltip}"
        action.setToolTip(tooltip)

    def refresh_method_availability(self) -> None:
        """Keep unavailable entries disabled without changing the request."""
        from ui.right_panel import refresh_experimental_selectors
        refresh_experimental_selectors(self)
        manager = getattr(self, 'render_manager', None)
        if manager is not None and getattr(self, 'btn_render', None) is not None:
            manager.refresh_action_labels()

    def apply_experimental_features(self, *, fallback_to_stable: bool = False) -> None:
        """Refresh desktop gates; optionally fall back to Stable defaults when disabled."""
        from ui.menus import refresh_mosaic_action
        refresh_mosaic_action(self)
        if getattr(self, 'combo_fusion', None) is None or getattr(self, 'combo_align', None) is None:
            return
        if fallback_to_stable and not experimental_enabled(self):
            switched = []
            fusion, align = self.current_fusion_method(), self.current_alignment_method()
            switch_f = fusion != 'none' and get_fusion(fusion).experimental and not get_fusion(fusion).legacy
            switch_a = alignment_is_experimental(align)
            if switch_f:
                self.set_fusion_method(FUSION_DEFAULT)
                switched.append(trans.t(get_fusion(FUSION_DEFAULT).label_key))
            if switch_a:
                self.set_alignment_method(ALIGN_DEFAULT)
                switched.append(trans.t(get_registration(ALIGN_DEFAULT).label_key))
            pref_f, pref_a = getattr(self, '_preferred_fusion_method', None), getattr(self, '_preferred_alignment_method', None)
            if switch_f or (pref_f not in (None, 'none') and get_fusion(pref_f).experimental and not get_fusion(pref_f).legacy):
                self._preferred_fusion_method = FUSION_DEFAULT if switch_f else fusion
            if switch_a or alignment_is_experimental(pref_a):
                self._preferred_alignment_method = ALIGN_DEFAULT if switch_a else align
            if pref_f != getattr(self, '_preferred_fusion_method', None) or pref_a != getattr(self, '_preferred_alignment_method', None):
                self.persist_settings()
            if switched:
                self._show_status_message(trans.t('experimental_fallback_notice').format(methods=', '.join(switched)), 6000)
        self.refresh_method_availability()
        if (watch_dialog := getattr(self, '_watch_folder_dialog', None)) is not None:
            (watch_dialog.refresh_method_choices if hasattr(watch_dialog, 'refresh_method_choices') else watch_dialog.refresh_alignment_choices)()

    def apply_legacy_features(self, *, fallback_to_modern: bool = False) -> None:
        if getattr(self, 'combo_fusion', None) is None or getattr(self, 'combo_align', None) is None:
            return

        if fallback_to_modern and not legacy_enabled(self):
            current_fusion, current_alignment = self.current_fusion_method(), self.combo_align.currentData()
            preferred_fusion = getattr(self, '_preferred_fusion_method', None)
            preferred_alignment = getattr(self, '_preferred_alignment_method', None)
            switched = []
            if fusion_is_legacy(current_fusion):
                current_fusion = FUSION_DEFAULT if desktop_fusion_lock_reason(self, 'stackmffv4') else 'stackmffv4'
                self.set_fusion_method(current_fusion)
                self._preferred_fusion_method = current_fusion
                switched.append(trans.t(get_fusion(current_fusion).label_key))
            elif fusion_is_legacy(preferred_fusion):
                self._preferred_fusion_method = current_fusion
            if alignment_is_legacy(current_alignment):
                current_alignment = ALIGN_DEFAULT
                self.set_alignment_method(current_alignment)
                self._preferred_alignment_method = current_alignment
                switched.append(trans.t(get_registration(current_alignment).label_key))
            elif alignment_is_legacy(preferred_alignment):
                self._preferred_alignment_method = current_alignment
            if (preferred_fusion != getattr(self, '_preferred_fusion_method', None)
                    or preferred_alignment != getattr(self, '_preferred_alignment_method', None)):
                self.persist_settings()
            if switched:
                self._show_status_message(trans.t('legacy_fallback_notice').format(method=', '.join(switched)), 6000)
        retranslate_fusion_combo(self.combo_fusion, none_label="radio_no_fusion", none_hint="radio_no_fusion_hint", window=self)
        fill_alignment_combo(self.combo_align, self, crop_only=True, recommended=ALIGN_DEFAULT)
        self.refresh_method_availability()
        self.refresh_registration_parameters()
        if (watch_dialog := getattr(self, '_watch_folder_dialog', None)) is not None:
            (watch_dialog.refresh_method_choices if hasattr(watch_dialog, 'refresh_method_choices') else watch_dialog.refresh_alignment_choices)()

    @property
    def batch_manager(self) -> 'BatchManager':
        if (manager := self.__dict__.get('_batch_manager_instance')) is None:
            manager = self._batch_manager_instance = _resolve_lazy('BatchManager')(self)
        return manager

    @batch_manager.setter
    def batch_manager(self, value) -> None:
        self._batch_manager_instance = value

    @property
    def update_manager(self) -> 'UpdateManager':
        if (manager := self.__dict__.get('_update_manager_instance')) is None:
            manager = self._update_manager_instance = _resolve_lazy('UpdateManager')(self)
        if manager is not None and not self.__dict__.get('_update_manager_signals_connected', False):
            if hasattr(manager, 'check_finished'):
                manager.check_finished.connect(self._show_update_result)
                manager.state_changed.connect(self._on_update_state)
                manager.error.connect(lambda title, message: show_warning_box(self, title, message))
                manager.manual_download_needed.connect(self._open_releases_page)
                manager.restart_requested.connect(self._quit_for_update)
            self._update_manager_signals_connected = True
        return manager

    @update_manager.setter
    def update_manager(self, value) -> None:
        self._update_manager_instance = value
        self._update_manager_signals_connected = False

    @property
    def image_loader(self):
        if (loader := self.__dict__.get('_image_loader')) is None:
            loader = self._image_loader = _resolve_lazy('ImageStackLoader')()
        return loader

    @image_loader.setter
    def image_loader(self, value) -> None:
        self._image_loader = value

    @property
    def gallery_controller(self):
        if (gallery := self.__dict__.get('_gallery_controller')) is None:
            from controllers.gallery_controller import GalleryController
            gallery = self._gallery_controller = GalleryController(self)
            gallery.attach_ui()
        return gallery

    @gallery_controller.setter
    def gallery_controller(self, value) -> None:
        self._gallery_controller = value

    # Direct bindings kept in OpenFocus.__dict__ for unit tests that bind methods onto mock hosts.
    _on_banner_dismissed = UpdateUIMixin._on_banner_dismissed
    _show_update_banner = UpdateUIMixin._show_update_banner
    open_project_dialog = ProjectSessionMixin.open_project_dialog
    _load_project_path = ProjectSessionMixin._load_project_path
    save_project_dialog = ProjectSessionMixin.save_project_dialog

    def _set_bool_option(self, attr: str, enabled: bool) -> bool:
        enabled = bool(enabled)
        changed = getattr(self, attr) != enabled
        setattr(self, attr, enabled)
        if changed:
            self._mark_project_setting_changed()
        self.persist_settings()
        return changed

    def set_reverse_order(self, enabled: bool) -> None:
        enabled = bool(enabled)
        changed = self.stack_reverse_order != enabled
        self.stack_reverse_order = enabled
        if changed:
            self.source_manager.refresh_exposure_reference_badge()
            self._mark_project_setting_changed()
        self.persist_settings()

    def set_sharpen_output(self, enabled: bool) -> None:
        self._set_bool_option("sharpen_output", enabled)

    def set_sharpen_strength(self, value: int) -> None:
        value = validate_sharpen_strength(value)
        if self.sharpen_strength != value:
            self.sharpen_strength = value
            self._mark_project_setting_changed()
        self.persist_settings()

    def set_brightness_option(self, option: str, method: str, enabled: bool) -> None:
        method, enabled = str(method), bool(enabled)
        memory = self.__dict__.setdefault("_brightness_by_method", {})
        existed, previous = (option, method) in memory, self.brightness_option_for(option, method)
        memory[(option, method)] = enabled
        if method == self.current_fusion_method():
            self._sync_brightness_checkboxes(method)
        if not existed or enabled != previous:
            self._mark_project_setting_changed()
        self.persist_settings()

    def brightness_option_for(self, option: str, method: str = None) -> bool:
        method = method or self.current_fusion_method()
        memory = self.__dict__.setdefault("_brightness_by_method", {})
        if (key := (option, method)) in memory:
            return bool(memory[key])
        if method == "none":
            return option == "exposure_match" and self.exposure_match
        spec = get_fusion(method)
        return spec.default_exposure_match if option == "exposure_match" else spec.default_base_correct

    def _set_brightness_option(self, option: str, enabled: bool) -> None:
        self.set_brightness_option(option, self.current_fusion_method(), enabled)

    def _sync_brightness_checkboxes(self, method: str = None) -> None:
        self.exposure_match = self.brightness_option_for("exposure_match", method)
        self.base_frame_correct = self.brightness_option_for("base_correct", method)
        for widget_name, option in (("chk_exposure_match", "exposure_match"), ("chk_base_correct", "base_correct")):
            _set_checked_quiet(getattr(self, widget_name, None), self.brightness_option_for(option, method))
        if (dialog := getattr(self, '_render_settings_dialog', None)) is not None:
            dialog.sync_exposure_options()
        self.source_manager.refresh_exposure_reference_badge()

    def set_base_correct(self, enabled: bool) -> None:
        self._set_brightness_option("base_correct", enabled)

    def set_exposure_match(self, enabled: bool) -> None:
        self._set_brightness_option("exposure_match", enabled)

    def set_exposure_match_rgb(self, enabled: bool) -> None:
        self._set_bool_option("exposure_match_rgb", enabled)

    def set_auto_defect_repair(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self.auto_defect_repair != enabled:
            self.auto_defect_repair = enabled
            if self.btn_preview_roi.isChecked():
                self.btn_preview_roi.setChecked(False)
            self.transform_manager.reset_roi_selection()
            self._invalidate_aligned_preview(refresh=True)
            self._mark_project_setting_changed()
        self.persist_settings()

    def _update_project_title(self) -> None:
        path = getattr(self, "project_path", None)
        if path:
            mark = "*" if getattr(self, "_project_dirty", False) else ""
            self.setWindowTitle(f"OpenFocus — {os.path.basename(path)}{mark}")
        else:
            self.setWindowTitle("OpenFocus")

    def _mark_project_dirty(self) -> None:
        self._project_edit_revision = getattr(self, '_project_edit_revision', 0) + 1
        if not getattr(self, "_project_dirty", False):
            self._project_dirty = True
            self._update_project_title()

    def _mark_project_setting_changed(self) -> None:
        if not getattr(self, "_restore_depth", 0):
            self._mark_project_dirty()

    def _clear_project_dirty(self) -> None:
        self._project_dirty = False
        self._update_project_title()

    def _remember_alignment_choice(self, *_args) -> None:
        if not self._applying_alignment_default:
            self._alignment_choice_explicit = True

    def current_fusion_method(self) -> str:
        code = self.combo_fusion.currentData()
        return "none" if code == "none" else get_fusion(code).id

    def is_crop_only_selected(self) -> bool:
        return getattr(self, 'combo_align', None) is not None and self.combo_align.currentData() == CROP_ONLY_ALIGNMENT

    def is_align_crop_selected(self) -> bool:
        return getattr(self, 'combo_align', None) is not None and self.combo_align.currentData() == ALIGN_CROP_ALIGNMENT

    def is_stack_crop_selected(self) -> bool:
        return getattr(self, 'combo_align', None) is not None and self.combo_align.currentData() in STACK_CROP_ALIGNMENTS

    def current_alignment_method(self) -> str:
        code = self.combo_align.currentData()
        return "none" if code in ("none", *STACK_CROP_ALIGNMENTS) else get_registration(code).id

    def set_fusion_method(self, code: str) -> None:
        if not getattr(self, '_restore_depth', 0):
            if (reason := desktop_fusion_lock_reason(self, code)):
                raise ValueError(reason)
        elif code != 'none':
            get_fusion(code)
        index = self.combo_fusion.findData(code)
        if index < 0 and code != 'none' and fusion_is_legacy(code):
            from ui.right_panel import label_recommended
            retranslate_fusion_combo(
                self.combo_fusion, none_label="radio_no_fusion", none_hint="radio_no_fusion_hint",
                window=self, include_current=code,
            )
            label_recommended(self.combo_fusion, FUSION_DEFAULT)
            if hasattr(self, 'refresh_method_availability'):
                self.refresh_method_availability()
            index = self.combo_fusion.findData(code)
        if index < 0:
            raise ValueError(f"Fusion method is not in the selector: {code}")
        if index != self.combo_fusion.currentIndex():
            self.combo_fusion.setCurrentIndex(index)
            self._mark_project_setting_changed()

    def set_alignment_method(self, code: str) -> None:
        if not getattr(self, '_restore_depth', 0) and (reason := desktop_alignment_lock_reason(self, code)):
            raise ValueError(reason)
        if code not in ('none', *STACK_CROP_ALIGNMENTS):
            get_registration(code)
        index = self.combo_align.findData(code)
        previous = self.combo_align.currentData()
        if index < 0 and alignment_is_legacy(code):
            fill_alignment_combo(self.combo_align, self, include_current=code, crop_only=True, recommended=ALIGN_DEFAULT)
            index = self.combo_align.findData(code)
        if index < 0:
            raise ValueError(f"Registration method is not in the selector: {code}")
        if not getattr(self, '_applying_alignment_default', False):
            self._alignment_choice_explicit = True
            self._preferred_alignment_method = code
        if index != self.combo_align.currentIndex():
            self.combo_align.setCurrentIndex(index)
            self._mark_project_setting_changed()
            if alignment_is_legacy(previous) and not legacy_enabled(self):
                fill_alignment_combo(self.combo_align, self, crop_only=True, recommended=ALIGN_DEFAULT)

    def fusion_parameters_for(self, method: str, depth: bool = False) -> dict:
        if method == "none":
            return {}
        values = getattr(self, "_fusion_parameters_by_method", {}).get(method, {})
        if depth:
            defaults = fusion_defaults(method, depth=True)
            values = {k: v for k, v in values.items() if k in defaults}
        return resolve_fusion_parameters(method, values, depth=depth)

    def set_fusion_parameters(self, method: str, values: dict) -> None:
        if method == "none":
            if values:
                raise ValueError("Alignment-only output has no fusion parameters")
            return
        previous = self.fusion_parameters_for(method)
        memory = self.__dict__.setdefault("_fusion_parameters_by_method", {})
        memory[method] = resolve_fusion_parameters(method, {**memory.get(method, {}), **values})
        if method == self.current_fusion_method() and self.fusion_parameter_panel.values() != memory[method]:
            self.refresh_algorithm_parameters()
        if memory[method] != previous:
            self._mark_project_setting_changed()
        self.persist_settings()

    def registration_parameters_for(self, method: str) -> dict:
        if method in ('none', *STACK_CROP_ALIGNMENTS):
            return {}
        values = getattr(self, "_registration_parameters_by_method", {}).get(method, {})
        return desktop_registration_parameters(method, values)

    def set_registration_parameters(self, method: str, values: dict) -> None:
        if method in ('none', *STACK_CROP_ALIGNMENTS):
            if values:
                raise ValueError("Crop-only mode has no registration parameters" if method == CROP_ONLY_ALIGNMENT
                                 else "Align-and-crop mode has no registration parameters" if method == ALIGN_CROP_ALIGNMENT
                                 else "Disabled registration has no parameters")
            return
        previous = self.registration_parameters_for(method)
        memory = self.__dict__.setdefault("_registration_parameters_by_method", {})
        memory[method] = desktop_registration_parameters(method, {**memory.get(method, {}), **values})
        if method == self.current_alignment_method() and self.registration_parameter_panel.values() != memory[method]:
            self.refresh_registration_parameters()
        if memory[method] != previous:
            self._mark_project_setting_changed()
            if callable(invalidate := getattr(self, '_invalidate_aligned_preview', None)):
                invalidate(refresh=True)
        self.persist_settings()

    def _set_fusion_option_available(self, widget, available: bool, hint_key: str,
                                     include_label: bool = True) -> None:
        if widget is None:
            return
        widget.setEnabled(available)
        hint = trans.t(hint_key)
        if hasattr(widget, "set_panel_hint"):
            widget.set_panel_hint(hint, include_label=include_label)
            return
        full = widget.text() if include_label else ""
        widget.setToolTip(f"{full}\n{hint}" if full else hint)

    def refresh_algorithm_parameters(self, *_args) -> None:
        method = self.current_fusion_method()
        if getattr(self, 'combo_align', None) is not None and not getattr(self, '_alignment_choice_explicit', False):
            self._applying_alignment_default = True
            try:
                self.set_alignment_method(ALIGN_DEFAULT)
            finally:
                self._applying_alignment_default = False
        spec = None if method == "none" else get_fusion(method)
        self.fusion_parameter_panel.set_parameters(() if spec is None else spec.parameters,
                                                   self.fusion_parameters_for(method))
        self._sync_brightness_checkboxes(method)
        no_fusion = spec is None
        self._set_fusion_option_available(getattr(self, "chk_exposure_match", None), True, "chk_exposure_match_hint")
        for attr, key in (("chk_base_correct", "chk_base_correct_hint"),
                          ("chk_sharpen_output", "chk_sharpen_output_hint")):
            self._set_fusion_option_available(getattr(self, attr, None), not no_fusion,
                                              "radio_no_fusion_hint" if no_fusion else key)
        locked = bool(spec is not None and spec.order_sensitive)
        reverse_hint = ("radio_no_fusion_hint" if no_fusion
                        else "chk_reverse_order_locked_hint" if locked else "chk_reverse_order_hint")
        self._set_fusion_option_available(getattr(self, "chk_reverse_order", None),
                                          spec is not None and not locked, reverse_hint, include_label=False)
        manager = getattr(self, 'render_manager', None)
        if manager is not None and getattr(self, 'btn_render', None) is not None:
            manager.refresh_action_labels()

    def refresh_registration_parameters(self, *_args) -> None:
        method = self.current_alignment_method()
        specs = () if method == "none" else registration_parameter_specs(method)
        self.registration_parameter_panel.set_parameters(
            specs, self.registration_parameters_for(method), inline=method != 'openfocus')
        lock_reason = desktop_alignment_lock_reason(self, method)
        self.registration_parameter_panel.setEnabled(not lock_reason)
        self.registration_parameter_panel.setToolTip(lock_reason)
        if (panel := getattr(self, 'right_panel_components', None)) is not None:
            stack_crop = self.is_stack_crop_selected()
            hint_key = 'action_align_crop_stack_hint' if self.is_align_crop_selected() else 'action_center_crop_stack_hint'
            panel.method_group.setEnabled(not stack_crop)
            panel.method_group.setToolTip(trans.t(hint_key) if stack_crop else '')
            if stack_crop and self.btn_preview_roi.isChecked():
                self.btn_preview_roi.setChecked(False)
            worker = getattr(self, 'roi_alignment_worker', None)
            self.btn_preview_roi.setEnabled(not stack_crop and not lock_reason and (worker is None or not worker.isRunning()))
            if (stack_crop or lock_reason) and self._live_preview_dialog is not None:
                self._live_preview_dialog.close()
            self._sync_fusion_mask_frame(self.current_display_index)
            self._refresh_live_preview_availability()
            self._sync_alignment_preview_controls()
            self._sync_crop_only_actions()
            if not (stack_crop or lock_reason) and worker is None and (selection := getattr(self, '_roi_restore_waiting', None)) is not None:
                self._roi_restore_waiting = None
                self.restore_roi_selection(selection)
        if (manager := getattr(self, 'render_manager', None)) is not None and getattr(self, 'btn_render', None) is not None:
            manager.refresh_action_labels()
        if callable(refresh_badge := getattr(getattr(self, 'source_manager', None), 'refresh_exposure_reference_badge', None)):
            refresh_badge()
        if callable(invalidate := getattr(self, '_invalidate_aligned_preview', None)):
            invalidate(refresh=True)

    def update_result_view(self, index):
        if getattr(self, 'roi_mode_active', False) and self.roi_aligned_images:
            self.output_manager.cancel_registration_preview()
            self._display_roi_aligned_image(index)
        else:
            self.output_manager.show_registration_result(index)

    def _bgr_to_pixmap(self, image) -> QPixmap:
        from core.source_frames import display_image
        return cv2_to_pixmap(display_image(image))

    def open_folder_dialog(self):
        self.source_manager.prompt_and_load_stack()

    def open_video_dialog(self):
        self.source_manager.prompt_and_load_video()

    def display_fusion_result(self):
        self.output_manager.show_fusion_result()

    def dragEnterEvent(self, event: QDragEnterEvent):
        event.acceptProposedAction() if self.source_manager.can_accept_drag(event) else event.ignore()

    def dropEvent(self, event: QDropEvent):
        self.source_manager.handle_drop_event(event)

    def on_splitter_moved(self, pos, index):
        self._refresh_image_views()

    def _focus_canvas_for_state(self, *, result: bool) -> None:
        """Bias the source/result splitter toward the canvas holding the work.

        Called only when that state changes—a fusion result was produced,
        or a stack finished loading without one—so manual splitter drags
        are never fought between transitions. Wipe compare owns the
        splitter while active and is left alone.
        """
        if getattr(self, "wipe_active", False):
            return
        splitter = getattr(self, "view_splitter", None)
        if splitter is None or sip.isdeleted(splitter) or splitter.count() < 2:
            return
        total = sum(splitter.sizes())
        if total <= 0:
            return

        def _min_width(widget) -> int:
            return max(widget.minimumWidth(), widget.minimumSizeHint().width()) if widget else 0

        source_width = round(total * (0.24 if result else 0.78))
        source_min, result_min = _min_width(splitter.widget(0)), _min_width(splitter.widget(1))
        if source_min + result_min < total:
            source_width = max(source_min, min(source_width, total - result_min))
        splitter.setSizes([source_width, total - source_width])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_image_views()

    def _refresh_image_views(self) -> None:
        for label in (getattr(self, "lbl_source_img", None), getattr(self, "lbl_result_img", None)):
            if label is not None and label.isVisible():
                label.update()
        if (wipe := getattr(self, "wipe_widget", None)) is not None and self.wipe_active:
            wipe.update()



    def rotate_stack(self, rotation_code):
        self.transform_manager.rotate_stack(rotation_code)

    def reload_image_stack(self):
        self.transform_manager.reload_image_stack()

    def flip_stack(self, flip_code):
        self.transform_manager.flip_stack(flip_code)

    def resize_all_images(self):
        self.transform_manager.resize_all_images()

    def _on_enter_source_preview(self):
        self._mouse_in_source_preview = True

    def _on_leave_source_preview(self):
        self._mouse_in_source_preview = False

    def _on_enter_result_preview(self):
        self._mouse_in_result_preview = True

    def _on_leave_result_preview(self):
        self._mouse_in_result_preview = False

    def _is_mouse_in_preview(self) -> bool:
        return self._mouse_in_source_preview or self._mouse_in_result_preview

    def persist_settings(self) -> None:
        if not getattr(self, "_restore_depth", 0):
            save_window_settings(self)

    def _restore_scope(self):
        @contextmanager
        def scope():
            depth = getattr(self, "_restore_depth", 0)
            self._restore_depth = depth + 1
            try:
                yield
            finally:
                self._restore_depth = depth

        return scope()

    def reset_parameter_memories(self) -> None:
        self.__dict__["_fusion_parameters_by_method"] = {}
        self.__dict__["_registration_parameters_by_method"] = {}
        self.__dict__["_brightness_by_method"] = {}


if __name__ == "__main__":
    from ui.app_bootstrap import launch_desktop_window
    sys.exit(launch_desktop_window(
        app, _single_server, OpenFocus,
        argv=_argv, restore_flag=_restore_flag, ai_runtime_flag=_ai_runtime_flag,
        control_socket=_control_socket, shell_paths=_shell_paths, shell_request=_shell_request,
    ))
