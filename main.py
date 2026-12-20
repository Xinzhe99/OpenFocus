import errno
import os
import sys
import threading
import weakref
from collections import OrderedDict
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
        elif arg.startswith("-") and arg not in {"--control", "--restore-session", "--ai-runtime"}:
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
    import multiprocessing
    multiprocessing.freeze_support()
    if sys.argv[1:] == ['--prepare-depth-cache']:
        from fusion_methods._depth_warmup import warm_depth_cache
        sys.exit(0 if warm_depth_cache() else 1)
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
    from utils.logging_setup import setup_logging, get_logger, log_session_start, log_action
    from utils.diagnostics import install_exception_hooks
    setup_logging()
    log_session_start()
    install_exception_hooks(claim_inherited_faulthandler=True)
    log_action("startup", args=sys.argv[1:])
    _log = get_logger(__name__)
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
    if _ai_runtime_flag:
        _argv.remove('--ai-runtime')
    _argv = [arg for arg in _argv if arg != "--control"]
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

    from PyQt6.QtWidgets import QMessageBox
    from core.app import OpenFocusApplication
    app = OpenFocusApplication(sys.argv)

    from PyQt6.QtNetwork import QLocalServer, QLocalSocket
    from PyQt6.QtCore import QLockFile, QThread
    import hashlib as _hashlib, json as _json, tempfile as _tempfile, time as _time
    _server_name = os.environ.get("OPENFOCUS_INSTANCE_NAME") or "OpenFocus-single-instance"
    _lock_name = _hashlib.sha256(_server_name.encode("utf-8")).hexdigest()[:24]
    # Unix local sockets have a short pathname limit; TMPDIR itself can be long.
    if os.name != 'nt' and len(os.fsencode(os.path.join(_tempfile.gettempdir(), _server_name))) >= 100:
        _server_name = 'of-' + _lock_name
        if len(os.fsencode(os.path.join(_tempfile.gettempdir(), _server_name))) >= 100:
            _socket_key = _hashlib.sha256(os.fsencode(os.path.join(
                _tempfile.gettempdir(), _server_name))).hexdigest()[:24]
            _server_name = os.path.join('/tmp', 'of-' + _socket_key)
    _instance_lock = QLockFile(os.path.join(_tempfile.gettempdir(), f"openfocus-{_lock_name}.lock"))
    _instance_lock.setStaleLockTime(0)
    _deadline, _owns_instance = _time.monotonic() + 60, False
    while True:
        if not _owns_instance and _instance_lock.tryLock(0):
            _owns_instance = True
        probe = QLocalSocket()
        probe.connectToServer(_server_name)
        if probe.waitForConnected(200):
            paths = (_shell_paths if _shell_paths is not None else
                     [os.path.abspath(a) for a in sys.argv[1:] if not a.startswith("-")])
            wire = (_json.dumps({
                "paths": paths, "explorer": _shell_paths is not None,
                "request_path": _shell_request, "ai_runtime": _ai_runtime_flag,
            }, ensure_ascii=False) + "\n").encode("utf-8")
            sent, reply_deadline = probe.write(wire) == len(wire), _time.monotonic() + 60
            while sent and not probe.canReadLine():
                remaining = int((reply_deadline - _time.monotonic()) * 1000)
                if remaining <= 0 or not probe.waitForReadyRead(remaining):
                    break
            accepted = sent and bytes(probe.readLine()) == b"OK\n"
            probe.disconnectFromServer()
            if not accepted:
                detail = "The running OpenFocus instance did not accept the import. Please try again."
                QMessageBox.warning(None, "OpenFocus",
                                    detail + (f" The selection is saved in: {_shell_request}" if _shell_request else ""))
                sys.exit(1)
            sys.exit(0)
        if _owns_instance:
            break
        if _time.monotonic() >= _deadline:
            detail = "OpenFocus is still starting. Please try the import again."
            QMessageBox.warning(None, "OpenFocus",
                                detail + (f" The selection is saved in: {_shell_request}" if _shell_request else ""))
            sys.exit(1)
        QThread.msleep(100)
    QLocalServer.removeServer(_server_name)
    _single_server = QLocalServer()
    _single_server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    if not _single_server.listen(_server_name):
        QMessageBox.warning(None, "OpenFocus", _single_server.errorString())
        sys.exit(1)
    app.aboutToQuit.connect(_single_server.close)
    app.aboutToQuit.connect(_instance_lock.unlock)

from typing import TYPE_CHECKING
from PyQt6 import QtWidgets as _qt_widgets, sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, QSignalBlocker, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QAction, QDesktopServices, QDragEnterEvent, QDropEvent, QFont,
    QFontMetrics, QIcon, QKeySequence, QPixmap, QShortcut, QWheelEvent,
)
from PyQt6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QMainWindow,
    QMenu, QMessageBox, QProgressBar, QProgressDialog, QPushButton, QSplitter, QTextBrowser, QWidget,
)
from constants import (
    AI_BATCH_SIZE, ALIGN_DEFAULT, REG_DOWNSCALE_WIDTH, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD, WINDOW_HEIGHT, WINDOW_WIDTH,
)
from core.algorithms import (
    CROP_ONLY_ALIGNMENT, FUSION_DEFAULT, desktop_registration_parameters, fusion_algorithms, fusion_defaults,
    get_fusion, get_fusion_or_none, get_registration, live_preview_fusion_ids, registration_algorithms,
    registration_parameter_specs, resolve_fusion_parameters,
)
from core.app import OpenFocusApplication, _serve_instance_request, process_command_line_args
from core.display_profiles import display_profile_for
from core.experimental import (
    alignment_is_experimental, alignment_is_legacy, alignment_is_locked, experimental_enabled, fusion_is_legacy, legacy_enabled,
)
from locales import trans
from ui._qt_builders import add_actions, make_button, make_hbox, make_vbox
from ui.algorithm_combo import desktop_alignment_lock_reason, desktop_fusion_lock_reason, fill_alignment_combo, retranslate_fusion_combo
from utils import (
    get_default_font, get_monospace_font_family, get_ui_font_family, resource_path,
    show_error_box, show_message_box, show_warning_box, style_message_box, recovery,
)
from utils.file_dialogs import FileDialog
from utils.logging_setup import get_logger
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.platform_utils import get_ui_font_families
from utils.settings_store import (
    bind_magnifier_settings, bind_wipe_divider_settings, get_last_dialog_dir, get_saved_language,
    get_settings, load_drag_export_format, load_window_settings, restore_window_layout,
    save_window_layout, save_window_settings, set_last_dialog_dir,
)
from utils.ui_utils import ask_confirmation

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
        from core.workers import ROIAlignmentWorker as worker_cls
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
    "chk_wipe_follow_right", "slider_wipe_right", "lbl_wipe_right_index", "btn_wipe",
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
_ACTIVE_DIALOG_SPECS = (
    ('account', 'AccountDialog', ('_cancel',)),
    ('depthmap', 'DepthMapDialog', ('_worker', '_export_worker', '_measurement_worker', '_visual_worker')),
    ('compare', 'CompareDialog', ('_worker', '_reference_worker', '_source_preview_workers', '_display_workers')),
    ('watermark', 'WatermarkDialog', ('_pixel_worker', '_region_worker')),
    ('scalebar', 'ScaleBarDialog', ('_pixel_worker', '_region_worker')),
    ('mosaic', 'MosaicDialog', ('worker',)),
    ('batch', 'BatchProcessingDialog', ('_import_worker', '_adaptive_worker', '_ome_preview_worker')),
    ('raw_develop', 'RawDevelopDialog', ('_preview_worker',)),
    ('batch_converter', 'BatchConverterDialog', ('worker',)),
    ('retouch', 'RetouchDialog', ('_edit_dialog', '_checkpoint_dialog', '_sharpness_worker')),
)
_SHUTDOWN_DIALOG_SPECS = (
    ('scalebar', 'ScaleBarDialog', 'pix_reg'), ('watermark', 'WatermarkDialog', 'pix_reg'),
    ('compare', 'CompareDialog', 'shutdown'), ('watch_folder', 'WatchFolderDialog', 'shutdown'),
    ('live_preview', 'LivePreviewDialog', 'shutdown'), ('batch_converter', 'BatchConverterDialog', 'close'),
    ('mosaic', 'MosaicDialog', 'mosaic'), ('batch', 'BatchProcessingDialog', 'reject_visible'),
    ('raw_develop', 'RawDevelopDialog', 'reject_visible'), ('depthmap', 'DepthMapDialog', 'reject'),
    ('roi', 'ROIRenderOptionsDialog', 'cancel_previews'),
)
_ORPHAN_POOL_SPECS = (
    ('dialogs.depthmap', '_ORPHAN_WORKERS', 'cancel', True),
    ('dialogs.retouch', '_SHARPNESS_WORKERS', 'requestInterruption', True),
    ('dialogs.roi', '_ROI_PREVIEW_WORKERS', 'request_cancel', False),
)
_WORKER_DICT_ATTRS = ('_source_decode_workers', '_source_preview_workers', '_roi_preview_workers')


def _copy_panel_attrs(host, panel, specs) -> None:
    for spec in specs:
        win_attr, panel_attr = spec if isinstance(spec, tuple) else (spec, spec)
        setattr(host, win_attr, getattr(panel, panel_attr))


def _log_suppressed(context: str) -> None:
    get_logger(__name__).debug("%s suppressed", context, exc_info=True)


def _set_checked_quiet(widget, checked: bool) -> None:
    if widget is not None:
        with QSignalBlocker(widget):
            widget.setChecked(bool(checked))


def _raise_and_focus(widget) -> None:
    widget.show()
    widget.raise_()
    widget.activateWindow()


def _reject_if_rgba(host, images) -> bool:
    if any(image.ndim == 3 and image.shape[2] == 4 for image in images):
        show_warning_box(host, trans.t('msg_warning'), trans.t('transparent_desktop_unsupported').format(path=''))
        return True
    return False


def _reset_show_aligned_label(host) -> None:
    if (btn := getattr(host, 'btn_show_aligned', None)) is not None:
        btn.setText(trans.t('btn_show_aligned'))


def _reset_roi_button(host, *, checked: bool | None = None) -> None:
    available = not host.is_crop_only_selected() and not alignment_is_locked(host, host.current_alignment_method())
    host.btn_preview_roi.setEnabled(available)
    host.btn_preview_roi.setText(trans.t("btn_roi"))
    if checked is not None:
        _set_checked_quiet(host.btn_preview_roi, checked)


def _wire_region_worker(worker, accept, failed, finished) -> None:
    worker.ready.connect(accept)
    worker.failed.connect(failed)
    worker.finished.connect(finished)


_ORIG_QMESSAGEBOX = QMessageBox


def _ask_choice_box(
    parent, title: str, text: str, buttons: tuple[tuple[str, QMessageBox.ButtonRole], ...],
    *, icon=QMessageBox.Icon.Question, default_idx: int | None = None, escape_idx: int | None = None, detailed_text: str = "",
):
    """Display a styled QMessageBox and return the clicked button and button list."""
    msg_cls = QMessageBox if QMessageBox is not _ORIG_QMESSAGEBOX else _qt_widgets.QMessageBox
    box = msg_cls(parent if isinstance(parent, QWidget) else None)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(text)
    if detailed_text:
        box.setDetailedText(detailed_text)
    created = [box.addButton(label, role) for label, role in buttons]
    if default_idx is not None and -len(created) <= default_idx < len(created):
        box.setDefaultButton(created[default_idx])
    if escape_idx is not None and -len(created) <= escape_idx < len(created):
        box.setEscapeButton(created[escape_idx])
    style_message_box(box)
    box.exec()
    clicked = box.clickedButton()
    if hasattr(box, "deleteLater"):
        box.deleteLater()
    return clicked, created


def _push_undo_entry(host, entry: dict, *, mark_dirty: bool = True) -> None:
    if mark_dirty and hasattr(host, "_mark_project_dirty"):
        host._mark_project_dirty()
    host._undo_stack.append(entry)
    if len(host._undo_stack) > getattr(host, "UNDO_LIMIT", 20):
        host._undo_stack.pop(0)
    host._redo_stack.clear()
    if callable(refresh := getattr(host, "_refresh_undo_actions", None)):
        refresh()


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


def _open_modal_dialog(parent, module_path: str, class_name: str, *args, **kwargs):
    cls = getattr(__import__(module_path, fromlist=[class_name]), class_name)
    dialog = cls(parent, *args, **kwargs)
    dialog.finished.connect(dialog.deleteLater)
    dialog.exec()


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


def _wipe_fit_pixels(frame):
    from core.source_frames import PREVIEW_EDGE, ProcessedFrame, SourceFrame, display_image
    if isinstance(frame, ProcessedFrame) or (isinstance(frame, SourceFrame) and frame.preview is None):
        return None
    image = display_image(frame)
    height, width = image.shape[:2]
    if max(width, height) <= PREVIEW_EDGE:
        return image
    scale = PREVIEW_EDGE / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    import numpy as np
    cols = ((np.arange(w) + .5) * (width / w)).astype(np.intp)
    rows = ((np.arange(h) + .5) * (height / h)).astype(np.intp)
    return image[rows[:, None], cols]


def _wipe_fit_pixmap(host, frame, metadata, *, labels=None, target='input', index=0,
                     scale_cfg=None, watermark_cfg=None, output_id=None, annotations_baked=False,
                     icc_profile=b''):
    image = _wipe_fit_pixels(frame)
    display_profile = display_profile_for(host) if getattr(host, 'enable_ui_icc_preview', True) else b''
    if not getattr(host, 'enable_ui_icc_preview', True):
        icc_profile = b''
    if image is None:
        pixmap = QPixmap(1, 1)
        pixmap.fill(Qt.GlobalColor.transparent)
    else:
        if metadata is not None and not getattr(frame, 'preview_is_display', False):
            from utils.linear_dng import develop_linear
            image = develop_linear(image, metadata)
        if labels is not None or scale_cfg or watermark_cfg:
            manager = labels if labels is not None else host.label_manager
            image = manager.display_bgr_image(
                target, image, index, output_id=output_id, source_shape=frame.shape,
                scale_cfg=scale_cfg, watermark_cfg=watermark_cfg, annotations_baked=annotations_baked)
        pixmap = (cv2_to_pixmap(image, icc_profile=icc_profile, display_profile=display_profile)
                  if (icc_profile or display_profile) else host._bgr_to_pixmap(image))
    native = (None if (image is not None and image.shape[:2] == frame.shape[:2]) else (
        frame, dict(metadata=metadata, labels=labels, target=target, index=index,
                    scale_cfg=scale_cfg, watermark_cfg=watermark_cfg,
                    icc_profile=icc_profile, display_profile=display_profile)))
    return pixmap, native


def _resolve_wipe_right_record(host, image, target):
    record = host.output_manager.record_for_image(image)
    if record is None and target == "registered":
        if (record_for_row := getattr(host.output_manager, "record_for_row", None)) is not None:
            for row in range(host.output_list.count()):
                cand = record_for_row(row)
                if cand is not None and cand.kind == "aligned" and any(f is image for f in (cand.aligned_frames or ())):
                    return cand
        selected = host.output_manager.record_for_item(host.output_list.currentItem())
        if selected is not None and selected.kind == "aligned":
            record = selected
    return record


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


def _shutdown_worker(worker, timeout_ms=1500):
    """Ask a QThread to stop, then wait; park at module scope rather than terminate()."""
    if worker is None:
        return
    if callable(interrupt := getattr(worker, "requestInterruption", None)):
        interrupt()
    if callable(cancel := getattr(worker, "cancel", None)):
        try:
            cancel()
        except Exception:
            _log_suppressed("worker cancel callback")
    elif hasattr(worker, "is_cancelled"):
        worker.is_cancelled = True
    if worker.isRunning():
        worker.quit()
        if not worker.wait(timeout_ms):
            _ORPHAN_THREADS.append(worker)


def _apply_font_family(qss: str, ui_font: str, mono_font: str) -> str:
    for stack in ('"Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif', '"Segoe UI", "Microsoft YaHei"'):
        qss = qss.replace(stack, ui_font)
    return qss.replace('Consolas, "Segoe UI", monospace', mono_font)


def _apply_application_appearance(theme, points):
    from ui.styles import get_theme_style, set_current_theme
    set_current_theme(theme, font_size=points)
    if (app := QApplication.instance()) is not None:
        app.setPalette(app.style().standardPalette())
        font = QFont()
        font.setFamilies(list(get_ui_font_families()))
        font.setPointSize(points)
        app.setFont(font)
        app.setStyleSheet(_apply_font_family(
            get_theme_style(theme, font_size=points), get_ui_font_family(), get_monospace_font_family()))


def update_manager_for(window) -> 'UpdateManager':
    """Return (creating on first use) the window's update manager."""
    if (manager := getattr(window, 'update_manager', None)) is None:
        manager = _resolve_lazy('UpdateManager')(window)
        window.update_manager = manager
    return manager


def _peek_lazy_attr(window, attr: str, private_attr: str):
    if getattr(type(window), attr, None) is getattr(OpenFocus, attr, None):
        return window.__dict__.get(private_attr)
    return getattr(window, attr, None)


def _lazy_fn(module_name: str, attr: str):
    def _call(*args, **kwargs):
        fn = getattr(__import__(module_name, fromlist=[attr]), attr)
        globals()[attr] = fn
        return fn(*args, **kwargs)
    return _call

cv2_to_pixmap = _lazy_fn('utils.image_utils', 'cv2_to_pixmap')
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

class OpenFocus(QMainWindow):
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
        from core.render_queue import RenderQueueManager
        from controllers.render_queue_store import RenderQueueStore
        from utils.app_paths import user_data_dir
        self.render_queue = RenderQueueManager(
            runner=self.render_manager.start_queued_render, cancel_runner=self.render_manager.cancel_queued_render,
            is_pipeline_busy=lambda: (not self._desktop_access.workspace_available() or self.render_manager.is_pipeline_busy()),
            parent=self)
        self.render_queue.queue_changed.connect(self._refresh_render_queue_badge)
        self.render_queue.all_jobs_finished.connect(self._on_render_queue_all_finished)
        self._render_queue_store = RenderQueueStore(self.render_queue, user_data_dir() / 'render-queue.json')

        self.output_manager, self.source_manager = _resolve_lazy('OutputManager')(self), _resolve_lazy('SourceManager')(self)
        self.label_manager, self.export_manager = _resolve_lazy('LabelManager')(self), _resolve_lazy('ExportManager')(self)
        self.transform_manager = _resolve_lazy('TransformManager')(self)
        from utils.usage_analytics import UsageAnalytics
        self.usage_analytics = UsageAnalytics(self)
        QTimer.singleShot(0, self.usage_analytics.start)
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
        from core.display_profiles import watch_display_profile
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
            (self.btn_clear_align_area.clicked, self.clear_alignment_roi),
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
            (self.chk_wipe_follow_right.toggled, self._on_wipe_follow_right_toggled),
            (self.slider_wipe_right.valueChanged, self._on_wipe_right_slider_changed),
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
        from ui.accelerator_setup import AcceleratorBanner
        from ui.menus import refresh_ai_pack_action
        self.accelerator_banner = AcceleratorBanner(self)
        self.accelerator_banner.installed.connect(self._update_dynamic_status)
        self.accelerator_banner.installed.connect(lambda: refresh_ai_pack_action(self))
        main_layout.addWidget(self.accelerator_banner)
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
        available = not reason and not self.is_crop_only_selected() and len(self.included_indices()) >= 2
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

    def _schedule_depth_warmup(self) -> None:
        from PyQt6.QtCore import QProcess
        from fusion_methods._depth_warmup import depth_cache_revision

        revision, key = depth_cache_revision(), 'runtime/depth_cache_revision'
        if revision is None or get_settings().value(key) == revision:
            return
        process = self._depth_warmup = QProcess(self)
        process.setStandardOutputFile(QProcess.nullDevice())
        process.setStandardErrorFile(QProcess.nullDevice())
        timer = self._depth_warmup_timer = QTimer(self)
        timer.setInterval(500)
        idle_ticks = 0

        def tick():
            nonlocal idle_ticks
            busy = (getattr(self, '_shutting_down', False) or self._has_work_in_flight()
                    or self._close_confirmation_active or QApplication.activeModalWidget() is not None)
            if process.state() != QProcess.ProcessState.NotRunning:
                if busy:
                    self._cancel_depth_warmup()
            elif busy:
                idle_ticks = 0
            else:
                idle_ticks += 1
                if idle_ticks == 5:
                    args = [] if getattr(sys, 'frozen', False) else [os.path.abspath(__file__)]
                    process.start(sys.executable, [*args, '--prepare-depth-cache'])

        def finished(code, status):
            timer.stop()
            if status == QProcess.ExitStatus.NormalExit and code == 0:
                get_settings().setValue(key, revision)

        process.finished.connect(finished)
        process.errorOccurred.connect(lambda _: timer.stop())
        timer.timeout.connect(tick)
        timer.start()

    def _cancel_depth_warmup(self) -> None:
        if (process := getattr(self, '_depth_warmup', None)) is not None:
            self._depth_warmup_timer.stop()
            if process.state() != process.ProcessState.NotRunning:
                process.kill()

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
            watch_dialog.refresh_alignment_choices()

    def check_for_updates(self, quiet: bool = False) -> None:
        if not quiet:
            self._show_status_message(trans.t('update_checking'), 3000)
            self._set_banner_dismissed_tag("")
        self.update_manager.check(quiet=quiet)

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

    def _update_manager(self) -> 'UpdateManager':
        return update_manager_for(self)

    def _build_update_banner(self) -> None:
        from widgets.update_banner import UpdateBanner
        self.update_banner = UpdateBanner(self)
        self.update_banner.update_requested.connect(self._on_banner_update_clicked)
        self.update_banner.whats_new_requested.connect(self._show_whats_new)
        self.update_banner.dismissed.connect(self._on_banner_dismissed)

    def _banner_dismissed_tag(self) -> str:
        try:
            from utils.settings_store import UPDATE_BANNER_DISMISSED_KEY
            return str(get_settings().value(UPDATE_BANNER_DISMISSED_KEY, "") or "")
        except Exception:
            _log_suppressed("read dismissed update banner setting")
            return ""

    def _set_banner_dismissed_tag(self, tag: str) -> None:
        try:
            from utils.settings_store import UPDATE_BANNER_DISMISSED_KEY
            settings = get_settings()
            settings.setValue(UPDATE_BANNER_DISMISSED_KEY, tag) if tag else settings.remove(UPDATE_BANNER_DISMISSED_KEY)
        except Exception:
            _log_suppressed("persist dismissed update banner setting")

    def _on_banner_dismissed(self, tag: str) -> None:
        self._set_banner_dismissed_tag(tag or self.update_manager.tag)

    def _show_update_banner(self, tag: str, ready: bool = False) -> None:
        banner = getattr(self, "update_banner", None)
        if banner is not None and tag and tag != self._banner_dismissed_tag():
            banner.show_for(tag, app_display_version(), ready=ready)

    def _on_banner_update_clicked(self) -> None:
        manager = self._update_manager()
        tag = getattr(self.update_banner, "tag", "") or manager.tag
        if manager.staged_tag():
            self.install_update_now()
        elif manager.zip_url and manager.can_self_update():
            self._apply_update_and_restart(manager.zip_url, tag)
        elif manager.setup_url:
            self._download_and_launch_update(manager.setup_url, tag)
        else:
            self._open_releases_page()

    def _show_whats_new(self) -> None:
        manager = self._update_manager()
        if not (notes := getattr(manager, "notes", "") or ""):
            self._open_releases_page()
            return
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.resize(620, 460)
        layout = make_vbox(dialog)
        view = QTextBrowser(dialog)
        view.setPlainText(notes)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(view)
        layout.addWidget(buttons)

        def refresh_labels():
            dialog.setWindowTitle(trans.t('update_available_title'))
            buttons.button(QDialogButtonBox.StandardButton.Close).setText(trans.t('btn_close'))

        refresh_labels()
        manager.notes_changed.connect(view.setPlainText)
        trans.languageChanged.connect(refresh_labels)
        try:
            dialog.exec()
        finally:
            trans.languageChanged.disconnect(refresh_labels)

    def _build_update_indicator(self) -> None:
        from ui.status_bar import SponsorLink
        bar = self.statusBar()
        container = QWidget(bar)
        layout = make_hbox(container, margins=(6, 0, 6, 0), spacing=6)
        self.lbl_update_status = QLabel("", container)
        self.update_progress = QProgressBar(container)
        self.update_progress.setFixedWidth(140)
        self.update_progress.setTextVisible(False)
        self.update_progress.setRange(0, 100)
        self.btn_update_action = make_button("", self._on_update_action_clicked, parent=container)
        self.btn_update_action.setFlat(True)
        for widget in (self.lbl_update_status, self.update_progress, self.btn_update_action):
            layout.addWidget(widget)
        bar.add_activity(container)
        container.hide()
        self.lbl_status_sponsor = SponsorLink(bar)
        self._refresh_status_sponsor()
        bar.add_sponsor(self.lbl_status_sponsor)
        bar.setVisible(True)
        self._update_indicator = container
        self.source_manager.refresh_review_text()

    def _refresh_status_sponsor(self) -> None:
        if (label := getattr(self, 'lbl_status_sponsor', None)) is not None:
            label.refresh(self.ui_theme)

    def _set_review_status(self, text: str) -> None:
        self.statusBar().set_review_status(text)

    def _show_status_message(self, text: str, timeout_ms: int = 5000) -> None:
        bar = self.statusBar()
        bar.setVisible(True)
        bar.showMessage(text, timeout_ms)

    def _refresh_update_indicator(self) -> None:
        if not hasattr(self, '_update_indicator'):
            return
        manager = _peek_lazy_attr(self, 'update_manager', '_update_manager_instance')
        action = getattr(self, 'ui_objs', {}).get('action_install_update')
        if manager is None:
            self._update_indicator.setVisible(False)
            self.statusBar().setVisible(True)
            if action is not None:
                action.setVisible(False)
            return
        from controllers.update_manager import (
            STATE_CANCELLED, STATE_CANCELLING, STATE_DOWNLOADING, STATE_FAILED, STATE_READY, STATE_STAGING,
        )
        state, tag, percent = manager.state, manager.tag, manager.percent
        self.btn_update_action.setEnabled(state != STATE_CANCELLING)
        specs = {
            STATE_STAGING: (trans.t('update_status_preparing'), True, 'btn_cancel_download'),
            STATE_CANCELLING: (trans.t('msg_update_cancel_stopping'), True, 'btn_cancel_download'),
            STATE_READY: (trans.t('update_status_ready').format(version=tag), False, 'btn_restart_now'),
            STATE_FAILED: (trans.t('update_status_failed'), False, 'btn_retry'),
            STATE_CANCELLED: (trans.t('msg_render_cancelled'), False, 'btn_retry'),
        }
        if state == STATE_DOWNLOADING:
            msg = (trans.t('update_bg_downloading').format(version=tag, percent=percent)
                   if percent >= 0 else trans.t('update_downloading'))
            self.lbl_update_status.setText(msg)
            if percent >= 0:
                self.update_progress.setRange(0, 100)
                self.update_progress.setValue(percent)
            else:
                from ui.progress import show_waiting
                show_waiting(self.update_progress)
            self.update_progress.show()
            btn_key, show = 'btn_cancel_download', True
        elif state in specs:
            msg, waiting, btn_key = specs[state]
            self.lbl_update_status.setText(msg)
            if waiting:
                from ui.progress import show_waiting
                show_waiting(self.update_progress)
                self.update_progress.show()
            else:
                self.update_progress.hide()
            show = True
        else:
            show, btn_key = False, None
        if btn_key:
            self.btn_update_action.setText(trans.t(btn_key))
            self.btn_update_action.show()
        self._update_indicator.setVisible(show)
        self.statusBar().setVisible(True)
        if action is not None:
            staged = manager.staged_tag()
            action.setVisible(bool(staged))
            if staged:
                action.setText(trans.t('menu_install_update').format(version=staged))

    def startup_update_check(self) -> None:
        if not getattr(self, "_shutting_down", False):
            self.update_manager.start_idle()

    def _on_update_state(self, state: str, tag: str, percent: int) -> None:
        from controllers.update_manager import STATE_READY
        if state == STATE_READY and tag:
            self._show_update_banner(tag, ready=True)
        elif not tag and getattr(self, "update_banner", None) is not None:
            self.update_banner.hide_banner()
        self._refresh_update_indicator()

    def _on_update_action_clicked(self) -> None:
        from controllers.update_manager import (
            STATE_CANCELLED, STATE_DOWNLOADING, STATE_FAILED, STATE_STAGING,
        )
        manager = self.update_manager
        if manager.state in (STATE_DOWNLOADING, STATE_STAGING):
            manager.cancel_download()
        elif manager.state in (STATE_FAILED, STATE_CANCELLED) and manager.zip_url:
            manager.download(manager.tag, manager.zip_url, manual=True)
        else:
            self.install_update_now()

    def install_update_now(self) -> None:
        manager = self._update_manager()
        if not manager.staged_tag():
            if manager.zip_url:
                manager.download(manager.tag, manager.zip_url, manual=True)
            return
        manager.apply_and_restart()

    def _confirm_update_quit(self) -> bool:
        clicked, (cancel_tasks, _keep) = _ask_choice_box(
            self, trans.t('msg_warning'), trans.t('msg_update_discards_work'),
            ((trans.t('btn_cancel_tasks_and_update'), QMessageBox.ButtonRole.DestructiveRole),
             (trans.t('btn_continue'), QMessageBox.ButtonRole.RejectRole)),
            default_idx=1,
        )
        if clicked is not cancel_tasks:
            return False
        self._show_status_message(trans.t('msg_update_cancel_stopping'), 5000)
        self._cancel_running_work()
        return True

    def prepare_for_update_restart(self) -> bool:
        """Protect every kind of work before the update swap script starts."""
        editor = QApplication.activeModalWidget()
        if editor is not None and editor is not self:
            editor.raise_()
            editor.activateWindow()
            return False
        if self._has_work_in_flight() and not self._confirm_update_quit():
            return False
        if self._has_work_in_flight():
            self._show_status_message(trans.t('msg_update_cancel_stopping'), 5000)
            return False
        if hasattr(self, "output_manager") and not self.output_manager.confirm_unexported_on_exit():
            return False
        if getattr(self, "_project_dirty", False) and not self._confirm_discard_project_changes(
                "msg_discard_unsaved_project_quit"):
            return False
        try:
            self.persist_settings()
            ok = recovery.write_snapshot(self)
        except OSError:
            ok = False
        if not ok:
            show_warning_box(self, trans.t('update_check_failed_title'), trans.t('msg_update_snapshot_failed'))
            return False
        return True

    def _cancel_running_work(self) -> None:
        """Cooperative stop of every long-running job (no terminate())."""
        logger = get_logger(__name__)

        def cancel(action):
            try:
                action()
            except Exception:
                logger.exception('Unable to cancel running work')

        if (loader := getattr(self, '_standalone_retouch_load_dialog', None)) is not None:
            cancel(loader.reject)
        if (render := getattr(self, 'render_manager', None)) is not None:
            cancel(render.cancel_pending_start)
            if (cw := getattr(render, 'context_worker', None)) is not None:
                cancel(cw.cancel)
            if (worker := getattr(render, 'worker', None)) is not None and worker.isRunning():
                cancel(lambda w=worker: setattr(w, 'is_cancelled', True))
        if (source := getattr(self, 'source_manager', None)) is not None:
            if getattr(source, '_load_worker', None) is not None:
                cancel(source.cancel_load)
            for worker in (getattr(source, '_review_worker', None), *tuple(getattr(source, '_retiring_review_workers', ()))):
                if worker is not None and worker.isRunning():
                    cancel(worker.cancel)
        if (exports := getattr(self, 'export_manager', None)) is not None:
            cancel(exports.cancel_active_exports)
        output = getattr(self, 'output_manager', None)
        if (dng := getattr(output, 'linear_dng_worker', None)) is not None and dng.isRunning():
            cancel(dng.cancel)
            if (progress := getattr(output, 'linear_dng_progress', None)) is not None:
                progress.setLabelText(trans.t('depth_cancelling'))
        if (batch := _peek_lazy_attr(self, 'batch_manager', '_batch_manager_instance')) is not None:
            cancel(batch._cancel_running_batch)
        if (roi := getattr(self, 'roi_alignment_worker', None)) is not None and roi.isRunning():
            cancel(roi.cancel)
        cancel(self._cancel_aligned_preview_worker)
        for name in _WORKER_DICT_ATTRS:
            for worker in tuple(getattr(self, name, {}).values()):
                if name == '_roi_preview_workers':
                    worker.next_request = None
                cancel(worker.request_cancel)
        if (accel := getattr(self, 'accelerator_banner', None)) is not None and accel.installing():
            cancel(accel.shutdown_running)
        try:
            from dialogs.depthmap import _ORPHAN_WORKERS
            for worker in tuple(_ORPHAN_WORKERS):
                if worker.isRunning():
                    cancel(worker.cancel)
        except Exception:
            logger.exception('Unable to cancel depth workers')

    def _open_releases_page(self) -> None:
        from utils.updater import RELEASES_PAGE_URL
        QDesktopServices.openUrl(QUrl(RELEASES_PAGE_URL))

    def _quit_for_update(self) -> None:
        # Use close() rather than QApplication.quit() so closeEvent drains workers/files.
        self._restart_for_update = True
        self.close()

    def set_auto_download(self, enabled: bool) -> None:
        self.update_manager.set_auto_download(enabled)
        self.persist_settings()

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
            if option == "exposure_match":
                self.exposure_match = enabled
                self.source_manager.refresh_exposure_reference_badge()
            else:
                self.base_frame_correct = enabled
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

    def _show_update_result(self, state: str, tag: str, page_url: str,
                            zip_url: str = "", setup_url: str = "") -> None:
        if state == "update":
            manager = self._update_manager()
            staged = bool(manager.staged_tag())
            self._show_update_banner(tag, ready=staged)
            if not manager.manual_check:
                return
            can_one_click = manager.can_self_update() and (bool(zip_url) or staged)
            notes = getattr(self.update_manager, "notes", "") or ""
            notes_hint = ("\n" + trans.t('update_notes_hint')) if notes else ""
            if staged:
                msg_key, primary_key = 'update_ready_text', 'btn_restart_now'
            elif can_one_click:
                msg_key, primary_key = 'update_available_oneclick_text', 'btn_update_restart'
            else:
                msg_key = 'update_available_text'
                primary_key = 'btn_download_install' if setup_url else None
            specs = []
            if primary_key:
                specs.append((trans.t(primary_key), QMessageBox.ButtonRole.AcceptRole))
            specs.extend([
                (trans.t('btn_open_downloads'), QMessageBox.ButtonRole.ActionRole),
                (trans.t('btn_later'), QMessageBox.ButtonRole.RejectRole),
            ])
            clicked, btns = _ask_choice_box(
                self, trans.t('update_available_title'),
                trans.t(msg_key).format(version=tag) + notes_hint, tuple(specs),
                icon=QMessageBox.Icon.Information, detailed_text=notes,
            )
            if manager.tag != tag:
                return
            primary_btn = btns[0] if primary_key else None
            open_btn = btns[1 if primary_key else 0]
            if primary_btn is not None and clicked is primary_btn:
                if staged:
                    self.install_update_now()
                elif can_one_click:
                    self._apply_update_and_restart(zip_url, tag)
                else:
                    self._download_and_launch_update(setup_url, tag)
            elif clicked is open_btn:
                QDesktopServices.openUrl(QUrl(page_url))
        elif not self._update_manager().manual_check:
            return
        elif state == "latest":
            from constants import app_display_version
            show_message_box(
                self, trans.t('update_up_to_date_title'),
                f"{trans.t('update_up_to_date_text')}\n{trans.t('update_banner_hint').format(current=app_display_version())}",
                icon=QMessageBox.Icon.Information,
            )
        else:
            show_message_box(self, trans.t('update_check_failed_title'),
                             trans.t('update_check_failed_text'), icon=QMessageBox.Icon.Warning)

    def open_project_dialog(self) -> None:
        from utils.project_file import PROJECT_SUFFIX
        if not self._confirm_discard_project_changes("msg_discard_unsaved_project"):
            return
        path, _ = FileDialog.getOpenFileName(
            self, trans.t('menu_open_project'), get_last_dialog_dir(), f"OpenFocus Project (*{PROJECT_SUFFIX})")
        if path:
            self._load_project_path(path, remember_directory=True)

    def open_project_path(self, path: str) -> None:
        if self._confirm_discard_project_changes("msg_discard_unsaved_project"):
            self._load_project_path(path)

    def _load_project_path(self, path: str, *, remember_directory: bool = False) -> None:
        from utils.project_file import apply_project, validate_project_for_open
        ok, err, state = validate_project_for_open(self, path)
        if not ok:
            if err:
                record_feature_event(feature="project_open", outcome="failed", source="gui")
                show_warning_box(self, trans.t("msg_error"), err)
            return
        if remember_directory:
            set_last_dialog_dir(path)
        if "retouch_session" in state:
            self._open_resumable_retouch_project(path, state)
            return

        def loaded():
            self.project_path = path
            self._clear_project_dirty()
            if state.get("sources_relocated"):
                self._mark_project_dirty()
            self.add_recent_project(path)

        def finished(error):
            outcome = "success" if error is None else ("cancelled" if error.startswith("CANCELLED") else "failed")
            record_feature_event(feature="project_open", outcome=outcome, source="gui",
                                 error_code="io_error" if outcome == "failed" else None)

        try:
            apply_project(self, state, on_loaded=loaded, on_finished=finished)
        except Exception as exc:
            record_feature_event(feature="project_open", outcome="failed", source="gui", error_code=exc)
            raise

    def _open_resumable_retouch_project(self, path, state) -> None:
        if getattr(self, '_standalone_retouch_load_dialog', None) is not None:
            return
        from controllers.output_manager import OutputRecord
        from dialogs.retouch import RetouchDialog, RetouchProjectLoadDialog
        loader = RetouchProjectLoadDialog(path, state, self)
        self._standalone_retouch_load_dialog = loader
        try:
            loader.start()
            error = loader.worker.error
            cancelled = loader.cancel_requested or loader.worker.cancelled
            loaded = loader.worker.result
            loader.worker.result = None
        finally:
            self._standalone_retouch_load_dialog = None
            loader.worker.deleteLater()
            loader.deleteLater()
        if cancelled or getattr(self, '_shutting_down', False):
            record_feature_event(feature="project_open", outcome="cancelled", source="gui")
            return
        if error or loaded is None:
            record_feature_event(feature="project_open", outcome="failed", source="gui",
                                 error_code="io_error" if error else None)
            if error:
                show_message_box(self, trans.t("msg_error"), trans.t("retouch_project_open_failed"),
                                 error, QMessageBox.Icon.Critical)
            return
        document, context, label, displays = loaded
        record = OutputRecord.create(document.base, label, context=context)
        record.display_name = state['retouch_session'].get('display_name', '')
        try:
            dialog = RetouchDialog(self, record=record, document=document, project_path=path,
                                   initial_displays=displays, apply_callback=self._apply_retouch_output)
        except Exception as exc:
            record_feature_event(feature="project_open", outcome="failed", source="gui", error_code=exc)
            show_message_box(self, trans.t("msg_error"), trans.t("retouch_project_open_failed"),
                             str(exc), QMessageBox.Icon.Critical)
            return
        del document, context, record, displays, loaded
        self.add_recent_project(path)
        record_feature_event(feature="project_open", outcome="success", source="gui")
        dialog.exec()

    def save_project_dialog(self, save_as: bool = False) -> None:
        from utils.project_file import PROJECT_SUFFIX, save_project, suggest_project_path
        target = getattr(self, "project_path", None)
        if save_as or not target:
            suggested = suggest_project_path(self) or os.path.join(
                get_last_dialog_dir() or os.path.expanduser("~"), "OpenFocus" + PROJECT_SUFFIX)
            path, _ = FileDialog.getSaveFileName(
                self, trans.t('menu_save_project'), suggested, f"OpenFocus Project (*{PROJECT_SUFFIX})")
            if not path:
                return
            if not path.endswith(PROJECT_SUFFIX):
                path += PROJECT_SUFFIX
            set_last_dialog_dir(path)
            target = path
        ok, err = save_project(self, target)
        record_feature_event(feature="project_save", outcome="success" if ok else "failed",
                             source="gui", error_code=None if ok else "io_error")
        if ok:
            self.project_path = target
            self._clear_project_dirty()
            message = trans.t('msg_project_saved_config').format(path=target)
            try:
                pending = len(self.output_manager.protected_records())
            except Exception:
                pending = 0
            if pending:
                message += " " + trans.t('msg_project_unexported_note').format(n=pending)
            self._show_status_message(message, 8000)
        else:
            show_warning_box(self, trans.t("msg_error"), trans.t('msg_project_save_failed').format(err=err))

    def save_template_dialog(self) -> None:
        from utils.project_file import TEMPLATE_SUFFIX, save_template
        path, _ = FileDialog.getSaveFileName(
            self, trans.t('menu_save_template'), get_last_dialog_dir(), f"OpenFocus Template (*{TEMPLATE_SUFFIX})")
        if not path:
            return
        if not path.lower().endswith(TEMPLATE_SUFFIX):
            path += TEMPLATE_SUFFIX
        try:
            save_template(self, path)
            set_last_dialog_dir(path)
            self._show_status_message(trans.t('msg_template_saved'), 8000)
        except (OSError, ValueError, TypeError) as exc:
            show_warning_box(self, trans.t('msg_error'), str(exc))

    def open_template_dialog(self) -> None:
        from utils.project_file import TEMPLATE_SUFFIX, apply_template, load_template
        path, _ = FileDialog.getOpenFileName(
            self, trans.t('menu_open_template'), get_last_dialog_dir(),
            f"OpenFocus Template, Recipe or Project (*{TEMPLATE_SUFFIX} *.json *.ofproj)")
        if not path:
            return
        try:
            apply_template(self, load_template(path))
            set_last_dialog_dir(path)
            self._show_status_message(trans.t('msg_template_applied'), 8000)
        except (OSError, ValueError, TypeError) as exc:
            show_warning_box(self, trans.t('msg_error'), str(exc))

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

    def _confirm_discard_project_changes(self, action_key: str) -> bool:
        if not getattr(self, "_project_dirty", False):
            return True
        clicked, (save_button, discard, _cancel) = _ask_choice_box(
            self, trans.t("msg_warning"), trans.t(action_key),
            ((trans.t("menu_save_project"), QMessageBox.ButtonRole.AcceptRole),
             (trans.t("btn_discard_changes"), QMessageBox.ButtonRole.DestructiveRole),
             (trans.t("btn_cancel"), QMessageBox.ButtonRole.RejectRole)),
            default_idx=2,
        )
        if clicked is save_button:
            self.save_project_dialog(save_as=False)
            return not getattr(self, "_project_dirty", False)
        return clicked is discard

    def load_demo_stack(self, *, on_loaded=None) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_close_confirmation_active", False):
            return

        def _after_demo():
            if getattr(self, "_shutting_down", False):
                return
            if hasattr(self, "add_recent_file"):
                self.add_recent_file(self.current_folder_path)
            if callable(on_loaded):
                on_loaded()

        self.source_manager._start_load_worker(demo=True, scale=1.0, append=False, on_success=_after_demo)

    def _apply_update_and_restart(self, zip_url: str, tag: str) -> None:
        from utils import self_update
        from utils.updater import RELEASES_PAGE_URL
        if not self_update.is_frozen():
            QDesktopServices.openUrl(QUrl(RELEASES_PAGE_URL))
            return
        update_manager_for(self).download_and_apply(tag, zip_url)

    def _stage_and_restart(self, zip_path: str, staging_root: str, tag: str) -> None:
        update_manager_for(self).stage_and_handoff(zip_path, staging_root, tag)

    def _download_and_launch_update(self, url: str, tag: str) -> None:
        """Download the installer on a worker thread, then offer to run it."""
        running = getattr(self, "_update_download_worker", None)
        if running is not None and running.isRunning():
            show_warning_box(self, trans.t('update_check_failed_title'), trans.t('msg_update_in_progress'))
            return
        from pathlib import Path
        from core.frame_storage import storage_directory
        import shutil
        import tempfile
        from utils import updater
        from utils.self_update import sanitize_tag

        if not url or (asset := update_manager_for(self).installer_for(tag, url)) is None:
            QDesktopServices.openUrl(QUrl(updater.RELEASES_PAGE_URL))
            return
        try:
            staging_dir = tempfile.mkdtemp(prefix='OpenFocus-update-', dir=storage_directory())
        except OSError as exc:
            show_warning_box(self, trans.t('update_check_failed_title'), str(exc))
            return
        suffix = 'setup.exe' if sys.platform == 'win32' else 'macos.dmg'
        dest = os.path.join(staging_dir, f'OpenFocus-{sanitize_tag(tag)}-{suffix}')

        class _DownloadWorker(QThread):
            progress = pyqtSignal(int, int)
            done = pyqtSignal(bool, str)

            def __init__(self):
                super().__init__()
                self._cancelled = False

            def cancel(self) -> None:
                self._cancelled = True

            def run(self) -> None:
                try:
                    updater.download_verified_installer(
                        url, dest, digest=asset.digest, size=asset.size,
                        on_progress=lambda d, tt: self.progress.emit(d, tt),
                        should_cancel=lambda: self._cancelled)
                    self.done.emit(True, dest)
                except Exception as exc:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    self.done.emit(False, str(exc))

        self._update_progress = QProgressDialog(
            trans.t('update_downloading'), trans.t('btn_cancel_download'), 0, 100, self)
        self._update_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._update_progress.setMinimumDuration(0)
        self._update_progress.setWindowTitle(trans.t('update_downloading'))

        def _on_download_done(ok: bool, message: str) -> None:
            self._update_progress.close()
            if getattr(self, '_shutting_down', False):
                if ok:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                return
            if not ok:
                if message != "download cancelled":
                    show_warning_box(self, trans.t('update_check_failed_title'), message)
                return
            confirmed = ask_confirmation(
                self, trans.t('update_downloaded_title'), trans.t('update_run_installer'),
                cancel=QMessageBox.StandardButton.No, default_cancel=False)
            if not confirmed or getattr(self, '_shutting_down', False):
                shutil.rmtree(staging_dir, ignore_errors=True)
                return
            try:
                staging_root = Path(staging_dir).resolve(strict=True)
                installer = Path(message).resolve(strict=True)
                if installer != staging_root / Path(dest).name or not installer.is_file():
                    raise ValueError(trans.t('msg_update_stage_failed'))
                if sys.platform == 'win32':
                    os.startfile(str(installer))
                else:
                    import subprocess
                    subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(installer)])
            except (OSError, RuntimeError, ValueError) as exc:
                shutil.rmtree(staging_dir, ignore_errors=True)
                show_warning_box(self, trans.t('update_check_failed_title'), str(exc))

        worker = self._update_download_worker = _DownloadWorker()
        worker.progress.connect(lambda d, t: self._update_progress.setValue(int(d * 100 / max(1, t))))
        worker.done.connect(_on_download_done)
        self._update_progress.canceled.connect(worker.cancel)
        worker.start()

    def remove_scale_bar(self, where: str) -> None:
        """Remove the bar from the requested canvas or everywhere."""
        from utils import scalebar
        previous = self._capture_scalebar_state()
        candidate = dict(previous)
        scalebar.remove_live_target(candidate, "registered,output" if where == "output" else where)
        self.scale_bar_enabled, self.scale_bar_target = candidate["enabled"], candidate["target"]
        if where in ("all", "output"):
            for row in range(self.output_list.count()):
                record = self.output_manager.record_for_row(row)
                if record is not None and not record.annotations_baked:
                    record.scale_bar_config = None
                    record.scale_bar_initialized = True
        if self._capture_scalebar_state() == previous:
            self.statusBar().showMessage(trans.t("scalebar_none_msg"), 6000)
            return
        self.push_scalebar_undo(previous)
        self.persist_settings()
        self.refresh_annotation_views()
        msg_key = {"source": "scalebar_removed_source", "output": "scalebar_removed_output",
                   "all": "scalebar_removed_all"}.get(where, "scalebar_none_msg")
        self.statusBar().showMessage(trans.t(msg_key), 6000)

    def remove_watermark(self, where: str) -> None:
        """Clear one watermark scope, leaving the other scopes intact."""
        from utils import watermark
        previous = self._capture_watermark_state()
        item = getattr(self, "output_list", None)
        selected = (self.output_manager.record_for_item(item.currentItem())
                    if item is not None and item.currentItem() is not None else None)
        watermark.remove_target(self, where, selected)
        baked = any(getattr(record, "watermark_baked", False) for record in watermark._iter_records(self))
        if self._capture_watermark_state() == previous:
            self.statusBar().showMessage(
                trans.t("watermark_baked_notice" if baked and where in ("output", "all") else "watermark_none_msg"),
                6000)
            return
        self.push_watermark_undo(previous)
        self.persist_settings()
        try:
            recovery.write_snapshot(self)
        except Exception:
            _log_suppressed("recovery write_snapshot")
        self.refresh_annotation_views()
        if where == "all" and baked:
            msg_key = "watermark_removed_all_baked"
        else:
            msg_key = {"source": "watermark_removed_source", "registered": "watermark_removed_registered",
                       "output": "watermark_removed_output", "all": "watermark_removed_all"}.get(
                           where, "watermark_none_msg")
        self.statusBar().showMessage(trans.t(msg_key), 6000)

    def _sync_watermark_actions(self) -> None:
        if (action := getattr(self, "ui_objs", {}).get("action_watermark_add")) is not None:
            action.setEnabled(bool(
                getattr(self, "raw_images", ()) or getattr(self, "registration_results", ())
                or getattr(self, "fusion_result", None) is not None or getattr(self, "fusion_results", ())))
        self._sync_substack_actions()

    def _sync_substack_actions(self) -> None:
        if (action := getattr(self, "ui_objs", {}).get("action_render_substacks")) is None:
            return
        if self.is_crop_only_selected():
            action.setEnabled(False)
            return
        try:
            active_count = len(self.included_indices())
        except Exception:
            active_count = len(getattr(self, "raw_images", ()) or ())
        action.setEnabled(active_count >= 4)

    def _sync_crop_only_actions(self) -> None:
        crop_only = self.is_crop_only_selected()
        ui = getattr(self, "ui_objs", {})
        for key in ("action_method_compare", "menu_depth_map"):
            if (action := ui.get(key)) is not None:
                action.setEnabled(not crop_only)
        self._sync_substack_actions()

    def show_render_substacks_dialog(self) -> None:
        if self.is_crop_only_selected() or self.current_fusion_method() == "none":
            show_warning_box(self, trans.t("substack_dialog_title"), trans.t("substack_need_fusion_method"))
            return
        included = self.included_indices()
        if len(included) < 4:
            show_warning_box(self, trans.t("substack_dialog_title"), trans.t("substack_need_frames"))
            return
        from dialogs.render_substacks import RenderSubstacksDialog
        from utils.watermark import stack_lineage
        source = self.raw_images
        revision = getattr(self, "source_revision", 0)
        lineage = stack_lineage(self)
        saved_lineage, settings = getattr(self, "_substack_dialog_settings", (None, None))
        dialog = RenderSubstacksDialog(
            self, frame_count=len(included), included_indices=included,
            fusion_method=self.current_fusion_method(), alignment_method=self.current_alignment_method(),
            theme=getattr(self, "ui_theme", "light"), settings=settings if lineage == saved_lineage else None,
            pipeline_busy=lambda: self.render_queue.is_running() or self.render_manager.is_pipeline_busy(),
        )
        try:
            action = dialog.exec()
            if action not in (QDialog.DialogCode.Accepted, dialog.Enqueue):
                return
            if (self.raw_images is not source or getattr(self, "source_revision", 0) != revision
                    or stack_lineage(self) != lineage or self.included_indices() != included):
                self.statusBar().showMessage(trans.t("msg_render_stack_changed"), 8000)
                return
            ranges, auto_restack = dialog.substack_ranges(), dialog.auto_restack()
            if action == dialog.Enqueue:
                job_id = self.enqueue_render_job(
                    method=self.current_fusion_method(), align_method=self.current_alignment_method(),
                    frame_indices=included,
                    options={"substack_plan": {
                        "ranges": tuple((span.start, span.end) for span in ranges),
                        "auto_restack": auto_restack,
                    }},
                    label=trans.t("substack_preview_summary").format(
                        substacks=len(ranges), frames=len(included), overlap=dialog.overlap()),
                )
                if job_id is None:
                    return
            else:
                self.render_manager.start_substack_render(ranges, auto_restack=auto_restack)
            self._substack_dialog_settings = lineage, dialog.plan_settings()
        finally:
            dialog.deleteLater()

    def refresh_annotation_views(self) -> None:
        """Redraw both canvases after label or scale-bar state changes."""
        self.invalidate_annotation_caches()
        self.output_manager.refresh_annotation_export_state()
        self._sync_watermark_actions()
        try:
            if self.current_display_index is not None and self.stack_images:
                self.update_source_view(self.current_display_index)
        except Exception:
            _log_suppressed("refresh source annotation view")
        try:
            if (item := self.output_list.currentItem()) is not None:
                self.output_manager.display_output_image_in_result_view(item)
            elif self.fusion_result is not None:
                self.output_manager.show_fusion_result()
            elif self.registration_results:
                self.output_manager.show_registration_result(getattr(self, "current_result_index", 0))
        except Exception:
            _log_suppressed("refresh output annotation view")
        if getattr(self, "wipe_active", False):
            self._update_wipe_images()

    def show_scale_bar_dialog(self) -> None:
        _open_modal_dialog(self, "dialogs.scalebar", "ScaleBarDialog")

    def show_watermark_dialog(self) -> None:
        _open_modal_dialog(self, "dialogs.watermark", "WatermarkDialog")

    def show_depth_map_dialog(self) -> None:
        if self.is_crop_only_selected() or _reject_if_rgba(self, self.raw_images):
            return
        from dialogs.depthmap import DepthMapDialog
        DepthMapDialog(self).exec()

    def show_standalone_retouch(self) -> None:
        if (getattr(self, '_shutting_down', False)
                or getattr(self, '_standalone_retouch_load_dialog', None) is not None):
            return
        from controllers.output_manager import OutputRecord
        from dialogs.retouch import RetouchDialog, StandaloneRetouchLoadDialog

        show_message_box(self, trans.t('standalone_retouch_action'),
                         trans.t('standalone_retouch_intro'), '', QMessageBox.Icon.Information)
        image_filter = 'PNG / TIFF / JPEG / BMP (*.png *.tif *.tiff *.jpg *.jpeg *.bmp)'
        result_path, _ = FileDialog.getOpenFileName(
            self, trans.t('standalone_retouch_result'), get_last_dialog_dir(), image_filter)
        if not result_path:
            return
        source_paths, _ = FileDialog.getOpenFileNames(
            self, trans.t('standalone_retouch_sources'), os.path.dirname(result_path), image_filter)
        if not source_paths:
            return
        set_last_dialog_dir(os.path.dirname(result_path))
        try:
            loader = StandaloneRetouchLoadDialog(result_path, source_paths, self)
            self._standalone_retouch_load_dialog = loader
            try:
                loader.start()
                if loader.worker.error is not None:
                    raise loader.worker.error
                loaded = loader.worker.result
            finally:
                self._standalone_retouch_load_dialog = None
                loader.deleteLater()
            if getattr(self, '_shutting_down', False) or loader.worker.cancelled or loaded is None:
                return
            image, context = loaded
            record = OutputRecord.create(image, os.path.basename(result_path), context=context)

            def apply_selected(base, edited):
                success, message = self._apply_retouch_output(base, edited)
                if success:
                    protected = getattr(self, '_standalone_retouch_paths', set())
                    protected.update([result_path, *source_paths])
                    self._standalone_retouch_paths = protected
                return success, message

            RetouchDialog(self, record=record, apply_callback=apply_selected,
                          input_paths=[result_path, *source_paths]).exec()
        except Exception as exc:
            show_message_box(self, trans.t('msg_error'), trans.t('msg_proc_error'), str(exc), QMessageBox.Icon.Critical)

    def show_retouch_dialog(self, item=None) -> None:
        from dialogs.retouch import RetouchDialog
        if item is not None and not hasattr(item, "data"):
            item = None
        if self.output_list.count() == 0:
            show_warning_box(self, trans.t("msg_no_result_title"), trans.t("retouch_need_result"))
            return
        if item is None:
            selected = self.output_list.selectedItems()
            if len(selected) > 1:
                show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_multi_selection"))
                return
            item = selected[0] if len(selected) == 1 else None
        if item is None:
            show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_select_result"))
            return
        self.output_list.clearSelection()
        item.setSelected(True)
        self.output_list.setCurrentItem(item)
        record = self.output_manager.record_for_item(item)
        if record is not None and record.image is not None and _reject_if_rgba(self, (record.image,)):
            return
        if record is None or not record.retouchable:
            show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_no_source"))
            return
        try:
            RetouchDialog(self, record=record, apply_callback=self._apply_retouch_output).exec()
        except Exception as exc:
            show_message_box(self, trans.t("msg_error"), trans.t("msg_proc_error"), str(exc), QMessageBox.Icon.Critical)

    def _apply_retouch_output(self, base_record, image):
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        profile = (profile_stack_inputs(frames=[image] if image is not None else ())
                   if is_feature_telemetry_enabled() else {})
        try:
            self.output_manager.add_retouched_output(base_record, image)
            self.statusBar().showMessage(f"{trans.t('retouch_applied')} · {trans.t('retouch_unexported')}", 8000)
            try:
                recovery.write_snapshot(self)
            except Exception:
                _log_suppressed("retouch recovery write_snapshot")
            record_feature_event(feature="retouch", outcome="success", source="gui", **profile)
            return True, ""
        except Exception as exc:
            _log_suppressed("retouch output publish")
            record_feature_event(feature="retouch", outcome="failed", source="gui", error_code=exc, **profile)
            return False, str(exc)

    def show_advanced_settings_dialog(self) -> None:
        _open_modal_dialog(self, "dialogs.advanced_settings", "AdvancedSettingsDialog")

    def show_raw_develop_dialog(self) -> None:
        _open_modal_dialog(self, "dialogs.raw_develop", "RawDevelopDialog", theme=getattr(self, "ui_theme", None))

    def _settings_reset_busy(self) -> bool:
        render = self.render_manager
        update_mgr = _peek_lazy_attr(self, 'update_manager', '_update_manager_instance')
        return (self._has_work_in_flight() or self.source_manager._reset_busy()
                or self.source_manager._review_worker is not None
                or bool(getattr(render, '_render_pending', False))
                or render._render_after_load is not None or render._compare_mode
                or getattr(render, '_substack_mode', False)
                or (update_mgr is not None and update_mgr.is_busy())
                or QApplication.activeModalWidget() is not None
                or any(dialog.isVisible() for dialog in self.findChildren(QDialog)))

    def restore_default_settings(self) -> None:
        if self._settings_reset_busy():
            show_warning_box(self, trans.t('action_restore_defaults'), trans.t('restore_defaults_busy'))
            return
        clicked, (restore, _cancel) = _ask_choice_box(
            self, trans.t('action_restore_defaults'), trans.t('restore_defaults_confirm'),
            ((trans.t('restore_defaults_button'), QMessageBox.ButtonRole.DestructiveRole),
             (trans.t('btn_cancel'), QMessageBox.ButtonRole.RejectRole)),
            default_idx=1, escape_idx=1,
        )
        if clicked is not restore:
            return
        if self._settings_reset_busy():
            show_warning_box(self, trans.t('action_restore_defaults'), trans.t('restore_defaults_busy'))
            return
        from utils.settings_store import restore_default_settings
        try:
            with self._restore_scope():
                restore_default_settings(self)
                self.lbl_source_img.reset_magnifier_settings()
                self.lbl_result_img.reset_magnifier_settings()
                self.wipe_widget.set_divider_ratio()
                configure_storage_directory(self.storage_directory)
                self.drag_export_format = '.jpg'
                self.reset_to_default()
                self.apply_theme(self.theme_mode)
                self.set_use_gpu(self.use_gpu)
                self.set_ui_icc_preview(self.enable_ui_icc_preview)
            self.persist_settings()
        except Exception as exc:
            show_message_box(self, trans.t('msg_error'), trans.t('msg_save_failed_text'), str(exc), QMessageBox.Icon.Critical)
            return
        self.update_ui_text()
        self.statusBar().showMessage(trans.t('restore_defaults_done'), 5000)

    def show_compare_dialog(self) -> None:
        if self.is_crop_only_selected():
            return
        if not self.raw_images or len(self.raw_images) < 2:
            show_warning_box(self, trans.t("msg_no_images_title"), trans.t("msg_render_need_images_text"))
            return
        if not _reject_if_rgba(self, self.raw_images):
            from dialogs.compare import CompareDialog
            CompareDialog(self).exec()

    def _cached_live_preview_transforms(self, included):
        n = len(included)
        if n < 2:
            return None
        manager = getattr(self, "render_manager", None)
        diagnostic = getattr(manager, "alignment_diagnostics", None) if manager is not None else None
        if not diagnostic:
            return None
        try:
            entries, _names, indices = diagnostic
        except (TypeError, ValueError):
            return None
        if not entries or list(indices) != included:
            return None
        transforms, found_any = [None] * n, False
        for entry in entries:
            idx = entry.get("frame_index")
            if isinstance(idx, int) and 0 <= idx < n and (mat := entry.get("transform")) is not None:
                transforms[idx] = mat
                found_any = True
        return transforms if found_any else None

    def open_live_preview(self):
        if self.is_crop_only_selected():
            return None
        if reason := desktop_alignment_lock_reason(self, self.current_alignment_method()):
            self._show_status_message(reason, 6000)
            return None
        images, filenames, included = self.effective_stack()
        if len(images) < 2:
            show_warning_box(self, trans.t("msg_no_images_title"), trans.t("live_preview_need_two_frames"))
            return None
        if _reject_if_rgba(self, images):
            return None
        existing = getattr(self, "_live_preview_dialog", None)
        current_rev = int(getattr(self, "source_revision", 0))
        if existing is not None:
            try:
                if existing.isVisible() and existing.matches_stack(images, current_rev):
                    _raise_and_focus(existing)
                    return existing
                existing.close()
            except RuntimeError:
                pass
            self._live_preview_dialog = None

        from dialogs.live_preview import LivePreviewDialog
        preview_methods = live_preview_fusion_ids()
        method = self.current_fusion_method()
        if method not in preview_methods:
            method = FUSION_DEFAULT if FUSION_DEFAULT in preview_methods else preview_methods[0]
        alignment = self.current_alignment_method()
        cached_transforms = aligned_frames = None
        if self._has_matching_cached_alignment(included):
            cached_transforms, aligned_frames = self._cached_live_preview_transforms(included), self.aligned_images

        dialog = self._live_preview_dialog = LivePreviewDialog(
            self, images=images, filenames=filenames, source_indices=included,
            initial_method=method, method_params={m: self.fusion_parameters_for(m) for m in preview_methods},
            alignment_method=alignment, registration_params=self.registration_parameters_for(alignment),
            cached_transforms=cached_transforms, aligned_frames=aligned_frames,
            source_revision=current_rev, theme=getattr(self, "ui_theme", "light"),
        )

        def _clear_ref(*_args):
            if getattr(self, "_live_preview_dialog", None) is dialog:
                self._live_preview_dialog = None

        dialog.finished.connect(_clear_ref)
        dialog.destroyed.connect(_clear_ref)
        _raise_and_focus(dialog)
        return dialog

    def apply_flat_field_to_stack(self, gain, remove_index=None, prepared=None, reference=None) -> bool:
        if _reject_if_rgba(self, self.raw_images):
            return False
        import time as _time
        from utils.dust_map import apply_flat_field_stack
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        from core.resource_policy import ResourceLimitError
        t0 = _time.time()
        ff_profile = (profile_stack_inputs(frames=self.raw_images, paths=getattr(self, "image_source_paths", ()))
                      if is_feature_telemetry_enabled() else {})

        def _emit_ff(outcome: str, err=None) -> None:
            record_feature_event(
                feature="flat_field", outcome=outcome, source="gui",
                duration_ms=int(round((_time.time() - t0) * 1000)),
                **({"error_code": err} if err is not None else {}), **ff_profile,
            )

        try:
            if prepared is None:
                from utils.frame_pixels import run_pixel_worker
                raw, base = tuple(self.raw_images), tuple(getattr(self, 'base_images', ()) or ())
                corrected_raw, corrected_base = run_pixel_worker(
                    self, trans.t('dust_title'),
                    lambda: (apply_flat_field_stack(raw, gain), apply_flat_field_stack(base, gain) if base else None))
            else:
                corrected_raw, corrected_base = prepared
            if (len(corrected_raw) != len(self.raw_images)
                    or (corrected_base is not None and len(corrected_base) != len(self.base_images))
                    or (remove_index is not None and not 0 <= remove_index < len(corrected_raw))):
                return False
            corrected_raw = [image for i, image in enumerate(corrected_raw) if i != remove_index]
            if corrected_base is not None:
                corrected_base = [image for i, image in enumerate(corrected_base) if i != remove_index]
        except ResourceLimitError as exc:
            _emit_ff("failed", exc)
            show_warning_box(self, trans.t("msg_error"), str(exc))
            return False
        except (ValueError, MemoryError) as exc:
            get_logger("openfocus").warning("flat-field apply failed: %s", exc)
            _emit_ff("failed", exc)
            show_warning_box(self, trans.t("msg_error"), trans.t("dust_err_not_white"))
            return False
        try:
            self.push_undo()
        except Exception as exc:
            if is_feature_telemetry_enabled():
                _emit_ff("failed", exc)
            raise
        self.raw_images = corrected_raw
        if corrected_base is not None:
            self.base_images = corrected_base
        if remove_index is not None:
            for attr in ("image_filenames", "image_source_paths", "image_source_exifs", "image_icc_profiles"):
                setattr(self, attr, [v for i, v in enumerate(getattr(self, attr)) if i != remove_index])
            self.source_manager.remap_source_rows_after_delete((remove_index,))
        cur_scale = float(getattr(self, "current_scale_factor", 1.0) or 1.0)
        base_scale = float(getattr(self, "base_scale_factor", 1.0) or 1.0)
        if reference and remove_index is None and abs(cur_scale - base_scale) < 1e-9:
            self.source_transforms = [*getattr(self, "source_transforms", []),
                                      {"operation": "flat_field", **reference, "scale": cur_scale}]
        else:
            self.unrecoverable_source_changes = [*(getattr(self, "unrecoverable_source_changes", []) or []),
                                                 trans.t('dust_title')]
        if hasattr(self.get_or_create_source_pixmap, "cache_clear"):
            self.get_or_create_source_pixmap.cache_clear()
        self.transform_manager._invalidate_processing_results(clear_output_view=True, preserve_outputs=True)
        index = getattr(self, "current_display_index", 0)
        if remove_index is not None and remove_index < index:
            index -= 1
        self.transform_manager.reload_image_stack(initial_index=index)
        self.statusBar().showMessage(trans.t('dust_applied').format(n=len(self.raw_images), t=_time.time() - t0), 5000)
        if is_feature_telemetry_enabled():
            _emit_ff("success")
        return True

    def show_quick_start(self) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_close_confirmation_active", False):
            return
        from dialogs.welcome import WelcomeDialog
        if any(dialog.isVisible() for dialog in self.findChildren(WelcomeDialog)):
            return
        dialog = WelcomeDialog(self, main_window=self)
        try:
            dialog.exec()
        finally:
            if not sip.isdeleted(dialog):
                dialog.deleteLater()

    def start_guided_tour(self, *, load_demo_if_empty: bool = True) -> None:
        if getattr(self, "_shutting_down", False) or getattr(self, "_close_confirmation_active", False):
            return
        from ui.onboarding_tour import OnboardingTour
        if (tour := getattr(self, "_onboarding_tour", None)) is None:
            tour = self._onboarding_tour = OnboardingTour(self)
        tour.start()
        if not load_demo_if_empty or self.raw_images:
            return
        app = QApplication.instance()
        if (isinstance(app, OpenFocusApplication) and app.main_window is self
                and (app._pending or app._import_queue or app._import_processing)):
            return
        source = self.source_manager
        if (getattr(source, "_load_worker", None) is None
                and not self._has_work_in_flight() and not source._render_blocks_load()
                and QApplication.activeModalWidget() is None):
            self.load_demo_stack()

    _BOUNDED_SOURCE_PREVIEW_MAX_ENTRIES = 16
    _BOUNDED_SOURCE_PREVIEW_MAX_BYTES = 24 * 1024 * 1024

    def _has_bounded_source_score(self, frame) -> bool:
        fid = id(frame)
        if (scores := self.__dict__.get('_bounded_source_scores')) and (e := scores.get(fid)) and e[0] is frame and e[1] is not None:
            return True
        if (cache := self.__dict__.get('_bounded_source_previews')) and (e := cache.get(fid)) and e[0] is frame and e[2] is not None:
            return True
        return False

    def _remember_bounded_source_preview(self, frame, preview_img, score=None) -> None:
        fid = id(frame)
        if score is not None:
            self.__dict__.setdefault('_bounded_source_scores', {})[fid] = (frame, score)
        if preview_img is None:
            return
        cache = self.__dict__.get('_bounded_source_previews')
        if not isinstance(cache, OrderedDict):
            cache = self._bounded_source_previews = OrderedDict()
            self._bounded_source_preview_bytes = 0
        total_bytes = int(self.__dict__.get('_bounded_source_preview_bytes', 0))
        if (existing := cache.pop(fid, None)) is not None and existing[1] is not None:
            total_bytes = max(0, total_bytes - existing[1].nbytes)
        if score is None:
            score_entry = self.__dict__.get('_bounded_source_scores', {}).get(fid)
            if score_entry is not None and score_entry[0] is frame:
                score = score_entry[1]
            elif existing is not None and existing[0] is frame:
                score = existing[2]
        cache[fid] = (frame, preview_img, score)
        total_bytes += preview_img.nbytes
        while len(cache) > self._BOUNDED_SOURCE_PREVIEW_MAX_ENTRIES or total_bytes > self._BOUNDED_SOURCE_PREVIEW_MAX_BYTES:
            _, evicted = cache.popitem(last=False)
            if evicted[1] is not None:
                total_bytes = max(0, total_bytes - evicted[1].nbytes)
        self._bounded_source_preview_bytes = total_bytes

    def get_or_create_source_pixmap(self, index: int):
        if 0 <= index < len(self.stack_images):
            lru = self.__dict__.setdefault('_source_pixmap_lru', [])
            if self.stack_images[index] is None and index < len(self.raw_images):
                from core.source_frames import PREVIEW_EDGE, SourceFrame, display_image
                frame = self.raw_images[index]
                bounded = self.__dict__.get('_bounded_source_previews')
                entry = bounded.get(id(frame)) if bounded else None
                if entry is not None and entry[0] is frame and entry[1] is not None:
                    image = entry[1]
                    if hasattr(bounded, 'move_to_end'):
                        bounded.move_to_end(id(frame))
                else:
                    image = display_image(frame)
                    h, w = image.shape[:2]
                    if max(h, w) > 1024:
                        _cv2 = _resolve_lazy('cv2')
                        factor = 1024 / max(h, w)
                        image = _cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))),
                                            interpolation=_cv2.INTER_AREA)
                        if not isinstance(frame, SourceFrame):
                            pf = PREVIEW_EDGE / max(image.shape[:2])
                            p768 = (_cv2.resize(image, (max(1, round(image.shape[1] * pf)),
                                                        max(1, round(image.shape[0] * pf))),
                                                interpolation=_cv2.INTER_AREA) if pf < 1.0 else image)
                            self._remember_bounded_source_preview(frame, p768)
                if self.linear_dng_metadata is not None and not getattr(frame, 'preview_is_display', False):
                    from utils.linear_dng import develop_linear
                    image = develop_linear(image, self.linear_dng_metadata)
                if self.enable_ui_icc_preview:
                    from core.color_management import convert_bgr_for_display
                    profiles = self.image_icc_profiles
                    profile = profiles[index] if self.linear_dng_metadata is None and index < len(profiles) else b''
                    image = convert_bgr_for_display(image, profile, display_profile_for(self))
                self.stack_images[index] = self.image_loader.create_pixmaps([image], max_size=(1024, 1024))[0]
            if self.stack_images[index] is not None:
                if index in lru:
                    lru.remove(index)
                lru.append(index)
                while len(lru) > 12:
                    evict = lru.pop(0)
                    if 0 <= evict < len(self.stack_images) and evict != index:
                        self.stack_images[evict] = None
        return self.stack_images[index] if 0 <= index < len(self.stack_images) else None

    def _start_source_previews(self, selected_index=None):
        from core.source_frames import preview_ready
        from core.source_previews import SourcePreviewWorker
        revision = getattr(self, 'source_revision', 0)
        workers = self.__dict__.setdefault('_source_preview_workers', {})
        if selected_index is not None and selected_index in self.excluded_frames:
            return
        display_key = getattr(self, '_source_display_key', None) if selected_index is not None else None
        request = (revision, id(self.raw_images), selected_index, display_key)
        if workers:
            active_request, active_worker = next(iter(workers.items()))
            if request == active_request and not active_worker.cancelled:
                self._source_preview_pending = None
                return
            pending = getattr(self, '_source_preview_pending', None)
            if selected_index is None and (
                    (active_request[:2] == request[:2] and not active_worker.cancelled)
                    or (pending is not None and pending[:2] == request[:2])):
                return
            self._source_preview_pending = request
            active_worker.request_cancel()
            return
        self._source_preview_pending = None
        indices = ([selected_index] if selected_index is not None else
                   [i for i in self.included_indices()
                    if not preview_ready(self.raw_images[i])
                    or (self.file_list.item(i) is not None and self.file_list.item(i).icon().isNull())
                    or (_resolve_lazy('TransformManager')._is_heavy_non_source(self.raw_images[i])
                        and not self._has_bounded_source_score(self.raw_images[i]))])
        if not indices:
            if not getattr(self, '_skip_redundant_sharpness_sync', False):
                _resolve_lazy('TransformManager')._update_sharpness_curve(self)
            return
        worker = (SourcePreviewWorker(self.raw_images, request, indices, selected_display=True)
                  if selected_index is not None else SourcePreviewWorker(self.raw_images, request, indices))
        workers[request] = worker

        def accept(key, index, identity, thumb):
            if (getattr(self, '_shutting_down', False) or key[0] != getattr(self, 'source_revision', 0)
                    or key[1] != id(self.raw_images) or not 0 <= index < len(self.raw_images)
                    or identity != id(self.raw_images[index])):
                return
            if (br := getattr(worker, 'bounded_results', None)) and index in br:
                res_id, preview_img, score = br[index]
                if res_id == identity:
                    self._remember_bounded_source_preview(self.raw_images[index], preview_img, score)
                    br[index] = (res_id, None, score)
            item = self.file_list.item(index)
            if item is not None and (getattr(self, 'linear_dng_metadata', None) is None or item.icon().isNull()):
                item.setIcon(QIcon(cv2_to_pixmap(thumb)))
            if (index == getattr(self, 'current_display_index', -1) and index not in self.excluded_frames
                    and (selected_index is None or key[3] == getattr(self, '_source_display_key', None))
                    and self.stack_images[index] is None):
                self.update_source_view(index)

        def failed(key, message):
            if (key[0] == getattr(self, 'source_revision', 0)
                    and (selected_index is None or key[3] == getattr(self, '_source_display_key', None))):
                self.statusBar().showMessage(message)

        def finished():
            workers.pop(request, None)
            pending, self._source_preview_pending = getattr(self, '_source_preview_pending', None), None
            shutting_down = getattr(self, '_shutting_down', False)
            current = (getattr(self, 'source_revision', 0), id(self.raw_images))
            if not shutting_down and self.raw_images and request[:2] == current:
                if (br := getattr(worker, 'bounded_results', None)):
                    for idx, (identity, preview_img, score) in br.items():
                        if 0 <= idx < len(self.raw_images) and id(self.raw_images[idx]) == identity:
                            self._remember_bounded_source_preview(self.raw_images[idx], preview_img, score)
                _resolve_lazy('TransformManager')._update_sharpness_curve(self)
            if (br := getattr(worker, 'bounded_results', None)):
                br.clear()
            if hasattr(worker, 'frames'):
                worker.frames = ()
            worker.deleteLater()
            if shutting_down:
                return
            if pending is not None and pending[:2] == current:
                selected = pending[2]
                if selected is not None and (selected != getattr(self, 'current_display_index', -1)
                                             or pending[3] != getattr(self, '_source_display_key', None)):
                    selected = None
                self._start_source_previews(selected_index=selected)
            elif selected_index is not None and request[:2] == current:
                self._start_source_previews()

        _wire_region_worker(worker, accept, failed, finished)
        worker.start()

    def _release_source_regions(self, key):
        if (worker := getattr(self, '_source_decode_workers', {}).get(key)) is not None:
            worker.request_cancel()
        if (pending := getattr(self, '_source_region_pending', None)) is not None and pending[0] == key:
            self._source_region_pending = None
        if key == getattr(self, '_source_display_key', None):
            self._source_display_key = None

    def _request_source_region(self, key, request):
        if getattr(self, '_shutting_down', False) or key != getattr(self, '_source_display_key', None):
            return
        workers = self.__dict__.setdefault('_source_decode_workers', {})
        if (existing := workers.get(key)) is not None:
            existing.submit(request)
            return
        slider = getattr(self, 'stack_slider', None)
        if workers or (request[0] == 'view' and slider is not None and slider.isSliderDown()):
            pending = getattr(self, '_source_region_pending', None)
            if pending is None or pending[0] != key:
                pending = self._source_region_pending = (key, {})
            pending[1][request[0]] = request
            for w in workers.values():
                w.request_cancel()
            return
        index = key[2]
        if not 0 <= index < len(self.raw_images) or id(self.raw_images[index]) != key[1]:
            return
        from core.source_previews import SourceRegionWorker
        from utils import scalebar, watermark
        frame = self.raw_images[index]
        lin_meta = getattr(frame, 'linear_metadata', None) or self.linear_dng_metadata
        managed = bool(getattr(self, 'enable_ui_icc_preview', True))
        iccs = getattr(self, 'image_icc_profiles', ()) or ()
        worker_icc = (iccs[index] if 0 <= index < len(iccs) else b"") if (lin_meta is None and managed) else b""
        wm_cfg = watermark.export_cfg(self, target='source')
        wm_meta = watermark.context_exif_meta(self, target='source', frame_index=index) if wm_cfg else None
        worker = workers[key] = SourceRegionWorker(
            frame, key, labels=self.label_manager.snapshot(), index=index,
            scale_cfg=scalebar.export_cfg(self, target='source'), watermark_cfg=wm_cfg,
            watermark_meta=wm_meta, metadata=lin_meta, icc_profile=worker_icc,
            display_profile=display_profile_for(self) if managed else b'',
        )

        def accept(decoded_key, region_request, image, rect):
            if (decoded_key != getattr(self, '_source_display_key', None)
                    or getattr(self, '_shutting_down', False) or image is None):
                return
            self.lbl_source_img.set_source_region(
                cv2_to_pixmap(image, apply_icc=False), rect, source_key=decoded_key, request=region_request)

        def failed(decoded_key, message):
            if decoded_key == getattr(self, '_source_display_key', None) and not getattr(self, '_shutting_down', False):
                self.lbl_source_img.set_source_region_failed(decoded_key)
                self.statusBar().showMessage(message)

        def finished():
            workers.pop(key, None)
            worker.deleteLater()
            self._flush_source_region_requests()

        _wire_region_worker(worker, accept, failed, finished)
        worker.submit(request)
        worker.start()

    def _flush_source_region_requests(self):
        pending, self._source_region_pending = getattr(self, '_source_region_pending', None), None
        if pending is not None:
            key, requests = pending
            for request in requests.values():
                self._request_source_region(key, request)

    def _finish_source_slider_drag(self):
        self._flush_source_region_requests()
        index = self.current_display_index
        if 0 <= index < len(self.raw_images) and not self.lbl_source_img._has_pixmap():
            self._start_source_previews(selected_index=index)

    def update_source_view(self, index):
        if not self.stack_images:
            return
        if index == -1:
            self.current_display_index = -1
            self._source_display_key = self._source_region_pending = None
            self.lbl_source_img.clear()
            self.lbl_stack_info.setText("-- / --")
            self._sync_fusion_mask_frame(-1)
            self.source_manager.refresh_exposure_reference_badge()
            self.sharpness_curve.set_current(-1)
            return
        if not (0 <= index < len(self.stack_images) and index not in self.excluded_frames):
            return
        self.current_display_index = index
        self._sync_fusion_mask_frame(index)
        self.source_manager.refresh_exposure_reference_badge()
        frame = self.raw_images[index]
        generation = self._source_display_generation = getattr(self, '_source_display_generation', 0) + 1
        key = self._source_display_key = (getattr(self, 'source_revision', 0), id(frame), index, generation)
        self._source_region_pending = None
        for pending_key, worker in getattr(self, '_source_decode_workers', {}).items():
            if pending_key != key:
                worker.request_cancel()
        self.source_manager.sync_preview_position(index)
        self.sharpness_curve.set_current(index)
        from core.source_frames import preview_ready
        from core.image_loader import is_raw_source
        if not preview_ready(frame) or (not getattr(frame, 'preview_is_available', True) and is_raw_source(frame.path)):
            self.lbl_source_img.clear()
            self.lbl_source_img.setText(trans.t('msg_loading_stack'))
            self._start_source_previews(selected_index=None if self.stack_slider.isSliderDown() else index)
            return
        try:
            aligned_pixmap = (self._get_aligned_source_pixmap(index)
                              if getattr(self, '_show_aligned_active', False) else None)
            original_pixmap = aligned_pixmap if aligned_pixmap is not None else self.get_or_create_source_pixmap(index)
            from utils import scalebar, watermark
            display_pixmap = self.label_manager.apply_labels_to_source_pixmap(
                original_pixmap, index,
                scale_cfg=scalebar.export_cfg(self, target="source"),
                watermark_cfg=watermark.export_cfg(self, target="source"))
            if not getattr(self, '_source_regions_connected', False):
                self.lbl_source_img.sourceRegionRequested.connect(self._request_source_region)
                self.lbl_source_img.sourceRegionsReleased.connect(self._release_source_regions)
                self._source_regions_connected = True
            extra = {"source_pixmap": display_pixmap} if aligned_pixmap is not None else {}
            self.lbl_source_img.set_display_pixmap(
                display_pixmap, source_size=(frame.shape[1], frame.shape[0]), source_key=key, **extra)
            if self.wipe_active and self.chk_wipe_follow_left.isChecked():
                self.slider_wipe_left.setValue(index)
                self._update_wipe_images()
        except Exception as e:
            show_message_box(self, trans.t("msg_display_error_title"),
                             trans.t("msg_display_source_failed_text"), f"Error: {e}", QMessageBox.Icon.Critical)

    def _remember_alignment_choice(self, *_args) -> None:
        if not self._applying_alignment_default:
            self._alignment_choice_explicit = True

    def current_fusion_method(self) -> str:
        code = self.combo_fusion.currentData()
        return "none" if code == "none" else get_fusion(code).id

    def is_crop_only_selected(self) -> bool:
        combo = getattr(self, 'combo_align', None)
        return combo is not None and combo.currentData() == CROP_ONLY_ALIGNMENT

    def current_alignment_method(self) -> str:
        code = self.combo_align.currentData()
        return "none" if code in ("none", CROP_ONLY_ALIGNMENT) else get_registration(code).id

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
        if code not in ('none', CROP_ONLY_ALIGNMENT):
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
        if method in ('none', CROP_ONLY_ALIGNMENT):
            return {}
        values = getattr(self, "_registration_parameters_by_method", {}).get(method, {})
        return desktop_registration_parameters(method, values)

    def set_registration_parameters(self, method: str, values: dict) -> None:
        if method in ('none', CROP_ONLY_ALIGNMENT):
            if values:
                raise ValueError("Crop-only mode has no registration parameters" if method == CROP_ONLY_ALIGNMENT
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
            crop_only = self.is_crop_only_selected()
            panel.method_group.setEnabled(not crop_only)
            panel.method_group.setToolTip(trans.t('action_center_crop_stack_hint') if crop_only else '')
            if crop_only and self.btn_preview_roi.isChecked():
                self.btn_preview_roi.setChecked(False)
            worker = getattr(self, 'roi_alignment_worker', None)
            self.btn_preview_roi.setEnabled(not crop_only and not lock_reason and (worker is None or not worker.isRunning()))
            if (crop_only or lock_reason) and self._live_preview_dialog is not None:
                self._live_preview_dialog.close()
            self._sync_fusion_mask_frame(self.current_display_index)
            self._refresh_live_preview_availability()
            self._sync_alignment_preview_controls()
            self._sync_crop_only_actions()
            if not (crop_only or lock_reason) and worker is None and (selection := getattr(self, '_roi_restore_waiting', None)) is not None:
                self._roi_restore_waiting = None
                self.restore_roi_selection(selection)
        manager = getattr(self, 'render_manager', None)
        if manager is not None and getattr(self, 'btn_render', None) is not None:
            manager.refresh_action_labels()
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

    def _wipe_right_record(self, image, target):
        return _resolve_wipe_right_record(self, image, target)

    def _wipe_pixmap(self, kind: str, index: int, image):
        """Pixmap for one side of the wipe, cached by image identity and annotation state."""
        if image is None:
            return None
        cache = getattr(self, "_wipe_pix_cache", None)
        if cache is None:
            cache = self._wipe_pix_cache = {}
        record = None
        target = "input" if kind == "left" else ("registered" if self._wipe_right_shows_registration() else "output")
        if kind == "right":
            record = _resolve_wipe_right_record(self, image, target)
            if target == 'registered' and record is not None and record.kind == 'aligned':
                index = next((i for i, item in enumerate(record.aligned_frames) if item is image), index)
        if target == "output":
            index = 0
        baked = record is not None and record.annotations_baked
        labeled = not baked and self.label_manager.is_enabled_for_target(target)
        label_revision = int(getattr(self.label_manager, "revision", 0))
        from utils import scalebar, watermark
        wm_target = "source" if target == "input" else target
        scale_cfg = None if baked else scalebar.export_cfg(self, target=wm_target, record=record)
        watermark_cfg = watermark.export_cfg(self, target=wm_target, record=record)
        scale_key = None if scale_cfg is None else tuple(sorted(scale_cfg.items()))
        watermark_key = None if watermark_cfg is None else tuple(sorted(watermark_cfg.items()))
        if target == "registered":
            metadata = (record.linear_dng_metadata if record is not None and record.kind == "aligned"
                        else getattr(self, "linear_dng_metadata", None))
        elif target == "output":
            metadata = getattr(record, "linear_dng_metadata", None)
            if record is None and (preview_rec := getattr(self, "_wipe_preview_record", None)) is not None and preview_rec.image is image:
                metadata = preview_rec.linear_dng_metadata
        else:
            metadata = getattr(self, 'linear_dng_metadata', None)
        metadata = metadata or getattr(image, 'linear_metadata', None)
        profile = b''
        if metadata is None:
            if target == 'input':
                profiles = getattr(self, 'image_icc_profiles', ())
                profile = profiles[index] if index < len(profiles) else b''
            elif target == 'registered':
                profiles = getattr(record, 'frame_icc_profiles', ())
                profile = profiles[index] if index < len(profiles) else b''
            elif (color_record := record or getattr(self, '_wipe_preview_record', None)) is not None and color_record.image is image:
                profile = color_record.icc_profile
        output_id = getattr(record, 'output_id', None)
        key = (target, index, baked, labeled, scale_key, label_revision, watermark_key, output_id, metadata)
        entry = cache.get(kind)
        if entry is not None and entry[0] is image and entry[1] == key:
            return entry[2]
        labels = None
        if labeled:
            overrides = ({'registered': getattr(record, 'aligned_frame_ids', ())}
                         if target == 'registered' and record is not None and record.kind == 'aligned' else None)
            labels = self.label_manager.snapshot(frame_ids_override=overrides)
            if output_id is not None:
                labels._snapshot_output_id = output_id
        pixmap, native = _wipe_fit_pixmap(
            self, image, metadata, labels=labels, target=target, index=index,
            scale_cfg=scale_cfg, watermark_cfg=watermark_cfg, output_id=output_id,
            annotations_baked=baked, icc_profile=profile,
        )
        cache[kind] = (image, key, pixmap, native)
        return pixmap

    def set_wipe_mode(self, enabled: bool) -> None:
        """Toggle the A/B wipe compare page of the result panel."""
        if enabled:
            if getattr(self, 'roi_mode_active', False):
                enabled = False
            elif self.fusion_result is None and not self.fusion_results and not self.registration_results:
                show_warning_box(self, trans.t("msg_warning"), trans.t("wipe_need_result"))
                enabled = False
        _set_checked_quiet(self.btn_wipe, enabled)
        if not enabled:
            if not self.wipe_active:
                return
            self.wipe_active = False
            self.wipe_bar.setVisible(False)
            self.wipe_widget.clear()
            self._wipe_source_cache = None
            self._wipe_pix_cache = {}
            if (sizes := self._wipe_normal_sizes) is not None:
                # QSplitter scales the saved sizes to the current view width.
                self._wipe_normal_sizes = None
                self.view_splitter.setSizes(sizes)
            self.view_stack.setCurrentIndex(0)
            return
        was_active = self.wipe_active
        sizes = None if was_active else self.view_splitter.sizes()
        self.render_manager.dismiss_live_preview()
        self.wipe_active = True
        self._setup_wipe_sliders()
        self.wipe_bar.setVisible(True)
        self.view_stack.setCurrentIndex(1)
        if sizes is not None:
            self._wipe_normal_sizes = sizes
            splitter = self.view_splitter
            source = splitter.widget(0)
            total = sum(sizes)
            source_width = max(source.minimumWidth(), source.minimumSizeHint().width(), total // 3)
            if source_width < sizes[0]:
                splitter.setSizes([source_width, total - source_width])
        self._update_wipe_images()
        if not was_active:
            record_feature_event(feature="wipe_compare", outcome="success", source="gui")

    def _setup_wipe_sliders(self) -> None:
        self._setup_wipe_left_slider()
        with QSignalBlocker(self.slider_wipe_right):
            self._wipe_right_count = len(self.fusion_results) or len(self.registration_results)
            self.slider_wipe_right.setRange(0, max(0, self._wipe_right_count - 1))
            self.slider_wipe_right.setEnabled(not self.chk_wipe_follow_right.isChecked() and self._wipe_right_count > 0)

    def _setup_wipe_left_slider(self) -> None:
        record = self._wipe_record()
        context = record.context if record is not None else None
        frames = (record.aligned_source_frames if record is not None and record.kind == "aligned"
                  else context.frames if context is not None else ())
        with QSignalBlocker(self.slider_wipe_left):
            self.slider_wipe_left.setRange(0, max(0, len(frames) - 1))
            self.slider_wipe_left.setEnabled(bool(frames) and not self.chk_wipe_follow_left.isChecked())

    def refresh_wipe_controls(self) -> None:
        self._setup_wipe_sliders()
        self._update_wipe_images()

    def _on_wipe_follow_left_toggled(self, checked: bool) -> None:
        self._setup_wipe_left_slider()
        if checked and 0 <= self.current_display_index:
            self.slider_wipe_left.setValue(self.current_display_index)
        if self.wipe_active:
            self._update_wipe_images()

    def _on_wipe_left_slider_changed(self, value: int) -> None:
        if self.wipe_active:
            self.lbl_wipe_left_index.setText(trans.t("wipe_frame_fmt").format(value + 1))
            self._update_wipe_images()

    def _on_wipe_follow_right_toggled(self, checked: bool) -> None:
        self.slider_wipe_right.setEnabled(not checked and getattr(self, "_wipe_right_count", 0) > 0)
        if self.wipe_active:
            self._update_wipe_images()

    def _on_wipe_right_slider_changed(self, value: int) -> None:
        if self.wipe_active:
            self.lbl_wipe_right_index.setText(trans.t("wipe_result_fmt").format(value + 1))
            self._update_wipe_images()

    def _wipe_record(self):
        if (image := self._wipe_right_image()) is None:
            return None
        preview = getattr(self, "_wipe_preview_record", None)
        if preview is not None and preview.image is image:
            return preview
        row = self.output_list.currentRow() if self.chk_wipe_follow_right.isChecked() else self.slider_wipe_right.value()
        record = self.output_manager.record_for_row(row)
        if record is not None and record.kind == "aligned" and any(frame is image for frame in record.aligned_frames):
            return record
        return self.output_manager.record_for_image(image)

    def _wipe_left_index(self) -> int:
        record = self._wipe_record()
        context = record.context if record is not None else None
        frames = (record.aligned_source_frames if record is not None and record.kind == "aligned"
                  else context.frames if context is not None else ())
        if not frames:
            return -1
        if self.chk_wipe_follow_left.isChecked():
            indices = record.aligned_source_indices if record.kind == "aligned" else context.source_indices
            return indices.index(self.current_display_index) if self.current_display_index in indices else 0
        return min(self.slider_wipe_left.value(), len(frames) - 1)

    def _wipe_left_frame(self):
        record = self._wipe_record()
        context = record.context if record is not None else None
        if (index := self._wipe_left_index()) < 0:
            return None
        if record.kind == "aligned":
            from core.render_context import SourceFrame
            return SourceFrame(str(index), "", record.aligned_source_frames[index])
        frame = context.frames[index]
        image = self._wipe_right_image()
        if (image is None or image.shape[:2] != (context.height, context.width)
                or frame.offset_x < 0 or frame.offset_y < 0
                or frame.offset_x + frame.width > context.width or frame.offset_y + frame.height > context.height):
            return None
        return frame

    def _wipe_right_index(self) -> int:
        if self.chk_wipe_follow_right.isChecked():
            if self.fusion_result is not None:
                return max(0, self.output_list.currentRow())
            if self.registration_results:
                return max(0, min(self.current_result_index, len(self.registration_results) - 1))
            return 0
        return self.slider_wipe_right.value()

    def _wipe_right_image(self):
        if self.chk_wipe_follow_right.isChecked():
            if self.fusion_result is not None:
                return self.fusion_result
            return self.registration_results[self._wipe_right_index()] if self.registration_results else None
        index = self.slider_wipe_right.value()
        if self.fusion_results:
            record = self.output_manager.record_for_row(index)
            if record is not None and record.kind == "aligned":
                frames = record.aligned_frames
                return frames[max(0, min(self.current_result_index, len(frames) - 1))] if frames else None
            return self.fusion_results[index] if 0 <= index < len(self.fusion_results) else None
        return self.registration_results[index] if 0 <= index < len(self.registration_results) else None

    def _wipe_right_shows_registration(self) -> bool:
        if self.chk_wipe_follow_right.isChecked():
            return self.fusion_result is None and bool(self.registration_results)
        record = self.output_manager.record_for_row(self.slider_wipe_right.value())
        return bool(record is not None and record.kind == "aligned") or (
            not self.fusion_results and bool(self.registration_results))

    def _update_wipe_images(self) -> None:
        if not self.wipe_active or getattr(self, '_shutting_down', False):
            return
        self._setup_wipe_left_slider()
        record = self._wipe_record()
        context = record.context if record is not None else None
        revision = (record.aligned_source_revision if record is not None and record.kind == "aligned"
                    else context.source_revision if context is not None else None)
        stale = revision is not None and revision != getattr(self, "source_revision", 0)
        if stale and self.chk_wipe_follow_left.isChecked():
            _set_checked_quiet(self.chk_wipe_follow_left, False)
            self.slider_wipe_left.setValue(0)
            self._setup_wipe_left_slider()
        right_image = self._wipe_right_image()
        frame = self._wipe_left_frame()
        left_idx = self._wipe_left_index()
        source_index = (context.source_indices[left_idx]
                        if context is not None and 0 <= left_idx < len(context.source_indices) else -1)
        annotate_source = (frame is not None and not stale and record.kind != "aligned"
                           and frame.offset_x == 0 and frame.offset_y == 0
                           and 0 <= source_index < len(self.raw_images)
                           and self.raw_images[source_index] is frame.image)
        if not annotate_source:
            getattr(self, '_wipe_pix_cache', {}).pop('left', None)
        cached = getattr(self, "_wipe_source_cache", None)
        left_native = None
        metadata = (getattr(record, 'linear_dng_metadata', None)
                    or (getattr(frame.image, 'linear_metadata', None) if frame is not None else None))
        if frame is None:
            self._wipe_source_cache = None
            left_pix = None
        elif annotate_source:
            self._wipe_source_cache = None
            left_pix = self._wipe_pixmap("left", source_index, frame.image)
            entry = getattr(self, '_wipe_pix_cache', {}).get('left')
            left_native = entry[3] if entry is not None else None
        elif cached is not None and cached[0] is frame.image and cached[1] is metadata:
            left_pix, left_native = cached[2:]
        else:
            profiles = getattr(context, 'frame_icc_profiles', ())
            profile = profiles[left_idx] if metadata is None and left_idx < len(profiles) else b''
            left_pix, left_native = _wipe_fit_pixmap(self, frame.image, metadata, icc_profile=profile)
            self._wipe_source_cache = (frame.image, metadata, left_pix, left_native)
        right_pix = self._wipe_pixmap("right", self._wipe_right_index(), right_image)
        entry = getattr(self, '_wipe_pix_cache', {}).get('right')
        right_native = entry[3] if right_pix is not None and entry is not None else None
        left_title = trans.t("wipe_output_source").format(n=left_idx + 1) if frame is not None else "-"
        if self.chk_wipe_follow_right.isChecked():
            right_title = trans.t("wipe_opt_registered" if self._wipe_right_shows_registration() else "wipe_opt_result")
        else:
            right_title = trans.t("wipe_result_fmt").format(self.slider_wipe_right.value() + 1)
        record = self._wipe_record()
        independent = bool(frame is not None and record is not None and record.kind == "aligned")
        notices = ([trans.t("wipe_source_unavailable")] if frame is None else
                   ([trans.t("wipe_source_historical")] if stale else [])
                   + ([trans.t("wipe_alignment_independent")] if independent else []))
        self.wipe_widget.set_images(
            left_pix, right_pix, f"A: {left_title}", f"B: {right_title}",
            left_offset=(frame.offset_x, frame.offset_y) if frame is not None else (0, 0),
            left_size=(frame.width, frame.height) if frame is not None else None,
            right_size=(right_image.shape[1], right_image.shape[0]) if right_image is not None else None,
            independent=independent, notice="\n".join(notices),
            left_native=left_native, right_native=right_native,
        )
        self.lbl_wipe_left_index.setText(left_title)
        self.lbl_wipe_right_index.setText(right_title)

    
    def open_folder_dialog(self):
        self.source_manager.prompt_and_load_stack()

    def open_video_dialog(self):
        self.source_manager.prompt_and_load_video()

    def _start_account_load(self) -> None:
        from dialogs.account import _AccountJob
        from utils.account_client import AccountClient
        job = self._account_load_job = _AccountJob(lambda _started: AccountClient(), self)
        job.finished.connect(self._account_loaded)
        job.finished.connect(job._release)
        job.start()
        self._refresh_account_action()

    def _account_loaded(self, client, error) -> None:
        self._account_load_job = None
        if error is not None:
            from utils.account_client import log_sign_in_failure
            log_sign_in_failure('restore', error)
        should_verify = False
        if error is None and getattr(self, '_account_client', None) is None:
            self._account_client = client
            if client.is_signed_in() and not getattr(self, '_shutting_down', False):
                self._desktop_access.remember_account()
                should_verify = True
                from dialogs.account import enable_disclosed_reports
                from utils.report_client import ReportError
                try:
                    enable_disclosed_reports(self, client.accepted_terms_version())
                except (OSError, ReportError) as exc:
                    get_logger(__name__).warning('Could not restore automatic reporting: %s', type(exc).__name__)
                    self.statusBar().showMessage(trans.t('report_cleanup_failed'), 5000)
        if not getattr(self, '_shutting_down', False):
            if should_verify:
                self._start_account_session_verify(client)
            self.account_session_loaded.emit(getattr(self, '_account_client', None), error)
            self._refresh_account_action()

    def _start_account_session_verify(self, client) -> None:
        """Asynchronously verify a restored local session via /v1/me off the UI thread."""
        if (getattr(self, '_shutting_down', False) or client is None
                or not hasattr(client, 'is_signed_in') or not client.is_signed_in()
                or not callable(getattr(client, 'me', None))):
            return
        initial_generation = getattr(client, '_generation', None)

        def _is_invalid_session(exc) -> bool:
            return (getattr(exc, 'status', None) == 401
                    or getattr(exc, 'category', None) in (
                        'account_disabled', 'invalid_token', 'token_revoked', 'session_revoked'))

        def _worker() -> None:
            if getattr(self, '_shutting_down', False):
                return
            from utils.account_client import AccountError
            invalidated = False
            try:
                client.me()
            except AccountError as exc:
                if _is_invalid_session(exc):
                    invalidated = True
                    if (client.is_signed_in() and not getattr(client, 'logout_cleanup_pending', False)
                            and getattr(client, '_generation', None) == initial_generation):
                        try:
                            if callable(getattr(client, 'clear_local_session', None)):
                                client.clear_local_session()
                            elif (getattr(client, 'store', None) is not None
                                  and callable(getattr(client.store, 'clear', None))):
                                client.store.clear()
                        except (AccountError, OSError) as clear_exc:
                            get_logger(__name__).debug('startup local session clear failed: %s', type(clear_exc).__name__)
                elif exc.status in (401, 403) and not client.is_signed_in():
                    invalidated = True
                else:
                    get_logger(__name__).debug('startup account session verification skipped (%s, status=%s)',
                                               exc.category, exc.status)
            except Exception as exc:
                get_logger(__name__).debug('startup account session verification failed: %s', type(exc).__name__)
            if not getattr(self, '_shutting_down', False):
                try:
                    self._account_session_verified.emit(client, invalidated)
                except RuntimeError:
                    pass

        thread = self._account_verify_thread = threading.Thread(
            target=_worker, daemon=True, name='openfocus-account-verify')
        thread.start()

    def _on_account_session_verified(self, client, _invalidated: bool) -> None:
        if (thread := getattr(self, '_account_verify_thread', None)) is not None and not thread.is_alive():
            self._account_verify_thread = None
        if getattr(self, '_shutting_down', False) or getattr(self, '_account_client', None) is not client:
            return
        self._refresh_account_action()
        self.account_session_changed.emit(client)
        self._desktop_access.check_soon()

    def _refresh_account_action(self) -> None:
        client = getattr(self, '_account_client', None)
        if (gallery := _peek_lazy_attr(self, 'gallery_controller', '_gallery_controller')) is not None:
            gallery.sync_account_session(client)
        if (action := getattr(self, 'ui_objs', {}).get('action_account')) is None:
            return
        if client is not None and getattr(client, 'logout_cleanup_pending', False):
            text = trans.t('account_cleanup_pending')
        elif client is not None and client.is_signed_in():
            self._desktop_access.remember_account()
            user = client.current_user() or {}
            text = trans.t('account_signed_in').format(email=user.get('email') or user.get('name') or trans.t('account_title'))
        elif getattr(self, '_account_load_job', None) is not None:
            text = trans.t('account_checking')
        else:
            text = trans.t('account_heading')
        action.setToolTip(text)
        action.setText(QFontMetrics(action.font()).elidedText(text, Qt.TextElideMode.ElideRight, 360).replace('&', '&&'))

    def _require_account(self) -> bool:
        from PyQt6.QtCore import QEventLoop
        if getattr(self, '_account_load_job', None) is not None:
            loop = QEventLoop()
            timer = QTimer(loop, singleShot=True, interval=75)
            timer.timeout.connect(loop.quit)
            self.account_session_loaded.connect(loop.quit)
            try:
                timer.start()
                loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            finally:
                self.account_session_loaded.disconnect(loop.quit)
                timer.stop()
        return self._desktop_access.admit()

    def show_account_dialog(self) -> None:
        self._desktop_access.manage_account()

    def _gallery_call(self, method_name: str, *args, **kwargs):
        gallery = getattr(self, 'gallery_controller', None)
        return getattr(gallery, method_name)(*args, **kwargs) if gallery is not None else None

    def open_account_center(self, initial_tab: int = 0):
        return self._gallery_call('open_account_center', initial_tab=initial_tab)

    def open_gallery_hub(self, initial_tab: int = 0):
        return self._gallery_call('open_gallery_hub', initial_tab=initial_tab)

    def open_gallery_downloads(self):
        return self._gallery_call('open_downloads_folder')

    @property
    def gallery_showcase_page(self):
        gallery = getattr(self, 'gallery_controller', None)
        return gallery.showcase if gallery is not None else None

    def open_gallery_showcase(self):
        return self._gallery_call('show_gallery_showcase', force=True)

    def open_gallery_screensaver(self):
        return self._gallery_call('open_screensaver')

    def apply_community_feature_state(self, *, start_remote: bool = True) -> bool:
        from core.developer_options import is_community_enabled
        from ui.menus import apply_community_menu_visibility
        enabled = is_community_enabled()
        apply_community_menu_visibility(self, enabled)
        start_timer = getattr(self, "_gallery_start_timer", None)
        if not enabled and start_timer is not None and start_timer.isActive():
            start_timer.stop()
        if (gallery := getattr(self, "gallery_controller", None)) is not None:
            gallery.set_community_enabled(enabled, start_remote=start_remote)
        return enabled

    def _start_developer_grant_revalidation(self) -> None:
        if getattr(self, "_shutting_down", False):
            return
        from core.developer_options import load_developer_grant, revalidate_saved_developer_grant
        if load_developer_grant() is None:
            return
        client = getattr(self, "_account_client", None)

        def _worker() -> None:
            bearer = None
            if client is not None and hasattr(client, "is_signed_in"):
                try:
                    if client.is_signed_in() and hasattr(client, "token"):
                        bearer = client.token()
                except Exception:
                    bearer = None
            try:
                result = revalidate_saved_developer_grant(bearer_token=bearer)
            except Exception:
                result = None
            if not getattr(self, "_shutting_down", False):
                try:
                    self._developer_grant_revalidated.emit(result)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, daemon=True, name="openfocus-dev-revalidate").start()

    def _on_developer_grant_revalidated(self, result: object) -> None:
        if getattr(self, "_shutting_down", False):
            return
        self._refresh_account_action()
        if (client := getattr(self, "_account_client", None)) is not None:
            self.account_session_changed.emit(client)
        if result is not None and getattr(result, "revoked", False):
            self.apply_community_feature_state(start_remote=False)

    def show_feedback_dialog(self) -> None:
        _open_modal_dialog(self, "dialogs.feedback", "FeedbackDialog")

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

    def capture_roi_selection(self):
        if not getattr(self, 'roi_mode_active', False):
            return (getattr(self, '_roi_align_restore', None)
                    or getattr(self, '_roi_restore_waiting', None) or {"active": False})
        height, width = self.roi_aligned_images[0].shape[:2]
        rect = self.lbl_result_img.get_roi_rect()
        return {"active": True, "size": [width, height],
                "rect": list(map(int, rect.getRect())) if rect is not None else None}

    def restore_roi_selection(self, selection):
        if self.is_crop_only_selected() or len(self.included_indices()) < 2:
            return
        if self.roi_alignment_worker is not None or alignment_is_locked(self, self.current_alignment_method()):
            self._roi_restore_waiting = selection
            return
        _set_checked_quiet(self.btn_preview_roi, True)
        self.toggle_roi_mode(True, restored_roi=selection)

    def _on_roi_rectangle_changed(self, *_args):
        if self.lbl_result_img.roi_mode:
            self._mark_project_setting_changed()

    def _activate_roi_selection(self, selection=None):
        self.roi_mode_active = True
        self.lbl_result_img.roi_mode = True
        with QSignalBlocker(self.result_slider):
            self.result_slider.setRange(0, len(self.roi_aligned_images) - 1)
            self.result_slider.setValue(0)
        self.result_slider.setEnabled(True)
        self._display_roi_aligned_image(0)
        if selection and selection['rect'] is not None:
            self.lbl_result_img.set_roi_rect(QRectF(*selection['rect']))
        if selection is None:
            self._mark_project_setting_changed()

    def build_roi_context_menu(self):
        lbl_result = getattr(self, "lbl_result_img", None)
        if (lbl_result is None or not getattr(self, "roi_mode_active", False)
                or not getattr(lbl_result, "roi_mode", False)
                or not getattr(self, "roi_aligned_images", None)):
            return None
        menu = QMenu(lbl_result)
        menu.setObjectName("roi_canvas_context_menu")
        menu.setProperty("controlId", "roi_canvas_context_menu")
        edit_action = add_actions(menu, lbl_result, [(
            trans.t("action_edit_roi_coordinates"), self.show_roi_coordinates_dialog,
            {"enabled": not self.render_manager.is_pipeline_busy()},
        )])[0]
        edit_action.setObjectName("action_edit_roi_coordinates")
        return menu

    def _show_result_canvas_context_menu(self, position):
        if (lbl_result := getattr(self, "lbl_result_img", None)) is None:
            return None
        if getattr(lbl_result, "roi_mode", False):
            if (menu := self.build_roi_context_menu()) is None:
                return None
            try:
                menu.exec(lbl_result.mapToGlobal(position))
            finally:
                menu.deleteLater()
            return menu
        return self.output_manager.show_result_canvas_context_menu(position)

    def show_roi_coordinates_dialog(self) -> bool:
        lbl_result = getattr(self, "lbl_result_img", None)
        roi_frames = getattr(self, "roi_aligned_images", None)
        if (lbl_result is None or not getattr(self, "roi_mode_active", False)
                or not getattr(lbl_result, "roi_mode", False)
                or not roi_frames or self.render_manager.is_pipeline_busy()):
            return False
        from ui.image_panels import ROICoordinatesDialog
        height, width = roi_frames[0].shape[:2]
        dialog = ROICoordinatesDialog(width, height, lbl_result.get_roi_rect(), parent=self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            if (not getattr(self, "roi_mode_active", False) or not getattr(lbl_result, "roi_mode", False)
                    or self.roi_aligned_images is not roi_frames or self.render_manager.is_pipeline_busy()):
                return False
            rect = dialog.roi_rect()
        finally:
            dialog.deleteLater()
        lbl_result.set_roi_rect(rect, edited=True)
        return True

    def toggle_roi_mode(self, enabled: bool, *, restored_roi=None):
        if enabled:
            alignment_method = self.current_alignment_method()
            if reason := desktop_alignment_lock_reason(self, alignment_method):
                _set_checked_quiet(self.btn_preview_roi, False)
                self._show_status_message(reason, 6000)
                return
            if getattr(self, "roi_alignment_worker", None) is not None:
                return
            images, names, indices = self.effective_stack()
            if len(images) < 2:
                show_warning_box(self, trans.t("msg_warning"), trans.t("roi_need_images"))
                _set_checked_quiet(self.btn_preview_roi, False)
                return
            self.btn_fusion_mask.setChecked(False)
            alignment_key = self.render_manager._alignment_key(indices)
            self.render_manager.dismiss_live_preview()
            if getattr(self, 'wipe_active', False):
                self.btn_wipe.setChecked(False)
            if (bool(self.roi_aligned_images) and getattr(self, "roi_included_indices", ()) == tuple(indices)
                    and getattr(self, "roi_source_revision", -1) == getattr(self, "source_revision", 0)
                    and getattr(self, "roi_alignment_key", None) == alignment_key):
                self._activate_roi_selection(restored_roi)
                return
            self.btn_preview_roi.setEnabled(False)
            self.btn_preview_roi.setText(trans.t("roi_aligning"))
            self._roi_align_snapshot = list(images)
            self._roi_align_restore = restored_roi
            self._roi_align_context = (getattr(self, "source_revision", 0),
                                       tuple(indices), tuple(names), alignment_key)
            self._roi_frame_ids = tuple(self.label_manager.frame_ids("input")[i] for i in indices)
            if alignment_method == 'none' and not self.auto_defect_repair:
                self.roi_alignment_worker = None
                self._on_roi_alignment_finished(list(images), 0.0)
                return
            worker = self.roi_alignment_worker = _get_roi_alignment_worker()(
                self._roi_align_snapshot, reg_downscale_width=self.reg_downscale_width,
                thread_count=self.thread_count, resource_preference=self.resource_preference,
                alignment=alignment_method,
                registration_parameters=self.registration_parameters_for(alignment_method),
                exposure_match=self.brightness_option_for('exposure_match'),
                auto_defect_repair=self.auto_defect_repair, use_gpu=self.use_gpu,
                reverse_registration=alignment_key[-1] == 'reverse-registration-v1',
                alignment_roi=getattr(self, 'alignment_roi', None),
            )
            worker.finished_signal.connect(self._on_roi_alignment_finished)
            worker.error_signal.connect(self._on_roi_alignment_error)
            worker.finished.connect(lambda w=worker: self._release_roi_worker(w))
            worker.start()
        else:
            self._roi_restore_waiting = self._roi_align_restore = None
            if self.roi_mode_active:
                self._mark_project_setting_changed()
            if (worker := getattr(self, "roi_alignment_worker", None)) is not None and worker.isRunning():
                worker.cancel()
            if (key := getattr(self, '_roi_display_key', None)) is not None:
                self._release_roi_regions(key)
            self.roi_mode_active = False
            if hasattr(self, 'lbl_result_img'):
                self.lbl_result_img.roi_mode = False
            if self.fusion_result is not None:
                self.output_manager.show_fusion_result()
            elif self.registration_results:
                self.output_manager.show_registration_result(self.current_result_index)
            else:
                self.lbl_result_img.clear()
                self.lbl_result_img.setText(trans.t("result_hint"))
                self.lbl_result_info.setText("")
                self.result_control_bar.setVisible(False)
            self.roi_aligned_images = []
            self.roi_defect_repair = None

    def _on_roi_alignment_finished(self, aligned_images, alignment_time):
        snapshot_count = len(getattr(self, "_roi_align_snapshot", None) or ())
        self._roi_align_snapshot = []
        selection, self._roi_align_restore = getattr(self, '_roi_align_restore', None), None
        _images, names, indices = self.effective_stack()
        context_now = (getattr(self, "source_revision", 0), tuple(indices), tuple(names),
                       self.render_manager._alignment_key(indices))
        invalid_restore = (selection is not None and (
            not aligned_images or list(aligned_images[0].shape[:2][::-1]) != selection['size']))
        if (context_now != getattr(self, "_roi_align_context", None)
                or getattr(self.roi_alignment_worker, "_cancelled", False) or invalid_restore):
            _reset_roi_button(self, checked=False)
            if not invalid_restore and selection is None:
                self._show_status_message(trans.t("msg_render_cancelled"), 4000)
            return

        self.roi_aligned_images = aligned_images
        self.roi_registration_details = getattr(self.roi_alignment_worker, 'registration_details', None)
        self.roi_defect_repair = getattr(self.roi_alignment_worker, 'defect_repair', None)
        self.roi_aligned_raw_count = snapshot_count
        self.roi_source_revision, self.roi_reg_downscale_width = context_now[0], self.reg_downscale_width
        self.roi_alignment_key, self.roi_included_indices = context_now[3], tuple(indices)
        self.roi_frame_ids, self.roi_filenames = self._roi_frame_ids, list(names)
        _reset_roi_button(self)
        if aligned_images:
            self._activate_roi_selection(selection)
            if selection is None and self.current_alignment_method() != 'none':
                show_message_box(self, trans.t("roi_ready_title"), trans.t("roi_ready_msg"),
                                 trans.t("roi_ready_detail").format(alignment_time), QMessageBox.Icon.Information)

    def _on_roi_alignment_error(self, error_message):
        self._roi_align_snapshot = []
        selection, self._roi_align_restore = self._roi_align_restore, None
        _reset_roi_button(self, checked=False)
        if self._roi_align_context is None:
            return
        if selection is not None:
            self._show_status_message(trans.t("roi_align_failed"), 5000)
        elif error_message.startswith("CANCELLED"):
            self._show_status_message(trans.t("msg_render_cancelled"), 4000)
        else:
            show_error_box(self, trans.t("msg_error"), trans.t("roi_align_failed"), error_message)

    def _release_roi_worker(self, worker):
        if self.roi_alignment_worker is worker:
            self.roi_alignment_worker = None
        worker.deleteLater()
        selection, self._roi_restore_waiting = self._roi_restore_waiting, None
        if selection is not None and not getattr(self, '_shutting_down', False):
            self.restore_roi_selection(selection)
        self.render_manager._notify_queue_idle()

    def _release_roi_regions(self, key):
        for worker in tuple(getattr(self, '_roi_preview_workers', {}).values()):
            if worker.next_request is not None and worker.next_request[0] == key:
                worker.next_request = None
            if worker.key == key:
                worker.request_cancel()
        if key == getattr(self, '_roi_display_key', None):
            self._roi_display_key = None

    def _request_roi_region(self, key, request):
        if (key != getattr(self, '_roi_display_key', None) or not self.roi_mode_active
                or getattr(self, '_shutting_down', False)):
            return
        workers = self.__dict__.setdefault('_roi_preview_workers', {})
        slot = request[0]
        if slot in workers:
            worker = workers[slot]
            worker.next_request = (key, request)
            if worker.key != key:
                worker.request_cancel()
            return
        from core.workers import ROIFramePreviewWorker
        frame = self.roi_aligned_images[key[3]]
        worker = workers[slot] = ROIFramePreviewWorker(
            frame, key, request, metadata=getattr(frame, 'linear_metadata', None) or self.linear_dng_metadata)

        def accept(decoded_key, completed_request, image, rect):
            if (decoded_key != getattr(self, '_roi_display_key', None) or image is None
                    or worker.next_request is not None or not self.roi_mode_active
                    or getattr(self, '_shutting_down', False)):
                return
            if completed_request[0] == 'preview':
                self.lbl_result_img.set_display_pixmap(
                    cv2_to_pixmap(image), source_size=(frame.shape[1], frame.shape[0]), source_key=key)
            else:
                self.lbl_result_img.set_source_region(
                    cv2_to_pixmap(image), rect, source_key=key, request=completed_request)

        def failed(decoded_key, message):
            if decoded_key == getattr(self, '_roi_display_key', None):
                show_error_box(self, trans.t('msg_error'), trans.t('roi_display_failed'), message)

        def finished():
            pending = worker.next_request
            if workers.get(slot) is worker:
                workers.pop(slot, None)
            worker.deleteLater()
            if pending is not None:
                self._request_roi_region(*pending)

        _wire_region_worker(worker, accept, failed, finished)
        worker.start()

    def _display_roi_aligned_image(self, index: int):
        if not self.roi_aligned_images or not 0 <= index < len(self.roi_aligned_images):
            return
        frame = self.roi_aligned_images[index]
        if not getattr(self, '_roi_regions_connected', False):
            self.lbl_result_img.sourceRegionRequested.connect(self._request_roi_region)
            self.lbl_result_img.sourceRegionsReleased.connect(self._release_roi_regions)
            self._roi_regions_connected = True
        if (previous_key := getattr(self, '_roi_display_key', None)) is not None:
            self._release_roi_regions(previous_key)
        self.lbl_result_img.clear()
        serial = self._roi_display_serial = getattr(self, '_roi_display_serial', 0) + 1
        key = self._roi_display_key = ('roi', getattr(self, 'source_revision', 0),
                                       id(self.roi_aligned_images), index, id(frame), serial)
        self._request_roi_region(key, ('preview', 0, (0, 0, frame.shape[1], frame.shape[0]), (766, 766)))
        self.lbl_result_info.setText(f'{index + 1} / {len(self.roi_aligned_images)}')
        self.result_slider.setVisible(True)
        self.result_control_bar.setVisible(True)

    def _on_roi_mode_exit_requested(self):
        if self.roi_mode_active:
            self.btn_preview_roi.setChecked(False)

    def _sync_fusion_mask_frame(self, index):
        if (editor := getattr(self, 'fusion_mask_editor', None)) is None:
            return
        available = len(self.raw_images) > 1 and 0 <= index < len(self.raw_images)
        self.btn_fusion_mask.setEnabled(available and not self.is_crop_only_selected())
        if not self.btn_fusion_mask.isEnabled():
            self.btn_fusion_mask.setChecked(False)
        if available:
            editor.set_frame(index, self.raw_images[index].shape[:2], self.fusion_masks.get(index, ()))
            self._refresh_undo_actions()
        else:
            editor.set_frame(None, None, ())

    def _toggle_fusion_mask(self, enabled):
        if enabled:
            self.toggle_alignment_area_mode(False)
            self.btn_show_aligned.setChecked(False)
            self._sync_fusion_mask_frame(self.current_display_index)
        self.fusion_mask_editor.set_active(enabled and self.btn_fusion_mask.isEnabled())

    def _set_fusion_mask(self, row, strokes):
        self.fusion_masks[row] = strokes if strokes else self.fusion_masks.pop(row, None)
        if not strokes:
            self.fusion_masks.pop(row, None)
        self._sync_fusion_mask_frame(self.current_display_index)
        self._mark_project_dirty()

    def _commit_fusion_mask(self, row, strokes):
        if row != self.current_display_index or not 0 <= row < len(self.raw_images):
            return
        previous = self.fusion_masks.get(row, ())
        if previous == strokes:
            return
        _push_undo_entry(self, {'fusion_mask_edit': (row, previous)}, mark_dirty=False)
        self._set_fusion_mask(row, strokes)
        self._refresh_undo_actions()

    def _sync_alignment_preview_controls(self) -> None:
        has_multi = len(getattr(self, 'raw_images', ()) or ()) >= 2
        has_roi = getattr(self, 'alignment_roi', None) is not None
        crop_only = self.is_crop_only_selected()
        alignment_locked = alignment_is_locked(self, self.current_alignment_method())
        for btn_name in ('btn_align_area', 'btn_reg_align_area', 'btn_show_aligned'):
            if (btn := getattr(self, btn_name, None)) is not None:
                btn.setEnabled(has_multi and not crop_only and not alignment_locked)
        if crop_only or alignment_locked:
            self.toggle_alignment_area_mode(False)
            if getattr(self, '_show_aligned_active', False):
                self.btn_show_aligned.setChecked(False)
        if not has_multi:
            if getattr(self, '_show_aligned_active', False):
                self._show_aligned_active = False
                _set_checked_quiet(getattr(self, 'btn_show_aligned', None), False)
                _reset_show_aligned_label(self)
                self._cancel_aligned_preview_worker()
            self._aligned_preview_cache, self._aligned_preview_pixmaps = None, {}
            if getattr(self, 'alignment_roi', None) is not None or (
                hasattr(self, 'lbl_source_img') and getattr(self.lbl_source_img, 'align_roi_mode', False)
            ):
                self.toggle_alignment_area_mode(False)
                self.clear_alignment_roi(refresh=False)
        if (clear_bar := getattr(self, 'btn_clear_align_area', None)) is not None:
            clear_bar.setVisible(has_roi and not crop_only)
        if (clear_panel := getattr(self, 'btn_reg_clear_align_area', None)) is not None:
            clear_panel.setEnabled(has_roi and not crop_only)
        self._update_source_title_text()

    def _update_source_title_text(self) -> None:
        if (lbl := getattr(self, 'lbl_source_title', None)) is not None:
            base = trans.t('panel_source_stack')
            lbl.setText(f"{base} · {trans.t('source_aligned_badge')}"
                        if getattr(self, '_show_aligned_active', False) else base)

    def toggle_alignment_area_mode(self, enabled: bool) -> None:
        enabled = bool(enabled) and len(getattr(self, 'raw_images', ()) or ()) >= 2
        if enabled and hasattr(self, 'btn_fusion_mask'):
            self.btn_fusion_mask.setChecked(False)
        for btn_name in ('btn_align_area', 'btn_reg_align_area'):
            if (btn := getattr(self, btn_name, None)) is not None and btn.isChecked() != enabled:
                _set_checked_quiet(btn, enabled)
        if hasattr(self, 'lbl_source_img'):
            self.lbl_source_img.align_roi_mode = enabled

    def _on_alignment_area_mode_exit_requested(self) -> None:
        self.toggle_alignment_area_mode(False)

    def set_alignment_roi(self, roi) -> None:
        if roi is None:
            self.clear_alignment_roi(refresh=True)
            return
        rx, ry, rw, rh = (int(round(v)) for v in roi)
        if self.raw_images:
            from utils.validators import intersect_roi
            h, w = self.raw_images[0].shape[:2]
            area = intersect_roi(rx, ry, rw, rh, w, h)
            rx, ry, rw, rh = area if area is not None else (0, 0, 0, 0)
        if rw < 8 or rh < 8:
            self.clear_alignment_roi(refresh=True)
            return
        normalized = (rx, ry, rw, rh)
        if normalized == getattr(self, 'alignment_roi', None):
            return
        self.alignment_roi = normalized
        if hasattr(self, 'lbl_source_img'):
            self.lbl_source_img.set_align_roi_rect(QRectF(rx, ry, rw, rh))
        self._sync_alignment_preview_controls()
        self._invalidate_aligned_preview(refresh=True)

    def _on_alignment_roi_changed(self, rect) -> None:
        self.set_alignment_roi((rect.x(), rect.y(), rect.width(), rect.height()))

    def clear_alignment_roi(self, refresh: bool = True) -> None:
        had_roi = getattr(self, 'alignment_roi', None) is not None
        self.alignment_roi = None
        if hasattr(self, 'lbl_source_img'):
            with QSignalBlocker(self.lbl_source_img):
                self.lbl_source_img.set_align_roi_rect(None)
        self._sync_alignment_preview_controls()
        if had_roi and refresh:
            self._invalidate_aligned_preview(refresh=True)

    def _aligned_preview_key(self):
        _, _, included = self.effective_stack()
        method = self.current_alignment_method()
        return (getattr(self, 'source_revision', 0), tuple(included), method,
                tuple(sorted(self.registration_parameters_for(method).items())), getattr(self, 'alignment_roi', None))

    def _cancel_aligned_preview_worker(self) -> None:
        if (timer := getattr(self, '_aligned_preview_timer', None)) is not None:
            timer.stop()
        if (worker := getattr(self, '_aligned_preview_worker', None)) is not None:
            worker.cancel()

    def _on_cached_alignment_updated(self) -> None:
        self._aligned_preview_pixmaps = {}
        if getattr(self, '_show_aligned_active', False) and self.stack_images:
            self._cancel_aligned_preview_worker()
            _reset_show_aligned_label(self)
            self.update_source_view(self.current_display_index)

    def _invalidate_aligned_preview(self, *, refresh: bool = False) -> None:
        self._cancel_aligned_preview_worker()
        self._aligned_preview_cache, self._aligned_preview_pixmaps = None, {}
        if not getattr(self, '_show_aligned_active', False) or not refresh or len(getattr(self, 'raw_images', ()) or ()) < 2:
            return
        if (timer := getattr(self, '_aligned_preview_timer', None)) is None:
            timer = self._aligned_preview_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(120)
            timer.timeout.connect(self._ensure_aligned_preview)
        timer.start()

    def toggle_show_aligned(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and (len(getattr(self, 'raw_images', ()) or ()) < 2 or self.is_crop_only_selected()
                        or alignment_is_locked(self, self.current_alignment_method())):
            _set_checked_quiet(getattr(self, 'btn_show_aligned', None), False)
            self._show_aligned_active = False
            self._update_source_title_text()
            return
        if enabled and hasattr(self, 'btn_fusion_mask'):
            self.btn_fusion_mask.setChecked(False)
        self._show_aligned_active = enabled
        self._update_source_title_text()
        if not enabled:
            self._cancel_aligned_preview_worker()
            _reset_show_aligned_label(self)
            if self.stack_images:
                self.update_source_view(self.current_display_index)
            return
        self._ensure_aligned_preview()

    def _has_matching_cached_alignment(self, included):
        if not (getattr(self, 'is_images_aligned', False) and getattr(self, 'aligned_images', None)):
            return False
        if len(self.aligned_images) != len(included) or (manager := getattr(self, 'render_manager', None)) is None:
            return False
        return getattr(self, 'alignment_request_key', None) == manager._alignment_key(included)

    def _ensure_aligned_preview(self) -> None:
        if (not getattr(self, '_show_aligned_active', False)
                or alignment_is_locked(self, self.current_alignment_method())):
            return
        images, _, included = self.effective_stack()
        if len(images) < 2:
            return
        key, cache = self._aligned_preview_key(), getattr(self, '_aligned_preview_cache', None)
        if self._has_matching_cached_alignment(included) or (cache is not None and cache[0] == key):
            _reset_show_aligned_label(self)
            self.update_source_view(self.current_display_index)
            return
        self._start_aligned_preview_worker(images, included, key)

    def _start_aligned_preview_worker(self, images, included, key) -> None:
        from core.workers import AlignedPreviewWorker
        self._cancel_aligned_preview_worker()
        method = self.current_alignment_method()
        index_map = {orig_idx: pos for pos, orig_idx in enumerate(included)}
        if (btn := getattr(self, 'btn_show_aligned', None)) is not None:
            btn.setText(trans.t('btn_show_aligned_computing'))
        worker = self._aligned_preview_worker = AlignedPreviewWorker(
            list(images), alignment=method, registration_parameters=self.registration_parameters_for(method),
            alignment_roi=getattr(self, 'alignment_roi', None), max_edge=640,
            thread_count=getattr(self, 'thread_count', 4), cache_key=(key, index_map),
        )
        worker.finished_signal.connect(self._on_aligned_preview_finished)
        worker.error_signal.connect(self._on_aligned_preview_error)
        worker.finished.connect(lambda w=worker: self._release_aligned_preview_worker(w))
        worker.start()

    def _on_aligned_preview_finished(self, payload_key, aligned_frames) -> None:
        key, index_map = payload_key
        if (getattr(self, '_shutting_down', False) or not getattr(self, '_show_aligned_active', False)
                or key != self._aligned_preview_key()):
            return
        self._aligned_preview_cache = (key, aligned_frames, index_map)
        self._aligned_preview_pixmaps = {}
        _reset_show_aligned_label(self)
        if self.stack_images:
            self.update_source_view(self.current_display_index)

    def _on_aligned_preview_error(self, payload_key, message: str) -> None:
        if getattr(self, '_shutting_down', False) or payload_key[0] != self._aligned_preview_key():
            return
        _reset_show_aligned_label(self)
        if hasattr(self, '_show_status_message'):
            self._show_status_message(trans.t('show_aligned_failed').format(reason=message), 6000)

    def _release_aligned_preview_worker(self, worker) -> None:
        if getattr(self, '_aligned_preview_worker', None) is worker:
            self._aligned_preview_worker = None
        worker.deleteLater()

    def _get_aligned_source_pixmap(self, index: int):
        _, _, included = self.effective_stack()
        if len(included) < 2:
            return None
        pixmaps = self.__dict__.setdefault('_aligned_preview_pixmaps', {})
        apply_icc = getattr(self, 'enable_ui_icc_preview', True)
        profiles = getattr(self, 'image_icc_profiles', ())
        profile = profiles[index] if getattr(self, 'linear_dng_metadata', None) is None and 0 <= index < len(profiles) else b''
        icc_kw = dict(icc_profile=profile, apply_icc=apply_icc,
                      display_profile=display_profile_for(self) if apply_icc else b'')

        if self._has_matching_cached_alignment(included) and index in included:
            pkey = ('full', self.render_manager._alignment_key(included), index)
            if (cached_pix := pixmaps.get(pkey)) is not None:
                return cached_pix
            frame = self.aligned_images[included.index(index)]
            from core.aligned_previews import can_preview, registered_preview
            from core.source_frames import PREVIEW_EDGE, _small, display_image
            preview_img = None
            if can_preview(frame):
                if (res := registered_preview(frame, captured_only=False)) is not None:
                    img, is_display = res
                    preview_img = img if is_display else display_image(img)
            else:
                import numpy as np
                if isinstance(frame, np.ndarray):
                    preview_img = display_image(_small(frame, PREVIEW_EDGE))
            if preview_img is not None:
                pix = pixmaps[pkey] = cv2_to_pixmap(preview_img, **icc_kw)
                return pix

        key, cache = self._aligned_preview_key(), getattr(self, '_aligned_preview_cache', None)
        if cache is not None and cache[0] == key:
            _ckey, frames, index_map = cache
            if (pos := index_map.get(index)) is not None and 0 <= pos < len(frames):
                pkey = ('proxy', key, index)
                if (cached_pix := pixmaps.get(pkey)) is not None:
                    return cached_pix
                pix = pixmaps[pkey] = cv2_to_pixmap(frames[pos], **icc_kw)
                return pix
        return None

    def _system_theme_changed(self, scheme):
        if self.theme_mode == 'system' and not getattr(self, '_shutting_down', False):
            system_theme = 'dark' if scheme == Qt.ColorScheme.Dark else 'light'
            if system_theme != self.ui_theme:
                self._apply_appearance(system_theme)

    def _resolved_theme(self):
        if self.theme_mode != 'system':
            return self.theme_mode
        return 'dark' if QApplication.instance().styleHints().colorScheme() == Qt.ColorScheme.Dark else 'light'

    def apply_theme(self, mode: str) -> None:
        self.theme_mode = mode
        self._apply_appearance(self._resolved_theme())
        self.persist_settings()

    def set_ui_font_size(self, mode):
        if mode == 'custom':
            from dialogs.font_size import FontSizeDialog
            dialog = FontSizeDialog(self.custom_font_size, self)
            try:
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    self._sync_appearance_actions()
                    return
                dialog.size_spin.interpretText()
                self.custom_font_size = int(dialog.size_spin.value())
            finally:
                dialog.deleteLater()
        self.font_size_mode = mode
        self._apply_appearance(self.ui_theme)
        self.persist_settings()

    def _apply_appearance(self, theme, *, application_ready=False):
        if not application_ready:
            from utils.design_tokens import UI_FONT_PRESETS
            self.ui_theme = theme
            _apply_application_appearance(theme, UI_FONT_PRESETS.get(self.font_size_mode, self.custom_font_size))
        if (banner := getattr(self, "update_banner", None)) is not None:
            banner.apply_theme(theme)
        from ui.image_panels import apply_panel_theme
        from ui.styles import help_button_style
        from widgets.stepper import StepperSpinBox
        from dialogs._community_layout import apply_community_theme
        for panel in getattr(self, "_panel_widgets", []):
            try:
                apply_panel_theme(panel, theme)
            except RuntimeError:
                pass
        self._refresh_status_sponsor()
        for dialog in self.findChildren(QDialog, 'communityDialog'):
            apply_community_theme(dialog)
        for dialog in self.findChildren(QDialog, 'renderSubstacksDialog'):
            if hasattr(dialog, 'apply_theme'):
                dialog.apply_theme(theme)
        for widget in self.findChildren(QPushButton):
            try:
                if widget.objectName() == "helpButton" and widget.styleSheet():
                    widget.setStyleSheet(help_button_style(theme))
            except RuntimeError:
                pass
        for widget in self.findChildren(StepperSpinBox):
            try:
                widget.reapply_theme()
            except RuntimeError:
                pass
        if (tour := getattr(self, "_onboarding_tour", None)) is not None and tour.is_active:
            tour.reapply_theme()
        if (gallery := _peek_lazy_attr(self, 'gallery_controller', '_gallery_controller')) is not None:
            gallery.apply_theme(theme)
        for attr in ("_watch_folder_dialog", "_live_preview_dialog"):
            if (dlg := getattr(self, attr, None)) is not None:
                try:
                    dlg.apply_theme(theme)
                except RuntimeError:
                    setattr(self, attr, None)
        queue_dialog = getattr(self, "_render_queue_dialog", None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.apply_theme(theme)
        self._enable_dark_title_bar(dark=(theme != "light"))
        self._sync_appearance_actions()

    def _sync_appearance_actions(self):
        for key, mode in (('menu_theme', self.theme_mode), ('menu_ui_font', self.font_size_mode)):
            if (menu := self.ui_objs.get(key)) is not None:
                for action in menu.actions():
                    action.setChecked(action.data() == mode)

    def _enable_dark_title_bar(self, dark: bool = True):
        from ui.native_titlebar import apply_native_titlebar_theme, sync_app_native_titlebars
        sync_app_native_titlebars(dark=dark)
        apply_native_titlebar_theme(self, dark=dark)

    def show_contact_info(self):
        from dialogs.about import ContactInfoDialog
        from dialogs._community_layout import show_community_dialog
        show_community_dialog(self, ContactInfoDialog)

    def show_watch_folder_dialog(self) -> None:
        from dialogs.watch_folder import WatchFolderDialog
        if (dialog := getattr(self, "_watch_folder_dialog", None)) is not None:
            try:
                dialog.apply_theme(getattr(self, "ui_theme", "light"))
                _raise_and_focus(dialog)
                return
            except RuntimeError:
                self._watch_folder_dialog = None
        dialog = self._watch_folder_dialog = WatchFolderDialog(self, theme=getattr(self, "ui_theme", "light"))
        _raise_and_focus(dialog)

    def enqueue_render_job(
        self, *, method: str | None = None, align_method: str | None = None,
        method_params: dict | None = None, align_params: dict | None = None,
        frame_indices=None, options: dict | None = None, label: str | None = None,
        interactive: bool = True,
    ) -> str | None:
        """Capture a render snapshot and enqueue it onto the background queue."""
        from copy import deepcopy
        from core.render_queue import RenderQueueItem, format_queue_job_label
        from controllers.render_queue_store import capture_source

        def _fail(title_key: str, message: str):
            if interactive:
                show_warning_box(self, trans.t(title_key), message)
                return None
            raise ValueError(message)

        if self._render_queue_store.blocked_storage:
            return _fail('render_queue_title', trans.t('render_queue_storage_blocked'))
        resolved_align = align_method
        if resolved_align is None:
            resolved_align = (CROP_ONLY_ALIGNMENT if method is None and self.is_crop_only_selected()
                              else self.current_alignment_method())
        crop_only = resolved_align == CROP_ONLY_ALIGNMENT
        resolved_method = 'none' if crop_only else (method if method is not None else self.current_fusion_method())
        if options and 'substack_plan' in options and resolved_method == 'none':
            return _fail('substack_dialog_title', trans.t('substack_need_fusion_method'))
        lock_reason = desktop_fusion_lock_reason(self, resolved_method) or desktop_alignment_lock_reason(self, resolved_align)
        if lock_reason:
            return _fail('msg_error', lock_reason)

        resolved_indices = tuple(int(i) for i in frame_indices) if frame_indices is not None else tuple(self.included_indices())
        raw_count = len(self.raw_images or ())
        if len(resolved_indices) < (1 if crop_only else 2) or any(i < 0 or i >= raw_count for i in resolved_indices):
            if interactive:
                show_warning_box(self, trans.t("msg_no_images_title"),
                                 trans.t("center_crop_stack_empty" if crop_only else "msg_render_need_images_text"))
            return None

        if crop_only:
            resolved_method_params, resolved_align_params, resolved_options = {}, {}, {}
        else:
            resolved_method_params = (
                resolve_fusion_parameters(resolved_method, method_params)
                if method_params is not None and resolved_method != 'none'
                else self.fusion_parameters_for(resolved_method)
            )
            resolved_align_params = (
                desktop_registration_parameters(resolved_align, align_params) if align_params is not None
                else self.registration_parameters_for(resolved_align)
            )
            resolved_options = {
                "exposure_match": bool(self.brightness_option_for("exposure_match", resolved_method)),
                "exposure_reference_index": getattr(self, "exposure_reference_index", None),
                "exposure_match_rgb": bool(getattr(self, "exposure_match_rgb", False)),
                "auto_defect_repair": bool(getattr(self, "auto_defect_repair", False)),
                "base_correct": bool(self.brightness_option_for("base_correct", resolved_method)),
                "reverse_order": bool(getattr(self, "stack_reverse_order", False)),
                "sharpen_output": bool(getattr(self, "sharpen_output", False)),
                "sharpen_strength": getattr(self, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
                "preview": False,
                **{k: getattr(self, k, None) for k in (
                    'alignment_roi', 'reg_downscale_width', 'tile_enabled', 'tile_block_size',
                    'tile_overlap', 'tile_threshold', 'sensor_denoise', 'defect_mask_path',
                    'collect_alignment_report', 'thread_count', 'resource_preference',
                    'ai_batch_size', 'use_gpu', 'profile_performance')},
            }
            if options:
                resolved_options.update(deepcopy(options))
            if "substack_plan" in resolved_options:
                from core.substack_utils import read_substack_plan
                resolved_options["substack_plan"] = read_substack_plan(
                    resolved_options["substack_plan"], len(resolved_indices))
            if resolved_options.get('defect_mask_path'):
                resolved_options['defect_mask_path'] = os.path.abspath(resolved_options['defect_mask_path'])
            if self.fusion_masks:
                resolved_options['fusion_masks'] = {
                    row: self.fusion_masks[row] for row in resolved_indices if row in self.fusion_masks}

        from dataclasses import asdict
        from core.raw_develop import load_raw_develop_settings
        from core.source_frames import SourceFrame
        if any(isinstance(self.raw_images[i], SourceFrame) and self.raw_images[i]._raw_kind for i in resolved_indices):
            resolved_options['raw_develop'] = asdict(load_raw_develop_settings())

        job_label = label or format_queue_job_label(
            resolved_method, resolved_method_params, align_method=resolved_align,
            frame_count=len(resolved_indices), options=resolved_options,
        )
        source_reference = capture_source(self, resolved_indices, resolved_options)
        item = RenderQueueItem(
            label=job_label, method=resolved_method, align_method=resolved_align,
            method_params=resolved_method_params, align_params=resolved_align_params,
            frame_indices=resolved_indices, options=resolved_options, frame_count=len(resolved_indices),
            source_content_revision=getattr(self, "source_content_revision", 0),
            source_frame_ids=tuple(map(id, self.raw_images)),
            source_reference=source_reference, session_only=source_reference is None,
        )
        if resolved_options.get('roi_rect') is not None:
            item.roi_snapshot = self.render_manager.capture_queued_roi(item)
        job_id = self.render_queue.enqueue(item)
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                trans.t('render_queue_enqueued').format(label=job_label)
                if source_reference is not None else trans.t('render_queue_session_only'), 4000)
        return job_id

    def show_render_queue_dialog(self):
        from dialogs.render_queue import RenderQueueDialog
        dialog = getattr(self, "_render_queue_dialog", None)
        if dialog is None or sip.isdeleted(dialog):
            dialog = self._render_queue_dialog = RenderQueueDialog(
                self.render_queue, self, theme=getattr(self, 'ui_theme', None), store=self._render_queue_store)
            dialog.view_result_requested.connect(self._view_queue_result)
        else:
            dialog.apply_theme(getattr(self, "ui_theme", None))
            dialog.refresh()
        _raise_and_focus(dialog)
        return dialog

    def _view_queue_result(self, job_id: str) -> bool:
        item = self.render_queue.get_job(job_id)
        output_list, output_manager = getattr(self, "output_list", None), getattr(self, "output_manager", None)
        if item is None or output_list is None or output_manager is None:
            return False
        target_row = None
        if item.result_output_id and hasattr(output_manager, "record_for_row"):
            for row in range(output_list.count()):
                rec = output_manager.record_for_row(row)
                if rec is not None and getattr(rec, "output_id", None) == item.result_output_id:
                    target_row = row
                    break
        if target_row is None:
            if hasattr(self, "statusBar") and self.statusBar() is not None:
                self.statusBar().showMessage(trans.t("render_queue_result_missing"), 4000)
            return False
        output_list.clearSelection()
        output_list.setCurrentRow(target_row)
        if callable(display_row := getattr(output_manager, "display_current_output_row", None)):
            display_row(target_row)
        self.raise_()
        self.activateWindow()
        return True

    def _refresh_render_queue_badge(self) -> None:
        button = getattr(self, "btn_render_queue", None)
        queue = getattr(self, "render_queue", None)
        active_count = queue.active_and_pending_count() if queue is not None else 0
        more_btn = getattr(self, "btn_render_more", None)
        if more_btn is not None and not sip.isdeleted(more_btn) and hasattr(more_btn, "set_badge_count"):
            more_btn.set_badge_count(active_count)
        if button is None or sip.isdeleted(button):
            return
        button.setText(trans.t("btn_render_queue_count").format(count=active_count)
                       if active_count > 0 else trans.t("btn_render_queue"))
        button.setToolTip(f"{trans.t('btn_render_queue')}\n{trans.t('btn_render_queue_hint')}")

    def _on_render_queue_all_finished(self) -> None:
        from core.render_queue import STATUS_COMPLETED
        completed = sum(1 for item in self.render_queue.items() if item.status == STATUS_COMPLETED)
        if completed and hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(trans.t("render_queue_all_finished").format(count=completed), 8000)

    def show_batch_processing_dialog(self, preload_folder_paths: list[str] = None, scale_factor: float = 1.0):
        from dialogs import BatchProcessingDialog
        dialog = BatchProcessingDialog(self)
        try:
            if preload_folder_paths:
                if len(preload_folder_paths) == 1 and os.path.isdir(preload_folder_paths[0]):
                    dialog.preload_single_folder(preload_folder_paths[0], scale_factor)
                else:
                    dialog.preload_multiple_folders(preload_folder_paths, scale_factor)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._start_batch_from_dialog(dialog)
        finally:
            dialog.deleteLater()

    def _start_batch_from_dialog(self, dialog) -> None:
        output_type, output_path = dialog.get_output_settings()
        import_mode = dialog.get_import_mode()
        kwargs = {
            "output_type": output_type, "output_path": output_path,
            "processing_settings": dialog.get_processing_settings(), "import_mode": import_mode,
        }
        if import_mode == "single_folder":
            split_method, split_param = dialog.get_split_settings()
            kwargs.update(folder_paths=[], split_method=split_method, split_param=split_param,
                          single_folder_images_with_times=dialog.single_folder_images_with_times)
        else:
            kwargs["folder_paths"] = dialog.folder_paths
        self.batch_manager.start_batch_processing(**kwargs)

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

    def _opened_dialogs(self, module_name, class_name):
        dialog_type = getattr(sys.modules.get(f'dialogs.{module_name}'), class_name, None)
        return self.findChildren(dialog_type) if dialog_type is not None else ()

    @staticmethod
    def _retiring_dialog_workers():
        for module_name, field in (('batch', '_TRACKED_IMPORT_WORKERS'),
                                   ('raw_develop', '_ORPHAN_PREVIEW_WORKERS'),
                                   ('live_preview', '_ORPHAN_PREVIEW_WORKERS')):
            yield from getattr(sys.modules.get(f'dialogs.{module_name}'), field, ())

    def _has_work_in_flight(self) -> bool:
        """Check for running user work before offering to stop it on exit."""
        running = [getattr(self, '_standalone_retouch_load_dialog', None) is not None]
        if (rm := getattr(self, 'render_manager', None)) is not None:
            running.append(bool(
                any(getattr(rm, a, None) for a in (
                    '_pending_storage', '_render_pending', '_render_after_load', '_compare_queue',
                    '_compare_chain_timer', 'context_worker', '_retiring_context_workers'))
                or (getattr(rm, 'worker', None) and rm.worker.isRunning())))
        if (rq := getattr(self, 'render_queue', None)) is not None:
            running.append(bool(rq.is_running() or rq.pending_count() > 0))
        if (bm := _peek_lazy_attr(self, 'batch_manager', '_batch_manager_instance')) is not None and getattr(bm, '_thread', None):
            running.append(bm._thread.isRunning())
        if (em := getattr(self, 'export_manager', None)) is not None:
            running.extend(w.isRunning() for w in em.active_workers())
        om, sm = getattr(self, 'output_manager', None), getattr(self, 'source_manager', None)
        if sm is not None:
            running.extend(w.isRunning() for w in getattr(sm, '_retiring_review_workers', ()))
        if (gallery := _peek_lazy_attr(self, 'gallery_controller', '_gallery_controller')) is not None:
            running.append(gallery.publication_in_progress)
        if (accel := getattr(self, 'accelerator_banner', None)) is not None:
            running.append(accel.installing())
        running.extend(w.isRunning() for w in getattr(sys.modules.get('ui.sensor_cleanup'), '_INSPECTIONS', ()))
        for name in _WORKER_DICT_ATTRS:
            running.extend(w.isRunning() for w in getattr(self, name, {}).values())
        for owner, attr in ((self, 'roi_alignment_worker'), (self, '_aligned_preview_worker'),
                            (om, 'linear_dng_worker'), (om, '_stack_thumbnail_worker'),
                            (om, '_registration_preview_worker'), (sm, '_load_worker'), (sm, '_review_worker')):
            if (w := getattr(owner, attr, None)) is not None:
                running.append(w.isRunning())
        for module, name, fields in _ACTIVE_DIALOG_SPECS:
            for dialog in self._opened_dialogs(module, name):
                running.append(dialog.isVisible() and any(getattr(dialog, f, None) for f in fields))
        running.extend(d.engine.has_running_workers for d in self._opened_dialogs('watch_folder', 'WatchFolderDialog'))
        running.extend(w.isRunning() for w in self._retiring_dialog_workers())
        running.extend(d.loading_overlay.isVisible() for d in self._opened_dialogs('live_preview', 'LivePreviewDialog'))
        running.extend(w.isRunning() for w in getattr(sys.modules.get('dialogs.depthmap'), '_ORPHAN_WORKERS', ()))
        return any(running)

    def _close_protection_state(self):
        return (getattr(self, 'source_revision', 0), getattr(self, '_project_edit_revision', 0),
                getattr(self, '_project_dirty', False),
                frozenset(record.output_id for record in self.output_manager.protected_records()))

    def _confirm_workspace_close(self, *, confirm_running):
        self._close_confirmation_active = True
        try:
            while True:
                initial = self._close_protection_state()
                if not self.output_manager.confirm_unexported_on_exit():
                    return None
                if self._close_protection_state() != initial:
                    continue
                if not self._confirm_discard_project_changes('msg_discard_unsaved_project_quit'):
                    return None
                if self._close_protection_state() != initial:
                    continue
                if confirm_running and self._has_work_in_flight():
                    clicked, (quit_btn, _keep_btn) = _ask_choice_box(
                        self, trans.t('msg_warning'), trans.t('msg_quit_during_render'),
                        ((trans.t('btn_quit_anyway'), QMessageBox.ButtonRole.AcceptRole),
                         (trans.t('btn_continue'), QMessageBox.ButtonRole.RejectRole)),
                        default_idx=1,
                    )
                    if clicked is not quit_btn:
                        return None
                    confirm_running = False
                if self._close_protection_state() == initial:
                    return initial
        finally:
            self._close_confirmation_active = False

    def _freeze_for_shutdown(self, approved_state):
        windows = [w for w in self.findChildren(QWidget) if w.isWindow() and w.isVisible() and w.isEnabled()]
        self._close_frozen_windows = (self, *windows)
        self._close_approved_state = approved_state
        for widget in self._close_frozen_windows:
            widget.setEnabled(False)
        self._show_status_message(trans.t('msg_quit_stopping'), 0)

    @staticmethod
    def _flush_pending_feature_telemetry() -> None:
        from utils.feature_telemetry import get_feature_telemetry, is_feature_telemetry_enabled
        if is_feature_telemetry_enabled() and (telemetry := get_feature_telemetry()).has_pending():
            telemetry.flush_async()

    def _cancel_shutdown_activities(self, *, frozen_windows) -> bool:
        """Ask active dialogs, controllers, and background workers to stop; return True if still draining."""
        opened_dialogs = self._opened_dialogs
        account_dialog = sys.modules.get('dialogs.account')
        busy = account_dialog is not None and account_dialog.cancel_account_jobs(self)
        if (gallery := _peek_lazy_attr(self, 'gallery_controller', '_gallery_controller')) is not None:
            busy = gallery.publication_in_progress or busy
        if (accel := getattr(self, 'accelerator_banner', None)) is not None:
            busy = accel.shutdown_running() or busy
        if (sc := sys.modules.get('ui.sensor_cleanup')) is not None:
            busy = sc.cancel_sensor_inspections(self) or busy
        for mod, cls, mode in _SHUTDOWN_DIALOG_SPECS:
            for dialog in opened_dialogs(mod, cls):
                if mode == 'pix_reg':
                    if dialog._pixel_worker is not None or dialog._region_worker is not None:
                        busy = dialog.shutdown_running() or busy
                elif mode == 'shutdown':
                    busy = dialog.shutdown_running() or busy
                elif mode == 'close':
                    if not dialog.close():
                        busy = True
                elif mode == 'mosaic':
                    if dialog.worker is not None:
                        dialog.reject()
                        busy = True
                elif mode == 'reject_visible':
                    if dialog.isVisible():
                        dialog.reject()
                elif mode == 'reject':
                    dialog.reject()
                elif mode == 'cancel_previews':
                    dialog._cancel_previews()
        busy = busy or any(w.isRunning() for w in self._retiring_dialog_workers())
        for dialog in opened_dialogs('retouch', 'RetouchDialog'):
            dialog_busy = dialog._applying
            for name in ("_edit_dialog", "_checkpoint_dialog"):
                if (op := getattr(dialog, name, None)) is not None:
                    op.reject()
                    dialog_busy = True
            if (sw := getattr(dialog, "_sharpness_worker", None)) is not None and sw.isRunning():
                sw.requestInterruption()
                dialog_busy = True
            busy = busy or dialog_busy
        for mod_name, field, method, only_running in _ORPHAN_POOL_SPECS:
            for worker in tuple(getattr(sys.modules.get(mod_name), field, ())):
                if only_running:
                    if worker.isRunning():
                        getattr(worker, method)()
                        busy = True
                else:
                    getattr(worker, method)()
                    busy = worker.isRunning() or busy
        if (loader := getattr(self, '_standalone_retouch_load_dialog', None)) is not None:
            loader.reject()
            busy = True
        if (rw := getattr(self.render_manager, 'worker', None)) is not None and rw.isRunning():
            rw.cancel()
            busy = True
        batch_manager = _peek_lazy_attr(self, 'batch_manager', '_batch_manager_instance')
        if (bt := getattr(batch_manager, '_thread', None)) is not None and bt.isRunning():
            batch_manager._teardown_worker()
            busy = True
        if (cw := getattr(self.render_manager, 'context_worker', None)) is not None:
            cw.cancel()
            busy = True
        for worker in tuple(getattr(self.render_manager, '_retiring_context_workers', ())):
            if worker.isRunning():
                worker.cancel()
            busy = True
        self._source_display_key = None
        for name in _WORKER_DICT_ATTRS:
            for worker in tuple(getattr(self, name, {}).values()):
                if name == '_roi_preview_workers':
                    worker.next_request = None
                worker.request_cancel()
                busy = worker.isRunning() or busy
        output_manager = getattr(self, 'output_manager', None)
        for cancel_attr in ('cancel_stack_thumbnails', 'cancel_registration_preview'):
            if callable(fn := getattr(output_manager, cancel_attr, None)):
                busy = fn() or busy
        if (wipe := getattr(self, 'wipe_widget', None)) is not None:
            busy = wipe.cancel_regions() or busy
        if not frozen_windows:
            self._cancel_aligned_preview_worker()
        source_manager = getattr(self, 'source_manager', None)
        if (load_worker := getattr(source_manager, '_load_worker', None)) is not None:
            load_worker.request_cancel()
            busy = load_worker.isRunning() or busy
        for worker in (getattr(self, 'roi_alignment_worker', None), getattr(self, '_aligned_preview_worker', None),
                       getattr(output_manager, 'linear_dng_worker', None), getattr(self, '_update_download_worker', None),
                       getattr(source_manager, '_review_worker', None),
                       *getattr(source_manager, '_retiring_review_workers', ())):
            if worker is not None and worker.isRunning():
                worker.cancel()
                busy = True
        export_manager = getattr(self, 'export_manager', None)
        if export_manager is not None and any(w.isRunning() for w in export_manager.active_workers()):
            export_manager.cancel_active_exports()
            busy = True
        if (queue_store := getattr(self, '_render_queue_store', None)) is not None:
            busy = queue_store.flush() or busy
        return busy

    def closeEvent(self, event):
        """Drain workers before committing session shutdown."""
        if getattr(self, '_shutdown_complete', False):
            super().closeEvent(event)
            return
        if getattr(self, '_close_confirmation_active', False):
            event.ignore()
            return
        frozen_windows = getattr(self, '_close_frozen_windows', ())
        force_quit = bool(getattr(self, '_force_quit', False) or getattr(self, '_restart_for_update', False))
        approved_state = getattr(self, '_close_approved_state', None)
        if not frozen_windows and not force_quit:
            if (approved_state := self._confirm_workspace_close(confirm_running=True)) is None:
                event.ignore()
                return
        self._shutting_down = True

        opened_dialogs = self._opened_dialogs
        render_queue = getattr(self, 'render_queue', None)
        queue_store = getattr(self, '_render_queue_store', None)
        if not frozen_windows:
            self._close_resume_queue = render_queue is not None and not render_queue.is_paused()
            if render_queue is not None:
                render_queue.pause()
            if queue_store is not None:
                queue_store.retry_save()
            self._cancel_depth_warmup()
            self.render_manager.cancel_pending_start()

        timer = getattr(self, '_shutdown_timer', None)
        if self._cancel_shutdown_activities(frozen_windows=frozen_windows):
            if not frozen_windows:
                self._freeze_for_shutdown(approved_state)
            if timer is None:
                timer = self._shutdown_timer = QTimer(self)
                timer.setSingleShot(True)
                timer.timeout.connect(self.close)
            timer.start(50)
            event.ignore()
            return
        if timer is not None:
            timer.stop()
        if frozen_windows:
            self._close_frozen_windows, self._close_approved_state = (), None
            for widget in frozen_windows:
                if not sip.isdeleted(widget):
                    widget.setEnabled(True)
            self.statusBar().clearMessage()
            if not force_quit and self._close_protection_state() != approved_state:
                self._shutting_down = False
                if (approved_state := self._confirm_workspace_close(confirm_running=False)) is None:
                    if self._close_resume_queue:
                        render_queue.resume()
                    event.ignore()
                    return
                self._shutting_down = True
                self._freeze_for_shutdown(approved_state)
                timer.start(0)
                event.ignore()
                return

        if queue_store is not None and queue_store.has_unsaved_changes:
            self._close_confirmation_active = True
            try:
                clicked, (quit_btn, _keep_btn) = _ask_choice_box(
                    self, trans.t('render_queue_title'), trans.t('render_queue_save_error'),
                    ((trans.t('btn_quit_anyway'), QMessageBox.ButtonRole.DestructiveRole),
                     (trans.t('btn_continue'), QMessageBox.ButtonRole.RejectRole)),
                    icon=QMessageBox.Icon.Warning, default_idx=1,
                )
            finally:
                self._close_confirmation_active = False
            if clicked is not quit_btn:
                self._shutting_down = False
                if self._close_resume_queue:
                    render_queue.resume()
                event.ignore()
                return
        if queue_store is not None:
            queue_store.closed = True
        self.render_manager._closing = True
        self.hide()  # Vanish from screen at once; teardown below runs hidden.
        for dialog in opened_dialogs('retouch', 'RetouchDialog'):
            dialog._allow_close = True
            dialog.close()
        for mod, cls in (('scalebar', 'ScaleBarDialog'), ('watermark', 'WatermarkDialog')):
            for dialog in opened_dialogs(mod, cls):
                dialog.reject()
        if (render_process := sys.modules.get('core.render_process')) is not None:
            render_process.shutdown_persistent_worker(background=True)
        queue_dialog = getattr(self, '_render_queue_dialog', None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.close()
        if (tour := getattr(self, '_onboarding_tour', None)) is not None:
            tour.stop()
        for dialog in opened_dialogs('welcome', 'WelcomeDialog'):
            if dialog.isVisible():
                dialog.reject()
        if (activity := getattr(self, '_activity_logger', None)) is not None:
            activity.stop()
            self._activity_logger = None

        from time import perf_counter
        from utils.logging_setup import log_action
        shutdown_started = perf_counter()
        log_action("shutdown.started", restart=bool(getattr(self, '_restart_for_update', False)))
        for timer_attr in ("_gallery_start_timer", "_feature_telemetry_timer"):
            if (t := getattr(self, timer_attr, None)) is not None:
                t.stop()
        if (gallery := _peek_lazy_attr(self, 'gallery_controller', '_gallery_controller')) is not None:
            gallery.shutdown()
        self.usage_analytics.shutdown(telemetry_timeout=0.0)

        try:
            self.persist_settings()
            save_window_layout(self)
        except Exception:
            get_logger(__name__).exception("Unable to persist settings during shutdown")

        if getattr(self, 'raw_images', None) and getattr(self, 'restore_last_stack', False):
            recovery.write_snapshot(self)
        for attr in ('roi_alignment_worker', '_aligned_preview_worker'):
            if getattr(self, attr, None) is not None:
                _shutdown_worker(getattr(self, attr))
                setattr(self, attr, None)
        if hasattr(self, 'source_manager'):
            _shutdown_worker(getattr(self.source_manager, '_load_worker', None))
            _shutdown_worker(getattr(self.source_manager, '_review_worker', None))
            for worker in tuple(getattr(self.source_manager, '_retiring_review_workers', ())):
                _shutdown_worker(worker)
            self.source_manager._load_worker = None
        if (manager := _peek_lazy_attr(self, 'update_manager', '_update_manager_instance')) is not None:
            manager.shutdown()
        if (rm := getattr(self, 'render_manager', None)) is not None:
            getattr(rm, 'dismiss_live_preview', lambda: None)()
            rm.worker = None
        batch_manager = _peek_lazy_attr(self, 'batch_manager', '_batch_manager_instance')
        if batch_manager is not None and batch_manager._thread is not None:
            batch_manager._teardown_worker()
        if hasattr(self, 'status_timer') and self.status_timer.isActive():
            self.status_timer.stop()
        if hasattr(self, 'output_list') and hasattr(self.output_list, 'cleanup_temp_files'):
            self.output_list.cleanup_temp_files()
        recovery.mark_clean_exit()
        self._shutdown_complete = True
        app = QApplication.instance()
        had_tray = isinstance(app, OpenFocusApplication) and app.close_tray_icon()
        log_action("shutdown.completed", elapsed_ms=round((perf_counter() - shutdown_started) * 1000, 3))
        try:
            from ui.shutdown_reports import start_shutdown_reports
            start_shutdown_reports(self)
        except Exception:
            get_logger(__name__).exception('Could not start error reporting')
        for dialog in opened_dialogs('account', 'AccountDialog'):
            dialog.reject()
        if getattr(self, '_context_help_manager', None) is not None:
            self._context_help_manager.uninstall()
        super().closeEvent(event)
        if had_tray and not self.isVisible() and app.quitOnLastWindowClosed():
            QTimer.singleShot(0, app.quit)

    def set_language(self, lang_code: str) -> None:
        trans.set_language(lang_code)
        if trans.current_lang == lang_code:
            self.persist_settings()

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

    def set_use_gpu(self, enabled: bool) -> None:
        enabled, pending = bool(enabled), False
        if enabled:
            from fusion_methods import neural_runtime
            from core.multi_focus_fusion import is_ai_fusion_available, neural_device_kind, openfocus_gpu_available
            kind, opencl = neural_device_kind(), openfocus_gpu_available()
            if opencl is None or (kind is None and is_ai_fusion_available()):
                pending = True
                self._probe_device_kind_async()
            elif not opencl and not neural_runtime.is_accelerator(kind):
                enabled = False
        self._gpu_pending_enable, self.use_gpu = pending, enabled
        self._update_dynamic_status()
        self._refresh_gpu_action()
        self.persist_settings()
        if self.use_gpu and hasattr(self, "source_manager"):
            self.source_manager.schedule_v4_prewarm()

    def set_ui_icc_preview(self, enabled: bool) -> None:
        self.enable_ui_icc_preview = bool(enabled)
        action = getattr(self, "ui_objs", {}).get("action_ui_icc_preview")
        if action is not None and action.isChecked() != self.enable_ui_icc_preview:
            action.setChecked(self.enable_ui_icc_preview)
        self._refresh_color_previews()
        self.persist_settings()

    def _screen_profile_changed(self):
        if self.enable_ui_icc_preview and not getattr(self, '_shutting_down', False):
            self._refresh_color_previews()

    def _refresh_color_previews(self):
        if getattr(self, "stack_images", None):
            self.stack_images = [None] * len(self.stack_images)
        if (cache := getattr(self, "_wipe_pix_cache", None)) is not None:
            cache.clear()
        self._wipe_source_cache = None
        self._aligned_preview_pixmaps = {}
        if hasattr(self, "refresh_annotation_views"):
            try:
                self.refresh_annotation_views()
            except Exception:
                _log_suppressed("refresh annotation views after language switch")

    def set_restore_last_stack(self, enabled: bool) -> None:
        self.restore_last_stack = bool(enabled)
        self.persist_settings()

    def set_ask_load_scale(self, enabled: bool) -> None:
        self.ask_load_scale = bool(enabled)
        self.persist_settings()

    def add_recent_file(self, path: str) -> None:
        from utils.settings_store import add_recent_file as _store_add
        _store_add(self, path)

    def add_recent_project(self, path: str) -> None:
        from utils.settings_store import add_recent_project as _store_add
        _store_add(self, path)

    def rebuild_recent_projects_menu(self) -> None:
        menu = self.ui_objs.get('menu_recent_projects') if hasattr(self, 'ui_objs') else None
        if menu is None:
            return
        menu.clear()
        recent = list(getattr(self, 'recent_projects', []))
        if not recent:
            add_actions(menu, menu, [(trans.t('menu_recent_projects_empty'), None, {"enabled": False})])
            return
        specs = [(path, lambda checked=False, p=path: self._open_recent_project(p)) for path in recent]
        specs.extend([None, (trans.t('menu_recent_projects_clear'), self._clear_recent_projects)])
        add_actions(menu, menu, specs)

    def _open_recent_project(self, path: str) -> None:
        if not os.path.exists(path):
            show_warning_box(self, trans.t('msg_recent_missing_title'), trans.t('msg_recent_project_missing'))
            if path in getattr(self, 'recent_projects', []):
                self.recent_projects.remove(path)
                self.persist_settings()
                self.rebuild_recent_projects_menu()
            return
        self.open_project_path(path)

    def _clear_recent_projects(self) -> None:
        self.recent_projects = []
        self.persist_settings()
        self.rebuild_recent_projects_menu()

    def rebuild_recent_menu(self) -> None:
        menu = self.ui_objs.get('menu_recent') if hasattr(self, 'ui_objs') else None
        if menu is None:
            return
        menu.clear()
        restore = add_actions(menu, menu, [(trans.t('action_restore_last_stack_now'),
                                            lambda: self.source_manager.restore_last_stack(manual=True), {"enabled": False}),
                                           None])[0]
        self.ui_objs['action_restore_last_stack_now'] = restore
        recent = list(getattr(self, 'recent_files', []))
        if not recent:
            add_actions(menu, menu, [(trans.t('menu_recent_empty'), None, {"enabled": False})])
            return
        specs = []
        for i, entry in enumerate(recent):
            label = entry
            if isinstance(entry, dict):
                paths = entry["paths"]
                label = paths[0] if len(paths) == 1 else trans.t('menu_recent_frame_set').format(
                    path=paths[0], count=len(paths))
            label = label.replace('&', '&&')
            specs.append((f"&{i + 1}  {label}" if i < 9 else label,
                          lambda checked=False, row=entry: self._open_recent_path(row)))
        specs.extend([None, (trans.t('menu_recent_clear'), self._clear_recent_files)])
        add_actions(menu, menu, specs)

    def _refresh_last_stack_action(self) -> None:
        from utils.settings_store import has_last_stack
        self.ui_objs['action_restore_last_stack_now'].setEnabled(has_last_stack())

    def _open_recent_path(self, entry: str | dict) -> None:
        if isinstance(entry, dict):
            self.source_manager.load_frame_files(entry['paths'], linear_raw=entry['linear_raw'])
            return
        if not os.path.exists(entry):
            show_warning_box(self, trans.t('msg_recent_missing_title'), trans.t('msg_recent_missing_text'), entry)
            return
        if os.path.isdir(entry):
            self.source_manager.load_image_stack(entry)
        elif os.path.splitext(entry)[1].lower() in _resolve_lazy('ImageStackLoader').SUPPORTED_VIDEO_FORMATS:
            self.source_manager.load_video_stack(entry)
        else:
            self.source_manager.load_frame_files([entry])

    def _clear_recent_files(self) -> None:
        self.recent_files = []
        self.persist_settings()
        self.rebuild_recent_menu()

    def update_ui_text(self) -> None:
        """Update all UI strings based on current language."""
        for key, obj in getattr(self, 'ui_objs', {}).items():
            if ((key.startswith('action_lang_') and isinstance(obj, QAction))
                    or key == 'action_install_update' or obj.property("trans_key") == 'menu_install_update'):
                continue
            text = trans.t(obj.property("trans_key") or key)
            if isinstance(obj, QMenu):
                obj.setTitle(text)
            elif isinstance(obj, QAction):
                obj.setText(text)
        from ui.menus import apply_community_menu_visibility, update_development_actions
        update_development_actions(self)
        self._refresh_account_action()
        if (watch_dlg := getattr(self, "_watch_folder_dialog", None)) is not None:
            try:
                watch_dlg.retranslate_ui()
            except RuntimeError:
                self._watch_folder_dialog = None

        c = self.right_panel_components
        c.method_group.setTitle(trans.t('group_fusion'))
        from ui.right_panel import label_recommended
        current_fusion = c.combo_fusion.currentData()
        include_legacy = current_fusion if (current_fusion not in (None, 'none') and fusion_is_legacy(current_fusion)) else None
        retranslate_fusion_combo(c.combo_fusion, none_label="radio_no_fusion", none_hint="radio_no_fusion_hint",
                                 window=self, include_current=include_legacy)
        label_recommended(c.combo_fusion, FUSION_DEFAULT)
        from ui.right_panel import set_panel_label
        for attr, key, hint_key in (
            ('chk_base_correct', 'chk_base_correct', 'chk_base_correct_hint'),
            ('chk_exposure_match', 'chk_exposure_match', 'chk_exposure_match_hint'),
            ('chk_exposure_match_rgb', 'chk_exposure_match_rgb', 'chk_exposure_match_rgb_hint'),
            ('chk_auto_defect_repair', 'chk_auto_defect_repair', 'chk_auto_defect_repair_hint'),
            ('chk_sharpen_output', 'chk_sharpen_output', 'chk_sharpen_output_hint'),
            ('chk_reverse_order', 'chk_reverse_order', 'chk_reverse_order_hint'),
        ):
            if (chk := getattr(c, attr, None)) is not None:
                set_panel_label(chk, trans.t(key), trans.t(hint_key))

        c.registration_group.setTitle(trans.t('group_registration'))

        self.refresh_algorithm_parameters()
        for attr, key, hint_key in (
            ('btn_reset', 'btn_reset', 'ctx_help_btn_reset_hint'),
            ('btn_render_settings', 'render_settings_title', 'ctx_help_btn_render_settings_hint'),
            ('btn_render_more', 'ctx_help_btn_menu_more', 'ctx_help_btn_menu_more_hint'),
            ('btn_enqueue', 'btn_enqueue', 'btn_enqueue_hint'),
        ):
            if (btn := getattr(c, attr, None)) is not None:
                btn.setText(trans.t(key))
                btn.setToolTip(f"{trans.t(key)}\n{trans.t(hint_key)}")

        if getattr(c, 'btn_find_command', None) is not None:
            c.btn_find_command.retranslate()
        if getattr(c, 'btn_context_help', None) is not None:
            c.btn_context_help.retranslate()
            corner = getattr(self, "_menubar_help_corner", None)
            if corner is not None and not sip.isdeleted(corner):
                if getattr(c, 'btn_find_command', None) is not None:
                    c.btn_find_command.adjustSize()
                c.btn_context_help.adjustSize()
                corner.adjustSize()
                if hasattr(self, "menuBar") and (menubar := self.menuBar()) is not None:
                    menubar.setCornerWidget(corner, Qt.Corner.TopRightCorner)
                    menubar.updateGeometry()
        if (live_preview := getattr(self, '_live_preview_dialog', None)) is not None:
            try:
                live_preview.retranslate()
            except RuntimeError:
                self._live_preview_dialog = None
        self._refresh_render_queue_badge()
        queue_dialog = getattr(self, '_render_queue_dialog', None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.retranslate()
        self.source_manager.decorate_source_items()
        self.source_manager.refresh_exposure_reference_badge()
        if callable(refresh_actions := getattr(self.render_manager, "refresh_action_labels", None)):
            refresh_actions()
        elif not (getattr(self.render_manager, 'worker', None) is not None and self.render_manager.worker.isRunning()):
            c.btn_render.setText(trans.t('btn_render'))
            c.btn_compare.setText(trans.t('btn_compare_all'))
            c.btn_compare.setToolTip(f"{trans.t('btn_compare_all')}\n{trans.t('btn_compare_all_hint')}")

        if hasattr(self, 'lbl_source_title'):
            self._update_source_title_text()
        if hasattr(self, 'lbl_result_title'):
            self.lbl_result_title.setText(trans.t('panel_output'))
        if (dialog := getattr(self, '_render_settings_dialog', None)) is not None:
            dialog.retranslate()
        for owner, attr, text_key, tip_key in (
            (self, 'btn_preview_roi', 'btn_roi', 'btn_roi_hint'),
            (self, 'btn_align_area', 'btn_align_area', 'btn_align_area_hint'),
            (self, 'btn_clear_align_area', None, 'btn_clear_align_area_hint'),
            (self, 'btn_wipe', 'btn_wipe', None),
            (self, 'chk_wipe_follow_left', 'wipe_follow_source', None),
            (self, 'chk_wipe_follow_right', 'wipe_follow_latest', None),
            (c, 'lbl_reg_align_area', 'label_align_area', 'btn_align_area_hint'),
            (c, 'btn_reg_align_area', 'btn_align_area', 'btn_align_area_hint'),
            (c, 'btn_reg_clear_align_area', 'btn_clear_align_area', 'btn_clear_align_area_hint'),
        ):
            if (widget := getattr(owner, attr, None)) is not None:
                if text_key:
                    widget.setText(trans.t(text_key))
                if tip_key:
                    widget.setToolTip(trans.t(tip_key))
        if hasattr(self, 'btn_show_aligned'):
            worker = getattr(self, '_aligned_preview_worker', None)
            computing = worker is not None and worker.isRunning()
            self.btn_show_aligned.setText(trans.t('btn_show_aligned_computing' if computing else 'btn_show_aligned'))
            self.btn_show_aligned.setToolTip(trans.t('btn_show_aligned_hint'))
        if hasattr(self, 'btn_fusion_mask'):
            self.btn_fusion_mask.setText(trans.t('fusion_mask_tool'))
            self.btn_fusion_mask.setAccessibleName(trans.t('fusion_mask_tool'))
            self.btn_fusion_mask.setToolTip(trans.t('fusion_mask_tool_hint'))
            self.fusion_mask_editor.retranslate()
        if hasattr(self, 'lbl_source_img'):
            self.lbl_source_img.update()

        count = self.file_list.count()
        try:
            c.source_images_label.setText(self.source_manager._source_count_text(count))
        except Exception:
            c.source_images_label.setText(trans.t('label_source_images').format(count))
        if hasattr(self, 'source_manager') and getattr(self.source_manager, '_review_action', None) is not None:
            self.source_manager._refresh_source_actions()
        else:
            source_hint = trans.t('source_list_interaction_hint')
            c.source_images_label.setToolTip(source_hint)
            c.file_list.setToolTip(source_hint)
        c.output_label.setText(trans.t('label_output').format(self.output_list.count()))
        c.output_list.setToolTip(trans.t('output_list_interaction_hint'))
        self.update_loaded_status()
        self._update_dynamic_status()
        if not self.stack_images and hasattr(self, 'lbl_source_img'):
            self.lbl_source_img.setText(trans.t('drag_hint'))
        if getattr(self, 'fusion_result', None) is None and not getattr(self, 'registration_results', None) and hasattr(self, 'lbl_result_img'):
            self.lbl_result_img.setText(trans.t('result_hint'))
        elif getattr(self, 'fusion_result', None) is not None:
            self.output_manager.refresh_result_info()
        for key, action in list(getattr(self, 'ui_objs', {}).items()):
            if key.startswith('action_lang_') and hasattr(action, 'setChecked'):
                action.setChecked(trans.current_lang == key[len('action_lang_'):])
        self.sharpness_curve.set_tooltip_base(trans.t('sharpness_curve_tooltip'))
        if getattr(self, 'lbl_depth_smooth', None) is not None:
            self.lbl_depth_smooth.setText(trans.t('label_depth_smoothing'))
            self.lbl_depth_smooth.setToolTip(trans.t('label_depth_smoothing_hint'))
            self.spin_depth_smooth.setToolTip(trans.t('label_depth_smoothing_hint'))
        self._refresh_update_indicator()
        self._refresh_status_sponsor()
        for target in (getattr(self, "update_banner", None), getattr(self, 'accelerator_banner', None),
                       _peek_lazy_attr(self, 'gallery_controller', '_gallery_controller')):
            if target is not None:
                target.retranslate()
        self.rebuild_recent_menu()
        self.rebuild_recent_projects_menu()
        self.apply_experimental_features()
        self.apply_legacy_features()
        if (tour := getattr(self, "_onboarding_tour", None)) is not None and tour.is_active:
            tour.retranslate()
        from core.developer_options import is_community_enabled
        apply_community_menu_visibility(self, is_community_enabled())


if __name__ == "__main__":
    window = OpenFocus()
    _log.info("main window ready")
    from ui.report_retry import schedule_report_retries, start_failure_capture
    from utils.app_paths import user_data_dir
    start_failure_capture(window)
    if (user_data_dir() / 'reports' / 'reports.json').exists():
        schedule_report_retries(window)

    _quit_on_last_window = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    try:
        _admitted = window._require_account()
    finally:
        app.setQuitOnLastWindowClosed(_quit_on_last_window)
    if not _admitted or getattr(window, '_shutting_down', False):
        app.aboutToQuit.emit()
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        sys.exit(0)
    app.set_main_window(window)
    app.show_tray_icon()

    _control_server = None
    try:
        from core.control.server import ControlServer
        _control_server = ControlServer(window, socket_name=_control_socket)
        app.aboutToQuit.connect(_control_server.close)
        _log.info("control channel: %s", _control_server.socket_name)
    except Exception:
        _log.exception("Could not start the control channel")

    def _on_second_instance(paths_json: str) -> bool:
        if getattr(window, "_shutting_down", False):
            return False
        try:
            request = _json.loads(paths_json)
            paths = request if isinstance(request, list) else request["paths"]
            explorer = False if isinstance(request, list) else request.get("explorer", False)
            request_path = None if isinstance(request, list) else request.get("request_path")
            if request_path:
                from core.windows_shell import is_request_file
                if not explorer or not is_request_file(request_path):
                    return False
            if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                return False
        except (ValueError, TypeError, KeyError):
            return False
        if paths:
            app.queue_import(paths, explorer=explorer, request_path=request_path)
        if not window._desktop_access.workspace_available():
            if (modal := app.activeModalWidget()) is not None:
                modal.raise_()
                modal.activateWindow()
            return True
        _raise_and_focus(window)
        if isinstance(request, dict) and request.get('ai_runtime') is True:
            window.accelerator_banner.open_settings()
        return True

    def _on_new_connection() -> None:
        while _single_server.hasPendingConnections():
            _serve_instance_request(_single_server.nextPendingConnection(), _on_second_instance)

    _single_server.newConnection.connect(_on_new_connection)
    _on_new_connection()

    restore_hint = recovery.pending_restore()
    if restore_hint is None and _restore_flag:
        restore_hint = ""
    from ui.session_recovery import restore_after_update
    recovered = restore_after_update(window, restore_hint) if restore_hint is not None else False

    from utils import self_update as _self_update
    from utils.frame_pixels import window_unavailable as _window_unavailable
    for tag_res, ok_res, detail_res in _self_update.consume_results():
        if ok_res:
            _log.info("in-place update to %s succeeded", tag_res)
            if detail_res:
                _log.info("previous installation and local files saved at %s", detail_res)
            QTimer.singleShot(900, lambda t=tag_res, path=detail_res: not _window_unavailable(window) and window._show_status_message(
                trans.t('update_applied').format(version=t) + (f"  {path}" if path else ""), 10000))
        else:
            _log.warning("in-place update to %s failed: %s", tag_res, detail_res)
            show_warning_box(window, trans.t('update_check_failed_title'), trans.t('update_failed_after_restart'))

    if not recovered:
        from ui.session_recovery import restore_crash_session
        recovered = restore_crash_session(window)
    if getattr(window, '_shutting_down', False):
        app.aboutToQuit.emit()
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        sys.exit(0)
    recovery.init_lock()

    if len(_argv) > 0 and not recovered:
        process_command_line_args(window, _argv)
    if _shell_paths is not None:
        app.queue_import(_shell_paths, explorer=True, request_path=_shell_request)

    window.show()
    window._schedule_depth_warmup()
    QTimer.singleShot(0, window._client_governance.start)
    QTimer.singleShot(0, window.accelerator_banner.open_settings if _ai_runtime_flag else window.accelerator_banner.check_at_startup)
    try:
        from ui.crash_report import offer_previous_crash
        offer_previous_crash(window)
    except Exception:
        _log.exception('Could not offer the previous crash report')
    _log.info("entering event loop")

    QTimer.singleShot(4000, lambda: None if _window_unavailable(window) else window.startup_update_check())

    if not _ai_runtime_flag and str(get_settings().value("ui/first_run_done", "") or "") != "1":
        def _show_welcome():
            source = getattr(window, "source_manager", None)
            if (_window_unavailable(window) or getattr(window, "_close_confirmation_active", False)
                    or not window.isVisible() or QApplication.activeModalWidget() is not None
                    or QApplication.activePopupWidget() is not None or getattr(window, "raw_images", None)
                    or getattr(source, "_load_worker", None) is not None or getattr(window, "project_path", None)
                    or app._pending or app._import_queue or app._import_processing):
                return
            window.show_quick_start()
            get_settings().setValue("ui/first_run_done", "1")
        QTimer.singleShot(1500, _show_welcome)

    exit_code = app.exec()
    if getattr(window, '_shutting_down', False):
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    sys.exit(exit_code)
