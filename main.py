import sys
import os
import tempfile
import weakref

from constants import CLI_SUBCOMMANDS

# Two OpenMP runtimes reach this process: Intel MKL (through numpy/scipy from
# the Anaconda distribution) and torch's own libiomp5md.dll. Whichever loads
# second aborts the process with "OMP: Error #15 ... already initialized" —
# observed as a hard crash the moment an ECC + AI render started, because that
# is the first code path that touches both. The variable must be set before
# numpy or torch is imported, so it lives here rather than in a helper module.
# Intel documents it as unsupported-but-safe for this exact case; the
# alternative (rebuilding numpy or torch against a single runtime) is not
# something a user install can do.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

if __name__ == "__main__":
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

# Windowed PyInstaller builds may set Python's streams to None even when a CLI
# caller supplied inherited handles. Never attach or create a console.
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
                fd = os.dup(1 if standard_handle == -11 else 2)
                return os.fdopen(fd, "w", encoding="utf-8", errors="replace", buffering=1)
            except OSError:
                return open(os.devnull, "w", encoding="utf-8")
        try:
            import ctypes
            import msvcrt
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetStdHandle.argtypes = [wintypes.DWORD]
            kernel.GetStdHandle.restype = wintypes.HANDLE
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            kernel.DuplicateHandle.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                               wintypes.HANDLE, ctypes.POINTER(wintypes.HANDLE),
                                               wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.DuplicateHandle.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.GetStdHandle(standard_handle & 0xffffffff)
            duplicate = wintypes.HANDLE()
            process = kernel.GetCurrentProcess()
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


    # Bootstrap before GUI imports: CLI and import-time failures share the
    # same diagnostics, including on systems without Qt installed.
    from utils.logging_setup import setup_logging, get_logger, log_session_start, log_action
    from utils.diagnostics import install_exception_hooks
    setup_logging()
    log_session_start()
    install_exception_hooks(claim_inherited_faulthandler=True)
    log_action("startup", args=sys.argv[1:])
    _log = get_logger(__name__)
    _shell_request = None
    _shell_paths = None
    if sys.platform == "win32" and len(sys.argv) == 3 and sys.argv[1] == "--shell-import":
        import json as _shell_json
        from core.windows_shell import is_request_file
        _shell_request = sys.argv[2]
        try:
            if not is_request_file(_shell_request):
                raise ValueError("Invalid Explorer import request file")
            with open(_shell_request, encoding="utf-8") as _stream:
                _shell_paths = _shell_json.load(_stream)
            if (not isinstance(_shell_paths, list) or not _shell_paths
                    or not all(isinstance(p, str) for p in _shell_paths)):
                raise ValueError("Invalid Explorer import request")
        except (OSError, ValueError) as _exc:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(_exc), "OpenFocus", 0x10)
            sys.exit(1)
        sys.argv = [sys.argv[0]]
    # The updater's restore flag belongs to the GUI, never to argparse.
    _argv = [arg for arg in sys.argv[1:] if arg != "--restore-session"]
    _restore_flag = len(_argv) != len(sys.argv[1:])
    # A subcommand owns its own flags.
    if _argv and (_argv[0] in CLI_SUBCOMMANDS or _argv[0] in ('--version', '-V', '--describe')):
        from core.cli import run_cli
        sys.exit(run_cli(_argv))
    _ai_runtime_flag = '--ai-runtime' in _argv
    if _ai_runtime_flag:
        _argv.remove('--ai-runtime')
    # Consume the legacy flag and optional socket name before GUI startup.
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

    # Serialize startup as well as forwarding, so concurrent Explorer
    # activations cannot both create a GUI or remove each other's server.
    from PyQt6.QtNetwork import QLocalServer, QLocalSocket
    from PyQt6.QtCore import QLockFile, QThread
    import hashlib as _hashlib
    import json as _json
    import tempfile as _tempfile
    import time as _time
    _server_name = os.environ.get("OPENFOCUS_INSTANCE_NAME") or "OpenFocus-single-instance"
    _lock_name = _hashlib.sha256(_server_name.encode("utf-8")).hexdigest()[:24]
    # Unix local sockets have a short pathname limit. A shortened name is
    # insufficient when TMPDIR itself is long, as on isolated macOS sessions.
    if os.name != 'nt' and len(os.fsencode(os.path.join(_tempfile.gettempdir(), _server_name))) >= 100:
        _server_name = 'of-' + _lock_name
        if len(os.fsencode(os.path.join(_tempfile.gettempdir(), _server_name))) >= 100:
            _socket_key = _hashlib.sha256(os.fsencode(os.path.join(
                _tempfile.gettempdir(), _server_name))).hexdigest()[:24]
            _server_name = os.path.join('/tmp', 'of-' + _socket_key)
    _instance_lock = QLockFile(os.path.join(_tempfile.gettempdir(), "openfocus-" + _lock_name + ".lock"))
    _instance_lock.setStaleLockTime(0)
    _deadline = _time.monotonic() + 60
    _owns_instance = False
    while True:
        probe = QLocalSocket()
        probe.connectToServer(_server_name)
        if probe.waitForConnected(200):
            paths = (_shell_paths if _shell_paths is not None else
                     [os.path.abspath(a) for a in sys.argv[1:] if not a.startswith("-")])
            payload = {"paths": paths, "explorer": _shell_paths is not None,
                       "request_path": _shell_request, "ai_runtime": _ai_runtime_flag}
            wire = (_json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            sent = probe.write(wire) == len(wire)
            reply_deadline = _time.monotonic() + 60
            while sent and not probe.canReadLine():
                remaining = int((reply_deadline - _time.monotonic()) * 1000)
                if remaining <= 0 or not probe.waitForReadyRead(remaining):
                    break
            accepted = sent and bytes(probe.readLine()) == b"OK\n"
            probe.disconnectFromServer()
            if not accepted:
                detail = ("The running OpenFocus instance did not accept the import. "
                          "Please try again.")
                if _shell_request:
                    detail += " The selection is saved in: " + _shell_request
                QMessageBox.warning(None, "OpenFocus", detail)
                sys.exit(1)
            sys.exit(0)
        if _owns_instance:
            break
        if _instance_lock.tryLock(0):
            _owns_instance = True
            continue  # Probe once more while holding the startup lock.
        if _time.monotonic() >= _deadline:
            detail = "OpenFocus is still starting. Please try the import again."
            if _shell_request:
                detail += " The selection is saved in: " + _shell_request
            QMessageBox.warning(None, "OpenFocus", detail)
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

from PyQt6 import sip
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QMessageBox,
    QProgressDialog,
    QDialog,
    QPushButton,
)
from typing import TYPE_CHECKING

from PyQt6.QtCore import QPoint, QPointF, Qt, QThread, QUrl, QEvent, QSignalBlocker, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut, QWheelEvent
from PyQt6.QtGui import QFont, QIcon, QDesktopServices, QDragEnterEvent, QDropEvent, QPixmap
from core.app import OpenFocusApplication, _serve_instance_request, process_command_line_args
from locales import trans
from utils import (
    get_ui_font_family,
    get_monospace_font_family,
    get_default_font,
    show_message_box,
    show_warning_box,
    show_error_box,
    show_success_box,
    show_custom_message_box,
    style_message_box,
    resource_path,
)
from utils.image_utils import cv2_to_pixmap
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.platform_utils import get_ui_font_families
from utils.settings_store import (
    bind_magnifier_settings,
    bind_wipe_divider_settings,
    load_window_settings,
    save_window_settings,
    get_saved_language,
    load_drag_export_format,
    get_drag_export_format,
    set_drag_export_format,
    save_window_layout,
    restore_window_layout,
    get_settings,
)
from core.frame_storage import (configure_storage_directory, restore_storage_directory,
                                set_storage_fallback_notifier)
from core.experimental import (alignment_is_experimental, experimental_enabled,
                               fusion_is_legacy, legacy_enabled)
from ui.image_panels import create_source_panel, create_result_panel
from ui.menus import setup_menus
from ui.right_panel import bind_right_panel, create_right_panel, set_panel_label
from ui.algorithm_combo import desktop_fusion_lock_reason
from controllers.output_manager import OutputManager
from controllers.source_manager import SourceManager
from controllers.label_manager import LabelManager
from controllers.export_manager import ExportManager
from controllers.transform_manager import TransformManager
from constants import (
    WINDOW_WIDTH, WINDOW_HEIGHT,
    TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD,
    REG_DOWNSCALE_WIDTH, DEFAULT_THREAD_COUNT,
    AI_BATCH_SIZE,
)
from core.algorithms import (
    CROP_ONLY_ALIGNMENT,
    FUSION_DEFAULT, fusion_algorithms, registration_algorithms, get_fusion, get_registration,
    fusion_defaults, resolve_fusion_parameters, desktop_registration_parameters,
    registration_parameter_specs, live_preview_fusion_ids,
)

if TYPE_CHECKING:
    from controllers.batch_manager import BatchManager
    from controllers.render_manager import RenderManager
    from controllers.update_manager import UpdateManager

_LAZY_IMPORTS = {
    'cv2': ('cv2', None),
    'ImageStackLoader': ('core', 'ImageStackLoader'),
    'is_ai_fusion_available': ('core', 'is_ai_fusion_available'),
    'RenderManager': ('controllers.render_manager', 'RenderManager'),
    'BatchManager': ('controllers.batch_manager', 'BatchManager'),
    'UpdateManager': ('controllers.update_manager', 'UpdateManager'),
    'STATE_DOWNLOADING': ('controllers.update_manager', 'STATE_DOWNLOADING'),
    'STATE_FAILED': ('controllers.update_manager', 'STATE_FAILED'),
    'STATE_READY': ('controllers.update_manager', 'STATE_READY'),
    'STATE_STAGING': ('controllers.update_manager', 'STATE_STAGING'),
    'STATE_CANCELLING': ('controllers.update_manager', 'STATE_CANCELLING'),
    'STATE_CANCELLED': ('controllers.update_manager', 'STATE_CANCELLED'),
}


def _resolve_lazy(name: str):
    value = globals().get(name)
    if value is not None:
        return value
    module_name, attr = _LAZY_IMPORTS[name]
    if attr is None:
        value = __import__(module_name)
    else:
        value = getattr(__import__(module_name, fromlist=[attr]), attr)
    globals()[name] = value
    return value


def _get_roi_alignment_worker():
    worker_cls = globals().get('ROIAlignmentWorker')
    if worker_cls is None:
        from core.workers import ROIAlignmentWorker as worker_cls
        globals()['ROIAlignmentWorker'] = worker_cls
    return worker_cls


def __getattr__(name: str):
    if name == 'ROIAlignmentWorker':
        return _get_roi_alignment_worker()
    if name in _LAZY_IMPORTS:
        return _resolve_lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# QThreads still running when the app shuts down. They are kept alive at
# module scope instead of being terminated: QThread.terminate() on a thread
# inside cv2/torch native code can corrupt the process, and dropping the last
# reference aborts it ("QThread: Destroyed while thread is still running").
_ORPHAN_THREADS: list = []


def _log_suppressed(context: str) -> None:
    from utils.logging_setup import get_logger
    get_logger(__name__).debug("%s suppressed", context, exc_info=True)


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
    """Apply a snapshot scale-bar state, ignoring hosts without one."""
    if not isinstance(saved, dict) or not saved:
        return
    restore = getattr(host, "_restore_scalebar_state", None)
    if restore is None:
        return
    restore(saved)


def _restore_watermark_state(host, saved) -> None:
    """Apply a snapshot watermark state, ignoring hosts without a window."""
    if not isinstance(saved, dict) or not saved:
        return
    restore = getattr(host, "_restore_watermark_state", None)
    if restore is not None:
        restore(saved)
        return
    from utils import watermark
    watermark.restore_state(host, saved)


def _capture_watermark_snapshot(host) -> dict:
    """Watermark state for an undo snapshot, tolerant of partial test hosts."""
    from utils import watermark
    try:
        return watermark.capture_state(host)
    except Exception:
        _log_suppressed("watermark capture_state")
        return {}


def _wipe_fit_pixels(frame):
    """Read a ready preview or sample a resident image for the wipe canvas."""
    from core.source_frames import PREVIEW_EDGE, ProcessedFrame, SourceFrame, display_image
    if isinstance(frame, ProcessedFrame) or (isinstance(frame, SourceFrame) and frame.preview is None):
        # No inexpensive base image. The visible region worker supplies it.
        return None
    image = display_image(frame)
    height, width = image.shape[:2]
    if max(width, height) <= PREVIEW_EDGE:
        return image
    scale = PREVIEW_EDGE / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    # Sample pixel centres directly, including for rotated or mapped arrays.
    # cv2.resize may first copy an entire non-contiguous resident frame.
    import numpy as np
    cols = ((np.arange(w) + .5) * (width / w)).astype(np.intp)
    rows = ((np.arange(h) + .5) * (height / h)).astype(np.intp)
    return image[rows[:, None], cols]


def _wipe_fit_pixmap(host, frame, metadata, *, labels=None, target='input', index=0,
                     scale_cfg=None, watermark_cfg=None, output_id=None, annotations_baked=False,
                     icc_profile=b''):
    image = _wipe_fit_pixels(frame)
    display_profile = b''
    if getattr(host, 'enable_ui_icc_preview', True):
        from core.display_profiles import display_profile_for

        display_profile = display_profile_for(host)
    else:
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
                scale_cfg=scale_cfg, watermark_cfg=watermark_cfg,
                annotations_baked=annotations_baked)
        if icc_profile or display_profile:
            pixmap = cv2_to_pixmap(image, icc_profile=icc_profile, display_profile=display_profile)
        else:
            pixmap = host._bgr_to_pixmap(image)
    native = None
    if image is None or image.shape[:2] != frame.shape[:2]:
        native = (frame, dict(metadata=metadata, labels=labels, target=target, index=index,
                              scale_cfg=scale_cfg, watermark_cfg=watermark_cfg,
                              icc_profile=icc_profile, display_profile=display_profile))
    return pixmap, native


def _resolve_wipe_right_record(host, image, target):
    """Record owning the B-side pixels, including independent aligned history."""
    record = host.output_manager.record_for_image(image)
    if record is None and target == "registered":
        record_for_row = getattr(host.output_manager, "record_for_row", None)
        if record_for_row is not None:
            for row in range(host.output_list.count()):
                candidate = record_for_row(row)
                if (candidate is not None and candidate.kind == "aligned"
                        and any(frame is image
                                for frame in (candidate.aligned_frames or ()))):
                    return candidate
        selected = host.output_manager.record_for_item(
            host.output_list.currentItem())
        if selected is not None and selected.kind == "aligned":
            record = selected
    return record


def _restore_label_state(host, label_state) -> None:
    """Apply a snapshot label state, ignoring hosts without a manager."""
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
    """Ask a QThread to stop, then wait; never terminate it.

    Cancellation is polled between pipeline stages, so a worker deep inside
    cv2/torch cannot be interrupted. Killing it with terminate() mid-native-
    call is undefined behaviour; park the reference at module scope instead
    (the process is exiting).
    """
    if worker is None:
        return
    interrupt = getattr(worker, "requestInterruption", None)
    if callable(interrupt):
        interrupt()
    cancel = getattr(worker, "cancel", None)
    if callable(cancel):
        try:
            cancel()
        except Exception:
            _log_suppressed("worker cancel callback")
    elif hasattr(worker, "is_cancelled"):
        worker.is_cancelled = True
    if worker.isRunning():
        worker.quit()  # no-op for run() overrides, harmless otherwise
        if not worker.wait(timeout_ms):
            _ORPHAN_THREADS.append(worker)


def _apply_font_family(qss: str, ui_font: str, mono_font: str) -> str:
    """Swap the stylesheet's font stacks for the resolved families.

    The old code replaced one literal string; when the generator changed its
    font stack the replacement silently stopped matching and the QSS kept its
    own family. Match every stack the generator can emit.
    """
    for stack in ('"Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif',
                  '"Segoe UI", "Microsoft YaHei"'):
        qss = qss.replace(stack, ui_font)
    for stack in ('Consolas, "Segoe UI", monospace',):
        qss = qss.replace(stack, mono_font)
    return qss


def _apply_application_appearance(theme, points):
    from ui.styles import get_theme_style, set_current_theme

    set_current_theme(theme, font_size=points)
    app = QApplication.instance()
    if app is not None:
        # Replace the sheet in place. Clearing it first destroyed and rebuilt
        # Qt's style sheet style and its object caches for every new window;
        # a later style sheet change then repolished an object that was
        # already gone and crashed. With a sheet active, app.style() is a
        # QStyleSheetStyle whose standardPalette() is the base style's.
        app.setPalette(app.style().standardPalette())
        font = QFont()
        font.setFamilies(list(get_ui_font_families()))
        font.setPointSize(points)
        app.setFont(font)
        app.setStyleSheet(_apply_font_family(get_theme_style(theme, font_size=points),
                                             get_ui_font_family(), get_monospace_font_family()))


def update_manager_for(window) -> 'UpdateManager':
    """Return (creating on first use) the window's update manager.

    Module-level so the update entry points keep working on hosts that never
    ran OpenFocus.__init__ — the test suite binds those two methods onto a
    bare widget to exercise the whole download -> stage -> hand-off chain.
    """
    manager = getattr(window, 'update_manager', None)
    if manager is None:
        manager = _resolve_lazy('UpdateManager')(window)
        window.update_manager = manager
    return manager


def _peek_lazy_attr(window, attr: str, private_attr: str):
    """Return a lazily initialized OpenFocus attribute without forcing creation."""
    if getattr(type(window), attr, None) is getattr(OpenFocus, attr, None):
        return window.__dict__.get(private_attr)
    return getattr(window, attr, None)


def _restore_storage_directory(window):
    try:
        configure_storage_directory(window.storage_directory)
    except OSError as exc:
        path = window.storage_directory
        restore_storage_directory(path)
        import errno
        if exc.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', -1)):
            return trans.t("advanced_storage_invalid").format(error=str(exc))
        return trans.t("advanced_storage_fallback").format(
            path=path, error=str(exc), fallback=tempfile.gettempdir())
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

        # Logging must exist however the class is constructed: the packaged
        # app calls setup_logging() from the __main__ block, but tests,
        # scripts and embeddings that import this module never reach it, and
        # then every action log silently vanished.
        from utils.logging_setup import setup_logging, log_session_start
        setup_logging()
        log_session_start()

        self.setWindowTitle("OpenFocus")
        self._close_confirmation_active = False
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)
        
        # 设置窗口图标
        icon_path = resource_path("assets", "OpenFocus.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        
        # 数据初始化为空
        self.stack_images = []  # QPixmap列表
        self.current_img_index = -1
        self.image_filenames = []  # 文件名列表
        self.raw_images = []  # 存储原始的numpy数组图像，用于配准和融合
        self.exposure_reference_index: int | None = None
        self.linear_dng_metadata = None
        self.base_images = []  # 存储首次加载的基准尺寸图像，用于恢复和resize计算
        # Scale the loader used to decode base_images, relative to the files on
        # disk; resize_all_images must never offer more detail than that.
        self.base_scale_factor = 1.0
        self.current_scale_factor = 1.0
        # Full path of each frame in image_filenames, when the origin is known
        self.image_source_paths = []
        # Per-frame source EXIF, aligned with image_source_paths/image_filenames.
        self.image_source_exifs = []
        self.image_icc_profiles = []
        self.fusion_masks = {}
        self.fusion_result = None  # 存储最新的融合结果
        self.fusion_results = []  # 存储所有融合结果的历史记录
        self.registration_results = []  # 存储配准后的图像栈
        self.current_result_index = -1  # 当前显示的结果图像索引
        self.aligned_images = []  # 存储已对齐的图像栈，避免重复对齐
        self.is_images_aligned = False  # 标记图像是否已对齐
        self.last_alignment_options = None  # 存储上次使用的对齐选项
        
        # ROI模式相关属性
        self.roi_aligned_images = []  # 存储ROI模式下对齐的图像栈
        self.roi_defect_repair = None
        self.roi_alignment_worker = None  # ROI配准工作线程
        self.roi_mode_active = False  # ROI模式是否激活
        self.roi_aligned_raw_count = 0  # 记录对齐时原始图像的数量，用于判断是否可以复用
        self.roi_alignment_key = None
        self._roi_restore_waiting = None
        self._roi_align_restore = None

        # Alignment Detection Area & Pre-Render Alignment Preview (#13 / #14)
        self.alignment_roi = None  # Optional (x, y, w, h) in source image coordinates
        self._show_aligned_active = False
        self._aligned_preview_worker = None
        self._aligned_preview_cache = None
        self._aligned_preview_pixmaps = {}
        self._aligned_preview_timer = None

        # Tile settings defaults
        self.tile_enabled = True
        self.tile_block_size = TILE_BLOCK_SIZE
        self.tile_overlap = TILE_OVERLAP
        self.tile_threshold = TILE_THRESHOLD
        # Registration downscale default (用户可在 Settings -> Registration 中修改)
        self.reg_downscale_width = REG_DOWNSCALE_WIDTH
        # Zero selects automatic concurrency; saved positive values remain caps.
        self.thread_count = 0
        # 资源偏好：只影响并发/预算，不改变任何融合结果
        self.resource_preference = "balanced"
        # StackMFF V3 resource hint for project and automation inputs.
        self.ai_batch_size = AI_BATCH_SIZE
        # GPU 加速开关（Settings 菜单可切换，QSettings 持久化）
        self.use_gpu = True
        self._gpu_pending_enable = False
        # 基底校正（消除亮度漂移）：默认关闭，右面板开关控制
        self.base_frame_correct = False
        # The current method's brightness option is synchronized after UI setup.
        self.exposure_match = True
        self.exposure_match_rgb = False
        self.auto_defect_repair = False
        # Explicit choices and restored projects take priority over method defaults.
        self._alignment_choice_explicit = False
        self._applying_alignment_default = False
        self.profile_performance = False
        self.strip_exif_on_export = False
        self.enable_ui_icc_preview = True
        self.legacy_features = False
        # 恢复持久化设置与最近文件（语言需在菜单构建前应用）
        load_window_settings(self)
        settings = get_settings()
        if (not settings.contains('ui/legacy_features')
                and fusion_is_legacy(getattr(self, '_preferred_fusion_method', None))):
            self.legacy_features = True
            settings.setValue('ui/legacy_features', True)
        self.ui_theme = self._resolved_theme()
        saved_alignment = getattr(self, '_preferred_alignment_method', None)
        self._alignment_choice_explicit = bool(saved_alignment is not None and (
            experimental_enabled(self) or not alignment_is_experimental(saved_alignment)))
        load_drag_export_format(self)
        saved_lang = get_saved_language()
        if saved_lang:
            trans.set_language(saved_lang)
        from utils.design_tokens import UI_FONT_PRESETS
        points = UI_FONT_PRESETS.get(self.font_size_mode, self.custom_font_size)
        _apply_application_appearance(self.ui_theme, points)
        from ui.status_bar import WorkspaceStatusBar
        self.setStatusBar(WorkspaceStatusBar(self))
        from ui.desktop_access import DesktopAccess
        self._desktop_access = DesktopAccess(self)
        self._account_verify_thread = None
        self._account_session_verified.connect(
            self._on_account_session_verified, Qt.ConnectionType.QueuedConnection
        )
        self._start_account_load()
        storage_warning = _restore_storage_directory(self)
        from core import scratch_registry
        scratch_registry.sweep_in_background([self.storage_directory] if self.storage_directory else [])
        self.recent_files = getattr(self, 'recent_files', [])
        self.recent_projects = getattr(self, 'recent_projects', [])
        self._undo_stack = []
        self._redo_stack = []
        self._undo_guard = False
        self.excluded_frames = set()
        
        self.render_manager = _resolve_lazy('RenderManager')(self)
        from core.render_queue import RenderQueueManager
        self.render_queue = RenderQueueManager(
            runner=self.render_manager.start_queued_render,
            cancel_runner=self.render_manager.cancel_queued_render,
            is_pipeline_busy=lambda: (not self._desktop_access.workspace_available()
                                      or self.render_manager.is_pipeline_busy()),
            parent=self,
        )
        self.render_queue.queue_changed.connect(self._refresh_render_queue_badge)
        self.render_queue.all_jobs_finished.connect(self._on_render_queue_all_finished)
        from controllers.render_queue_store import RenderQueueStore
        from utils.app_paths import user_data_dir
        self._render_queue_store = RenderQueueStore(self.render_queue, user_data_dir() / 'render-queue.json')
        self._render_queue_dialog = None
        self.output_manager = OutputManager(self)
        self.source_manager = SourceManager(self)
        self.label_manager = LabelManager(self)
        self.export_manager = ExportManager(self)
        self.transform_manager = TransformManager(self)
        self._batch_manager_instance = None
        self._update_manager_instance = None
        self._update_manager_signals_connected = False
        from controllers.gallery_controller import GalleryController
        self.gallery_controller = GalleryController(self)
        from utils.usage_analytics import UsageAnalytics
        from PyQt6.QtCore import QTimer as _QTimer
        self.usage_analytics = UsageAnalytics(self)
        _QTimer.singleShot(0, self.usage_analytics.start)
        self._developer_grant_revalidated.connect(
            self._on_developer_grant_revalidated, Qt.ConnectionType.QueuedConnection
        )
        self._gallery_start_timer = _QTimer(self)
        self._gallery_start_timer.setSingleShot(True)
        self._gallery_start_timer.timeout.connect(self.gallery_controller.start)
        from core.developer_options import is_community_enabled, load_developer_grant
        if is_community_enabled():
            self._gallery_start_timer.start(1500)
        if load_developer_grant() is not None:
            _QTimer.singleShot(250, self._start_developer_grant_revalidation)

        # 初始化图像加载器
        self.image_loader = _resolve_lazy('ImageStackLoader')()
        
        # 启用拖放
        self.setAcceptDrops(True)
        
        # 当前显示的图像索引
        self.current_display_index = -1
        self.current_folder_path = ""

        # Build the workspace with its final application font and palette.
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
        def notify_storage_fallback(path, error, fallback):
            window = window_ref()
            if window is not None:
                window.storage_fallback_notice.emit(path, error, fallback)
        set_storage_fallback_notifier(notify_storage_fallback)
        if storage_warning is not None:
            def show_storage_warning():
                if not getattr(self, "_shutting_down", False):
                    QMessageBox.warning(self, trans.t("msg_warning"), storage_warning)
            self._storage_warning_timer = _QTimer(self)
            self._storage_warning_timer.setSingleShot(True)
            self._storage_warning_timer.timeout.connect(show_storage_warning)
            self._storage_warning_timer.start(0)

        # Install global event filter to handle Space key for panning
        QApplication.instance().installEventFilter(self)

        self._mouse_in_source_preview = False
        self._mouse_in_result_preview = False
        
        # Connect language change signal
        trans.languageChanged.connect(self.update_ui_text)

        # Restore geometry and splitter positions before the first show.
        self._right_splitter_restored = restore_window_layout(self)

        # Optionally re-load the last opened stack a moment after launch
        if getattr(self, "restore_last_stack", False):
            def restore_last_stack():
                if not getattr(self, "_shutting_down", False):
                    self.source_manager.restore_last_stack()
            _QTimer.singleShot(1500, restore_last_stack)

        # Set initial text for drag hint if needed (it is set in image_panels or loaded later, 
        # but let's Ensure it matches current lang if empty)
        # Note: image_panels create_source_panel sets initial text. 
        # We might want to update it here or in update_ui_text called initially?
        # Let's call update_ui_text once to sync everything if needed, or just leave it.
        # Actually image_panels.py uses hardcoded text. 
        # I should probably update image_panels.py too, or just override text here.
        if hasattr(self, 'lbl_source_img'):
             self.lbl_source_img.setText(trans.t('drag_hint'))
        if hasattr(self, 'lbl_result_img'):
            self.lbl_result_img.setText(trans.t('result_hint'))

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._enable_dark_title_bar(dark=self.ui_theme != "light")
        from core.display_profiles import watch_display_profile

        watch_display_profile(self, self._screen_profile_changed)
        if self._right_splitter_restored is not None:
            self.right_panel_components.fit_configuration(restored=self._right_splitter_restored)
            self._right_splitter_restored = None

    def _mount_context_help_beacon(self):
        """Dock the help beacon in the menu bar top-right corner when non-native."""
        beacon = getattr(self, "btn_context_help", None)
        menubar = self.menuBar() if hasattr(self, "menuBar") else None
        if beacon is None or menubar is None or menubar.isNativeMenuBar():
            return
        corner_host = QWidget(menubar)
        corner_host.setObjectName("menuBarHelpCorner")
        corner_layout = QHBoxLayout(corner_host)
        corner_layout.setContentsMargins(4, 0, 8, 0)
        corner_layout.setSpacing(0)
        corner_layout.addWidget(beacon, 0, Qt.AlignmentFlag.AlignVCenter)
        menubar.setCornerWidget(corner_host, Qt.Corner.TopRightCorner)
        corner_host.show()
        beacon.show()
        self._menubar_help_corner = corner_host
        host = getattr(getattr(self, "right_panel_components", None), "context_help_host", None)
        if host is not None and not sip.isdeleted(host):
            host.hide()

    def _show_storage_fallback(self, path, error, fallback):
        if not getattr(self, '_shutting_down', False):
            message = trans.t('advanced_storage_fallback').format(
                path=path, error=error, fallback=fallback).replace('\n', ' ')
            self.statusBar().showMessage(message, 15000)

    def init_ui(self):
        setup_menus(self)
        self.rebuild_recent_menu()
        self.ui_objs['menu_recent'].aboutToShow.connect(self._refresh_last_stack_action)
        self.rebuild_recent_projects_menu()

        # 2. 主容器
        main_container = QWidget()
        self.setCentralWidget(main_container)
        # 垂直：顶部可选更新横幅 + 主分割器。横幅默认隐藏，隐藏时不占高度。
        main_layout = QVBoxLayout(main_container)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # === 核心布局：主分割器 ===
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # ---------------------------------------------------------
        # A. 图像显示区 (左侧)
        # ---------------------------------------------------------
        image_display_container = QWidget()
        image_display_layout = QVBoxLayout(image_display_container)
        image_display_layout.setContentsMargins(0, 0, 0, 0) # 边缘贴合
        image_display_layout.setSpacing(0)

        # 双视图分割器 (左：源图像栈， 右：融合结果)
        self.view_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # --- A1/A2. 图像视图面板 ---
        source_panel = create_source_panel()
        self._panel_widgets = [source_panel.widget]
        self.lbl_source_title = source_panel.title
        self.lbl_source_img = source_panel.image_label
        bind_magnifier_settings(self.lbl_source_img, 'source')
        self.exposure_reference_badge = source_panel.exposure_reference_badge
        self.lbl_source_img.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.lbl_source_img.customContextMenuRequested.connect(
            self.source_manager.show_canvas_context_menu)
        self.source_control_bar = source_panel.control_bar
        self.stack_slider = source_panel.slider
        self.lbl_stack_info = source_panel.info_label
        self.stack_slider.valueChanged.connect(self.source_manager.sync_list_from_slider)

        # ROI Button & Alignment Preview / Detection Area buttons
        self.btn_preview_roi = source_panel.roi_btn
        self.btn_preview_roi.toggled.connect(self.toggle_roi_mode)
        self.btn_align_area = source_panel.align_area_btn
        self.btn_clear_align_area = source_panel.clear_align_area_btn
        self.btn_show_aligned = source_panel.show_aligned_btn
        self.btn_align_area.toggled.connect(self.toggle_alignment_area_mode)
        self.btn_clear_align_area.clicked.connect(self.clear_alignment_roi)
        self.btn_show_aligned.toggled.connect(self.toggle_show_aligned)
        self.btn_fusion_mask = source_panel.fusion_mask_btn
        self.fusion_mask_editor = source_panel.fusion_mask_editor
        self.btn_fusion_mask.toggled.connect(self._toggle_fusion_mask)
        self.fusion_mask_editor.strokesChanged.connect(self._commit_fusion_mask)
        self.fusion_mask_editor.undoRequested.connect(self.undo)
        self.fusion_mask_editor.redoRequested.connect(self.redo)
        self.lbl_source_img.alignRoiChanged.connect(self._on_alignment_roi_changed)
        self.lbl_source_img.alignRoiCleared.connect(self.clear_alignment_roi)
        self.lbl_source_img.alignRoiModeExitRequested.connect(self._on_alignment_area_mode_exit_requested)
        self.sharpness_curve = source_panel.sharpness_curve
        self.sharpness_curve.set_tooltip_base(trans.t('sharpness_curve_tooltip'))
        self.sharpness_curve.frame_clicked.connect(self.source_manager.show_preview_row)

        result_panel = create_result_panel()
        self._panel_widgets.append(result_panel.widget)
        self.lbl_result_title = result_panel.title
        self.lbl_result_img = result_panel.image_label
        bind_magnifier_settings(self.lbl_result_img, 'result')
        self.lbl_result_img.roiChanged.connect(self._on_roi_rectangle_changed)
        self.lbl_result_img.roiDeleted.connect(self._on_roi_rectangle_changed)
        self.result_control_bar = result_panel.control_bar
        self.result_slider = result_panel.slider
        self.live_preview_page = result_panel.live_preview_page
        self.result_slider.actionTriggered.connect(self.render_manager.inspect_previous_output)
        # 连接右侧面板的ROI模式退出请求信号
        self.lbl_result_img.roiModeExitRequested.connect(self._on_roi_mode_exit_requested)
        self.lbl_result_img.customContextMenuRequested.connect(
            self._show_result_canvas_context_menu
        )
        self.lbl_result_info = result_panel.info_label
        self.result_slider.valueChanged.connect(self.update_result_view)

        # Wipe A/B compare mode (result panel second page)
        self.wipe_active = False
        self.view_stack = result_panel.view_stack
        self.wipe_widget = result_panel.wipe_widget
        bind_wipe_divider_settings(self.wipe_widget)
        self.wipe_bar = result_panel.wipe_bar
        self.chk_wipe_follow_left = result_panel.chk_wipe_follow_left
        self.slider_wipe_left = result_panel.slider_wipe_left
        self.lbl_wipe_left_index = result_panel.lbl_wipe_left_index
        self.chk_wipe_follow_right = result_panel.chk_wipe_follow_right
        self.slider_wipe_right = result_panel.slider_wipe_right
        self.lbl_wipe_right_index = result_panel.lbl_wipe_right_index
        self.btn_wipe = result_panel.btn_wipe
        self.btn_wipe.toggled.connect(self.set_wipe_mode)
        self.chk_wipe_follow_left.toggled.connect(self._on_wipe_follow_left_toggled)
        self.slider_wipe_left.valueChanged.connect(self._on_wipe_left_slider_changed)
        self.chk_wipe_follow_right.toggled.connect(self._on_wipe_follow_right_toggled)
        self.slider_wipe_right.valueChanged.connect(self._on_wipe_right_slider_changed)

        self.lbl_source_img.enterPreview.connect(self._on_enter_source_preview)
        self.lbl_source_img.leavePreview.connect(self._on_leave_source_preview)
        self.lbl_result_img.enterPreview.connect(self._on_enter_result_preview)
        self.lbl_result_img.leavePreview.connect(self._on_leave_result_preview)

        self.view_splitter.addWidget(source_panel.widget)
        self.view_splitter.addWidget(result_panel.widget)
        
        # 监听分割器移动事件，实时更新图像尺寸
        self.view_splitter.splitterMoved.connect(self.on_splitter_moved)
        
        image_display_layout.addWidget(self.view_splitter)
        self.main_splitter.addWidget(image_display_container)

        # ---------------------------------------------------------
        # B. 右侧控制面板
        # ---------------------------------------------------------
        right_panel_components = create_right_panel(window=self)
        self.right_panel_components = right_panel_components
        self.right_splitter = right_panel_components.splitter
        self.btn_reset = right_panel_components.btn_reset
        self.btn_render = right_panel_components.btn_render
        self.btn_live_preview = right_panel_components.btn_live_preview
        self._live_preview_dialog = None
        self.btn_enqueue = right_panel_components.btn_enqueue
        self.btn_render_queue = right_panel_components.btn_render_queue
        self.btn_render_more = right_panel_components.btn_render_more
        self.btn_compare_all = right_panel_components.btn_compare
        self.btn_compare_all.clicked.connect(self.render_manager.start_compare_all)
        self.btn_method_help = right_panel_components.btn_method_help
        self.btn_reg_help = right_panel_components.btn_reg_help
        self.btn_context_help = right_panel_components.btn_context_help
        # 融合/对齐算法均为下拉单选；window.current_fusion_method() /
        # current_alignment_method() 是统一的读取入口
        self.combo_fusion = right_panel_components.combo_fusion
        self.combo_align = right_panel_components.combo_align
        for combo, attr in ((self.combo_fusion, "_preferred_fusion_method"),
                            (self.combo_align, "_preferred_alignment_method")):
            saved = getattr(self, attr, None)
            locked = (combo is self.combo_align and not experimental_enabled(self)
                      and alignment_is_experimental(saved))
            if saved is not None and not locked:
                index = combo.findData(saved)
                if index >= 0:
                    combo.setCurrentIndex(index)
        self.chk_base_correct = right_panel_components.chk_base_correct
        self.chk_exposure_match = right_panel_components.chk_exposure_match
        self.chk_exposure_match_rgb = right_panel_components.chk_exposure_match_rgb
        self.chk_exposure_match_rgb.setChecked(self.exposure_match_rgb)
        self.chk_auto_defect_repair = right_panel_components.chk_auto_defect_repair
        self.chk_auto_defect_repair.setChecked(self.auto_defect_repair)
        self.chk_sharpen_output = right_panel_components.chk_sharpen_output
        self.chk_reverse_order = right_panel_components.chk_reverse_order
        self.fusion_parameter_panel = right_panel_components.fusion_parameter_panel
        self.registration_parameter_panel = right_panel_components.registration_parameter_panel
        self.lbl_reg_align_area = right_panel_components.lbl_reg_align_area
        self.btn_reg_align_area = right_panel_components.btn_reg_align_area
        self.btn_reg_clear_align_area = right_panel_components.btn_reg_clear_align_area
        self.source_images_label = right_panel_components.source_images_label
        self.file_list = right_panel_components.file_list
        self.source_manager.bind_preview_stepping()
        self.output_label = right_panel_components.output_label
        self.output_list = right_panel_components.output_list
        
        # Status labels
        self.lbl_status_loaded = right_panel_components.lbl_status_loaded
        self.lbl_status_resolution = right_panel_components.lbl_status_resolution
        self.lbl_status_gpu = right_panel_components.lbl_status_gpu
        self.lbl_status_memory = right_panel_components.lbl_status_memory

        # Stable control ids for the interactive canvases.  Agents address
        # mouse coordinates relative to these widgets.
        for _attribute, _control in ((
                "lbl_source_img", "view_source"),
                ("lbl_result_img", "view_result"),
                ("wipe_widget", "wipe_compare"),
                ("wipe_bar", "wipe_bar"),
                ("view_stack", "result_view_stack"),
                ("stack_slider", "slider_source"),
                ("result_slider", "slider_result"),
                ("btn_preview_roi", "btn_roi"),
                ("btn_wipe", "btn_wipe"),
                ("main_splitter", "splitter_main"),
                ("view_splitter", "splitter_view"),
                ("right_splitter", "splitter_right")):
            _widget = getattr(self, _attribute, None)
            if _widget is not None:
                _widget.setProperty("controlId", _control)

        self.main_splitter.addWidget(right_panel_components.widget)
        self.output_list.currentRowChanged.connect(self.render_manager.inspect_previous_output)
        self.output_list.itemClicked.connect(self.render_manager.inspect_previous_output)
        bind_right_panel(self, right_panel_components)
        from ui.context_help import ContextHelpManager
        self._context_help_manager = ContextHelpManager(self)
        if getattr(self, "btn_context_help", None) is not None:
            self._context_help_manager.attach_beacon(self.btn_context_help)
            self._mount_context_help_beacon()
        self.source_revision_changed.connect(self._refresh_live_preview_availability)
        self._refresh_live_preview_availability()
        if hasattr(self, "gallery_controller"):
            self.gallery_controller.attach_ui()
        # Selecting a method through the combo box is a project edit even
        # though it does not go through set_fusion_method()/set_alignment_method().
        for combo in (self.combo_fusion, self.combo_align):
            combo.currentIndexChanged.connect(
                lambda *_: self._mark_project_setting_changed())
        self.combo_align.currentIndexChanged.connect(self._remember_alignment_choice)
        self.combo_fusion.currentIndexChanged.connect(self._maybe_probe_device_kind)
        self.combo_fusion.currentIndexChanged.connect(self.source_manager.schedule_v4_prewarm)
        self.combo_align.activated.connect(self._remember_alignment_choice)

        # Brightness options are remembered independently for each method.
        self._sync_brightness_checkboxes()
        self.chk_reverse_order.blockSignals(True)
        self.chk_reverse_order.setChecked(bool(
            getattr(self, "stack_reverse_order", False)))
        self.chk_reverse_order.blockSignals(False)
        self.chk_sharpen_output.blockSignals(True)
        self.chk_sharpen_output.setChecked(bool(getattr(self, "sharpen_output", False)))
        self.chk_sharpen_output.blockSignals(False)

        # Warm the torch-availability cache in a worker that holds no window
        # reference; a window-owned QTimer applies the result on the UI thread.
        from PyQt6.QtCore import QTimer
        self._build_update_banner()
        self._build_update_indicator()
        QTimer.singleShot(0, self._probe_stackmff_availability_async)

        # 确保分割器已经添加了子部件后再设置折叠属性
        # 使用QTimer来延迟设置折叠属性，确保所有子部件都已正确添加
        from PyQt6.QtCore import QTimer
        
        # Timer for system status updates
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._update_dynamic_status)
        self.status_timer.start(2000) # Update every 2 seconds

        # Panel actions have no menu entry, so give them shortcuts here.
        # They must not clash with the menu shortcuts in ui/menus.py.
        for keys, handler in (
                ("Ctrl+R", lambda: self.render_manager.start_render()),
                ("Ctrl+Shift+R", lambda: self.render_manager.start_compare_all()),
                ("Ctrl+Shift+B", lambda: self.show_batch_processing_dialog()),
                ("Ctrl+M", lambda: self.show_depth_map_dialog()),
                ("Ctrl+E", lambda: self.btn_wipe.toggle()),
                ("Ctrl+=", lambda: self._zoom_active_canvas(1)),
                ("Ctrl++", lambda: self._zoom_active_canvas(1)),
                ("Ctrl+-", lambda: self._zoom_active_canvas(-1)),
                ("Ctrl+0", lambda: self._zoom_active_canvas(0)),
        ):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(handler)

        def set_splitter_properties():
            try:
                if self.view_splitter.count() >= 2:
                    self.view_splitter.setCollapsible(0, False)
                    self.view_splitter.setCollapsible(1, False)
                if self.right_splitter.count() >= 3:
                    self.right_splitter.setCollapsible(0, False)
                    self.right_splitter.setCollapsible(1, False)
                    self.right_splitter.setCollapsible(2, False)
                if self.main_splitter.count() >= 2:
                    self.main_splitter.setCollapsible(0, False)
                    self.main_splitter.setCollapsible(1, False)
            except IndexError:
                pass

        splitter_timer = QTimer(self)
        splitter_timer.setSingleShot(True)
        splitter_timer.timeout.connect(set_splitter_properties)
        splitter_timer.start(100)
        
        # 比例设置：左侧图像区域占据大部分空间，右侧控制面板可调整
        self.main_splitter.setStretchFactor(0, 3)  # 左侧图像区域伸展因子为3
        self.main_splitter.setStretchFactor(1, 1)  # 右侧控制面板伸展因子为1
        
        # 设置初始分割比例（可选）
        # 获取窗口宽度并设置初始比例为 75% : 25%
        total_width = self.width()
        self.main_splitter.setSizes([int(total_width * 0.75), int(total_width * 0.25)])

        main_layout.addWidget(self.update_banner)
        from ui.accelerator_setup import AcceleratorBanner
        self.accelerator_banner = AcceleratorBanner(self)
        self.accelerator_banner.installed.connect(self._update_dynamic_status)
        from ui.menus import refresh_ai_pack_action
        self.accelerator_banner.installed.connect(lambda: refresh_ai_pack_action(self))
        main_layout.addWidget(self.accelerator_banner)
        main_layout.addWidget(self.main_splitter, 1)

    def _zoom_active_canvas(self, direction: int) -> None:
        """Apply Ctrl+=/Ctrl+-/Ctrl+0 zoom or fit-reset to the active canvas."""
        if getattr(self, "wipe_active", False):
            wipe = getattr(self, "wipe_widget", None)
            if wipe is not None and wipe.isVisible():
                if direction == 0:
                    wipe.reset_view()
                else:
                    center = wipe.rect().center()
                    wheel = QWheelEvent(
                        QPointF(center), QPointF(wipe.mapToGlobal(center)), QPoint(),
                        QPoint(0, 120 if direction > 0 else -120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
                    )
                    QApplication.sendEvent(wipe, wheel)
            return
        source = getattr(self, "lbl_source_img", None)
        result = getattr(self, "lbl_result_img", None)
        target = None
        if source is not None and source.isVisible() and source.underMouse():
            target = source
        elif result is not None and result.isVisible() and result.underMouse():
            target = result
        elif result is not None and result.isVisible() and result.view_zoom_state()[3]:
            target = result
        elif source is not None and source.isVisible() and source.view_zoom_state()[3]:
            target = source
        if target is None:
            return
        if direction == 0:
            target.reset_view()
        else:
            target.zoom_view(direction > 0)

    _KEY_PRESS = QEvent.Type.KeyPress
    _KEY_RELEASE = QEvent.Type.KeyRelease

    def eventFilter(self, obj, event):
        """Global event filter to handle Space key and Delete key interactions."""
        etype = event.type()
        if etype != self._KEY_PRESS and etype != self._KEY_RELEASE:
            return False
        if etype == self._KEY_RELEASE:
            if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
                if hasattr(self, 'lbl_source_img') and self.lbl_source_img:
                    self.lbl_source_img.set_space_pressed(False)
                if hasattr(self, 'lbl_result_img') and self.lbl_result_img:
                    self.lbl_result_img.set_space_pressed(False)
            return False

        key = event.key()
        if key not in (Qt.Key.Key_Space, Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            return False

        # Never intercept keys meant for another window, modal/popup, or text input.
        if (not self.isActiveWindow()
                or QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None):
            return False

        focus = self.focusWidget()
        if focus is not None:
            from PyQt6.QtWidgets import QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit
            if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                return False

        # Handle Delete/Backspace for ROI
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if hasattr(self, 'lbl_source_img') and self.lbl_source_img:
                if self.lbl_source_img.isVisible() and self.lbl_source_img.underMouse():
                    if self.lbl_source_img.get_roi_rect() is not None:
                        self.lbl_source_img.set_roi_rect(None)
                        self.lbl_source_img.roiDeleted.emit()
                        return True

        if key == Qt.Key.Key_Space:
            if isinstance(focus, QAbstractItemView):
                return False
            handled = False
            if hasattr(self, 'lbl_source_img') and self.lbl_source_img and self.lbl_source_img.isVisible():
                if self.lbl_source_img.underMouse():
                    self.lbl_source_img.set_space_pressed(True)
                    handled = True
            if hasattr(self, 'lbl_result_img') and self.lbl_result_img and self.lbl_result_img.isVisible():
                if self.lbl_result_img.underMouse():
                    self.lbl_result_img.set_space_pressed(True)
                    handled = True
            if handled:
                return True

        return False

    # --- Status Display ---
    def update_loaded_status(self):
        """Update loaded images count and resolution info."""
        count = len(self.stack_images)
        if count > 0:
            # Calculate average size (approximate from QPixmap or numpy array if available)
            # self.raw_images stores numpy arrays
            total_size_mb = 0
            if self.raw_images:
                # height * width * channels * 1 byte (uint8) / 1024 / 1024
                # assuming 3 channels uint8
                try:
                    total_size_bytes = sum(img.nbytes for img in self.raw_images)
                    avg_size_mb = (total_size_bytes / count) / (1024 * 1024)
                    self.lbl_status_loaded.setText(trans.t('status_loaded_fmt').format(count, avg_size_mb))
                    
                    h, w = self.raw_images[0].shape[:2]
                    self.lbl_status_resolution.setText(trans.t('status_res_fmt').format(w, h))
                except Exception:
                    self.lbl_status_loaded.setText(trans.t('status_loaded').format(count))
                    self.lbl_status_resolution.setText(trans.t('status_res').format('-'))
            else:
                self.lbl_status_loaded.setText(trans.t('status_loaded').format(count))
                self.lbl_status_resolution.setText(trans.t('status_res').format('-'))
        else:
            self.lbl_status_loaded.setText(trans.t('status_loaded').format(0))
            self._sync_fusion_mask_frame(-1)
            self.lbl_status_resolution.setText(trans.t('status_res').format('-'))
        sync_align = getattr(self, '_sync_alignment_preview_controls', None)
        if callable(sync_align):
            sync_align()
        self._refresh_live_preview_availability()
        self._sync_substack_actions()
        self.source_revision_changed.emit()

    def _refresh_live_preview_availability(self) -> None:
        has_stack = not self.is_crop_only_selected() and len(self.included_indices()) >= 2
        btn = getattr(self, "btn_live_preview", None)
        if btn is not None:
            btn.setEnabled(has_stack)
        action = getattr(self, "ui_objs", {}).get("action_live_preview")
        if action is not None:
            action.setEnabled(has_stack)

    def _update_dynamic_status(self):
        """Update GPU and Memory status."""
        from utils import memory
        available = memory.available_memory_bytes()
        total = memory.total_memory_bytes()
        if total > 0 and 0 < available <= total:
            used_gb = (total - available) / (1024**3)
            total_gb = total / (1024**3)
            self.lbl_status_memory.setText(trans.t('status_ram_fmt').format(used_gb, total_gb))
        else:
            self.lbl_status_memory.setText(trans.t('status_ram').format('N/A'))

        from core.multi_focus_fusion import (neural_device_kind, openfocus_gpu_available,
                                             openfocus_gpu_name, short_render_device_name)
        from fusion_methods import neural_runtime
        try:
            capability = neural_device_kind()
            opencl = openfocus_gpu_available()
            self._maybe_probe_device_kind()
            opencl_name = openfocus_gpu_name() or 'OpenCL'
            method = self.combo_fusion.currentData()
            if method == 'stackmffv4':
                capability = neural_runtime.prefer_v4_device(capability)
            result = (self.render_manager.last_result
                      if self.render_manager.last_state == 'done' else None)
            unadmitted = neural_runtime.unadmitted_accelerator()
            capability = neural_runtime.admitted_kind(capability)

            state = 'selected'
            device = 'CPU'
            if getattr(self, 'use_gpu', True):
                if result and result.get('method') == method:
                    device = result['device']
                    state = 'actual'
                elif method not in (None, 'none') and get_fusion(method).opencl:
                    if opencl:
                        device, state = opencl_name, 'ready'
                    elif opencl is None:
                        device, state = '…', 'pending'
                elif self._ai_method_selected():
                    if neural_runtime.is_accelerator(capability):
                        device, state = neural_runtime.display_name(capability), 'ready'
                    elif capability is None:
                        device, state = '…', 'pending'

            kind = short_render_device_name(device).removeprefix('NVIDIA GeForce ')
            detail = trans.t('status_gpu').format(device)
            if state == 'ready':
                detail = trans.t('neural_provider_ready').format(device)
            elif state == 'actual':
                detail = trans.t('info_proc_unit').format(device)
            self.lbl_status_gpu.setText(trans.t('status_gpu').format(kind))
            diagnostics = neural_runtime.device_diagnostics()
            hardware = '\n'.join(f'{name} (DXGI {index})' for index, name, *_ in diagnostics['hardware'])
            self.lbl_status_gpu.setToolTip('\n'.join(filter(None, (
                detail,
                hardware,
                'ONNX Runtime: ' + ', '.join(diagnostics['providers']),
                'OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT & DTCWT: '
                + (opencl_name if opencl else 'CPU' if opencl is False else '…'),
                trans.t('env_gpu_accel') + ': ' + neural_runtime.display_name(capability)
                if neural_runtime.is_accelerator(capability)
                else trans.t('env_gpu_memory_unknown').format(
                    device=neural_runtime.display_name(unadmitted)) if unadmitted
                else 'ONNX Runtime: CPU',
                trans.t('msg_gpu_accel_hint'),
                '\n'.join(diagnostics['probe_errors'])))))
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

    # --- 逻辑控制 ---

    # --- Undo / redo for stack mutations (rotate, flip, resize, delete,
    #     drag-reorder and the per-frame exclusion set) ---

    UNDO_LIMIT = 20

    def _capture_stack_state(self) -> dict:
        """Snapshot stack membership for undo, without copying pixels.

        Every stack mutation (rotate, flip, resize, delete, drag-reorder,
        flat-field correction) replaces the array objects instead of writing
        into them, so list references are a valid snapshot and undo costs
        O(frames) memory instead of a full second copy of the stack.
        Invariant: never modify a frame array in place after push_undo().
        """
        return {
            "raw": list(self.raw_images),
            "linear_dng_metadata": getattr(self, "linear_dng_metadata", None),
            "stack_baseline": getattr(getattr(self, "source_manager", None), "_stack_baseline", None),
            "filenames": list(self.image_filenames),
            "folder": getattr(self, "current_folder_path", ""),
            "source_paths": list(getattr(self, "image_source_paths", [])),
            "source_exifs": list(getattr(self, "image_source_exifs", [])),
            "icc_profiles": list(getattr(self, "image_icc_profiles", [])),
            "base": list(getattr(self, "base_images", [])),
            "excluded": set(getattr(self, "excluded_frames", set())),
            "fusion_masks": dict(getattr(self, "fusion_masks", {})),
            "exposure_reference_index": getattr(self, "exposure_reference_index", None),
            "roi_selection": OpenFocus.capture_roi_selection(self),
            "current": getattr(self, "current_display_index", getattr(self, "current_img_index", 0)),
            "scale": float(getattr(self, "current_scale_factor", 1.0) or 1.0),
            "base_scale": float(getattr(self, "base_scale_factor", 1.0) or 1.0),
            "source_px_um": getattr(self, "source_px_um", None),
            "source_transforms": list(getattr(self, "source_transforms", [])),
            "unrecoverable_source_changes": list(getattr(
                self, "unrecoverable_source_changes", []) or []),
            "scalebar": self._capture_scalebar_state(),
            "watermark": _capture_watermark_snapshot(self),
            "labels": _capture_label_state(self),
            "parameters": self._capture_parameter_state(),
        }

    def _capture_scalebar_state(self) -> dict:
        from utils.scalebar import capture_state
        return capture_state(self)

    def _capture_watermark_state(self) -> dict:
        from utils import watermark
        return watermark.capture_state(self)

    def push_watermark_undo(self, previous: dict) -> None:
        """Record a watermark configuration change as one undoable step."""
        if getattr(self, "_undo_guard", False):
            return
        state = self._capture_stack_state()
        state["watermark"] = dict(previous or {})
        state["annotations_only"] = True
        self._mark_project_dirty()
        self._undo_stack.append(state)
        if len(self._undo_stack) > self.UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._refresh_undo_actions()

    def _restore_watermark_state(self, saved) -> None:
        if not isinstance(saved, dict) or not saved:
            return
        from utils import watermark
        before = watermark.capture_state(self)
        watermark.restore_state(self, saved)
        if watermark.capture_state(self) == before:
            return
        # Undo/redo of a watermark change is committed state, exactly like an
        # apply or a removal: a crash must restore it instead of a stale
        # snapshot that would resurrect a removed watermark.
        try:
            from utils import recovery
            recovery.write_snapshot(self)
        except Exception:
            _log_suppressed("recovery write_snapshot")

    def _capture_label_state(self):
        """Label set as plain data, for undo snapshots.

        Captions belong to the session state, so undoing a stack mutation
        must not leave captions that were added against the old frames.
        """
        manager = getattr(self, "label_manager", None)
        if manager is None:
            return None
        try:
            return manager.export_state()
        except Exception:
            _log_suppressed("stack snapshot label export_state")
            return None

    def prepare_scalebar_undo(self, previous: dict) -> dict:
        """Capture annotation history before publishing a scale-bar change."""
        state = self._capture_stack_state()
        state["scalebar"] = dict(previous or {})
        state["annotations_only"] = True
        return state

    def push_scalebar_undo(self, previous: dict, *, prepared=None) -> None:
        """Record a scale-bar configuration change as one undoable step."""
        if getattr(self, "_undo_guard", False):
            return
        state = prepared if prepared is not None else self.prepare_scalebar_undo(previous)
        self._mark_project_dirty()
        self._undo_stack.append(state)
        if len(self._undo_stack) > self.UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._refresh_undo_actions()

    def _restore_scalebar_state(self, saved) -> None:
        from utils.scalebar import restore_state
        restore_state(self, saved)

    def push_label_undo(self, previous) -> None:
        """Record a label-only change as one undoable step.

        The undo stack holds stack snapshots; a label edit captures the
        current stack unchanged plus the previous label set, so undo/redo
        walks captions without touching pixels.
        """
        if getattr(self, "_undo_guard", False):
            return
        state = self._capture_stack_state()
        if previous is not None:
            state["labels"] = previous
        state["annotations_only"] = True
        self._mark_project_dirty()
        self._undo_stack.append(state)
        if len(self._undo_stack) > self.UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._refresh_undo_actions()

    def _capture_parameter_state(self) -> dict:
        return {
            "method": self.current_fusion_method(),
            "alignment": self.combo_align.currentData(),
            "stack_reverse_order": self.stack_reverse_order,
            "exposure_match_rgb": getattr(self, "exposure_match_rgb", False),
            "auto_defect_repair": getattr(self, "auto_defect_repair", False),
            "fusion_parameters": {spec.id: self.fusion_parameters_for(spec.id)
                                  for spec in fusion_algorithms()},
            "registration_parameters": {
                spec.id: self.registration_parameters_for(spec.id)
                for spec in registration_algorithms()},
            "brightness": dict(getattr(self, "_brightness_by_method", {})),
        }

    def push_parameter_undo(self, previous: dict) -> None:
        self._undo_stack.append({"parameters": previous, "parameters_only": True})
        if len(self._undo_stack) > self.UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._mark_project_dirty()
        self._refresh_undo_actions()

    def _restore_parameter_state(self, saved: dict) -> None:
        """Restore arbitrary registered parameters in one persisted operation."""
        fusion = {method: resolve_fusion_parameters(method, values)
                  for method, values in saved["fusion_parameters"].items()}
        registration = {method: desktop_registration_parameters(method, values)
                        for method, values in saved["registration_parameters"].items()}
        with self._restore_scope():
            self._fusion_parameters_by_method = fusion
            self._registration_parameters_by_method = registration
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
        """Drop rendered views that depend on labels or the scale bar."""
        cache = getattr(self, "_wipe_pix_cache", None)
        if cache is not None:
            cache.clear()
        if hasattr(self, "get_or_create_source_pixmap"):
            try:
                self.get_or_create_source_pixmap.cache_clear()
            except Exception:
                _log_suppressed("source pixmap cache_clear")

    def push_undo(self) -> None:
        """Snapshot the stack before a mutation.

        Snapshots hold references (see _capture_stack_state), so the undo
        limit is about edit history, not memory.
        """
        if getattr(self, "_undo_guard", False):
            return
        # Any stack mutation makes the saved project stale.
        self._mark_project_dirty()
        self._undo_stack.append(self._capture_stack_state())
        if len(self._undo_stack) > self.UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._refresh_undo_actions()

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
            before = (self._capture_label_state(), self._capture_scalebar_state(),
                      self._capture_watermark_state())
            _restore_label_state(self, state.get("labels"))
            _restore_scalebar_state(self, state.get("scalebar"))
            _restore_watermark_state(self, state.get("watermark"))
            self.refresh_annotation_views()
            after = (self._capture_label_state(), self._capture_scalebar_state(),
                     self._capture_watermark_state())
            if after != before:
                self._mark_project_dirty()
            return
        manager = getattr(self, "source_manager", None)
        if manager is not None:
            manager._stack_baseline = state.get("stack_baseline")
        self.raw_images = list(state["raw"])
        self.linear_dng_metadata = state.get("linear_dng_metadata")
        self.image_filenames = list(state["filenames"])
        self.image_source_paths = list(state["source_paths"])
        if "folder" in state:
            self.current_folder_path = state["folder"]
        if "source_exifs" in state:
            self.image_source_exifs = list(state["source_exifs"])
        self.image_icc_profiles = list(state.get("icc_profiles", []))
        self.base_images = list(state["base"])
        self.excluded_frames = set(state["excluded"])
        self.fusion_masks = dict(state.get("fusion_masks", {}))
        self.exposure_reference_index = state.get("exposure_reference_index")
        self.current_img_index = state["current"]
        # Resize is undoable too; without the scale factors the Resize dialog
        # reopened with the post-resize percentage while showing the old pixels.
        self.current_scale_factor = float(state.get("scale", 1.0) or 1.0)
        self.base_scale_factor = float(state.get("base_scale", 1.0) or 1.0)
        self.source_px_um = state.get("source_px_um")
        self.source_transforms = list(state.get("source_transforms", []))
        self.unrecoverable_source_changes = list(state.get(
            "unrecoverable_source_changes", []) or [])
        self._mark_project_dirty()
        _restore_label_state(self, state.get("labels"))
        _restore_scalebar_state(self, state.get("scalebar"))
        _restore_watermark_state(self, state.get("watermark"))
        # The restored stack invalidates every derived result, exactly like
        # rotate/flip do.
        self.transform_manager.invalidate_processing_results(
            clear_output_view=False, preserve_outputs=True)
        self.transform_manager.reload_image_stack(
            initial_index=max(0, min(state["current"],
                                     len(self.raw_images) - 1)))
        roi = state.get("roi_selection")
        if roi and roi["active"]:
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
        if not self._undo_stack:
            return
        self._undo_guard = True
        try:
            state = self._undo_stack.pop()
            self._redo_stack.append(self._undo_counterpart(state))
            self._restore_stack_state(state)
        finally:
            self._undo_guard = False
        self._refresh_undo_actions()
        self._show_status_message(trans.t("msg_undo_done"), 3000)

    def redo(self) -> None:
        if not self._redo_stack:
            return
        self._undo_guard = True
        try:
            state = self._redo_stack.pop()
            self._undo_stack.append(self._undo_counterpart(state))
            self._restore_stack_state(state)
        finally:
            self._undo_guard = False
        self._refresh_undo_actions()
        self._show_status_message(trans.t("msg_redo_done"), 3000)

    def _refresh_undo_actions(self) -> None:
        ui = getattr(self, "ui_objs", {})
        undo_action = ui.get("action_undo")
        redo_action = ui.get("action_redo")
        if undo_action is not None:
            undo_action.setEnabled(bool(self._undo_stack))
        if redo_action is not None:
            redo_action.setEnabled(bool(self._redo_stack))
        editor = getattr(self, "fusion_mask_editor", None)
        if editor is not None:
            editor.set_undo_state(bool(self._undo_stack and "fusion_mask_edit" in self._undo_stack[-1]),
                                  bool(self._redo_stack and "fusion_mask_edit" in self._redo_stack[-1]))

    # --- Per-frame exclusion (checkboxes in the source list) ---

    def included_indices(self) -> list:
        """Indices of the frames that participate in registration/fusion."""
        excluded = getattr(self, "excluded_frames", set())
        return [i for i in range(len(self.raw_images)) if i not in excluded]

    def effective_stack(self):
        """(images, filenames, indices) of the frames that will be rendered.

        With nothing excluded this returns the live lists untouched, so every
        existing identity check keeps working.
        """
        idx = self.included_indices()
        all_names = list(self.image_filenames or [])
        if len(idx) == len(self.raw_images):
            return self.raw_images, all_names, idx
        images = [self.raw_images[i] for i in idx]
        names = [all_names[i] if i < len(all_names) else f"frame_{i + 1}"
                 for i in idx]
        return images, names, idx

    def reset_to_default(self):
        """重置到默认状态"""
        from ui.right_panel import ALIGN_DEFAULT
        with self._restore_scope():
            self.set_fusion_method(FUSION_DEFAULT)
            self.set_alignment_method(ALIGN_DEFAULT)
            self._preferred_fusion_method = FUSION_DEFAULT
            self._preferred_alignment_method = ALIGN_DEFAULT

            self._alignment_choice_explicit = False

            # Restore rendering options to their defaults.
            self.chk_base_correct.setChecked(False)
            self.chk_reverse_order.setChecked(False)
            self.chk_sharpen_output.setChecked(False)
            self.chk_exposure_match_rgb.setChecked(False)
            self.chk_auto_defect_repair.setChecked(False)
            self.sharpen_strength = DEFAULT_SHARPEN_STRENGTH
            self.defect_mask_path = ""
            self.sensor_denoise = False

            self.reset_parameter_memories()
            self.base_frame_correct = False
            self.refresh_algorithm_parameters()
            self.refresh_registration_parameters()
        # Reset is an explicit user edit. Mark directly: restore_default_settings
        # calls us inside its own outer _restore_scope(), so the guarded helper
        # would stay suppressed at depth 1.
        self._mark_project_dirty()
        self.persist_settings()

        # 重置图像显示缩放与放大镜状态
        self.lbl_source_img.reset_view()
        self.lbl_result_img.reset_view()
        
        # 恢复空状态提示 (如果当前没有加载图像)
        if hasattr(self, 'stack_images') and not self.stack_images:
            self.lbl_source_img.setText(trans.t('drag_hint'))
            self.lbl_source_img.setFont(QFont(get_default_font(), 16))
    


    def _configure_fusion_method_availability(self) -> None:
        """Disable fusion methods whose dependencies are not installed."""
        self._stackmff_available = bool(_resolve_lazy('is_ai_fusion_available')())
        self.refresh_method_availability()

    def _schedule_depth_warmup(self) -> None:
        from PyQt6.QtCore import QProcess, QTimer
        from fusion_methods._depth_warmup import depth_cache_revision
        from utils.settings_store import get_settings

        revision = depth_cache_revision()
        key = 'runtime/depth_cache_revision'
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
        process = getattr(self, '_depth_warmup', None)
        if process is not None:
            self._depth_warmup_timer.stop()
            if process.state() != process.ProcessState.NotRunning:
                process.kill()

    def _probe_device_kind_async(self, *, include_neural=True) -> None:
        """Probe the requested backends off the UI thread."""
        if getattr(self, "_shutting_down", False):
            return
        import threading
        from core.multi_focus_fusion import (is_ai_fusion_available, neural_device_kind,
                                             openfocus_gpu_available)
        include_neural = include_neural and is_ai_fusion_available()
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
            from core.multi_focus_fusion import (ensure_neural_device_kind,
                                                 ensure_openfocus_gpu_available)
            if probe_opencl:
                ensure_openfocus_gpu_available()
            if probe_neural:
                ensure_neural_device_kind()

        # Qt objects stay on the main thread. The worker only fills the cache.
        thread = threading.Thread(target=worker, daemon=True, name='render-device-probe')
        self._device_probe_thread = thread
        thread.start()

        from PyQt6.QtCore import QTimer
        timer = getattr(self, "_device_probe_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(100)
            timer.timeout.connect(self._poll_device_probe)
            self._device_probe_timer = timer
        timer.start()
        self._poll_device_probe()

    def _poll_device_probe(self) -> None:
        """UI-thread poll for the worker's cached backend decision."""
        if getattr(self, "_shutting_down", False):
            return
        from core.multi_focus_fusion import neural_device_kind
        thread = getattr(self, '_device_probe_thread', None)
        if thread is None or thread.is_alive():
            return
        self._device_probe_thread = None
        kind = neural_device_kind()
        timer = getattr(self, "_device_probe_timer", None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()
            self._device_probe_timer = None
        if self._device_probe_neural_requested and kind is None:
            self._probe_device_kind_async()
        self._apply_device_probe_kind(kind)

    def _probe_stackmff_availability_async(self) -> None:
        """Warm the neural-runtime availability cache without touching this window.

        The worker only calls the cached availability probe; a QTimer owned
        by the window polls a plain threading.Event, so a window destroyed
        mid-probe cannot be reached from the background thread.
        """
        if (getattr(self, "_shutting_down", False)
                or getattr(self, "_stackmff_probe_started", False)):
            return
        import threading
        self._stackmff_probe_started = True

        done = threading.Event()
        self._stackmff_probe_event = done

        def worker():
            from core.multi_focus_fusion import is_ai_fusion_available
            try:
                is_ai_fusion_available()
            except Exception:
                _log_suppressed("ai fusion availability probe")
            finally:
                done.set()

        thread = threading.Thread(target=worker, daemon=True,
                                  name="stackmff-probe")
        self._stackmff_probe_thread = thread
        thread.start()

        from PyQt6.QtCore import QTimer
        timer = getattr(self, "_stackmff_probe_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(50)
            timer.timeout.connect(self._poll_stackmff_probe)
            self._stackmff_probe_timer = timer
        timer.start()
        self._maybe_probe_device_kind()

    def _poll_stackmff_probe(self) -> None:
        """UI-thread poll; applies the cached availability once warm."""
        if getattr(self, "_shutting_down", False):
            return
        event = getattr(self, "_stackmff_probe_event", None)
        if event is None or not event.is_set():
            return
        try:
            from core.multi_focus_fusion import is_ai_fusion_available as availability
            available = bool(availability())
        except Exception:
            available = False
        timer = getattr(self, "_stackmff_probe_timer", None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()
            self._stackmff_probe_timer = None
        self._stackmff_probe_event = None
        self._apply_stackmff_availability(available)

    def _maybe_probe_device_kind(self) -> None:
        """Resolve the accelerator only when the selected method uses it."""
        if not getattr(self, 'use_gpu', True) or not self.isVisible():
            return
        from core.multi_focus_fusion import neural_device_kind, openfocus_gpu_available
        method = self.combo_fusion.currentData()
        if method not in (None, 'none') and get_fusion(method).opencl and openfocus_gpu_available() is None:
            self._probe_device_kind_async(include_neural=False)
        elif self._ai_method_selected() and neural_device_kind() is None:
            self._probe_device_kind_async()

    def _apply_stackmff_availability(self, available: bool) -> None:
        self._stackmff_available = bool(available)
        self.refresh_method_availability()
        # Refresh the active method's device display after availability changes.
        self._update_dynamic_status()

    def _apply_device_probe_kind(self, _kind: str = "N/A") -> None:
        """Apply the background backend result to status and the GPU action."""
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
        """Keep the preference reachable for a verified accelerator.

        The checked state is the user's preference, not a claim that the
        accelerator is admitted or that a job ran on it.
        """
        action = getattr(self, 'ui_objs', {}).get('action_gpu_accel')
        if action is None:
            return
        from fusion_methods import neural_runtime
        from core.multi_focus_fusion import (is_ai_fusion_available,
                                             neural_device_kind, openfocus_gpu_available)
        kind = neural_device_kind()
        opencl = openfocus_gpu_available()
        enabled = (neural_runtime.is_accelerator(kind) or opencl is True
                   or opencl is None or (kind is None and is_ai_fusion_available()))
        checked = bool(enabled and getattr(self, 'use_gpu', True))
        action.setEnabled(enabled)
        action.setChecked(checked)
        tooltip = (trans.t('msg_gpu_accel_hint') if enabled
                   else trans.t('msg_gpu_accel_unavailable'))
        if kind is not None and kind == neural_runtime.unadmitted_accelerator():
            tooltip = (trans.t('env_gpu_memory_unknown').format(
                device=neural_runtime.display_name(kind)) + '\n' + tooltip)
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
        if getattr(self, 'combo_fusion', None) is None or getattr(self, 'combo_align', None) is None:
            return
        if fallback_to_stable and not experimental_enabled(self):
            from ui.right_panel import ALIGN_DEFAULT
            switched = []
            fusion = self.current_fusion_method()
            align = self.current_alignment_method()
            switch_fusion = (fusion != 'none' and get_fusion(fusion).experimental
                             and not get_fusion(fusion).legacy)
            switch_align = alignment_is_experimental(align)
            if switch_fusion:
                self.set_fusion_method(FUSION_DEFAULT)
                switched.append(trans.t(get_fusion(FUSION_DEFAULT).label_key))
            if switch_align:
                self.set_alignment_method(ALIGN_DEFAULT)
                switched.append(trans.t(get_registration(ALIGN_DEFAULT).label_key))
            preferred_fusion = getattr(self, '_preferred_fusion_method', None)
            preferred_align = getattr(self, '_preferred_alignment_method', None)
            if switch_fusion or (
                    preferred_fusion not in (None, 'none')
                    and get_fusion(preferred_fusion).experimental
                    and not get_fusion(preferred_fusion).legacy):
                self._preferred_fusion_method = FUSION_DEFAULT if switch_fusion else fusion
            if switch_align or alignment_is_experimental(preferred_align):
                self._preferred_alignment_method = ALIGN_DEFAULT if switch_align else align
            if (preferred_fusion != getattr(self, '_preferred_fusion_method', None)
                    or preferred_align != getattr(self, '_preferred_alignment_method', None)):
                self.persist_settings()
            if switched:
                self._show_status_message(
                    trans.t('experimental_fallback_notice').format(methods=', '.join(switched)),
                    6000,
                )
        self.refresh_method_availability()

    def apply_legacy_features(self, *, fallback_to_modern: bool = False) -> None:
        """Show/hide superseded legacy algorithms and fall back to StackMFF V4 when disabled."""
        if getattr(self, 'combo_fusion', None) is None:
            return
        if fallback_to_modern and not legacy_enabled(self):
            current = self.current_fusion_method()
            switched_label = None
            if current != 'none' and fusion_is_legacy(current):
                target = 'stackmffv4' if experimental_enabled(self) else FUSION_DEFAULT
                self.set_fusion_method(target)
                switched_label = trans.t(get_fusion(target).label_key)
            preferred = getattr(self, '_preferred_fusion_method', None)
            if switched_label is not None or (
                    preferred not in (None, 'none') and fusion_is_legacy(preferred)):
                self._preferred_fusion_method = (
                    target if switched_label is not None else current
                )
                self.persist_settings()
            if switched_label is not None:
                self._show_status_message(
                    trans.t('legacy_fallback_notice').format(method=switched_label),
                    6000,
                )
        from ui.algorithm_combo import retranslate_fusion_combo
        from ui.right_panel import label_recommended
        current = self.combo_fusion.currentData()
        include_current = current if (current not in (None, 'none') and fusion_is_legacy(current)) else None
        retranslate_fusion_combo(
            self.combo_fusion,
            none_label="radio_no_fusion",
            none_hint="radio_no_fusion_hint",
            window=self,
            include_current=include_current,
        )
        label_recommended(self.combo_fusion, FUSION_DEFAULT)
        self.refresh_method_availability()

    # --- Update check ---

    def check_for_updates(self, quiet: bool = False) -> None:
        """Check the update service for the latest release asynchronously.

        The state machine lives in UpdateManager: quiet checks are
        rate-limited to one request per day and show an update banner without
        opening a dialog; a manual check reports results in a message box and
        re-arms the banner for a version that was dismissed.
        """
        if not quiet:
            self._show_status_message(trans.t('update_checking'), 3000)
            self._set_banner_dismissed_tag("")
        self.update_manager.check(quiet=quiet)

    # --- Update execution (background download / restart) ---

    @property
    def batch_manager(self) -> 'BatchManager':
        manager = self.__dict__.get('_batch_manager_instance')
        if manager is None:
            manager = _resolve_lazy('BatchManager')(self)
            self._batch_manager_instance = manager
        return manager

    @batch_manager.setter
    def batch_manager(self, value) -> None:
        self._batch_manager_instance = value

    @property
    def update_manager(self) -> 'UpdateManager':
        manager = self.__dict__.get('_update_manager_instance')
        if manager is None:
            manager = _resolve_lazy('UpdateManager')(self)
            self._update_manager_instance = manager
        if manager is not None and not self.__dict__.get('_update_manager_signals_connected', False):
            if hasattr(manager, 'check_finished'):
                manager.check_finished.connect(self._show_update_result)
                manager.state_changed.connect(self._on_update_state)
                manager.error.connect(
                    lambda title, message: show_warning_box(self, title, message))
                manager.manual_download_needed.connect(self._open_releases_page)
                manager.restart_requested.connect(self._quit_for_update)
            self._update_manager_signals_connected = True
        return manager

    @update_manager.setter
    def update_manager(self, value) -> None:
        self._update_manager_instance = value
        self._update_manager_signals_connected = False

    def _update_manager(self) -> 'UpdateManager':
        return update_manager_for(self)

    # --- Startup update banner ---

    def _build_update_banner(self) -> None:
        """Top-of-window reminder for a release the startup check found.

        The banner is the only update UI a user sees without opening a menu:
        the background check stays quiet, so without it a new release went
        unnoticed until the user happened to open Help. Dismissal is
        per-version (see utils.settings_store.UPDATE_BANNER_DISMISSED_KEY).
        """
        from widgets.update_banner import UpdateBanner
        self.update_banner = UpdateBanner(self)
        self.update_banner.update_requested.connect(self._on_banner_update_clicked)
        self.update_banner.whats_new_requested.connect(self._show_whats_new)
        self.update_banner.dismissed.connect(self._on_banner_dismissed)

    def _banner_dismissed_tag(self) -> str:
        try:
            from utils.settings_store import (UPDATE_BANNER_DISMISSED_KEY,
                                              get_settings)
            return str(get_settings().value(UPDATE_BANNER_DISMISSED_KEY, "") or "")
        except Exception:
            _log_suppressed("read dismissed update banner setting")
            return ""

    def _set_banner_dismissed_tag(self, tag: str) -> None:
        try:
            from utils.settings_store import (UPDATE_BANNER_DISMISSED_KEY,
                                              get_settings)
            settings = get_settings()
            if tag:
                settings.setValue(UPDATE_BANNER_DISMISSED_KEY, tag)
            else:
                settings.remove(UPDATE_BANNER_DISMISSED_KEY)
        except Exception:
            _log_suppressed("persist dismissed update banner setting")

    def _on_banner_dismissed(self, tag: str) -> None:
        self._set_banner_dismissed_tag(tag or self.update_manager.tag)

    def _show_update_banner(self, tag: str, ready: bool = False) -> None:
        """Show the startup reminder unless this exact version was dismissed."""
        banner = getattr(self, "update_banner", None)
        if banner is None or not tag:
            return
        # Hiding a version's reminder is a decision about that version, not
        # about the download state: a READY build used to bypass it and pop
        # the banner back up.
        if tag == self._banner_dismissed_tag():
            return
        from constants import app_display_version
        banner.show_for(tag, app_display_version(), ready=ready)

    def _on_banner_update_clicked(self) -> None:
        """Primary action: install when staged, otherwise start the update."""
        manager = self._update_manager()
        tag = getattr(self.update_banner, "tag", "") or manager.tag
        if manager.staged_tag():
            self.install_update_now()
            return
        if manager.zip_url and manager.can_self_update():
            self._apply_update_and_restart(manager.zip_url, tag)
        elif manager.setup_url:
            self._download_and_launch_update(manager.setup_url, tag)
        else:
            self._open_releases_page()

    def _show_whats_new(self) -> None:
        """'What's new': release notes when the check fetched them, else the
        releases page (a build with no notes has nothing to show inline)."""
        manager = self._update_manager()
        notes = getattr(manager, "notes", "") or ""
        if not notes:
            self._open_releases_page()
            return
        from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle(trans.t('update_available_title'))
        dialog.resize(620, 460)
        # Same theme rule as the other dialogs (light strips the dark inline
        # style, dark adds the control QSS); style_message_box only accepts a
        # QMessageBox and raises on a plain QDialog.
        # Styling comes from the generated application stylesheet.
        layout = QVBoxLayout(dialog)
        view = QTextBrowser(dialog)
        view.setPlainText(notes)
        layout.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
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
        """Build the update indicator and the right-hand sponsor link."""
        from PyQt6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget
        from ui.status_bar import SponsorLink

        bar = self.statusBar()
        container = QWidget(bar)
        layout = QHBoxLayout(container)
        layout.setContentsMargins(6, 0, 6, 0)
        layout.setSpacing(6)
        self.lbl_update_status = QLabel("", container)
        self.update_progress = QProgressBar(container)
        self.update_progress.setFixedWidth(140)
        self.update_progress.setTextVisible(False)
        self.update_progress.setRange(0, 100)
        self.btn_update_action = QPushButton("", container)
        self.btn_update_action.setFlat(True)
        self.btn_update_action.clicked.connect(self._on_update_action_clicked)
        layout.addWidget(self.lbl_update_status)
        layout.addWidget(self.update_progress)
        layout.addWidget(self.btn_update_action)
        bar.add_activity(container)
        container.hide()
        self.lbl_status_sponsor = SponsorLink(bar)
        self._refresh_status_sponsor()
        bar.add_sponsor(self.lbl_status_sponsor)
        bar.setVisible(True)
        self._update_indicator = container
        self.source_manager.refresh_review_text()

    def _refresh_status_sponsor(self) -> None:
        label = getattr(self, 'lbl_status_sponsor', None)
        if label is not None:
            label.refresh(self.ui_theme)

    def _set_review_status(self, text: str) -> None:
        self.statusBar().set_review_status(text)

    def _show_status_message(self, text: str, timeout_ms: int = 5000) -> None:
        bar = self.statusBar()
        bar.setVisible(True)
        bar.showMessage(text, timeout_ms)

    def _refresh_update_indicator(self) -> None:
        """Render the manager's current state into the status bar + menu."""
        if not hasattr(self, '_update_indicator'):
            return
        manager = _peek_lazy_attr(self, 'update_manager', '_update_manager_instance')
        if manager is None:
            self._update_indicator.setVisible(False)
            bar = self.statusBar()
            bar.setVisible(True)
            action = getattr(self, 'ui_objs', {}).get('action_install_update')
            if action is not None:
                action.setVisible(False)
            return
        from controllers.update_manager import (
            STATE_CANCELLING,
            STATE_CANCELLED,
            STATE_DOWNLOADING,
            STATE_FAILED,
            STATE_READY,
            STATE_STAGING,
        )
        state, tag, percent = manager.state, manager.tag, manager.percent
        show = True
        self.btn_update_action.setEnabled(state != STATE_CANCELLING)
        if state == STATE_DOWNLOADING:
            self.lbl_update_status.setText(
                trans.t('update_bg_downloading').format(version=tag, percent=percent)
                if percent >= 0 else trans.t('update_downloading'))
            if percent >= 0:
                self.update_progress.setRange(0, 100)
                self.update_progress.setValue(percent)
            else:
                from ui.progress import show_waiting
                show_waiting(self.update_progress)
            self.update_progress.show()
            self.btn_update_action.setText(trans.t('btn_cancel_download'))
            self.btn_update_action.show()
        elif state in (STATE_STAGING, STATE_CANCELLING):
            self.lbl_update_status.setText(
                trans.t('msg_update_cancel_stopping') if state == STATE_CANCELLING
                else trans.t('update_status_preparing'))
            from ui.progress import show_waiting
            show_waiting(self.update_progress)
            self.update_progress.show()
            self.btn_update_action.setText(trans.t('btn_cancel_download'))
            self.btn_update_action.show()
        elif state == STATE_READY:
            self.lbl_update_status.setText(
                trans.t('update_status_ready').format(version=tag))
            self.update_progress.hide()
            self.btn_update_action.setText(trans.t('btn_restart_now'))
            self.btn_update_action.show()
        elif state in (STATE_FAILED, STATE_CANCELLED):
            self.lbl_update_status.setText(
                trans.t('update_status_failed') if state == STATE_FAILED
                else trans.t('msg_render_cancelled'))
            self.update_progress.hide()
            self.btn_update_action.setText(trans.t('btn_retry'))
            self.btn_update_action.show()
        else:
            show = False
        self._update_indicator.setVisible(show)
        bar = self.statusBar()
        bar.setVisible(True)

        action = getattr(self, 'ui_objs', {}).get('action_install_update')
        if action is not None:
            staged = manager.staged_tag()
            action.setVisible(bool(staged))
            if staged:
                action.setText(trans.t('menu_install_update').format(version=staged))

    def startup_update_check(self) -> None:
        """Restore a staged update and start quiet checks after startup."""
        if getattr(self, "_shutting_down", False):
            return
        self.update_manager.start_idle()

    def _on_update_state(self, state: str, tag: str, percent: int) -> None:
        from controllers.update_manager import STATE_READY
        if state == STATE_READY and tag:
            self._show_status_message(
                trans.t('update_status_ready').format(version=tag), 8000)
            # The build finished downloading. The banner stays hidden if the
            # user hid this version; the status bar and Help menu still lead
            # to the restart, so the choice is not lost.
            self._show_update_banner(tag, ready=True)
        elif not tag and getattr(self, "update_banner", None) is not None:
            self.update_banner.hide_banner()
        self._refresh_update_indicator()

    def _on_update_action_clicked(self) -> None:
        from controllers.update_manager import (
            STATE_CANCELLED,
            STATE_DOWNLOADING,
            STATE_FAILED,
            STATE_STAGING,
        )
        manager = self.update_manager
        if manager.state in (STATE_DOWNLOADING, STATE_STAGING):
            manager.cancel_download()
        elif manager.state in (STATE_FAILED, STATE_CANCELLED) and manager.zip_url:
            manager.download(manager.tag, manager.zip_url, manual=True)
        else:
            self.install_update_now()

    def install_update_now(self) -> None:
        """User pressed "update": the staged build is swapped in immediately."""
        manager = self._update_manager()
        if not manager.staged_tag():
            if manager.zip_url:
                manager.download(manager.tag, manager.zip_url, manual=True)
            return
        # Applying the update closes the app and stops its workers. The
        # manager runs the shared protection (tasks, unexported pixels,
        # unsaved project, snapshot) before it starts the swap script.
        manager.apply_and_restart()

    def _confirm_update_quit(self) -> bool:
        """Ask before a restart stops running tasks.

        The safe choice is the default: the old dialog defaulted to quitting
        and discarding the running work.
        """
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(self)
        style_message_box(box)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(trans.t('msg_warning'))
        box.setText(trans.t('msg_update_discards_work'))
        cancel_tasks = box.addButton(trans.t('btn_cancel_tasks_and_update'),
                                     QMessageBox.ButtonRole.DestructiveRole)
        keep = box.addButton(trans.t('btn_continue'),
                             QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        if box.clickedButton() is not cancel_tasks:
            return False
        self._show_status_message(trans.t('msg_update_cancel_stopping'), 5000)
        self._cancel_running_work()
        return True

    def prepare_for_update_restart(self) -> bool:
        """Protect every kind of work before the swap script starts.

        Used by all restart entries. Returns False when the user decided to
        keep working, or when the session could not be saved; the staged build
        stays available in both cases.
        """
        editor = QApplication.activeModalWidget()
        if editor is not None and editor is not self:
            editor.raise_()
            editor.activateWindow()
            return False
        # 1) Running tasks: stop them cooperatively only after confirmation.
        if self._has_work_in_flight() and not self._confirm_update_quit():
            return False
        if self._has_work_in_flight():
            self._show_status_message(trans.t('msg_update_cancel_stopping'), 5000)
            return False
        # 2) Unexported result pixels: export, discard or cancel the restart.
        if hasattr(self, "output_manager") \
                and not self.output_manager.confirm_unexported_on_exit():
            return False
        # 3) Unsaved project state: save it, or let the user cancel.
        if getattr(self, "_project_dirty", False):
            if not self._confirm_discard_project_changes(
                    "msg_discard_unsaved_project_quit"):
                return False
        # 4) Persist preferences and a fresh session snapshot. Without a
        #    snapshot the relaunched build has nothing trustworthy to restore,
        #    so the update must not proceed.
        try:
            self.persist_settings()
        except OSError:
            show_warning_box(self, trans.t('update_check_failed_title'),
                             trans.t('msg_update_snapshot_failed'))
            return False
        from utils import recovery
        if not recovery.write_snapshot(self):
            show_warning_box(self, trans.t('update_check_failed_title'),
                             trans.t('msg_update_snapshot_failed'))
            return False
        return True

    def _cancel_running_work(self) -> None:
        """Cooperative stop of every long-running job (no terminate())."""
        from utils.logging_setup import get_logger
        logger = get_logger(__name__)

        def cancel(action):
            try:
                action()
            except Exception:
                logger.exception('Unable to cancel running work')
        loader = getattr(self, '_standalone_retouch_load_dialog', None)
        if loader is not None:
            cancel(loader.reject)

        render = getattr(self, 'render_manager', None)
        if render is not None:
            cancel(render.cancel_pending_start)
            context_worker = getattr(render, 'context_worker', None)
            if context_worker is not None:
                cancel(context_worker.cancel)
            worker = getattr(render, 'worker', None)
            if worker is not None and worker.isRunning():
                cancel(lambda: setattr(worker, 'is_cancelled', True))
        source = getattr(self, 'source_manager', None)
        if source is not None:
            if getattr(source, '_load_worker', None) is not None:
                cancel(source.cancel_load)
            for worker in (getattr(source, '_review_worker', None),
                           *tuple(getattr(source, '_retiring_review_workers', ()))):
                if worker is not None and worker.isRunning():
                    cancel(worker.cancel)
        exports = getattr(self, 'export_manager', None)
        if exports is not None:
            cancel(exports.cancel_active_exports)
        output = getattr(self, 'output_manager', None)
        dng = getattr(output, 'linear_dng_worker', None)
        if dng is not None and dng.isRunning():
            cancel(dng.cancel)
            progress = getattr(output, 'linear_dng_progress', None)
            if progress is not None:
                progress.setLabelText(trans.t('depth_cancelling'))
        batch = _peek_lazy_attr(self, 'batch_manager', '_batch_manager_instance')
        if batch is not None:
            cancel(batch._cancel_running_batch)
        roi = getattr(self, 'roi_alignment_worker', None)
        if roi is not None and roi.isRunning():
            cancel(roi.cancel)
        cancel(self._cancel_aligned_preview_worker)
        for name in ('_source_decode_workers', '_source_preview_workers', '_roi_preview_workers'):
            for worker in tuple(getattr(self, name, {}).values()):
                if name == '_roi_preview_workers':
                    worker.next_request = None
                cancel(worker.request_cancel)
        accelerator = getattr(self, 'accelerator_banner', None)
        if accelerator is not None and accelerator.installing():
            cancel(accelerator.shutdown_running)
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
        """The swap script is running: close so it can replace the binaries.

        close() (not QApplication.quit()): quit() tears the app down without
        waiting for the window's closeEvent cleanup, and the swap script's
        robocopy can then still hit locked files — the silent failure that
        made the app "disappear" and never come back updated.
        """
        self._restart_for_update = True
        self.close()

    def set_auto_download(self, enabled: bool) -> None:
        """Settings menu: download updates in the background while idle."""
        self.update_manager.set_auto_download(enabled)
        self.persist_settings()

    def set_reverse_order(self, enabled: bool) -> None:
        """右面板开关：反转帧序（倒序栈，仅影响 OpenFocus A/B/C）。"""
        enabled = bool(enabled)
        changed = self.stack_reverse_order != enabled
        self.stack_reverse_order = enabled
        if changed:
            self.source_manager.refresh_exposure_reference_badge()
            self._mark_project_setting_changed()
        self.persist_settings()

    def set_sharpen_output(self, enabled: bool) -> None:
        enabled = bool(enabled)
        changed = self.sharpen_output != enabled
        self.sharpen_output = enabled
        if changed:
            self._mark_project_setting_changed()
        self.persist_settings()

    def set_sharpen_strength(self, value: int) -> None:
        value = validate_sharpen_strength(value)
        changed = self.sharpen_strength != value
        self.sharpen_strength = value
        if changed:
            self._mark_project_setting_changed()
        self.persist_settings()


    def set_brightness_option(self, option: str, method: str,
                              enabled: bool) -> None:
        """Set exposure/base correction for a specific method."""
        method = str(method)
        enabled = bool(enabled)
        if method == self.current_fusion_method():
            self._set_brightness_option(option, enabled)
            return
        memory = self.__dict__.setdefault("_brightness_by_method", {})
        existed = (option, method) in memory
        previous = self.brightness_option_for(option, method)
        memory[(option, method)] = enabled
        # The first explicit choice is an edit even when it matches the
        # method default; repeating the stored value is not.
        if not existed or enabled != previous:
            self._mark_project_setting_changed()
        self.persist_settings()


    def brightness_option_for(self, option: str, method: str = None) -> bool:
        """Value of 'exposure_match' / 'base_correct' for *method*."""
        method = method or self.current_fusion_method()
        memory = self.__dict__.setdefault("_brightness_by_method", {})
        key = (option, method)
        if key in memory:
            return bool(memory[key])
        if method == "none":
            # With no separate choice yet, carry the current reference into
            # Alignment only so switching off fusion can reuse registered frames.
            return option == "exposure_match" and self.exposure_match
        spec = get_fusion(method)
        return (spec.default_exposure_match if option == "exposure_match"
                else spec.default_base_correct)

    def _set_brightness_option(self, option: str, enabled: bool) -> None:
        method = self.current_fusion_method()
        enabled = bool(enabled)
        memory = self.__dict__.setdefault("_brightness_by_method", {})
        existed = (option, method) in memory
        previous = self.brightness_option_for(option, method)
        memory[(option, method)] = enabled
        if option == "exposure_match":
            self.exposure_match = enabled
            self.source_manager.refresh_exposure_reference_badge()
        else:
            self.base_frame_correct = enabled
        if not existed or enabled != previous:
            self._mark_project_setting_changed()
        self.persist_settings()

    def _sync_brightness_checkboxes(self, method: str = None) -> None:
        """Show the selected method's own values in the two checkboxes."""
        self.exposure_match = self.brightness_option_for("exposure_match", method)
        self.base_frame_correct = self.brightness_option_for("base_correct", method)
        for widget_name, option in (
                ("chk_exposure_match", "exposure_match"),
                ("chk_base_correct", "base_correct")):
            widget = getattr(self, widget_name, None)
            if widget is None:
                continue
            widget.blockSignals(True)
            widget.setChecked(self.brightness_option_for(option, method))
            widget.blockSignals(False)
        dialog = getattr(self, '_render_settings_dialog', None)
        if dialog is not None:
            dialog.sync_exposure_options()
        self.source_manager.refresh_exposure_reference_badge()

    def set_base_correct(self, enabled: bool) -> None:
        """右面板开关：融合后的低频基底校正（按算法记忆）。"""
        self._set_brightness_option("base_correct", enabled)

    def set_exposure_match(self, enabled: bool) -> None:
        """Match frame brightness to the exposure reference before fusion."""
        self._set_brightness_option("exposure_match", enabled)

    def set_exposure_match_rgb(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self.exposure_match_rgb != enabled:
            self.exposure_match_rgb = enabled
            self._mark_project_setting_changed()
        self.persist_settings()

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
        from PyQt6.QtWidgets import QMessageBox

        if state == "update":
            manager = self._update_manager()
            staged = bool(manager.staged_tag())
            # A background check must never open a modal box, but it does show
            # the in-window banner: without it the startup check was invisible
            # to anyone who does not watch the status bar.
            self._show_update_banner(tag, ready=staged)
            if not manager.manual_check:
                return
            box = QMessageBox(self)
            style_message_box(box)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle(trans.t('update_available_title'))
            can_one_click = manager.can_self_update() and (bool(zip_url) or staged)
            download_btn = None
            notes = getattr(self.update_manager, "notes", "") or ""
            if notes:
                box.setDetailedText(notes)
            if staged:
                box.setText(trans.t('update_ready_text').format(version=tag)
                            + ("\n" + trans.t('update_notes_hint') if notes else ""))
                install_btn = box.addButton(
                    trans.t('btn_restart_now'), QMessageBox.ButtonRole.AcceptRole)
                open_btn = box.addButton(
                    trans.t('btn_open_downloads'), QMessageBox.ButtonRole.ActionRole)
                box.addButton(trans.t('btn_later'), QMessageBox.ButtonRole.RejectRole)
            elif can_one_click:
                box.setText(trans.t('update_available_oneclick_text').format(version=tag)
                            + ("\n" + trans.t('update_notes_hint') if notes else ""))
                install_btn = box.addButton(
                    trans.t('btn_update_restart'), QMessageBox.ButtonRole.AcceptRole)
                open_btn = box.addButton(
                    trans.t('btn_open_downloads'), QMessageBox.ButtonRole.ActionRole)
                box.addButton(trans.t('btn_later'), QMessageBox.ButtonRole.RejectRole)
            else:
                box.setText(trans.t('update_available_text').format(version=tag)
                            + ("\n" + trans.t('update_notes_hint') if notes else ""))
                if setup_url:
                    download_btn = box.addButton(
                        trans.t('btn_download_install'), QMessageBox.ButtonRole.AcceptRole)
                open_btn = box.addButton(
                    trans.t('btn_open_downloads'), QMessageBox.ButtonRole.ActionRole)
                box.addButton(trans.t('btn_later'), QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if manager.tag != tag:
                return
            if staged and clicked is install_btn:
                self.install_update_now()
            elif can_one_click and clicked is install_btn:
                self._apply_update_and_restart(zip_url, tag)
            elif download_btn is not None and clicked is download_btn:
                self._download_and_launch_update(setup_url, tag)
            elif clicked is open_btn:
                QDesktopServices.openUrl(QUrl(page_url))
        elif not self._update_manager().manual_check:
            return
        elif state == "latest":
            from constants import app_display_version
            show_message_box(
                self,
                trans.t('update_up_to_date_title'),
                trans.t('update_up_to_date_text') + "\n" +
                trans.t('update_banner_hint').format(current=app_display_version()),
                icon=QMessageBox.Icon.Information,
            )
        else:
            show_message_box(
                self,
                trans.t('update_check_failed_title'),
                trans.t('update_check_failed_text'),
                icon=QMessageBox.Icon.Warning,
            )

    # --- Project files (.ofproj) ---

    def open_project_dialog(self) -> None:
        from utils.file_dialogs import FileDialog
        from utils.project_file import PROJECT_SUFFIX
        from utils.settings_store import get_last_dialog_dir
        if not self._confirm_discard_project_changes(
                "msg_discard_unsaved_project"):
            return
        path, _ = FileDialog.getOpenFileName(
            self, trans.t('menu_open_project'),
            get_last_dialog_dir(), f"OpenFocus Project (*{PROJECT_SUFFIX})")
        if path:
            self._load_project_path(path, remember_directory=True)

    def open_project_path(self, path: str) -> None:
        """Open a project selected outside the file picker."""
        if self._confirm_discard_project_changes("msg_discard_unsaved_project"):
            self._load_project_path(path)

    def _load_project_path(self, path: str, *, remember_directory: bool = False) -> None:
        from utils.project_file import validate_project_for_open, apply_project

        ok, err, state = validate_project_for_open(self, path)
        if not ok:
            if err:
                show_warning_box(self, trans.t("msg_error"), err)
            return
        if remember_directory:
            from utils.settings_store import set_last_dialog_dir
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
        apply_project(self, state, on_loaded=loaded)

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
            return
        if error:
            show_message_box(self, trans.t("msg_error"), trans.t("retouch_project_open_failed"),
                             error, QMessageBox.Icon.Critical)
            return
        if loaded is None:
            return
        document, context, label, displays = loaded
        record = OutputRecord.create(document.base, label, context=context)
        record.display_name = state['retouch_session'].get('display_name', '')
        try:
            dialog = RetouchDialog(self, record=record, document=document, project_path=path,
                                   initial_displays=displays, apply_callback=self._apply_retouch_output)
        except Exception as exc:  # noqa: BLE001 - workspace initialization error
            show_message_box(self, trans.t("msg_error"), trans.t("retouch_project_open_failed"),
                             str(exc), QMessageBox.Icon.Critical)
            return
        del document, context, record, displays, loaded
        self.add_recent_project(path)
        dialog.exec()

    def save_project_dialog(self, save_as: bool = False) -> None:
        from utils.file_dialogs import FileDialog
        from utils.project_file import save_project, suggest_project_path, PROJECT_SUFFIX
        from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
        import os as _os
        target = getattr(self, "project_path", None)
        if save_as or not target:
            suggested = suggest_project_path(self) or _os.path.join(
                get_last_dialog_dir() or _os.path.expanduser("~"),
                "OpenFocus" + PROJECT_SUFFIX)
            path, _ = FileDialog.getSaveFileName(
                self, trans.t('menu_save_project'), suggested,
                f"OpenFocus Project (*{PROJECT_SUFFIX})")
            if not path:
                return
            if not path.endswith(PROJECT_SUFFIX):
                path += PROJECT_SUFFIX
            set_last_dialog_dir(path)
            target = path
        ok, err = save_project(self, target)
        if ok:
            self.project_path = target
            self._clear_project_dirty()
            # A project stores input references and restorable settings, not
            # result pixels: say so, and keep the count of results that still
            # need an image export visible in the same message.
            message = trans.t('msg_project_saved_config').format(path=target)
            try:
                pending = len(self.output_manager.protected_records())
            except Exception:
                pending = 0
            if pending:
                message += " " + trans.t(
                    'msg_project_unexported_note').format(n=pending)
            self._show_status_message(message, 8000)
        else:
            show_warning_box(self, trans.t("msg_error"),
                             trans.t('msg_project_save_failed').format(err=err))

    def save_template_dialog(self) -> None:
        from utils.file_dialogs import FileDialog
        from utils.project_file import save_template, TEMPLATE_SUFFIX
        from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
        path, _ = FileDialog.getSaveFileName(
            self, trans.t('menu_save_template'), get_last_dialog_dir(),
            f"OpenFocus Template (*{TEMPLATE_SUFFIX})")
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
        from utils.file_dialogs import FileDialog
        from utils.project_file import load_template, apply_template, TEMPLATE_SUFFIX
        from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir
        path, _ = FileDialog.getOpenFileName(
            self, trans.t('menu_open_template'), get_last_dialog_dir(),
            f"OpenFocus Template, Recipe or Project (*{TEMPLATE_SUFFIX} *.json *.ofproj)")
        if not path:
            return
        try:
            settings = load_template(path)
            apply_template(self, settings)
            set_last_dialog_dir(path)
            self._show_status_message(trans.t('msg_template_applied'), 8000)
        except (OSError, ValueError, TypeError) as exc:
            show_warning_box(self, trans.t('msg_error'), str(exc))

    def _update_project_title(self) -> None:
        """Show the modification marker on named projects only."""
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
        """Mark project-saved settings dirty outside a restore.

        Project load, recovery, template application and multi-field undo
        restores run inside ``_restore_scope``; their setters must update the
        UI without turning a clean document dirty.
        """
        if getattr(self, "_restore_depth", 0):
            return
        self._mark_project_dirty()

    def _clear_project_dirty(self) -> None:
        self._project_dirty = False
        self._update_project_title()

    def _confirm_discard_project_changes(self, action_key: str) -> bool:
        """Ask before an action that would drop unsaved project state."""
        if not getattr(self, "_project_dirty", False):
            return True
        box = QMessageBox(self)
        style_message_box(box)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(trans.t("msg_warning"))
        box.setText(trans.t(action_key))
        save_button = box.addButton(trans.t("menu_save_project"),
                                    QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton(trans.t("btn_discard_changes"),
                                QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(trans.t("btn_cancel"),
                               QMessageBox.ButtonRole.RejectRole)
        # Default to the safe choice: the old default discarded the work.
        box.setDefaultButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_button:
            self.save_project_dialog(save_as=False)
            # Saving may have been cancelled or failed; only continue when the
            # project is actually clean.
            return not getattr(self, "_project_dirty", False)
        return clicked is discard

    def load_demo_stack(self, *, on_loaded=None) -> None:
        """Load the bundled demo stack without a downsample dialog."""
        if (getattr(self, "_shutting_down", False)
                or getattr(self, "_close_confirmation_active", False)):
            return
        demo_dir = resource_path("assets", "demo_stack")
        if not os.path.isdir(demo_dir):
            show_warning_box(self, trans.t("msg_warning"), trans.t("msg_demo_missing"))
            return

        def _after_demo():
            if getattr(self, "_shutting_down", False):
                return
            if hasattr(self, "add_recent_file"):
                self.add_recent_file(demo_dir)
            if callable(on_loaded):
                on_loaded()

        self.source_manager._start_load_worker(
            folder=demo_dir, scale=1.0, append=False,
            on_success=_after_demo,
        )

    def _apply_update_and_restart(self, zip_url: str, tag: str) -> None:
        """One-click self-update: download if needed, then swap and restart.

        The download/stage/apply state machine lives in UpdateManager; this
        keeps the entry point the UI (and the tests) already use.
        """
        from utils import self_update
        from utils.updater import RELEASES_PAGE_URL

        if not self_update.is_frozen():
            QDesktopServices.openUrl(QUrl(RELEASES_PAGE_URL))
            return
        update_manager_for(self).download_and_apply(tag, zip_url)

    def _stage_and_restart(self, zip_path: str, staging_root: str, tag: str) -> None:
        """Extract the downloaded zip and hand off to the apply script.

        Delegates to UpdateManager so the download path, the "already staged"
        path and the tests share one implementation.
        """
        update_manager_for(self).stage_and_handoff(zip_path, staging_root, tag)

    def _download_and_launch_update(self, url: str, tag: str) -> None:
        """Download the installer on a worker thread, then offer to run it.

        All UI updates happen through queued signals - never from the
        download thread directly.
        """
        running = getattr(self, "_update_download_worker", None)
        if running is not None and running.isRunning():
            show_warning_box(self, trans.t('update_check_failed_title'),
                             trans.t('msg_update_in_progress'))
            return

        import shutil
        import tempfile
        from utils import updater
        from utils.self_update import sanitize_tag

        if not url:
            QDesktopServices.openUrl(QUrl(updater.RELEASES_PAGE_URL))
            return

        asset = update_manager_for(self).installer_for(tag, url)
        if asset is None:
            QDesktopServices.openUrl(QUrl(updater.RELEASES_PAGE_URL))
            return

        staging_dir = tempfile.mkdtemp(prefix='OpenFocus-update-')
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

        # A visible, working Cancel button. Passing "" used to create a
        # QPushButton with no text (the grey empty box in the dialog) that
        # cancelled nothing and left the download running invisibly.
        self._update_progress = QProgressDialog(
            trans.t('update_downloading'), trans.t('btn_cancel_download'),
            0, 100, self)
        self._update_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._update_progress.setMinimumDuration(0)
        self._update_progress.setWindowTitle(trans.t('update_downloading'))

        def _on_download_progress(done: int, total: int) -> None:
            self._update_progress.setValue(int(done * 100 / max(1, total)))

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
            reply = QMessageBox.question(
                self, trans.t('update_downloaded_title'),
                trans.t('update_run_installer'),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply != QMessageBox.StandardButton.Yes or getattr(self, '_shutting_down', False):
                shutil.rmtree(staging_dir, ignore_errors=True)
            else:
                if sys.platform == "win32":
                    os.startfile(message)  # noqa: S606 - user-confirmed installer
                else:
                    import subprocess
                    subprocess.Popen(["open", message])

        worker = _DownloadWorker()
        worker.progress.connect(_on_download_progress)
        worker.done.connect(_on_download_done)
        self._update_progress.canceled.connect(worker.cancel)
        self._update_download_worker = worker  # keep a reference
        worker.start()

    def remove_scale_bar(self, where: str) -> None:
        """Remove the bar from the requested canvas or everywhere."""
        from utils import scalebar

        previous = self._capture_scalebar_state()
        candidate = dict(previous)
        scalebar.remove_live_target(candidate, "registered,output" if where == "output" else where)
        self.scale_bar_enabled = candidate["enabled"]
        self.scale_bar_target = candidate["target"]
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
        # Complete literals: the i18n scanner cannot resolve a computed key.
        message = {
            "source": trans.t("scalebar_removed_source"),
            "output": trans.t("scalebar_removed_output"),
            "all": trans.t("scalebar_removed_all"),
        }.get(where, trans.t("scalebar_none_msg"))
        self.statusBar().showMessage(message, 6000)

    def remove_watermark(self, where: str) -> None:
        """Clear one watermark scope, leaving the other scopes intact."""
        from utils import watermark
        previous = self._capture_watermark_state()
        item = getattr(self, "output_list", None)
        selected = (self.output_manager.record_for_item(item.currentItem())
                    if item is not None and item.currentItem() is not None else None)
        watermark.remove_target(self, where, selected)
        baked = any(getattr(record, "watermark_baked", False)
                    for record in watermark._iter_records(self))
        if self._capture_watermark_state() == previous:
            self.statusBar().showMessage(
                trans.t("watermark_baked_notice") if baked and where in ("output", "all")
                else trans.t("watermark_none_msg"), 6000)
            return
        self.push_watermark_undo(previous)
        self.persist_settings()
        # Removal is committed state: without a fresh snapshot a crash or an
        # update restart would restore the watermark the user just deleted.
        try:
            from utils import recovery
            recovery.write_snapshot(self)
        except Exception:
            _log_suppressed("recovery write_snapshot")
        self.refresh_annotation_views()
        if where == "all" and baked:
            message = trans.t("watermark_removed_all_baked")
        else:
            message = {
                "source": trans.t("watermark_removed_source"),
                "registered": trans.t("watermark_removed_registered"),
                "output": trans.t("watermark_removed_output"),
                "all": trans.t("watermark_removed_all"),
            }.get(where, trans.t("watermark_none_msg"))
        self.statusBar().showMessage(message, 6000)

    def _sync_watermark_actions(self) -> None:
        """Disable the editor when there is nothing it could preview."""
        ui = getattr(self, "ui_objs", {})
        action = ui.get("action_watermark_add")
        if action is not None:
            has_target = bool(
                getattr(self, "raw_images", ()) or
                getattr(self, "registration_results", ()) or
                getattr(self, "fusion_result", None) is not None or
                getattr(self, "fusion_results", ()))
            action.setEnabled(has_target)
        self._sync_substack_actions()

    def _sync_substack_actions(self) -> None:
        """Enable Render Substacks when at least 4 active source frames are loaded and not Crop-Only."""
        ui = getattr(self, "ui_objs", {})
        action = ui.get("action_render_substacks")
        if action is None:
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
        """Disable fusion-dependent menu actions when Crop-Only alignment is selected."""
        crop_only = self.is_crop_only_selected()
        ui = getattr(self, "ui_objs", {})
        for key in ("action_method_compare", "menu_depth_map"):
            action = ui.get(key)
            if action is not None:
                action.setEnabled(not crop_only)
        self._sync_substack_actions()

    def show_render_substacks_dialog(self) -> None:
        """Configure substack rendering for the current ordered source stack."""
        if self.is_crop_only_selected():
            show_warning_box(self, trans.t("substack_dialog_title"), trans.t("substack_need_fusion_method"))
            return
        included = self.included_indices()
        if len(included) < 4:
            show_warning_box(self, trans.t("substack_dialog_title"), trans.t("substack_need_frames"))
            return
        if self.current_fusion_method() == "none":
            show_warning_box(self, trans.t("substack_dialog_title"), trans.t("substack_need_fusion_method"))
            return
        from dialogs.render_substacks import RenderSubstacksDialog
        from utils.watermark import stack_lineage

        source = self.raw_images
        revision = getattr(self, "source_revision", 0)
        lineage = stack_lineage(self)
        saved_lineage, settings = getattr(self, "_substack_dialog_settings", (None, None))

        def pipeline_busy():
            return self.render_queue.is_running() or self.render_manager.is_pipeline_busy()

        dialog = RenderSubstacksDialog(
            self,
            frame_count=len(included),
            included_indices=included,
            fusion_method=self.current_fusion_method(),
            alignment_method=self.current_alignment_method(),
            theme=getattr(self, "ui_theme", "light"),
            settings=settings if lineage == saved_lineage else None,
            pipeline_busy=pipeline_busy,
        )
        try:
            action = dialog.exec()
            if action not in (QDialog.DialogCode.Accepted, dialog.Enqueue):
                return
            if (self.raw_images is not source or getattr(self, "source_revision", 0) != revision
                    or stack_lineage(self) != lineage
                    or self.included_indices() != included):
                self.statusBar().showMessage(trans.t("msg_render_stack_changed"), 8000)
                return
            ranges = dialog.substack_ranges()
            auto_restack = dialog.auto_restack()
            if action == dialog.Enqueue:
                job_id = self.enqueue_render_job(
                    method=self.current_fusion_method(),
                    align_method=self.current_alignment_method(),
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
            item = self.output_list.currentItem()
            if item is not None:
                self.output_manager.display_output_image_in_result_view(item)
            elif self.fusion_result is not None:
                self.output_manager.show_fusion_result()
            elif self.registration_results:
                self.output_manager.show_registration_result(
                    getattr(self, "current_result_index", 0))
        except Exception:
            _log_suppressed("refresh output annotation view")
        if getattr(self, "wipe_active", False):
            self._update_wipe_images()


    def show_scale_bar_dialog(self) -> None:
        """Configure the exported-image scale bar with a live preview."""
        from dialogs.scalebar import ScaleBarDialog
        dialog = ScaleBarDialog(self)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    def show_watermark_dialog(self) -> None:
        """Configure the visible tiled watermark with a live preview."""
        from dialogs.watermark import WatermarkDialog
        dialog = WatermarkDialog(self)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    def show_depth_map_dialog(self) -> None:
        """Focus-position (pseudo-depth) map viewer and exporter."""
        if self.is_crop_only_selected():
            return
        if any(image.ndim == 3 and image.shape[2] == 4 for image in self.raw_images):
            show_warning_box(self, trans.t('msg_warning'),
                             trans.t('transparent_desktop_unsupported').format(path=''))
            return
        from dialogs.depthmap import DepthMapDialog
        DepthMapDialog(self).exec()

    def show_standalone_retouch(self) -> None:
        """Retouch a file with frames explicitly selected by the user."""
        if (getattr(self, '_shutting_down', False)
                or getattr(self, '_standalone_retouch_load_dialog', None) is not None):
            return
        from utils.file_dialogs import FileDialog
        from controllers.output_manager import OutputRecord
        from dialogs.retouch import RetouchDialog, StandaloneRetouchLoadDialog
        from utils.settings_store import get_last_dialog_dir, set_last_dialog_dir

        show_message_box(self, trans.t('standalone_retouch_action'),
                         trans.t('standalone_retouch_intro'), '',
                         QMessageBox.Icon.Information)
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
            if getattr(self, '_shutting_down', False) or loader.worker.cancelled:
                return
            if loaded is None:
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

            dialog = RetouchDialog(self, record=record, apply_callback=apply_selected,
                                   input_paths=[result_path, *source_paths])
            dialog.exec()
        except Exception as exc:  # noqa: BLE001 - report file and preparation errors
            show_message_box(self, trans.t('msg_error'), trans.t('msg_proc_error'),
                             str(exc), QMessageBox.Icon.Critical)

    def show_retouch_dialog(self, item=None) -> None:
        """Retouch the right-clicked output or the single selected output."""
        from dialogs.retouch import RetouchDialog

        # QAction.triggered passes a `checked` bool; treat it as "no item".
        if item is not None and not hasattr(item, "data"):
            item = None

        if self.output_list.count() == 0:
            show_warning_box(self, trans.t("msg_no_result_title"),
                             trans.t("retouch_need_result"))
            return

        if item is None:
            selected = self.output_list.selectedItems()
            if len(selected) > 1:
                show_warning_box(self, trans.t("msg_warning"),
                                 trans.t("retouch_multi_selection"))
                return
            if len(selected) == 1:
                item = selected[0]

        if item is None:
            show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_select_result"))
            return

        self.output_list.clearSelection()
        item.setSelected(True)
        self.output_list.setCurrentItem(item)

        record = self.output_manager.record_for_item(item)
        if (record is not None and record.image is not None and record.image.ndim == 3
                and record.image.shape[2] == 4):
            show_warning_box(self, trans.t('msg_warning'),
                             trans.t('transparent_desktop_unsupported').format(path=''))
            return
        if record is None or not record.retouchable:
            show_warning_box(self, trans.t("msg_warning"), trans.t("retouch_no_source"))
            return
        try:
            dlg = RetouchDialog(self, record=record,
                                apply_callback=self._apply_retouch_output)
        except Exception as exc:  # noqa: BLE001 - preparation failure
            show_message_box(self, trans.t("msg_error"), trans.t("msg_proc_error"),
                             str(exc), QMessageBox.Icon.Critical)
            return
        dlg.exec()

    def _apply_retouch_output(self, base_record, image):
        """Publish the edited buffer; the dialog stays open on failure."""
        from utils.feature_telemetry import (
            is_feature_telemetry_enabled,
            profile_stack_inputs,
            record_feature_event,
        )
        profile = (
            profile_stack_inputs(frames=[image] if image is not None else ())
            if is_feature_telemetry_enabled()
            else {}
        )
        try:
            self.output_manager.add_retouched_output(base_record, image)
            self.statusBar().showMessage(
                trans.t("retouch_applied") + " · " + trans.t("retouch_unexported"),
                8000)
            try:
                from utils import recovery
                recovery.write_snapshot(self)
            except Exception:
                _log_suppressed("retouch recovery write_snapshot")
            record_feature_event(feature="retouch", outcome="success", source="gui", **profile)
            return True, ""
        except Exception as exc:  # noqa: BLE001 - reported in the dialog
            _log_suppressed("retouch output publish")
            record_feature_event(
                feature="retouch", outcome="failed", source="gui", error_code=exc, **profile
            )
            return False, str(exc)

    def show_advanced_settings_dialog(self) -> None:
        """Open the categorized application preferences."""
        from dialogs.advanced_settings import AdvancedSettingsDialog
        dialog = AdvancedSettingsDialog(self)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    def show_raw_develop_dialog(self) -> None:
        """Open the interactive RAW Develop parameters dialog."""
        from dialogs.raw_develop import RawDevelopDialog
        dialog = RawDevelopDialog(self, theme=getattr(self, "ui_theme", None))
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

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
        """Confirm before changing preferences; an open workspace remains intact."""
        if self._settings_reset_busy():
            show_warning_box(self, trans.t('action_restore_defaults'),
                             trans.t('restore_defaults_busy'))
            return
        box = QMessageBox(self)
        style_message_box(box)
        box.setWindowTitle(trans.t('action_restore_defaults'))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(trans.t('restore_defaults_confirm'))
        restore = box.addButton(trans.t('restore_defaults_button'),
                                QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(trans.t('btn_cancel'), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        accepted = box.clickedButton() is restore
        box.deleteLater()
        if not accepted:
            return
        # A timer/control request may start work during the confirmation.
        if self._settings_reset_busy():
            show_warning_box(self, trans.t('action_restore_defaults'),
                             trans.t('restore_defaults_busy'))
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
            show_message_box(self, trans.t('msg_error'), trans.t('msg_save_failed_text'),
                             str(exc), QMessageBox.Icon.Critical)
            return
        self.update_ui_text()
        self.statusBar().showMessage(trans.t('restore_defaults_done'), 5000)


    def show_compare_dialog(self) -> None:
        """Side-by-side comparison of several fusion methods on this stack."""
        if self.is_crop_only_selected():
            return
        if not self.raw_images or len(self.raw_images) < 2:
            show_warning_box(self, trans.t("msg_no_images_title"),
                             trans.t("msg_render_need_images_text"))
            return
        if any(image.ndim == 3 and image.shape[2] == 4 for image in self.raw_images):
            show_warning_box(self, trans.t('msg_warning'),
                             trans.t('transparent_desktop_unsupported').format(path=''))
            return
        from dialogs.compare import CompareDialog
        CompareDialog(self).exec()

    def _cached_live_preview_transforms(self, included):
        """Return cached alignment transforms for this ordered selection."""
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
        transforms = [None] * n
        found_any = False
        for entry in entries:
            idx = entry.get("frame_index")
            if not isinstance(idx, int) or not 0 <= idx < n:
                continue
            mat = entry.get("transform")
            if mat is not None:
                transforms[idx] = mat
                found_any = True
        return transforms if found_any else None

    def open_live_preview(self):
        """Open or raise the standalone interactive Live Color Preview window."""
        if self.is_crop_only_selected():
            return None
        images, filenames, included = self.effective_stack()
        if len(images) < 2:
            show_warning_box(self, trans.t("msg_no_images_title"),
                             trans.t("live_preview_need_two_frames"))
            return None
        if any(image.ndim == 3 and image.shape[2] == 4 for image in images):
            show_warning_box(self, trans.t('msg_warning'),
                             trans.t('transparent_desktop_unsupported').format(path=''))
            return None

        existing = getattr(self, "_live_preview_dialog", None)
        current_rev = int(getattr(self, "source_revision", 0))
        if existing is not None:
            try:
                if existing.isVisible() and existing.matches_stack(images, current_rev):
                    existing.raise_()
                    existing.activateWindow()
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
        method_params = {
            m: self.fusion_parameters_for(m)
            for m in preview_methods
        }
        alignment = self.current_alignment_method()
        reg_params = self.registration_parameters_for(alignment)
        cached_transforms = aligned_frames = None
        if self._has_matching_cached_alignment(included):
            cached_transforms = self._cached_live_preview_transforms(included)
            aligned_frames = self.aligned_images

        dialog = LivePreviewDialog(
            self,
            images=images,
            filenames=filenames,
            source_indices=included,
            initial_method=method,
            method_params=method_params,
            alignment_method=alignment,
            registration_params=reg_params,
            cached_transforms=cached_transforms,
            aligned_frames=aligned_frames,
            source_revision=current_rev,
            theme=getattr(self, "ui_theme", "light"),
        )
        self._live_preview_dialog = dialog

        def _clear_ref(*_args):
            if getattr(self, "_live_preview_dialog", None) is dialog:
                self._live_preview_dialog = None

        dialog.finished.connect(_clear_ref)
        dialog.destroyed.connect(_clear_ref)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog


    def apply_flat_field_to_stack(self, gain, remove_index=None, prepared=None, reference=None) -> bool:
        """Commit corrected source/base frames and optional removal together."""
        if any(image.ndim == 3 and image.shape[2] == 4 for image in self.raw_images):
            show_warning_box(self, trans.t('msg_warning'),
                             trans.t('transparent_desktop_unsupported').format(path=''))
            return False
        import time as _time
        from utils.dust_map import apply_flat_field_stack
        from utils.feature_telemetry import (
            is_feature_telemetry_enabled,
            profile_stack_inputs,
            record_feature_event,
        )
        from core.resource_policy import ResourceLimitError
        t0 = _time.time()
        ff_profile = (
            profile_stack_inputs(
                frames=self.raw_images,
                paths=getattr(self, "image_source_paths", ()),
            )
            if is_feature_telemetry_enabled()
            else {}
        )
        # Apply to COPIES first: the previous order wrote raw_images and only
        # then tried base_images, so a failure on the second call left the
        # stack half-corrected with no way back.
        try:
            if prepared is None:
                from utils.frame_pixels import run_pixel_worker
                raw, base = tuple(self.raw_images), tuple(getattr(self, 'base_images', ()) or ())
                corrected_raw, corrected_base = run_pixel_worker(
                    self, trans.t('dust_title'),
                    lambda: (apply_flat_field_stack(raw, gain),
                             apply_flat_field_stack(base, gain) if base else None))
            else:
                corrected_raw, corrected_base = prepared
            if len(corrected_raw) != len(self.raw_images):
                return False
            if corrected_base is not None and len(corrected_base) != len(self.base_images):
                return False
            if remove_index is not None and not 0 <= remove_index < len(corrected_raw):
                return False
            corrected_raw = [image for i, image in enumerate(corrected_raw)
                             if i != remove_index]
            if corrected_base is not None:
                corrected_base = [image for i, image in enumerate(corrected_base)
                                  if i != remove_index]
        except ResourceLimitError as exc:
            record_feature_event(
                feature="flat_field", outcome="failed", source="gui",
                duration_ms=int(round((_time.time() - t0) * 1000)),
                error_code=exc, **ff_profile,
            )
            show_warning_box(self, trans.t("msg_error"), str(exc))
            return False
        except (ValueError, MemoryError) as exc:
            # A frame whose size disagrees with the white field must not die
            # silently in a Qt slot (the excepthook only writes a crash file).
            import logging
            logging.getLogger("openfocus").warning("flat-field apply failed: %s", exc)
            record_feature_event(
                feature="flat_field", outcome="failed", source="gui",
                duration_ms=int(round((_time.time() - t0) * 1000)),
                error_code=exc, **ff_profile,
            )
            show_warning_box(self, trans.t("msg_error"),
                             trans.t("dust_err_not_white"))
            return False
        try:
            self.push_undo()
        except Exception as exc:
            if is_feature_telemetry_enabled():
                record_feature_event(
                    feature="flat_field", outcome="failed", source="gui",
                    duration_ms=int(round((_time.time() - t0) * 1000)),
                    error_code=exc, **ff_profile,
                )
            raise
        self.raw_images = corrected_raw
        if corrected_base is not None:
            self.base_images = corrected_base
        if remove_index is not None:
            self.image_filenames = [name for i, name in enumerate(self.image_filenames)
                                    if i != remove_index]
            self.image_source_paths = [path for i, path in enumerate(self.image_source_paths)
                                       if i != remove_index]
            self.image_source_exifs = [exif for i, exif in enumerate(self.image_source_exifs)
                                       if i != remove_index]
            self.image_icc_profiles = [profile for i, profile in enumerate(self.image_icc_profiles)
                                       if i != remove_index]
            self.source_manager.remap_source_rows_after_delete((remove_index,))
        same_scale = abs(float(getattr(self, "current_scale_factor", 1.0) or 1.0)
                         - float(getattr(self, "base_scale_factor", 1.0) or 1.0)) < 1e-9
        if reference and remove_index is None and same_scale:
            self.source_transforms = list(getattr(self, "source_transforms", [])) + [{
                "operation": "flat_field", **reference,
                "scale": float(getattr(self, "current_scale_factor", 1.0) or 1.0)}]
        else:
            self.unrecoverable_source_changes = list(getattr(
                self, "unrecoverable_source_changes", []) or []) + [trans.t('dust_title')]
        if hasattr(self.get_or_create_source_pixmap, "cache_clear"):
            self.get_or_create_source_pixmap.cache_clear()
        self.transform_manager._invalidate_processing_results(
            clear_output_view=True, preserve_outputs=True)
        index = getattr(self, "current_display_index", 0)
        if remove_index is not None and remove_index < index:
            index -= 1
        self.transform_manager.reload_image_stack(initial_index=index)
        self.statusBar().showMessage(
            trans.t('dust_applied').format(n=len(self.raw_images),
                                           t=_time.time() - t0), 5000)
        if is_feature_telemetry_enabled():
            record_feature_event(
                feature="flat_field", outcome="success", source="gui",
                duration_ms=int(round((_time.time() - t0) * 1000)),
                **ff_profile,
            )
        return True

    def show_quick_start(self) -> None:
        if (getattr(self, "_shutting_down", False)
                or getattr(self, "_close_confirmation_active", False)):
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
        """Launch the interactive spotlight guided tour over the main workspace."""
        if (getattr(self, "_shutting_down", False)
                or getattr(self, "_close_confirmation_active", False)):
            return
        from ui.onboarding_tour import OnboardingTour

        tour = getattr(self, "_onboarding_tour", None)
        if tour is None:
            tour = OnboardingTour(self)
            self._onboarding_tour = tour
        tour.start()
        if not load_demo_if_empty or self.raw_images:
            return

        app = QApplication.instance()
        if (isinstance(app, OpenFocusApplication) and app.main_window is self
                and (app._pending or app._import_queue or app._import_processing)):
            return

        source = self.source_manager
        # The load transaction also owns the worker while its GUI result is pending.
        if (getattr(source, "_load_worker", None) is None
                and not self._has_work_in_flight() and not source._render_blocks_load()
                and QApplication.activeModalWidget() is None
                and os.path.isdir(resource_path("assets", "demo_stack"))):
            self.load_demo_stack()

    _BOUNDED_SOURCE_PREVIEW_MAX_ENTRIES = 16
    _BOUNDED_SOURCE_PREVIEW_MAX_BYTES = 24 * 1024 * 1024

    def _has_bounded_source_score(self, frame) -> bool:
        fid = id(frame)
        scores = self.__dict__.get('_bounded_source_scores')
        if scores:
            entry = scores.get(fid)
            if entry is not None and entry[0] is frame and entry[1] is not None:
                return True
        cache = self.__dict__.get('_bounded_source_previews')
        if cache:
            entry = cache.get(fid)
            if entry is not None and entry[0] is frame and entry[2] is not None:
                return True
        return False

    def _remember_bounded_source_preview(self, frame, preview_img, score=None) -> None:
        fid = id(frame)
        if score is not None:
            self.__dict__.setdefault('_bounded_source_scores', {})[fid] = (frame, score)
        if preview_img is None:
            return
        from collections import OrderedDict
        cache = self.__dict__.get('_bounded_source_previews')
        if not isinstance(cache, OrderedDict):
            cache = self._bounded_source_previews = OrderedDict()
            self._bounded_source_preview_bytes = 0
        total_bytes = int(self.__dict__.get('_bounded_source_preview_bytes', 0))
        existing = cache.pop(fid, None)
        if existing is not None and existing[1] is not None:
            total_bytes = max(0, total_bytes - existing[1].nbytes)
        if score is None:
            score_entry = self.__dict__.get('_bounded_source_scores', {}).get(fid)
            if score_entry is not None and score_entry[0] is frame:
                score = score_entry[1]
            elif existing is not None and existing[0] is frame:
                score = existing[2]
        cache[fid] = (frame, preview_img, score)
        total_bytes += preview_img.nbytes
        while (len(cache) > self._BOUNDED_SOURCE_PREVIEW_MAX_ENTRIES
               or total_bytes > self._BOUNDED_SOURCE_PREVIEW_MAX_BYTES):
            _, evicted = cache.popitem(last=False)
            if evicted[1] is not None:
                total_bytes = max(0, total_bytes - evicted[1].nbytes)
        self._bounded_source_preview_bytes = total_bytes

    def get_or_create_source_pixmap(self, index: int):
        """Return a bounded display pixmap without resolving original pixels."""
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
                            p_factor = PREVIEW_EDGE / max(image.shape[:2])
                            preview_768 = (_cv2.resize(
                                image,
                                (max(1, round(image.shape[1] * p_factor)),
                                 max(1, round(image.shape[0] * p_factor))),
                                interpolation=_cv2.INTER_AREA)
                                if p_factor < 1.0 else image)
                            self._remember_bounded_source_preview(frame, preview_768)
                if self.linear_dng_metadata is not None and not getattr(frame, 'preview_is_display', False):
                    from utils.linear_dng import develop_linear
                    image = develop_linear(image, self.linear_dng_metadata)
                if self.enable_ui_icc_preview:
                    from core.color_management import convert_bgr_for_display
                    from core.display_profiles import display_profile_for

                    profiles = self.image_icc_profiles
                    profile = profiles[index] if self.linear_dng_metadata is None and index < len(profiles) else b''
                    image = convert_bgr_for_display(image, profile, display_profile_for(self))
                made = self.image_loader.create_pixmaps([image], max_size=(1024, 1024))
                self.stack_images[index] = made[0]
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
        """Populate small list icons after the manifest has entered the workspace."""
        from core.source_frames import preview_ready
        from core.source_previews import SourcePreviewWorker
        from PyQt6.QtGui import QIcon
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
                   [index for index in self.included_indices()
                    if not preview_ready(self.raw_images[index])
                    or (self.file_list.item(index) is not None and
                        self.file_list.item(index).icon().isNull())
                    or (TransformManager._is_heavy_non_source(self.raw_images[index])
                        and not self._has_bounded_source_score(self.raw_images[index]))])
        if not indices:
            if not getattr(self, '_skip_redundant_sharpness_sync', False):
                TransformManager._update_sharpness_curve(self)
            return
        worker = (SourcePreviewWorker(self.raw_images, request, indices, selected_display=True)
                  if selected_index is not None else SourcePreviewWorker(self.raw_images, request, indices))
        workers[request] = worker
        def accept(key, index, identity, thumb):
            if (getattr(self, '_shutting_down', False) or key[0] != getattr(self, 'source_revision', 0)
                    or key[1] != id(self.raw_images) or not 0 <= index < len(self.raw_images)
                    or identity != id(self.raw_images[index])):
                return
            bounded_results = getattr(worker, 'bounded_results', None)
            if bounded_results and index in bounded_results:
                res_id, preview_img, score = bounded_results[index]
                if res_id == identity:
                    self._remember_bounded_source_preview(
                        self.raw_images[index], preview_img, score)
                    bounded_results[index] = (res_id, None, score)
            item = self.file_list.item(index)
            if item is not None and (getattr(self, 'linear_dng_metadata', None) is None or item.icon().isNull()):
                item.setIcon(QIcon(cv2_to_pixmap(thumb)))
            if (index == getattr(self, 'current_display_index', -1)
                    and index not in self.excluded_frames
                    and (selected_index is None or key[3] == getattr(self, '_source_display_key', None))
                    and self.stack_images[index] is None):
                self.update_source_view(index)
        def failed(key, message):
            if (key[0] == getattr(self, 'source_revision', 0)
                    and (selected_index is None or key[3] == getattr(self, '_source_display_key', None))):
                self.statusBar().showMessage(message)
        def finished():
            workers.pop(request, None)
            pending = getattr(self, '_source_preview_pending', None)
            self._source_preview_pending = None
            shutting_down = getattr(self, '_shutting_down', False)
            current = (getattr(self, 'source_revision', 0), id(self.raw_images))
            if not shutting_down and self.raw_images and request[:2] == current:
                bounded_results = getattr(worker, 'bounded_results', None)
                if bounded_results:
                    for idx, (identity, preview_img, score) in bounded_results.items():
                        if 0 <= idx < len(self.raw_images) and id(self.raw_images[idx]) == identity:
                            self._remember_bounded_source_preview(
                                self.raw_images[idx], preview_img, score)
                TransformManager._update_sharpness_curve(self)
            bounded_results = getattr(worker, 'bounded_results', None)
            if bounded_results:
                bounded_results.clear()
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
        worker.ready.connect(accept)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.start()

    def _release_source_regions(self, key):
        worker = getattr(self, '_source_decode_workers', {}).get(key)
        if worker is not None:
            worker.request_cancel()
        pending = getattr(self, '_source_region_pending', None)
        if pending is not None and pending[0] == key:
            self._source_region_pending = None
        if key == getattr(self, '_source_display_key', None):
            self._source_display_key = None

    def _request_source_region(self, key, request):
        """Resolve one selected original off-thread and upload only visible tiles."""
        if (getattr(self, '_shutting_down', False)
                or key != getattr(self, '_source_display_key', None)):
            return
        workers = self.__dict__.setdefault('_source_decode_workers', {})
        existing = workers.get(key)
        if existing is not None:
            existing.submit(request)
            return
        if workers:
            pending = getattr(self, '_source_region_pending', None)
            if pending is None or pending[0] != key:
                pending = self._source_region_pending = (key, {})
            pending[1][request[0]] = request
            for worker in workers.values():
                worker.request_cancel()
            return
        index = key[2]
        if not 0 <= index < len(self.raw_images) or id(self.raw_images[index]) != key[1]:
            return
        from core.source_previews import SourceRegionWorker
        from core.display_profiles import display_profile_for
        from utils import scalebar, watermark
        frame = self.raw_images[index]
        lin_meta = getattr(frame, 'linear_metadata', None) or self.linear_dng_metadata
        worker_icc = b""
        managed = bool(getattr(self, 'enable_ui_icc_preview', True))
        if lin_meta is None and managed:
            iccs = getattr(self, 'image_icc_profiles', ()) or ()
            worker_icc = iccs[index] if 0 <= index < len(iccs) else b""
        wm_cfg = watermark.export_cfg(self, target='source')
        wm_meta = watermark.context_exif_meta(self, target='source', frame_index=index) if wm_cfg else None
        worker = SourceRegionWorker(frame, key, labels=self.label_manager.snapshot(), index=index,
                                    scale_cfg=scalebar.export_cfg(self, target='source'),
                                    watermark_cfg=wm_cfg,
                                    watermark_meta=wm_meta,
                                    metadata=lin_meta,
                                    icc_profile=worker_icc,
                                    display_profile=display_profile_for(self) if managed else b'')
        workers[key] = worker
        def accept(decoded_key, region_request, image, rect):
            if (decoded_key != getattr(self, '_source_display_key', None)
                    or getattr(self, '_shutting_down', False) or image is None):
                return
            # ICC preview transform already ran off the UI thread inside SourceRegionWorker.
            self.lbl_source_img.set_source_region(
                cv2_to_pixmap(image, apply_icc=False),
                rect, source_key=decoded_key, request=region_request)
        def failed(decoded_key, message):
            if (decoded_key == getattr(self, '_source_display_key', None)
                    and not getattr(self, '_shutting_down', False)):
                self.lbl_source_img.set_source_region_failed(decoded_key)
                self.statusBar().showMessage(message)
        def finished():
            workers.pop(key, None)
            worker.deleteLater()
            pending = getattr(self, '_source_region_pending', None)
            self._source_region_pending = None
            if (pending is not None and pending[0] == getattr(self, '_source_display_key', None)
                    and not getattr(self, '_shutting_down', False)):
                for next_request in pending[1].values():
                    self._request_source_region(pending[0], next_request)
        worker.ready.connect(accept)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.submit(request)
        worker.start()

    def update_source_view(self, index):
        if not self.stack_images:
            return
        if index == -1:
            self.current_display_index = -1
            self._source_display_key = None
            self._source_region_pending = None
            self.lbl_source_img.clear()
            self.lbl_stack_info.setText("-- / --")
            self._sync_fusion_mask_frame(-1)
            self.source_manager.refresh_exposure_reference_badge()
            self.sharpness_curve.set_current(-1)
            return

        if 0 <= index < len(self.stack_images) and index not in self.excluded_frames:
            self.current_display_index = index
            self._sync_fusion_mask_frame(index)
            self.source_manager.refresh_exposure_reference_badge()
            frame = self.raw_images[index]
            generation = getattr(self, '_source_display_generation', 0) + 1
            self._source_display_generation = generation
            key = (getattr(self, 'source_revision', 0), id(frame), index, generation)
            self._source_display_key = key
            self._source_region_pending = None
            for pending_key, worker in getattr(self, '_source_decode_workers', {}).items():
                if pending_key != key:
                    worker.request_cancel()
            # Navigation state is independent of asynchronous RAW decoding.
            self.source_manager.sync_preview_position(index)
            self.sharpness_curve.set_current(index)
            from core.source_frames import preview_ready
            from core.image_loader import is_raw_source
            if (not preview_ready(frame) or
                    (not getattr(frame, 'preview_is_available', True) and is_raw_source(frame.path))):
                self.lbl_source_img.clear()
                self.lbl_source_img.setText(trans.t('msg_loading_stack'))
                self._start_source_previews(selected_index=index)
                return
            
            try:
                # 获取原始图片（或在启用“预览对齐效果”时获取对齐后的预览帧）并根据需要叠加标签
                aligned_pixmap = (
                    self._get_aligned_source_pixmap(index)
                    if getattr(self, '_show_aligned_active', False)
                    else None
                )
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
                if aligned_pixmap is not None:
                    self.lbl_source_img.set_display_pixmap(
                        display_pixmap,
                        source_size=(frame.shape[1], frame.shape[0]),
                        source_key=key,
                        source_pixmap=display_pixmap,
                    )
                else:
                    self.lbl_source_img.set_display_pixmap(
                        display_pixmap, source_size=(frame.shape[1], frame.shape[0]), source_key=key)
                
                # Keep the wipe view's left side following the current frame
                if self.wipe_active and self.chk_wipe_follow_left.isChecked():
                    self.slider_wipe_left.setValue(index)
                    self._update_wipe_images()
            except Exception as e:
                show_message_box(
                    self,
                    trans.t("msg_display_error_title"),
                    trans.t("msg_display_source_failed_text"),
                    f"Error: {str(e)}",
                    QMessageBox.Icon.Critical
                )
    
    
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
        """Return the geometric registration used by image processing."""
        code = self.combo_align.currentData()
        return "none" if code in ("none", CROP_ONLY_ALIGNMENT) else get_registration(code).id

    def set_fusion_method(self, code: str) -> None:
        if not getattr(self, '_restore_depth', 0):
            reason = desktop_fusion_lock_reason(self, code)
            if reason:
                raise ValueError(reason)
        elif code != 'none':
            get_fusion(code)
        index = self.combo_fusion.findData(code)
        if index < 0 and code != 'none' and fusion_is_legacy(code):
            from ui.algorithm_combo import retranslate_fusion_combo
            from ui.right_panel import label_recommended
            retranslate_fusion_combo(
                self.combo_fusion,
                none_label="radio_no_fusion",
                none_hint="radio_no_fusion_hint",
                window=self,
                include_current=code,
            )
            label_recommended(self.combo_fusion, FUSION_DEFAULT)
            if hasattr(self, 'refresh_method_availability'):
                self.refresh_method_availability()
            index = self.combo_fusion.findData(code)
        if index < 0:
            raise ValueError(f"Fusion method is not in the selector: {code}")
        if index == self.combo_fusion.currentIndex():
            return
        self.combo_fusion.setCurrentIndex(index)
        self._mark_project_setting_changed()

    def set_alignment_method(self, code: str) -> None:
        if (hasattr(self, 'experimental_features') and not experimental_enabled(self)
                and alignment_is_experimental(code) and not getattr(self, '_restore_depth', 0)):
            raise ValueError(trans.t('experimental_locked_hint'))
        if code not in ('none', CROP_ONLY_ALIGNMENT):
            get_registration(code)
        index = self.combo_align.findData(code)
        if index < 0:
            raise ValueError(f"Registration method is not in the selector: {code}")
        if not getattr(self, '_applying_alignment_default', False):
            self._alignment_choice_explicit = True
        if index == self.combo_align.currentIndex():
            return
        self.combo_align.setCurrentIndex(index)
        self._mark_project_setting_changed()

    def fusion_parameters_for(self, method: str, depth: bool = False) -> dict:
        if method == "none":
            return {}
        values = getattr(self, "_fusion_parameters_by_method", {}).get(method, {})
        if depth:
            defaults = fusion_defaults(method, depth=True)
            values = {key: value for key, value in values.items() if key in defaults}
        return resolve_fusion_parameters(method, values, depth=depth)

    def set_fusion_parameters(self, method: str, values: dict) -> None:
        if method == "none":
            if values:
                raise ValueError("Alignment-only output has no fusion parameters")
            return
        previous = self.fusion_parameters_for(method)
        memory = self.__dict__.setdefault("_fusion_parameters_by_method", {})
        memory[method] = resolve_fusion_parameters(method, {**memory.get(method, {}), **values})
        if (method == self.current_fusion_method()
                and self.fusion_parameter_panel.values() != memory[method]):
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
        memory[method] = desktop_registration_parameters(
            method, {**memory.get(method, {}), **values})
        if (method == self.current_alignment_method()
                and self.registration_parameter_panel.values() != memory[method]):
            self.refresh_registration_parameters()
        if memory[method] != previous:
            self._mark_project_setting_changed()
            invalidate = getattr(self, '_invalidate_aligned_preview', None)
            if callable(invalidate):
                invalidate(refresh=True)
        self.persist_settings()

    def _set_fusion_option_available(self, widget, available: bool,
                                     hint_key: str,
                                     include_label: bool = True) -> None:
        """Enable/disable a fusion-only option and refresh its full tooltip.

        The checkbox keeps its remembered value; disabling it says the current
        mode cannot consume that value instead of pretending it will.
        """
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
            target = 'ecc'
            self._applying_alignment_default = True
            try:
                self.set_alignment_method(target)
            finally:
                self._applying_alignment_default = False
        spec = None if method == "none" else get_fusion(method)
        specs = () if spec is None else spec.parameters
        self.fusion_parameter_panel.set_parameters(specs, self.fusion_parameters_for(method))
        self._sync_brightness_checkboxes(method)
        self._set_fusion_option_available(
            getattr(self, "chk_exposure_match", None), True, "chk_exposure_match_hint")
        no_fusion = spec is None
        self._set_fusion_option_available(
            getattr(self, "chk_base_correct", None), not no_fusion,
            "radio_no_fusion_hint" if no_fusion else "chk_base_correct_hint")
        self._set_fusion_option_available(
            getattr(self, "chk_sharpen_output", None), not no_fusion,
            "radio_no_fusion_hint" if no_fusion else "chk_sharpen_output_hint")
        # A model that reads the focus order must not expose a control that
        # silently does nothing; the checkbox keeps the global preference for
        # other methods but explains why it is unavailable here.
        reverse = getattr(self, "chk_reverse_order", None)
        locked = bool(spec is not None and spec.order_sensitive)
        if no_fusion:
            reverse_hint = "radio_no_fusion_hint"
        elif locked:
            reverse_hint = "chk_reverse_order_locked_hint"
        else:
            reverse_hint = "chk_reverse_order_hint"
        self._set_fusion_option_available(
            reverse, spec is not None and not locked, reverse_hint,
            include_label=False)
        manager = getattr(self, 'render_manager', None)
        if manager is not None and getattr(self, 'btn_render', None) is not None:
            manager.refresh_action_labels()

    def refresh_registration_parameters(self, *_args) -> None:
        method = self.current_alignment_method()
        specs = () if method == "none" else registration_parameter_specs(method)
        self.registration_parameter_panel.set_parameters(
            specs, self.registration_parameters_for(method), inline=method != 'openfocus')
        panel = getattr(self, 'right_panel_components', None)
        if panel is not None:
            crop_only = self.is_crop_only_selected()
            panel.method_group.setEnabled(not crop_only)
            panel.method_group.setToolTip(trans.t('action_center_crop_stack_hint') if crop_only else '')
            if crop_only and self.btn_preview_roi.isChecked():
                self.btn_preview_roi.setChecked(False)
            worker = getattr(self, 'roi_alignment_worker', None)
            self.btn_preview_roi.setEnabled(not crop_only and (worker is None or not worker.isRunning()))
            if crop_only and self._live_preview_dialog is not None:
                self._live_preview_dialog.close()
            self._sync_fusion_mask_frame(self.current_display_index)
            self._refresh_live_preview_availability()
            self._sync_alignment_preview_controls()
            self._sync_crop_only_actions()
        manager = getattr(self, 'render_manager', None)
        if manager is not None and getattr(self, 'btn_render', None) is not None:
            manager.refresh_action_labels()
        invalidate = getattr(self, '_invalidate_aligned_preview', None)
        if callable(invalidate):
            invalidate(refresh=True)
    
    def update_result_view(self, index):
        """更新Output区域显示的图像（用于配准结果或ROI模式下的对齐图像）"""
        # 如果ROI模式激活，显示对齐后的图像栈
        if getattr(self, 'roi_mode_active', False) and self.roi_aligned_images:
            self.output_manager.cancel_registration_preview()
            self._display_roi_aligned_image(index)
        else:
            self.output_manager.show_registration_result(index)

    # --- Wipe A/B compare ---

    def _bgr_to_pixmap(self, image) -> QPixmap:
        from core.source_frames import display_image
        return cv2_to_pixmap(display_image(image))

    def _wipe_right_record(self, image, target):
        return _resolve_wipe_right_record(self, image, target)

    def _wipe_pixmap(self, kind: str, index: int, image):
        """Pixmap for one side of the wipe, cached across slider steps.

        Both halves used to be re-converted from numpy on every step of
        either slider: 12 MP -> uint8 -> RGB -> pixmap is ~27 ms per side,
        so dragging one slider re-rendered the other side for nothing.
        The cache holds the source array itself, so its identity cannot be
        recycled by a later allocation while an entry is alive.

        The label revision and each output's scale-bar configuration are
        part of the cache key, so annotation edits invalidate both sides.
        """
        if image is None:
            return None
        cache = getattr(self, "_wipe_pix_cache", None)
        if cache is None:
            cache = self._wipe_pix_cache = {}
        record = None
        target = ("input" if kind == "left" else
                  "registered" if self._wipe_right_shows_registration() else "output")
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
        # Include the scaled-bar/watermark configuration in the key: without it
        # a cached pixmap kept showing an annotation after it was removed (or
        # kept hiding one after it was added), until the frame changed.
        scale_key = (None if scale_cfg is None
                     else tuple(sorted(scale_cfg.items())))
        watermark_key = (None if watermark_cfg is None
                         else tuple(sorted(watermark_cfg.items())))
        if target == "registered":
            metadata = (record.linear_dng_metadata if record is not None and record.kind == "aligned"
                        else getattr(self, "linear_dng_metadata", None))
        elif target == "output":
            metadata = getattr(record, "linear_dng_metadata", None)
            if record is None:
                preview_record = getattr(self, "_wipe_preview_record", None)
                if preview_record is not None and preview_record.image is image:
                    metadata = preview_record.linear_dng_metadata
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
            else:
                color_record = record or getattr(self, '_wipe_preview_record', None)
                if color_record is not None and color_record.image is image:
                    profile = color_record.icc_profile
        output_id = getattr(record, 'output_id', None)
        key = (target, index, baked, labeled, scale_key, label_revision, watermark_key, output_id, metadata)
        entry = cache.get(kind)
        if entry is not None and entry[0] is image and entry[1] == key:
            return entry[2]
        labels = None
        if labeled:
            overrides = ({'registered': getattr(record, 'aligned_frame_ids', ())}
                         if target == 'registered' and record is not None and record.kind == 'aligned'
                         else None)
            labels = self.label_manager.snapshot(frame_ids_override=overrides)
            if output_id is not None:
                labels._snapshot_output_id = output_id
        pixmap, native = _wipe_fit_pixmap(self, image, metadata, labels=labels, target=target,
                                          index=index, scale_cfg=scale_cfg,
                                          watermark_cfg=watermark_cfg, output_id=output_id,
                                          annotations_baked=baked, icc_profile=profile)
        cache[kind] = (image, key, pixmap, native)
        return pixmap

    def set_wipe_mode(self, enabled: bool) -> None:
        """Toggle the A/B wipe compare page of the result panel."""
        if not enabled:
            self.wipe_active = False
            self.wipe_bar.setVisible(False)
            self.view_stack.setCurrentIndex(0)
            self.wipe_widget.clear()
            self._wipe_source_cache = None
            self._wipe_pix_cache = {}
            return

        if getattr(self, 'roi_mode_active', False):
            self.btn_wipe.setChecked(False)
            return

        if self.fusion_result is None and not self.fusion_results and not self.registration_results:
            show_warning_box(self, trans.t("msg_warning"), trans.t("wipe_need_result"))
            self.btn_wipe.setChecked(False)
            return

        self.render_manager.dismiss_live_preview()
        self.wipe_active = True
        self._setup_wipe_sliders()
        self.wipe_bar.setVisible(True)
        self.view_stack.setCurrentIndex(1)
        self._update_wipe_images()

    def _setup_wipe_sliders(self) -> None:
        """Size the A/B frame sliders to the current stacks (follow checkboxes
        keep their state across renders)."""
        self._setup_wipe_left_slider()

        self.slider_wipe_right.blockSignals(True)
        # A registration-only render fills registration_results, not
        # fusion_results — size the slider to whatever B can actually show, or
        # both halves of the comparison go blank.
        self._wipe_right_count = len(self.fusion_results) or len(self.registration_results)
        self.slider_wipe_right.setRange(0, max(0, self._wipe_right_count - 1))
        self.slider_wipe_right.setEnabled(
            not self.chk_wipe_follow_right.isChecked() and self._wipe_right_count > 0)
        self.slider_wipe_right.blockSignals(False)

    def _setup_wipe_left_slider(self) -> None:
        record = self._wipe_record()
        context = record.context if record is not None else None
        frames = (record.aligned_source_frames if record is not None and record.kind == "aligned"
                  else context.frames if context is not None else ())
        self.slider_wipe_left.blockSignals(True)
        self.slider_wipe_left.setRange(0, max(0, len(frames) - 1))
        self.slider_wipe_left.setEnabled(
            bool(frames) and not self.chk_wipe_follow_left.isChecked())
        self.slider_wipe_left.blockSignals(False)

    def refresh_wipe_controls(self) -> None:
        """Re-range the wipe sliders after the stacks changed (new render,
        frames appended/deleted), keeping the user's positions where valid."""
        self._setup_wipe_sliders()
        self._update_wipe_images()

    def _on_wipe_follow_left_toggled(self, checked: bool) -> None:
        self._setup_wipe_left_slider()
        if checked and 0 <= self.current_display_index:
            self.slider_wipe_left.setValue(self.current_display_index)
        if self.wipe_active:
            self._update_wipe_images()

    def _on_wipe_left_slider_changed(self, value: int) -> None:
        if not self.wipe_active:
            return
        self.lbl_wipe_left_index.setText(trans.t("wipe_frame_fmt").format(value + 1))
        self._update_wipe_images()

    def _on_wipe_follow_right_toggled(self, checked: bool) -> None:
        self.slider_wipe_right.setEnabled(
            not checked and getattr(self, "_wipe_right_count", 0) > 0)
        if self.wipe_active:
            self._update_wipe_images()

    def _on_wipe_right_slider_changed(self, value: int) -> None:
        if not self.wipe_active:
            return
        self.lbl_wipe_right_index.setText(trans.t("wipe_result_fmt").format(value + 1))
        self._update_wipe_images()

    def _wipe_record(self):
        image = self._wipe_right_image()
        if image is None:
            return None
        preview = getattr(self, "_wipe_preview_record", None)
        if preview is not None and preview.image is image:
            return preview
        row = (self.output_list.currentRow() if self.chk_wipe_follow_right.isChecked()
               else self.slider_wipe_right.value())
        record = self.output_manager.record_for_row(row)
        if (record is not None and record.kind == "aligned"
                and any(frame is image for frame in record.aligned_frames)):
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
            indices = (record.aligned_source_indices if record.kind == "aligned"
                       else context.source_indices)
            if self.current_display_index in indices:
                return indices.index(self.current_display_index)
            return 0
        return min(self.slider_wipe_left.value(), len(frames) - 1)

    def _wipe_left_frame(self):
        record = self._wipe_record()
        context = record.context if record is not None else None
        index = self._wipe_left_index()
        if index < 0:
            return None
        if record.kind == "aligned":
            from core.render_context import SourceFrame
            return SourceFrame(str(index), "", record.aligned_source_frames[index])
        frame = context.frames[index]
        image = self._wipe_right_image()
        if (image is None or image.shape[:2] != (context.height, context.width)
                or frame.offset_x < 0 or frame.offset_y < 0
                or frame.offset_x + frame.width > context.width
                or frame.offset_y + frame.height > context.height):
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
        """Raw B-side frame; labels and bit-depth conversion happen once, in
        _wipe_pixmap, so the result can be cached by identity."""
        if self.chk_wipe_follow_right.isChecked():
            # The most recent render
            if self.fusion_result is not None:
                return self.fusion_result
            if self.registration_results:
                return self.registration_results[self._wipe_right_index()]
            return None
        index = self.slider_wipe_right.value()
        if self.fusion_results:
            record = self.output_manager.record_for_row(index)
            if record is not None and record.kind == "aligned":
                frames = record.aligned_frames
                frame_index = max(0, min(self.current_result_index, len(frames) - 1))
                return frames[frame_index] if frames else None
            return self.fusion_results[index] if 0 <= index < len(self.fusion_results) else None
        if 0 <= index < len(self.registration_results):
            return self.registration_results[index]
        return None

    def _wipe_right_shows_registration(self) -> bool:
        """True when B shows a registration result."""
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
            self.chk_wipe_follow_left.blockSignals(True)
            self.chk_wipe_follow_left.setChecked(False)
            self.chk_wipe_follow_left.blockSignals(False)
            self.slider_wipe_left.setValue(0)
            self._setup_wipe_left_slider()
        right_image = self._wipe_right_image()
        frame = self._wipe_left_frame()
        left_idx = self._wipe_left_index()
        # Current annotations are safe only on the identical, uncropped
        # source array at the same stack revision and source index.
        source_index = (context.source_indices[left_idx]
                        if context is not None and 0 <= left_idx < len(context.source_indices)
                        else -1)
        annotate_source = (frame is not None and not stale and record.kind != "aligned"
                           and frame.offset_x == 0 and frame.offset_y == 0
                           and 0 <= source_index < len(self.raw_images)
                           and self.raw_images[source_index] is frame.image)
        if not annotate_source:
            getattr(self, '_wipe_pix_cache', {}).pop('left', None)
        cached = getattr(self, "_wipe_source_cache", None)
        left_native = None
        metadata = (getattr(record, 'linear_dng_metadata', None) or
                    (getattr(frame.image, 'linear_metadata', None) if frame is not None else None))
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
            # B is the latest render; in a registration-only session that is an
            # aligned frame, so do not label it "Fusion Result".
            right_title = (trans.t("wipe_opt_registered")
                           if self._wipe_right_shows_registration()
                           else trans.t("wipe_opt_result"))
        else:
            right_title = trans.t("wipe_result_fmt").format(self.slider_wipe_right.value() + 1)
        record = self._wipe_record()
        independent = bool(frame is not None and record is not None and record.kind == "aligned")
        notices = []
        if frame is None:
            notices.append(trans.t("wipe_source_unavailable"))
        else:
            if stale:
                notices.append(trans.t("wipe_source_historical"))
            if independent:
                notices.append(trans.t("wipe_alignment_independent"))
        notice = "\n".join(notices)
        self.wipe_widget.set_images(
            left_pix, right_pix, f"A: {left_title}", f"B: {right_title}",
            left_offset=(frame.offset_x, frame.offset_y) if frame is not None else (0, 0),
            left_size=(frame.width, frame.height) if frame is not None else None,
            right_size=(right_image.shape[1], right_image.shape[0]) if right_image is not None else None,
            independent=independent, notice=notice,
            left_native=left_native, right_native=right_native)

        # Keep the index labels in sync with whatever is being shown
        self.lbl_wipe_left_index.setText(left_title)
        self.lbl_wipe_right_index.setText(right_title)

    
    # --- 文件加载功能 ---
    
    def open_folder_dialog(self):
        """打开文件夹选择对话框"""
        self.source_manager.prompt_and_load_stack()
    
    def open_video_dialog(self):
        """打开视频文件选择对话框"""
        self.source_manager.prompt_and_load_video()
    
    def _start_account_load(self) -> None:
        """Restore the local session without blocking the UI or contacting the service."""
        from dialogs.account import _AccountJob
        from utils.account_client import AccountClient
        job = _AccountJob(lambda _started: AccountClient(), self)
        self._account_load_job = job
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
                    from utils.logging_setup import get_logger
                    get_logger(__name__).warning('Could not restore automatic reporting: %s', type(exc).__name__)
                    self.statusBar().showMessage(trans.t('report_cleanup_failed'), 5000)
        if not getattr(self, '_shutting_down', False):
            if should_verify:
                self._start_account_session_verify(client)
            self.account_session_loaded.emit(getattr(self, '_account_client', None), error)
            self._refresh_account_action()

    def _start_account_session_verify(self, client) -> None:
        """Asynchronously verify a restored local session via /v1/me off the UI thread.

        Runs even when Community is disabled so revoked or device-evicted sessions
        are cleared promptly without blocking startup. Transient network or 5xx
        errors preserve the cached offline session.
        """
        if (getattr(self, '_shutting_down', False)
                or client is None
                or not hasattr(client, 'is_signed_in')
                or not client.is_signed_in()
                or not callable(getattr(client, 'me', None))):
            return
        import threading
        initial_generation = getattr(client, '_generation', None)

        def _is_invalid_session(exc) -> bool:
            return (
                getattr(exc, 'status', None) == 401
                or getattr(exc, 'category', None) in (
                    'account_disabled', 'invalid_token', 'token_revoked', 'session_revoked'
                )
            )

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
                    if (client.is_signed_in()
                            and not getattr(client, 'logout_cleanup_pending', False)
                            and getattr(client, '_generation', None) == initial_generation):
                        try:
                            if callable(getattr(client, 'clear_local_session', None)):
                                client.clear_local_session()
                            elif (getattr(client, 'store', None) is not None
                                  and callable(getattr(client.store, 'clear', None))):
                                client.store.clear()
                        except (AccountError, OSError) as clear_exc:
                            from utils.logging_setup import get_logger
                            get_logger(__name__).debug(
                                'startup local session clear failed: %s',
                                type(clear_exc).__name__,
                            )
                elif exc.status in (401, 403) and not client.is_signed_in():
                    invalidated = True
                else:
                    from utils.logging_setup import get_logger
                    get_logger(__name__).debug(
                        'startup account session verification skipped (%s, status=%s)',
                        exc.category,
                        exc.status,
                    )
            except Exception as exc:
                from utils.logging_setup import get_logger
                get_logger(__name__).debug(
                    'startup account session verification failed: %s',
                    type(exc).__name__,
                )
            if not getattr(self, '_shutting_down', False):
                try:
                    self._account_session_verified.emit(client, invalidated)
                except RuntimeError:
                    pass

        thread = threading.Thread(target=_worker, daemon=True, name='openfocus-account-verify')
        self._account_verify_thread = thread
        thread.start()

    def _on_account_session_verified(self, client, _invalidated: bool) -> None:
        thread = getattr(self, '_account_verify_thread', None)
        if thread is not None and not thread.is_alive():
            self._account_verify_thread = None
        if getattr(self, '_shutting_down', False):
            return
        if getattr(self, '_account_client', None) is not client:
            return
        self._refresh_account_action()
        self.account_session_changed.emit(client)
        self._desktop_access.check_soon()

    def _refresh_account_action(self) -> None:
        client = getattr(self, '_account_client', None)
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            gallery.sync_account_session(client)
        action = getattr(self, 'ui_objs', {}).get('action_account')
        if action is None:
            return
        if client is not None and getattr(client, 'logout_cleanup_pending', False):
            text = trans.t('account_cleanup_pending')
        elif client is not None and client.is_signed_in():
            self._desktop_access.remember_account()
            user = client.current_user() or {}
            email = user.get('email') or user.get('name') or trans.t('account_title')
            text = trans.t('account_signed_in').format(email=email)
        elif getattr(self, '_account_load_job', None) is not None:
            text = trans.t('account_checking')
        else:
            text = trans.t('account_heading')
        from PyQt6.QtGui import QFontMetrics
        action.setToolTip(text)
        action.setText(QFontMetrics(action.font()).elidedText(
            text, Qt.TextElideMode.ElideRight, 360).replace('&', '&&'))

    def _require_account(self) -> bool:
        """Restore the local account before admitting a signed-in user or guest."""
        from PyQt6.QtCore import QEventLoop, QTimer

        # The local restore normally completes while the workspace is being
        # built. Deliver its queued result before creating a sign-in dialog.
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
        """Manage sign-in without leaving an active trial."""
        self._desktop_access.manage_account()

    def open_account_center(self, initial_tab: int = 0):
        """Open the Account Center dialog (0: My Account, 1: Message Box)."""
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            return gallery.open_account_center(initial_tab=initial_tab)
        return None

    def open_gallery_hub(self, initial_tab: int = 0):
        """Open the 4-Tab OpenFocus Gallery Hub dialog."""
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            return gallery.open_gallery_hub(initial_tab=initial_tab)
        return None

    def open_gallery_downloads(self):
        """Open the local Gallery downloads directory in the OS file manager."""
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            return gallery.open_downloads_folder()
        return None

    @property
    def gallery_showcase_page(self):
        """Return the standalone Gallery Showcase widget when created."""
        gallery = getattr(self, 'gallery_controller', None)
        return gallery.showcase if gallery is not None else None

    def open_gallery_showcase(self):
        """Open the standalone OpenFocus Gallery Showcase window."""
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            return gallery.show_gallery_showcase(force=True)
        return None

    def open_gallery_screensaver(self):
        """Launch the Fullscreen Always-on-Top Gallery Screensaver."""
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            return gallery.open_screensaver()
        return None

    def apply_community_feature_state(self, *, start_remote: bool = True) -> bool:
        """Apply live Community menu visibility and GalleryController lifecycle state."""
        from core.developer_options import is_community_enabled
        from ui.menus import apply_community_menu_visibility

        enabled = is_community_enabled()
        apply_community_menu_visibility(self, enabled)
        start_timer = getattr(self, "_gallery_start_timer", None)
        if not enabled and start_timer is not None and start_timer.isActive():
            start_timer.stop()
        gallery = getattr(self, "gallery_controller", None)
        if gallery is not None:
            gallery.set_community_enabled(enabled, start_remote=start_remote)
        return enabled

    def _start_developer_grant_revalidation(self) -> None:
        """Background-revalidate any saved developer grant without blocking the UI thread."""
        if getattr(self, "_shutting_down", False):
            return
        from core.developer_options import load_developer_grant, revalidate_saved_developer_grant

        if load_developer_grant() is None:
            return

        import threading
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
        client = getattr(self, "_account_client", None)
        if client is not None:
            self.account_session_changed.emit(client)
        if result is not None and getattr(result, "revoked", False):
            self.apply_community_feature_state(start_remote=False)

    def show_feedback_dialog(self) -> None:
        """Report a bug or suggestion, with the session log attached."""
        from dialogs.feedback import FeedbackDialog
        dialog = FeedbackDialog(self)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    def display_fusion_result(self):
        """显示融合结果到右侧预览区"""
        self.output_manager.show_fusion_result()
    
    # --- 拖放功能 ---
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """拖动进入事件"""
        if self.source_manager.can_accept_drag(event):
            event.acceptProposedAction()
            return
        event.ignore()
    
    def dropEvent(self, event: QDropEvent):
        """拖放事件"""
        self.source_manager.handle_drop_event(event)
    
    def on_splitter_moved(self, pos, index):
        """分割器移动时重新缩放图像"""
        # The image labels re-fit themselves in resizeEvent from the pixmaps
        # they already hold; rebuilding those pixmaps from the numpy stack
        # here cost 55-165 ms per event while dragging the splitter.
        self._refresh_image_views()

    def resizeEvent(self, event):
        """窗口大小改变时重新缩放图像"""
        super().resizeEvent(event)
        self._refresh_image_views()

    def _refresh_image_views(self) -> None:
        """Repaint the image panels after a size change.

        MagnifierLabel (and WipeCompareWidget) recompute their fit, zoom and
        pan from the pixmap they already hold whenever they are resized, so
        a repaint is all that is needed — re-running the numpy -> uint8 ->
        pixmap pipeline here re-uploaded a 12 MP frame per resize event
        (measured 165 ms/event while dragging the window edge).
        """
        for label in (getattr(self, "lbl_source_img", None),
                      getattr(self, "lbl_result_img", None)):
            if label is not None and label.isVisible():
                label.update()
        wipe = getattr(self, "wipe_widget", None)
        if wipe is not None and self.wipe_active:
            wipe.update()

    def capture_roi_selection(self):
        """Capture the project ROI without retaining aligned frames or previews."""
        if not getattr(self, 'roi_mode_active', False):
            return (getattr(self, '_roi_align_restore', None)
                    or getattr(self, '_roi_restore_waiting', None) or {"active": False})
        height, width = self.roi_aligned_images[0].shape[:2]
        rect = self.lbl_result_img.get_roi_rect()
        return {"active": True, "size": [width, height],
                "rect": list(map(int, rect.getRect())) if rect is not None else None}

    def restore_roi_selection(self, selection):
        """Re-enter the normal aligned ROI workflow for a loaded or undone stack."""
        if self.is_crop_only_selected() or len(self.included_indices()) < 2:
            return
        if self.roi_alignment_worker is not None:
            # Let the previous stack's cancelled worker release its native operation.
            self._roi_restore_waiting = selection
            return
        with QSignalBlocker(self.btn_preview_roi):
            self.btn_preview_roi.setChecked(True)
        self.toggle_roi_mode(True, restored_roi=selection)

    def _on_roi_rectangle_changed(self, *_args):
        if self.lbl_result_img.roi_mode:
            self._mark_project_setting_changed()

    def _activate_roi_selection(self, selection=None):
        from PyQt6.QtCore import QRectF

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
        """Build the on-demand context menu for editing ROI coordinates."""
        lbl_result = getattr(self, "lbl_result_img", None)
        if (
            lbl_result is None
            or not getattr(self, "roi_mode_active", False)
            or not getattr(lbl_result, "roi_mode", False)
            or not getattr(self, "roi_aligned_images", None)
        ):
            return None
        from PyQt6.QtWidgets import QMenu

        menu = QMenu(lbl_result)
        menu.setObjectName("roi_canvas_context_menu")
        menu.setProperty("controlId", "roi_canvas_context_menu")
        edit_action = menu.addAction(trans.t("action_edit_roi_coordinates"))
        edit_action.setObjectName("action_edit_roi_coordinates")
        edit_action.setEnabled(not self.render_manager.is_pipeline_busy())
        edit_action.triggered.connect(self.show_roi_coordinates_dialog)
        return menu

    def _show_result_canvas_context_menu(self, position):
        """Dispatch right-click on the result canvas to ROI or output actions."""
        lbl_result = getattr(self, "lbl_result_img", None)
        if lbl_result is None:
            return None
        if getattr(lbl_result, "roi_mode", False):
            menu = self.build_roi_context_menu()
            if menu is None:
                return None
            try:
                menu.exec(lbl_result.mapToGlobal(position))
            finally:
                menu.deleteLater()
            return menu
        return self.output_manager.show_result_canvas_context_menu(position)

    def show_roi_coordinates_dialog(self) -> bool:
        """Edit the active ROI rectangle numerically on demand."""
        lbl_result = getattr(self, "lbl_result_img", None)
        roi_frames = getattr(self, "roi_aligned_images", None)
        if (
            lbl_result is None
            or not getattr(self, "roi_mode_active", False)
            or not getattr(lbl_result, "roi_mode", False)
            or not roi_frames
            or self.render_manager.is_pipeline_busy()
        ):
            return False
        from ui.image_panels import ROICoordinatesDialog

        height, width = roi_frames[0].shape[:2]
        dialog = ROICoordinatesDialog(
            width, height, lbl_result.get_roi_rect(), parent=self
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            if (
                not getattr(self, "roi_mode_active", False)
                or not getattr(lbl_result, "roi_mode", False)
                or self.roi_aligned_images is not roi_frames
                or self.render_manager.is_pipeline_busy()
            ):
                return False
            rect = dialog.roi_rect()
        finally:
            dialog.deleteLater()
        lbl_result.set_roi_rect(rect, edited=True)
        return True

    def toggle_roi_mode(self, enabled: bool, *, restored_roi=None):
        """Select an ROI on frames prepared with the current alignment settings."""
        if enabled:
            worker = getattr(self, "roi_alignment_worker", None)
            if worker is not None:
                return
            images, names, indices = self.effective_stack()
            if len(images) < 2:
                show_warning_box(self, trans.t("msg_warning"), trans.t("roi_need_images"))
                self.btn_preview_roi.blockSignals(True)
                self.btn_preview_roi.setChecked(False)
                self.btn_preview_roi.blockSignals(False)
                return
            self.btn_fusion_mask.setChecked(False)
            alignment_method = self.current_alignment_method()
            alignment_key = self.render_manager._alignment_key(indices)

            self.render_manager.dismiss_live_preview()
            # ROI 模式占用结果面板，进入前退出 wipe 对比
            if getattr(self, 'wipe_active', False):
                self.btn_wipe.setChecked(False)
            
            # 检查是否可以复用已有的对齐图像
            can_reuse = (
                bool(self.roi_aligned_images) and
                getattr(self, "roi_included_indices", ()) == tuple(indices) and
                getattr(self, "roi_source_revision", -1) == getattr(self, "source_revision", 0) and
                getattr(self, "roi_alignment_key", None) == alignment_key
            )
            
            if can_reuse:
                self._activate_roi_selection(restored_roi)
                return
            
            # 需要重新对齐，禁用按钮，显示处理中状态
            self.btn_preview_roi.setEnabled(False)
            self.btn_preview_roi.setText(trans.t("roi_aligning"))
            
            # Prepare the selected alignment on a background thread.
            # Snapshot the list (mid-run frame deletes mutate the live list)
            # and capture the stack identity so a stale result — finished
            # after the user loaded/rotated/deleted — is discarded instead
            # of being published for the wrong stack.
            self._roi_align_snapshot = list(images)
            self._roi_align_restore = restored_roi
            self._roi_align_context = (getattr(self, "source_revision", 0),
                                       tuple(indices), tuple(names), alignment_key)
            self._roi_frame_ids = tuple(self.label_manager.frame_ids("input")[i]
                                        for i in indices)
            if alignment_method == 'none' and not self.auto_defect_repair:
                self.roi_alignment_worker = None
                self._on_roi_alignment_finished(list(images), 0.0)
                return
            self.roi_alignment_worker = _get_roi_alignment_worker()(
                self._roi_align_snapshot,
                reg_downscale_width=self.reg_downscale_width,
                thread_count=self.thread_count,
                resource_preference=self.resource_preference,
                alignment=alignment_method,
                registration_parameters=self.registration_parameters_for(alignment_method),
                exposure_match=self.brightness_option_for('exposure_match'),
                auto_defect_repair=self.auto_defect_repair,
                use_gpu=self.use_gpu,
                reverse_registration=alignment_key[-1] == 'reverse-registration-v1',
                alignment_roi=getattr(self, 'alignment_roi', None),
            )
            self.roi_alignment_worker.finished_signal.connect(self._on_roi_alignment_finished)
            self.roi_alignment_worker.error_signal.connect(self._on_roi_alignment_error)
            worker = self.roi_alignment_worker
            worker.finished.connect(lambda w=worker: self._release_roi_worker(w))
            self.roi_alignment_worker.start()
        else:
            self._roi_restore_waiting = None
            self._roi_align_restore = None
            if self.roi_mode_active:
                self._mark_project_setting_changed()
            worker = getattr(self, "roi_alignment_worker", None)
            if worker is not None and worker.isRunning():
                worker.cancel()
            key = getattr(self, '_roi_display_key', None)
            if key is not None:
                self._release_roi_regions(key)
            # 退出ROI模式
            self.roi_mode_active = False
            if hasattr(self, 'lbl_result_img'):
                self.lbl_result_img.roi_mode = False
            # 恢复右侧面板显示
            if self.fusion_result is not None:
                self.output_manager.show_fusion_result()
            elif self.registration_results:
                self.output_manager.show_registration_result(self.current_result_index)
            else:
                self.lbl_result_img.clear()
                self.lbl_result_img.setText(trans.t("result_hint"))
                self.lbl_result_info.setText("")
                self.result_control_bar.setVisible(False)
            # 清理ROI对齐图像
            self.roi_aligned_images = []
            self.roi_defect_repair = None

    def _on_roi_alignment_finished(self, aligned_images, alignment_time):
        """ROI配准完成的回调"""
        # The snapshot only fed the worker; holding it after the run kept a
        # replaced stack's raw frames alive.
        snapshot_count = len(getattr(self, "_roi_align_snapshot", None) or ())
        self._roi_align_snapshot = []
        selection, self._roi_align_restore = getattr(self, '_roi_align_restore', None), None
        # Discard a result when the source or alignment settings changed.
        _images, names, indices = self.effective_stack()
        context_now = (getattr(self, "source_revision", 0), tuple(indices), tuple(names),
                       self.render_manager._alignment_key(indices))
        invalid_restore = (selection is not None and (not aligned_images
                           or list(aligned_images[0].shape[:2][::-1]) != selection['size']))
        if (context_now != getattr(self, "_roi_align_context", None)
                or getattr(self.roi_alignment_worker, "_cancelled", False) or invalid_restore):
            self.btn_preview_roi.setEnabled(not self.is_crop_only_selected())
            self.btn_preview_roi.setText(trans.t("btn_roi"))
            with QSignalBlocker(self.btn_preview_roi):
                self.btn_preview_roi.setChecked(False)
            if not invalid_restore and selection is None:
                self._show_status_message(trans.t("msg_render_cancelled"), 4000)
            return

        self.roi_aligned_images = aligned_images
        self.roi_registration_details = getattr(self.roi_alignment_worker, 'registration_details', None)
        self.roi_defect_repair = getattr(self.roi_alignment_worker, 'defect_repair', None)
        self.roi_aligned_raw_count = snapshot_count  # 对齐时快照的帧数
        self.roi_source_revision = context_now[0]
        self.roi_reg_downscale_width = self.reg_downscale_width
        self.roi_alignment_key = context_now[3]
        self.roi_included_indices = tuple(indices)
        self.roi_frame_ids = self._roi_frame_ids
        self.roi_filenames = list(names)
        # 恢复按钮状态
        self.btn_preview_roi.setEnabled(not self.is_crop_only_selected())
        self.btn_preview_roi.setText(trans.t("btn_roi"))
        
        if aligned_images:
            self._activate_roi_selection(selection)
            if selection is None and self.current_alignment_method() != 'none':
                show_message_box(
                    self,
                    trans.t("roi_ready_title"),
                    trans.t("roi_ready_msg"),
                    trans.t("roi_ready_detail").format(alignment_time),
                    QMessageBox.Icon.Information
                )
        

    def _on_roi_alignment_error(self, error_message):
        """ROI配准错误的回调"""
        self._roi_align_snapshot = []
        selection, self._roi_align_restore = self._roi_align_restore, None
        self.btn_preview_roi.setEnabled(not self.is_crop_only_selected())
        self.btn_preview_roi.setText(trans.t("btn_roi"))
        self.btn_preview_roi.blockSignals(True)
        self.btn_preview_roi.setChecked(False)
        self.btn_preview_roi.blockSignals(False)
        if self._roi_align_context is None:
            return
        if selection is not None:
            self._show_status_message(trans.t("roi_align_failed"), 5000)
            return
        if error_message.startswith("CANCELLED"):
            self._show_status_message(trans.t("msg_render_cancelled"), 4000)
            return
        
        show_error_box(
            self,
            trans.t("msg_error"),
            trans.t("roi_align_failed"),
            error_message
        )
        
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
        # Preview, viewport and loupe each own one active/retiring slot across
        # all frame generations, with only their latest request pending.
        slot = request[0]
        if slot in workers:
            worker = workers[slot]
            worker.next_request = (key, request)
            if worker.key != key:
                worker.request_cancel()
            return
        from core.workers import ROIFramePreviewWorker
        frame = self.roi_aligned_images[key[3]]
        worker = ROIFramePreviewWorker(frame, key, request,
            metadata=getattr(frame, 'linear_metadata', None) or self.linear_dng_metadata)
        workers[slot] = worker

        def accept(decoded_key, completed_request, image, rect):
            if (decoded_key != getattr(self, '_roi_display_key', None) or image is None
                    or worker.next_request is not None or not self.roi_mode_active
                    or getattr(self, '_shutting_down', False)):
                return
            if completed_request[0] == 'preview':
                self.lbl_result_img.set_display_pixmap(cv2_to_pixmap(image),
                    source_size=(frame.shape[1], frame.shape[0]), source_key=key)
            else:
                self.lbl_result_img.set_source_region(cv2_to_pixmap(image), rect,
                    source_key=key, request=completed_request)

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

        worker.ready.connect(accept)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.start()

    def _display_roi_aligned_image(self, index: int):
        """Display bounded background pixels in the aligned source coordinates."""
        if not self.roi_aligned_images or not 0 <= index < len(self.roi_aligned_images):
            return
        frame = self.roi_aligned_images[index]
        if not getattr(self, '_roi_regions_connected', False):
            self.lbl_result_img.sourceRegionRequested.connect(self._request_roi_region)
            self.lbl_result_img.sourceRegionsReleased.connect(self._release_roi_regions)
            self._roi_regions_connected = True
        previous_key = getattr(self, '_roi_display_key', None)
        if previous_key is not None:
            self._release_roi_regions(previous_key)
        self.lbl_result_img.clear()
        self._roi_display_serial = getattr(self, '_roi_display_serial', 0) + 1
        key = ('roi', getattr(self, 'source_revision', 0), id(self.roi_aligned_images),
               index, id(frame), self._roi_display_serial)
        self._roi_display_key = key
        self._request_roi_region(key, ('preview', 0, (0, 0, frame.shape[1], frame.shape[0]), (766, 766)))
        self.lbl_result_info.setText(f'{index + 1} / {len(self.roi_aligned_images)}')
        self.result_slider.setVisible(True)
        self.result_control_bar.setVisible(True)

    def _on_roi_mode_exit_requested(self):
        """处理ROI模式退出请求（点击X按钮或右键点击非ROI区域）"""
        if self.roi_mode_active:
            # 取消ROI按钮的选中状态，这会触发toggle_roi_mode(False)
            self.btn_preview_roi.setChecked(False)

    # --- Alignment Detection Area (#14) & Pre-Render Alignment Preview (#13) ---

    def _sync_fusion_mask_frame(self, index):
        editor = getattr(self, 'fusion_mask_editor', None)
        if editor is None:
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
        if strokes:
            self.fusion_masks[row] = strokes
        else:
            self.fusion_masks.pop(row, None)
        self._sync_fusion_mask_frame(self.current_display_index)
        self._mark_project_dirty()

    def _commit_fusion_mask(self, row, strokes):
        if row != self.current_display_index or not 0 <= row < len(self.raw_images):
            return
        previous = self.fusion_masks.get(row, ())
        if previous == strokes:
            return
        self._undo_stack.append({'fusion_mask_edit': (row, previous)})
        if len(self._undo_stack) > self.UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._set_fusion_mask(row, strokes)
        self._refresh_undo_actions()

    def _sync_alignment_preview_controls(self) -> None:
        has_multi = len(getattr(self, 'raw_images', ()) or ()) >= 2
        has_roi = getattr(self, 'alignment_roi', None) is not None
        crop_only = self.is_crop_only_selected()
        for btn_name in ('btn_align_area', 'btn_reg_align_area', 'btn_show_aligned'):
            btn = getattr(self, btn_name, None)
            if btn is not None:
                btn.setEnabled(has_multi and not crop_only)
        if crop_only:
            self.toggle_alignment_area_mode(False)
            if getattr(self, '_show_aligned_active', False):
                self.btn_show_aligned.setChecked(False)
        if not has_multi:
            if getattr(self, '_show_aligned_active', False):
                self._show_aligned_active = False
                btn = getattr(self, 'btn_show_aligned', None)
                if btn is not None:
                    with QSignalBlocker(btn):
                        btn.setChecked(False)
                    btn.setText(trans.t('btn_show_aligned'))
                self._cancel_aligned_preview_worker()
            self._aligned_preview_cache = None
            self._aligned_preview_pixmaps = {}
            if getattr(self, 'alignment_roi', None) is not None or (
                hasattr(self, 'lbl_source_img') and getattr(self.lbl_source_img, 'align_roi_mode', False)
            ):
                self.toggle_alignment_area_mode(False)
                self.clear_alignment_roi(refresh=False)
        clear_bar = getattr(self, 'btn_clear_align_area', None)
        if clear_bar is not None:
            clear_bar.setVisible(has_roi and not crop_only)
        clear_panel = getattr(self, 'btn_reg_clear_align_area', None)
        if clear_panel is not None:
            clear_panel.setEnabled(has_roi and not crop_only)
        self._update_source_title_text()

    def _update_source_title_text(self) -> None:
        lbl = getattr(self, 'lbl_source_title', None)
        if lbl is None:
            return
        base = trans.t('panel_source_stack')
        if getattr(self, '_show_aligned_active', False):
            lbl.setText(f"{base} · {trans.t('source_aligned_badge')}")
        else:
            lbl.setText(base)

    def toggle_alignment_area_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and len(getattr(self, 'raw_images', ()) or ()) < 2:
            enabled = False
        if enabled and hasattr(self, 'btn_fusion_mask'):
            self.btn_fusion_mask.setChecked(False)
        for btn_name in ('btn_align_area', 'btn_reg_align_area'):
            btn = getattr(self, btn_name, None)
            if btn is not None and btn.isChecked() != enabled:
                with QSignalBlocker(btn):
                    btn.setChecked(enabled)
        if hasattr(self, 'lbl_source_img'):
            self.lbl_source_img.align_roi_mode = enabled

    def _on_alignment_area_mode_exit_requested(self) -> None:
        self.toggle_alignment_area_mode(False)

    def set_alignment_roi(self, roi) -> None:
        from PyQt6.QtCore import QRectF
        if roi is None:
            self.clear_alignment_roi(refresh=True)
            return
        rx, ry, rw, rh = (int(round(v)) for v in roi)
        if self.raw_images:
            from utils.validators import intersect_roi
            h, w = self.raw_images[0].shape[:2]
            # Keep only the part on the image, as the render ROI does.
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
        params = self.registration_parameters_for(method)
        return (
            getattr(self, 'source_revision', 0),
            tuple(included),
            method,
            tuple(sorted(params.items())),
            getattr(self, 'alignment_roi', None),
        )

    def _cancel_aligned_preview_worker(self) -> None:
        timer = getattr(self, '_aligned_preview_timer', None)
        if timer is not None:
            timer.stop()
        worker = getattr(self, '_aligned_preview_worker', None)
        if worker is not None:
            worker.cancel()

    def _on_cached_alignment_updated(self) -> None:
        self._aligned_preview_pixmaps = {}
        if getattr(self, '_show_aligned_active', False) and self.stack_images:
            self._cancel_aligned_preview_worker()
            btn = getattr(self, 'btn_show_aligned', None)
            if btn is not None:
                btn.setText(trans.t('btn_show_aligned'))
            self.update_source_view(self.current_display_index)

    def _invalidate_aligned_preview(self, *, refresh: bool = False) -> None:
        self._cancel_aligned_preview_worker()
        self._aligned_preview_cache = None
        self._aligned_preview_pixmaps = {}
        if not getattr(self, '_show_aligned_active', False):
            return
        if not refresh or len(getattr(self, 'raw_images', ()) or ()) < 2:
            return
        # Debounce rapid parameter/box drags before starting background proxy alignment.
        timer = getattr(self, '_aligned_preview_timer', None)
        if timer is None:
            from PyQt6.QtCore import QTimer
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(120)
            timer.timeout.connect(self._ensure_aligned_preview)
            self._aligned_preview_timer = timer
        timer.start()

    def toggle_show_aligned(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and len(getattr(self, 'raw_images', ()) or ()) < 2:
            btn = getattr(self, 'btn_show_aligned', None)
            if btn is not None:
                with QSignalBlocker(btn):
                    btn.setChecked(False)
            self._show_aligned_active = False
            self._update_source_title_text()
            return
        if enabled and hasattr(self, 'btn_fusion_mask'):
            self.btn_fusion_mask.setChecked(False)
        self._show_aligned_active = enabled
        self._update_source_title_text()
        if not enabled:
            self._cancel_aligned_preview_worker()
            btn = getattr(self, 'btn_show_aligned', None)
            if btn is not None:
                btn.setText(trans.t('btn_show_aligned'))
            if self.stack_images:
                self.update_source_view(self.current_display_index)
            return
        self._ensure_aligned_preview()

    def _has_matching_cached_alignment(self, included):
        if not (getattr(self, 'is_images_aligned', False) and getattr(self, 'aligned_images', None)):
            return False
        if len(self.aligned_images) != len(included):
            return False
        manager = getattr(self, 'render_manager', None)
        if manager is None:
            return False
        return getattr(self, 'alignment_request_key', None) == manager._alignment_key(included)

    def _ensure_aligned_preview(self) -> None:
        if not getattr(self, '_show_aligned_active', False):
            return
        images, _, included = self.effective_stack()
        if len(images) < 2:
            return
        if self._has_matching_cached_alignment(included):
            btn = getattr(self, 'btn_show_aligned', None)
            if btn is not None:
                btn.setText(trans.t('btn_show_aligned'))
            self.update_source_view(self.current_display_index)
            return
        key = self._aligned_preview_key()
        cache = getattr(self, '_aligned_preview_cache', None)
        if cache is not None and cache[0] == key:
            btn = getattr(self, 'btn_show_aligned', None)
            if btn is not None:
                btn.setText(trans.t('btn_show_aligned'))
            self.update_source_view(self.current_display_index)
            return
        self._start_aligned_preview_worker(images, included, key)

    def _start_aligned_preview_worker(self, images, included, key) -> None:
        from core.workers import AlignedPreviewWorker

        self._cancel_aligned_preview_worker()
        method = self.current_alignment_method()
        params = self.registration_parameters_for(method)
        index_map = {orig_idx: pos for pos, orig_idx in enumerate(included)}
        btn = getattr(self, 'btn_show_aligned', None)
        if btn is not None:
            btn.setText(trans.t('btn_show_aligned_computing'))

        worker = AlignedPreviewWorker(
            list(images),
            alignment=method,
            registration_parameters=params,
            alignment_roi=getattr(self, 'alignment_roi', None),
            max_edge=640,
            thread_count=getattr(self, 'thread_count', 4),
            cache_key=(key, index_map),
        )
        self._aligned_preview_worker = worker
        worker.finished_signal.connect(self._on_aligned_preview_finished)
        worker.error_signal.connect(self._on_aligned_preview_error)
        worker.finished.connect(lambda w=worker: self._release_aligned_preview_worker(w))
        worker.start()

    def _on_aligned_preview_finished(self, payload_key, aligned_frames) -> None:
        key, index_map = payload_key
        if getattr(self, '_shutting_down', False) or not getattr(self, '_show_aligned_active', False):
            return
        if key != self._aligned_preview_key():
            return
        self._aligned_preview_cache = (key, aligned_frames, index_map)
        self._aligned_preview_pixmaps = {}
        btn = getattr(self, 'btn_show_aligned', None)
        if btn is not None:
            btn.setText(trans.t('btn_show_aligned'))
        if self.stack_images:
            self.update_source_view(self.current_display_index)

    def _on_aligned_preview_error(self, payload_key, message: str) -> None:
        key, _index_map = payload_key
        if getattr(self, '_shutting_down', False):
            return
        if key != self._aligned_preview_key():
            return
        btn = getattr(self, 'btn_show_aligned', None)
        if btn is not None:
            btn.setText(trans.t('btn_show_aligned'))
        if hasattr(self, '_show_status_message'):
            self._show_status_message(
                trans.t('show_aligned_failed').format(reason=message), 6000)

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
        linear = getattr(self, 'linear_dng_metadata', None)
        profile = profiles[index] if linear is None and 0 <= index < len(profiles) else b''
        from core.display_profiles import display_profile_for

        display_profile = display_profile_for(self) if apply_icc else b''

        if self._has_matching_cached_alignment(included) and index in included:
            alignment_key = self.render_manager._alignment_key(included)
            pkey = ('full', alignment_key, index)
            cached_pix = pixmaps.get(pkey)
            if cached_pix is not None:
                return cached_pix
            pos = included.index(index)
            frame = self.aligned_images[pos]
            from core.aligned_previews import can_preview, registered_preview
            from core.source_frames import display_image, _small, PREVIEW_EDGE
            preview_img = None
            if can_preview(frame):
                res = registered_preview(frame, captured_only=False)
                if res is not None:
                    img, is_display = res
                    preview_img = img if is_display else display_image(img)
            else:
                import numpy as np
                if isinstance(frame, np.ndarray):
                    preview_img = display_image(_small(frame, PREVIEW_EDGE))
            if preview_img is not None:
                pix = cv2_to_pixmap(preview_img, icc_profile=profile, apply_icc=apply_icc,
                                    display_profile=display_profile)
                pixmaps[pkey] = pix
                return pix

        key = self._aligned_preview_key()
        cache = getattr(self, '_aligned_preview_cache', None)
        if cache is not None and cache[0] == key:
            _ckey, frames, index_map = cache
            pos = index_map.get(index)
            if pos is not None and 0 <= pos < len(frames):
                pkey = ('proxy', key, index)
                cached_pix = pixmaps.get(pkey)
                if cached_pix is not None:
                    return cached_pix
                pix = cv2_to_pixmap(frames[pos], icc_profile=profile, apply_icc=apply_icc,
                                    display_profile=display_profile)
                pixmaps[pkey] = pix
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
        scheme = QApplication.instance().styleHints().colorScheme()
        return 'dark' if scheme == Qt.ColorScheme.Dark else 'light'

    def apply_theme(self, mode: str) -> None:
        """Apply the preferred theme and keep the choice across restarts."""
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
            points = UI_FONT_PRESETS.get(self.font_size_mode, self.custom_font_size)
            self.ui_theme = theme
            _apply_application_appearance(theme, points)

        # Refresh widget-specific styles that build on the application sheet.
        banner = getattr(self, "update_banner", None)
        if banner is not None:
            banner.apply_theme(theme)
        # Image panels carry their own QSS (title bar / canvas / control bar);
        # it must be rebuilt for the new palette.
        from ui.image_panels import apply_panel_theme
        for panel in getattr(self, "_panel_widgets", []):
            try:
                apply_panel_theme(panel, theme)
            except RuntimeError:
                pass
        self._refresh_status_sponsor()
        from dialogs._community_layout import apply_community_theme
        for dialog in self.findChildren(QDialog, 'communityDialog'):
            apply_community_theme(dialog)
        for dialog in self.findChildren(QDialog, 'renderSubstacksDialog'):
            if hasattr(dialog, 'apply_theme'):
                dialog.apply_theme(theme)
        # Inline "?" button styles are captured at creation; re-apply them for
        # the new theme or the dark chip stays dark on the light panel.
        from ui.styles import help_button_style
        for widget in self.findChildren(QPushButton):
            try:
                if widget.objectName() == "helpButton" and widget.styleSheet():
                    widget.setStyleSheet(help_button_style(theme))
            except RuntimeError:
                pass
        # Refresh the numeric steppers' inherited styles on the new palette.
        from widgets.stepper import StepperSpinBox
        for widget in self.findChildren(StepperSpinBox):
            try:
                widget.reapply_theme()
            except RuntimeError:
                pass

        tour = getattr(self, "_onboarding_tour", None)
        if tour is not None and tour.is_active:
            tour.reapply_theme()

        gallery = getattr(self, "gallery_controller", None)
        if gallery is not None:
            gallery.apply_theme(theme)

        watch_dlg = getattr(self, "_watch_folder_dialog", None)
        if watch_dlg is not None:
            try:
                watch_dlg.apply_theme(theme)
            except RuntimeError:
                self._watch_folder_dialog = None

        live_preview = getattr(self, "_live_preview_dialog", None)
        if live_preview is not None:
            try:
                live_preview.apply_theme(theme)
            except RuntimeError:
                self._live_preview_dialog = None

        queue_dialog = getattr(self, "_render_queue_dialog", None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.apply_theme(theme)

        self._enable_dark_title_bar(dark=(theme != "light"))
        self._sync_appearance_actions()

    def _sync_appearance_actions(self):
        for key, mode in (('menu_theme', self.theme_mode), ('menu_ui_font', self.font_size_mode)):
            menu = self.ui_objs.get(key)
            if menu is not None:
                for action in menu.actions():
                    action.setChecked(action.data() == mode)

    def _enable_dark_title_bar(self, dark: bool = True):
        """Windows: paint the native title bar dark/light to match the theme."""
        if sys.platform != "win32" or self.windowHandle() is None:
            return
        try:
            import ctypes
            hwnd = int(self.windowHandle().winId())
            value = ctypes.c_int(1 if dark else 0)
            # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE on Win10 20H1+; 19 on older builds
            for attribute in (20, 19):
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                        hwnd, attribute, ctypes.byref(value), 4) == 0:
                    break
        except Exception:
            _log_suppressed("DWM title bar theme update")

    def show_contact_info(self):
        """Open Contact Us without interrupting work in the main window."""
        from dialogs.about import ContactInfoDialog
        from dialogs._community_layout import show_community_dialog
        show_community_dialog(self, ContactInfoDialog)

    def show_watch_folder_dialog(self) -> None:
        """Open or raise the non-modal Watch Folder Monitor dialog."""
        from dialogs.watch_folder import WatchFolderDialog

        dialog = getattr(self, "_watch_folder_dialog", None)
        if dialog is not None:
            try:
                dialog.apply_theme(getattr(self, "ui_theme", "light"))
                dialog.show()
                dialog.raise_()
                dialog.activateWindow()
                return
            except RuntimeError:
                self._watch_folder_dialog = None
        dialog = WatchFolderDialog(self, theme=getattr(self, "ui_theme", "light"))
        self._watch_folder_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def enqueue_render_job(
        self,
        *,
        method: str | None = None,
        align_method: str | None = None,
        method_params: dict | None = None,
        align_params: dict | None = None,
        frame_indices=None,
        options: dict | None = None,
        label: str | None = None,
        interactive: bool = True,
    ) -> str | None:
        """Capture a render snapshot and enqueue it onto the background queue.

        Usable from the right panel, Tools menu, Render Queue window, or
        interactive preview tools without blocking workspace controls.
        """
        from copy import deepcopy
        from core.render_queue import RenderQueueItem, format_queue_job_label
        from controllers.render_queue_store import capture_source

        if self._render_queue_store.blocked_storage:
            message = trans.t('render_queue_storage_blocked')
            if interactive:
                show_warning_box(self, trans.t('render_queue_title'), message)
                return None
            raise ValueError(message)

        resolved_align = align_method
        if resolved_align is None:
            resolved_align = (CROP_ONLY_ALIGNMENT if method is None and self.is_crop_only_selected()
                              else self.current_alignment_method())
        crop_only = resolved_align == CROP_ONLY_ALIGNMENT
        resolved_method = 'none' if crop_only else (method if method is not None else self.current_fusion_method())
        if options and 'substack_plan' in options and resolved_method == 'none':
            message = trans.t('substack_need_fusion_method')
            if interactive:
                show_warning_box(self, trans.t('substack_dialog_title'), message)
                return None
            raise ValueError(message)
        lock_reason = desktop_fusion_lock_reason(self, resolved_method)
        if not lock_reason:
            from core.experimental import alignment_is_locked
            if alignment_is_locked(self, resolved_align):
                lock_reason = trans.t('experimental_locked_hint')
        if lock_reason:
            if interactive:
                show_warning_box(self, trans.t('msg_error'), lock_reason)
                return None
            raise ValueError(lock_reason)

        if frame_indices is not None:
            resolved_indices = tuple(int(i) for i in frame_indices)
        else:
            resolved_indices = tuple(self.included_indices())
        raw_count = len(self.raw_images or ())
        if (len(resolved_indices) < (1 if crop_only else 2)
                or any(i < 0 or i >= raw_count for i in resolved_indices)):
            if interactive:
                show_warning_box(
                    self,
                    trans.t("msg_no_images_title"),
                    trans.t("center_crop_stack_empty" if crop_only else "msg_render_need_images_text"),
                )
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
            }
            for key in ('alignment_roi', 'reg_downscale_width', 'tile_enabled', 'tile_block_size',
                        'tile_overlap', 'tile_threshold', 'sensor_denoise', 'defect_mask_path',
                        'collect_alignment_report', 'thread_count', 'resource_preference',
                        'ai_batch_size', 'use_gpu', 'profile_performance'):
                resolved_options[key] = getattr(self, key, None)
            if options:
                resolved_options.update(deepcopy(options))
            if "substack_plan" in resolved_options:
                from core.substack_utils import read_substack_plan

                resolved_options["substack_plan"] = read_substack_plan(
                    resolved_options["substack_plan"], len(resolved_indices))
            if resolved_options.get('defect_mask_path'):
                resolved_options['defect_mask_path'] = os.path.abspath(resolved_options['defect_mask_path'])
            if self.fusion_masks:
                resolved_options['fusion_masks'] = {row: self.fusion_masks[row] for row in resolved_indices
                                                    if row in self.fusion_masks}
        from dataclasses import asdict
        from core.raw_develop import load_raw_develop_settings
        from core.source_frames import SourceFrame

        if any(isinstance(self.raw_images[i], SourceFrame) and self.raw_images[i]._raw_kind
               for i in resolved_indices):
            resolved_options['raw_develop'] = asdict(load_raw_develop_settings())

        job_label = label or format_queue_job_label(
            resolved_method,
            resolved_method_params,
            align_method=resolved_align,
            frame_count=len(resolved_indices),
            options=resolved_options,
        )
        source_reference = capture_source(self, resolved_indices, resolved_options)
        item = RenderQueueItem(
            label=job_label,
            method=resolved_method,
            align_method=resolved_align,
            method_params=resolved_method_params,
            align_params=resolved_align_params,
            frame_indices=resolved_indices,
            options=resolved_options,
            frame_count=len(resolved_indices),
            source_content_revision=getattr(self, "source_content_revision", 0),
            source_frame_ids=tuple(map(id, self.raw_images)),
            source_reference=source_reference,
            session_only=source_reference is None,
        )
        if resolved_options.get('roi_rect') is not None:
            item.roi_snapshot = self.render_manager.capture_queued_roi(item)
        job_id = self.render_queue.enqueue(item)
        if hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                trans.t('render_queue_enqueued').format(label=job_label)
                if source_reference is not None else trans.t('render_queue_session_only'),
                4000,
            )
        return job_id

    def show_render_queue_dialog(self):
        """Open (or focus) the non-modal Background Render Queue window."""
        from dialogs.render_queue import RenderQueueDialog

        dialog = getattr(self, "_render_queue_dialog", None)
        if dialog is None or sip.isdeleted(dialog):
            dialog = RenderQueueDialog(
                self.render_queue, self, theme=getattr(self, 'ui_theme', None),
                store=self._render_queue_store,
            )
            dialog.view_result_requested.connect(self._view_queue_result)
            self._render_queue_dialog = dialog
        else:
            dialog.apply_theme(getattr(self, "ui_theme", None))
            dialog.refresh()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _view_queue_result(self, job_id: str) -> bool:
        """Select and display the output produced by a completed queue job."""
        item = self.render_queue.get_job(job_id)
        if item is None:
            return False
        output_list = getattr(self, "output_list", None)
        output_manager = getattr(self, "output_manager", None)
        if output_list is None or output_manager is None:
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
        display_row = getattr(output_manager, "display_current_output_row", None)
        if callable(display_row):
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
        if active_count > 0:
            button.setText(trans.t("btn_render_queue_count").format(count=active_count))
        else:
            button.setText(trans.t("btn_render_queue"))
        button.setToolTip(
            f"{trans.t('btn_render_queue')}\n{trans.t('btn_render_queue_hint')}"
        )

    def _on_render_queue_all_finished(self) -> None:
        from core.render_queue import STATUS_COMPLETED
        completed = sum(
            1 for item in self.render_queue.items() if item.status == STATUS_COMPLETED
        )
        if completed and hasattr(self, "statusBar") and self.statusBar() is not None:
            self.statusBar().showMessage(
                trans.t("render_queue_all_finished").format(count=completed), 8000
            )

    def show_batch_processing_dialog(self, preload_folder_paths: list[str] = None, scale_factor: float = 1.0):
        """显示批处理设置对话框

        Args:
            preload_folder_paths: 可选，预加载的文件夹路径列表（用于拖入场景）
            scale_factor: 缩放因子，用于预加载时缩放图像
        """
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
        """Start the batch described by an accepted dialog.

        Shared with the control channel, which shows the same dialog modelessly
        and cannot rely on the caller's ``exec()`` return value.
        """
        folder_paths = dialog.folder_paths
        output_type, output_path = dialog.get_output_settings()
        processing_settings = dialog.get_processing_settings()
        import_mode = dialog.get_import_mode()
        split_method, split_param = dialog.get_split_settings()

        if import_mode == "single_folder":
            self.batch_manager.start_batch_processing(
                folder_paths=[],
                output_type=output_type,
                output_path=output_path,
                processing_settings=processing_settings,
                import_mode=import_mode,
                split_method=split_method,
                split_param=split_param,
                single_folder_images_with_times=dialog.single_folder_images_with_times,
            )
        else:
            self.batch_manager.start_batch_processing(
                folder_paths=folder_paths,
                output_type=output_type,
                output_path=output_path,
                processing_settings=processing_settings,
                import_mode=import_mode,
            )

    def show_thread_settings(self):
        """显示线程数设置对话框"""
        from dialogs import ThreadSettingsDialog
        dialog = ThreadSettingsDialog(self)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    def show_ai_batch_settings(self):
        """显示 StackMFF V3 批量大小设置对话框"""
        from dialogs.settings import AIBatchSettingsDialog
        dialog = AIBatchSettingsDialog(self)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    def rotate_stack(self, rotation_code):
        """Delegate stack rotation to the transform manager."""
        self.transform_manager.rotate_stack(rotation_code)

    def reload_image_stack(self):
        """Ensure legacy callers refresh through the transform manager."""
        self.transform_manager.reload_image_stack()

    def flip_stack(self, flip_code):
        """Mirror the stack via the transform manager."""
        self.transform_manager.flip_stack(flip_code)

    def resize_all_images(self):
        """Resize images through the transform manager."""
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
        for module_name, field in (
            ('batch', '_TRACKED_IMPORT_WORKERS'),
            ('raw_develop', '_ORPHAN_PREVIEW_WORKERS'),
            ('live_preview', '_ORPHAN_PREVIEW_WORKERS'),
        ):
            yield from getattr(sys.modules.get(f'dialogs.{module_name}'), field, ())

    def _has_work_in_flight(self) -> bool:
        """Check for running user work before offering to stop it on exit."""
        running = []
        running.append(getattr(self, '_standalone_retouch_load_dialog', None) is not None)
        render_manager = getattr(self, 'render_manager', None)
        if render_manager is not None and getattr(render_manager, '_pending_storage', None) is not None:
            running.append(True)
        if render_manager is not None:
            running.append(bool(getattr(render_manager, '_render_pending', False)
                                or getattr(render_manager, '_render_after_load', None)
                                or getattr(render_manager, '_compare_queue', None)
                                or getattr(render_manager, '_compare_chain_timer', None)
                                or getattr(render_manager, 'context_worker', None)
                                or getattr(render_manager, '_retiring_context_workers', None)))
        if render_manager is not None and getattr(render_manager, 'worker', None):
            running.append(render_manager.worker.isRunning())
        render_queue = getattr(self, 'render_queue', None)
        if render_queue is not None:
            running.append(bool(render_queue.is_running() or render_queue.pending_count() > 0))
        batch_manager = _peek_lazy_attr(self, 'batch_manager', '_batch_manager_instance')
        if batch_manager is not None and getattr(batch_manager, '_thread', None):
            running.append(batch_manager._thread.isRunning())
        roi_worker = getattr(self, 'roi_alignment_worker', None)
        if roi_worker is not None:
            running.append(roi_worker.isRunning())
        export_manager = getattr(self, 'export_manager', None)
        if export_manager is not None:
            running.extend(worker.isRunning() for worker in export_manager.active_workers())
        output_manager = getattr(self, 'output_manager', None)
        dng_worker = getattr(output_manager, 'linear_dng_worker', None) if output_manager else None
        if dng_worker is not None:
            running.append(dng_worker.isRunning())
        source_manager = getattr(self, 'source_manager', None)
        load_worker = getattr(source_manager, '_load_worker', None) if source_manager else None
        if load_worker is not None:
            running.append(load_worker.isRunning())
        if source_manager is not None:
            review = getattr(source_manager, '_review_worker', None)
            if review is not None:
                running.append(review.isRunning())
            running.extend(worker.isRunning() for worker in
                           getattr(source_manager, '_retiring_review_workers', ()))
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            running.append(gallery.publication_in_progress)
        accelerator = getattr(self, 'accelerator_banner', None)
        if accelerator is not None:
            running.append(accelerator.installing())
        sensor_cleanup = sys.modules.get('ui.sensor_cleanup')
        running.extend(worker.isRunning() for worker in getattr(sensor_cleanup, '_INSPECTIONS', ()))
        for name in ('_source_decode_workers', '_source_preview_workers', '_roi_preview_workers'):
            running.extend(worker.isRunning() for worker in getattr(self, name, {}).values())
        for owner, name in ((self, '_aligned_preview_worker'),
                            (output_manager, '_stack_thumbnail_worker'),
                            (output_manager, '_registration_preview_worker')):
            worker = getattr(owner, name, None)
            if worker is not None:
                running.append(worker.isRunning())
        for module, name, fields in (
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
        ):
            for dialog in self._opened_dialogs(module, name):
                running.append(dialog.isVisible() and any(getattr(dialog, field, None) for field in fields))
        running.extend(dialog.engine.has_running_workers for dialog in
                       self._opened_dialogs('watch_folder', 'WatchFolderDialog'))
        running.extend(worker.isRunning() for worker in self._retiring_dialog_workers())
        running.extend(dialog.loading_overlay.isVisible() for dialog in
                       self._opened_dialogs('live_preview', 'LivePreviewDialog'))
        # An unopened dialog cannot own a depth worker. Avoid loading its
        # image-processing dependencies just to ask if the desktop is idle.
        depth_dialog = sys.modules.get('dialogs.depthmap')
        running.extend(w.isRunning() for w in getattr(depth_dialog, '_ORPHAN_WORKERS', ()))
        return any(running)

    def _close_protection_state(self):
        return (getattr(self, 'source_revision', 0),
                getattr(self, '_project_edit_revision', 0),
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
                    box = QMessageBox(self)
                    style_message_box(box)
                    box.setIcon(QMessageBox.Icon.Question)
                    box.setWindowTitle(trans.t('msg_warning'))
                    box.setText(trans.t('msg_quit_during_render'))
                    quit_btn = box.addButton(trans.t('btn_quit_anyway'), QMessageBox.ButtonRole.AcceptRole)
                    keep_btn = box.addButton(trans.t('btn_continue'), QMessageBox.ButtonRole.RejectRole)
                    box.setDefaultButton(keep_btn)
                    box.exec()
                    if box.clickedButton() is not quit_btn:
                        return None
                    confirm_running = False
                if self._close_protection_state() == initial:
                    return initial
        finally:
            self._close_confirmation_active = False

    def _freeze_for_shutdown(self, approved_state):
        windows = [widget for widget in self.findChildren(QWidget)
                   if widget.isWindow() and widget.isVisible() and widget.isEnabled()]
        self._close_frozen_windows = (self, *windows)
        self._close_approved_state = approved_state
        for widget in self._close_frozen_windows:
            widget.setEnabled(False)
        self._show_status_message(trans.t('msg_quit_stopping'), 0)

    def closeEvent(self, event):
        """Drain workers before committing session shutdown."""
        if getattr(self, '_shutdown_complete', False):
            super().closeEvent(event)
            return
        if getattr(self, '_close_confirmation_active', False):
            event.ignore()
            return
        frozen_windows = getattr(self, '_close_frozen_windows', ())
        force_quit = bool(getattr(self, '_force_quit', False)
                          or getattr(self, '_restart_for_update', False))
        approved_state = getattr(self, '_close_approved_state', None)
        if not frozen_windows and not force_quit:
            approved_state = self._confirm_workspace_close(confirm_running=True)
            if approved_state is None:
                event.ignore()
                return
        self._shutting_down = True
        from PyQt6.QtCore import QTimer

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

        # Keep dialog owners and their documents alive while native work stops.
        # A Python reference to a QThread cannot protect it from destruction
        # with its QObject parent. Retry the authorized close on the GUI loop
        # instead of waiting here or orphaning a dialog-owned worker.
        account_dialog = sys.modules.get('dialogs.account')
        shutdown_running = account_dialog is not None and account_dialog.cancel_account_jobs(self)
        gallery = getattr(self, 'gallery_controller', None)
        if gallery is not None:
            shutdown_running = gallery.publication_in_progress or shutdown_running
        accelerator = getattr(self, 'accelerator_banner', None)
        if accelerator is not None:
            shutdown_running = accelerator.shutdown_running() or shutdown_running
        sensor_cleanup = sys.modules.get('ui.sensor_cleanup')
        if sensor_cleanup is not None:
            shutdown_running = sensor_cleanup.cancel_sensor_inspections(self) or shutdown_running
        for module_name, class_name in (('scalebar', 'ScaleBarDialog'),
                                        ('watermark', 'WatermarkDialog')):
            for dialog in opened_dialogs(module_name, class_name):
                if dialog._pixel_worker is not None or dialog._region_worker is not None:
                    shutdown_running = dialog.shutdown_running() or shutdown_running
        for module_name, class_name in (('compare', 'CompareDialog'),
                                        ('watch_folder', 'WatchFolderDialog'),
                                        ('live_preview', 'LivePreviewDialog')):
            for dialog in opened_dialogs(module_name, class_name):
                shutdown_running = dialog.shutdown_running() or shutdown_running
        for dialog in opened_dialogs('batch_converter', 'BatchConverterDialog'):
            if not dialog.close():
                shutdown_running = True
        for dialog in opened_dialogs('mosaic', 'MosaicDialog'):
            if dialog.worker is not None:
                dialog.reject()
                shutdown_running = True
        for module_name, class_name in (('batch', 'BatchProcessingDialog'),
                                        ('raw_develop', 'RawDevelopDialog')):
            for dialog in opened_dialogs(module_name, class_name):
                if dialog.isVisible():
                    dialog.reject()
        for dialog in opened_dialogs('depthmap', 'DepthMapDialog'):
            dialog.reject()
        shutdown_running = shutdown_running or any(
            worker.isRunning() for worker in self._retiring_dialog_workers())
        depth = sys.modules.get('dialogs.depthmap')
        for worker in tuple(getattr(depth, '_ORPHAN_WORKERS', ())):
            if worker.isRunning():
                worker.cancel()
                shutdown_running = True
        loader = getattr(self, '_standalone_retouch_load_dialog', None)
        if loader is not None:
            loader.reject()
            shutdown_running = True
        render_worker = getattr(self.render_manager, 'worker', None)
        if render_worker is not None and render_worker.isRunning():
            render_worker.cancel()
            shutdown_running = True
        batch_manager = _peek_lazy_attr(self, 'batch_manager', '_batch_manager_instance')
        batch_thread = getattr(batch_manager, '_thread', None)
        if batch_thread is not None and batch_thread.isRunning():
            batch_manager._teardown_worker()
            shutdown_running = True
        context_worker = getattr(self.render_manager, 'context_worker', None)
        if context_worker is not None:
            context_worker.cancel()
            shutdown_running = True
        for worker in tuple(getattr(self.render_manager, '_retiring_context_workers', ())):
            if worker.isRunning():
                worker.cancel()
            shutdown_running = True
        for dialog in opened_dialogs('retouch', 'RetouchDialog'):
            dialog_busy = dialog._applying
            for name in ("_edit_dialog", "_checkpoint_dialog"):
                operation = getattr(dialog, name, None)
                if operation is not None:
                    # reject() also cancels exports before their startup timer.
                    operation.reject()
                    # Let the enclosing exec() caller clear the operation on
                    # a later event-loop turn before closing its workspace.
                    dialog_busy = True
            worker = getattr(dialog, "_sharpness_worker", None)
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                dialog_busy = True
            shutdown_running = shutdown_running or dialog_busy
        # Include detail-map workers detached by an already closed workspace.
        retouch = sys.modules.get('dialogs.retouch')
        for worker in tuple(getattr(retouch, '_SHARPNESS_WORKERS', ())):
            if worker.isRunning():
                worker.requestInterruption()
                shutdown_running = True
        self._source_display_key = None
        for name in ('_source_decode_workers', '_source_preview_workers', '_roi_preview_workers'):
            for worker in tuple(getattr(self, name, {}).values()):
                if name == '_roi_preview_workers':
                    worker.next_request = None
                worker.request_cancel()
                shutdown_running = worker.isRunning() or shutdown_running
        for dialog in opened_dialogs('roi', 'ROIRenderOptionsDialog'):
            dialog._cancel_previews()
        roi = sys.modules.get('dialogs.roi')
        for worker in tuple(getattr(roi, '_ROI_PREVIEW_WORKERS', ())):
            worker.request_cancel()
            shutdown_running = worker.isRunning() or shutdown_running
        output_manager = getattr(self, 'output_manager', None)
        cancel_thumbnails = getattr(output_manager, 'cancel_stack_thumbnails', None)
        if callable(cancel_thumbnails):
            shutdown_running = cancel_thumbnails() or shutdown_running
        cancel_registration_preview = getattr(output_manager, 'cancel_registration_preview', None)
        if callable(cancel_registration_preview):
            shutdown_running = cancel_registration_preview() or shutdown_running
        wipe = getattr(self, 'wipe_widget', None)
        if wipe is not None:
            shutdown_running = wipe.cancel_regions() or shutdown_running
        if not frozen_windows:
            self._cancel_aligned_preview_worker()
        source_manager = getattr(self, 'source_manager', None)
        load_worker = getattr(source_manager, '_load_worker', None)
        if load_worker is not None:
            load_worker.request_cancel()
            shutdown_running = load_worker.isRunning() or shutdown_running
        for worker in (getattr(self, 'roi_alignment_worker', None),
                       getattr(self, '_aligned_preview_worker', None),
                       getattr(output_manager, 'linear_dng_worker', None),
                       getattr(self, '_update_download_worker', None),
                       getattr(source_manager, '_review_worker', None),
                       *getattr(source_manager, '_retiring_review_workers', ())):
            if worker is not None and worker.isRunning():
                worker.cancel()
                shutdown_running = True
        export_manager = getattr(self, 'export_manager', None)
        if export_manager is not None and any(worker.isRunning() for worker in export_manager.active_workers()):
            export_manager.cancel_active_exports()
            shutdown_running = True
        if queue_store is not None:
            shutdown_running = queue_store.flush() or shutdown_running
        timer = getattr(self, '_shutdown_timer', None)
        if shutdown_running:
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
            self._close_frozen_windows = ()
            self._close_approved_state = None
            for widget in frozen_windows:
                if not sip.isdeleted(widget):
                    widget.setEnabled(True)
            self.statusBar().clearMessage()
            if not force_quit and self._close_protection_state() != approved_state:
                self._shutting_down = False
                approved_state = self._confirm_workspace_close(confirm_running=False)
                if approved_state is None:
                    if self._close_resume_queue:
                        render_queue.resume()
                    event.ignore()
                    return
                self._shutting_down = True
                # A confirmation can process queued completions or start an export.
                self._freeze_for_shutdown(approved_state)
                timer.start(0)
                event.ignore()
                return

        if queue_store is not None and queue_store.has_unsaved_changes:
            self._close_confirmation_active = True
            try:
                box = style_message_box(QMessageBox(self))
                box.setIcon(QMessageBox.Icon.Warning)
                box.setWindowTitle(trans.t('render_queue_title'))
                box.setText(trans.t('render_queue_save_error'))
                quit_button = box.addButton(trans.t('btn_quit_anyway'), QMessageBox.ButtonRole.DestructiveRole)
                keep_button = box.addButton(trans.t('btn_continue'), QMessageBox.ButtonRole.RejectRole)
                box.setDefaultButton(keep_button)
                box.exec()
            finally:
                self._close_confirmation_active = False
            if box.clickedButton() is not quit_button:
                self._shutting_down = False
                if self._close_resume_queue:
                    render_queue.resume()
                event.ignore()
                return
        if queue_store is not None:
            queue_store.closed = True

        self.render_manager._closing = True
        for dialog in opened_dialogs('retouch', 'RetouchDialog'):
            dialog._allow_close = True
            dialog.close()
        for module_name, class_name in (('scalebar', 'ScaleBarDialog'),
                                        ('watermark', 'WatermarkDialog')):
            for dialog in opened_dialogs(module_name, class_name):
                dialog.reject()
        render_process = sys.modules.get('core.render_process')
        if render_process is not None:
            render_process.shutdown_persistent_worker(background=True)
        queue_dialog = getattr(self, '_render_queue_dialog', None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.close()
        tour = getattr(self, '_onboarding_tour', None)
        if tour is not None:
            tour.stop()
        for dialog in opened_dialogs('welcome', 'WelcomeDialog'):
            if dialog.isVisible():
                dialog.reject()
        activity = getattr(self, '_activity_logger', None)
        if activity is not None:
            activity.stop()
            self._activity_logger = None

        from time import perf_counter
        from utils.logging_setup import log_action, get_logger
        shutdown_started = perf_counter()
        log_action("shutdown.started", restart=bool(getattr(self, '_restart_for_update', False)))
        start_timer = getattr(self, "_gallery_start_timer", None)
        if start_timer is not None:
            start_timer.stop()
        gallery = getattr(self, "gallery_controller", None)
        if gallery is not None:
            gallery.shutdown()
        self.usage_analytics.shutdown()

        # Persist user preferences, layout and recent files for next time
        try:
            self.persist_settings()
            save_window_layout(self)
        except Exception:
            get_logger(__name__).exception("Unable to persist settings during shutdown")

        # A fresh workspace leaves the previous snapshot alone. An explicit
        # stack clear already removes the snapshot when the stack is cleared.
        from utils import recovery
        if getattr(self, 'raw_images', None):
            recovery.write_snapshot(self)

        # Stop ROI alignment worker if running
        if getattr(self, 'roi_alignment_worker', None) is not None:
            _shutdown_worker(self.roi_alignment_worker)
            self.roi_alignment_worker = None
        if getattr(self, '_aligned_preview_worker', None) is not None:
            _shutdown_worker(self._aligned_preview_worker)
            self._aligned_preview_worker = None

        # Stop stack-load worker if running (closing mid-decode otherwise
        # destroys a running QThread at teardown and aborts the process)
        if hasattr(self, 'source_manager'):
            _shutdown_worker(getattr(self.source_manager, '_load_worker', None))
            _shutdown_worker(getattr(self.source_manager, '_review_worker', None))
            for worker in tuple(getattr(self.source_manager, '_retiring_review_workers', ())):
                _shutdown_worker(worker)
            self.source_manager._load_worker = None

        # Stop update download/stage workers if running. The background
        # update download is not "work in flight" — it is cancelled here
        # instead of nagging the user with the quit confirmation.
        manager = _peek_lazy_attr(self, 'update_manager', '_update_manager_instance')
        if manager is not None:
            manager.shutdown()

        self.render_manager.worker = None

        if batch_manager is not None and batch_manager._thread is not None:
            batch_manager._teardown_worker()

        # Stop status update timer
        if hasattr(self, 'status_timer') and self.status_timer.isActive():
            self.status_timer.stop()

        # Remove temp JPGs written for drag-out export
        if hasattr(self, 'output_list') and hasattr(self.output_list, 'cleanup_temp_files'):
            self.output_list.cleanup_temp_files()

        recovery.mark_clean_exit()
        self._shutdown_complete = True
        app = QApplication.instance()
        had_tray = isinstance(app, OpenFocusApplication) and app.close_tray_icon()

        log_action("shutdown.completed", elapsed_ms=round(
            (perf_counter() - shutdown_started) * 1000, 3))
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

    # --- Language ---
    
    def set_language(self, lang_code: str) -> None:
        """Switch application language (update_ui_text runs via the signal)."""
        trans.set_language(lang_code)
        if trans.current_lang == lang_code:
            self.persist_settings()

    # --- Settings persistence & recent files ---

    def persist_settings(self) -> None:
        """Write user preferences (thread count, tile params, GPU, language...)."""
        if getattr(self, "_restore_depth", 0):
            # A multi-field restore is in progress; its caller saves once.
            return
        save_window_settings(self)

    # Restores (startup defaults, project load, compare adoption, undo) write
    # many fields in a row. Inside this scope the setters update memory and the
    # UI but do not touch QSettings, so a half-applied state can never be
    # persisted; the caller saves once at the end.
    def _restore_scope(self):
        from contextlib import contextmanager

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
        """Drop every per-method override; defaults apply again next switch."""
        self.__dict__["_fusion_parameters_by_method"] = {}
        self.__dict__["_registration_parameters_by_method"] = {}
        self.__dict__["_brightness_by_method"] = {}

    def set_use_gpu(self, enabled: bool) -> None:
        """Toggle GPU acceleration (Settings menu); applies to future renders."""
        enabled = bool(enabled)
        pending = False
        if enabled:
            from fusion_methods import neural_runtime
            from core.multi_focus_fusion import (is_ai_fusion_available,
                                                 neural_device_kind, openfocus_gpu_available)
            kind = neural_device_kind()
            opencl = openfocus_gpu_available()
            if opencl is None or (kind is None and is_ai_fusion_available()):
                pending = True
                self._probe_device_kind_async()
            elif not opencl and not neural_runtime.is_accelerator(kind):
                enabled = False
        self._gpu_pending_enable = pending
        self.use_gpu = enabled
        self._update_dynamic_status()
        self._refresh_gpu_action()
        self.persist_settings()
        if self.use_gpu and hasattr(self, "source_manager"):
            self.source_manager.schedule_v4_prewarm()

    def set_ui_icc_preview(self, enabled: bool) -> None:
        """Toggle color-managed desktop previews without changing image data."""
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
        # Clear cached source pixmaps so the next paint reflects the new ICC preview setting.
        if getattr(self, "stack_images", None):
            self.stack_images = [None] * len(self.stack_images)
        cache = getattr(self, "_wipe_pix_cache", None)
        if cache is not None:
            cache.clear()
        self._wipe_source_cache = None
        self._aligned_preview_pixmaps = {}
        if hasattr(self, "refresh_annotation_views"):
            try:
                self.refresh_annotation_views()
            except Exception:
                _log_suppressed("refresh annotation views after language switch")

    def set_restore_last_stack(self, enabled: bool) -> None:
        """Toggle auto-restoring the last opened stack on startup."""
        self.restore_last_stack = bool(enabled)
        self.persist_settings()


    def set_ask_load_scale(self, enabled: bool) -> None:
        """Toggle the loading-scale prompt shown before every import."""
        self.ask_load_scale = bool(enabled)
        self.persist_settings()

    def add_recent_file(self, path: str) -> None:
        """Record a successfully opened stack at the top of the recent list."""
        from utils.settings_store import add_recent_file as _store_add
        _store_add(self, path)

    def add_recent_project(self, path: str) -> None:
        """Record a successfully opened project at the top of the recent list."""
        from utils.settings_store import add_recent_project as _store_add
        _store_add(self, path)

    def rebuild_recent_projects_menu(self) -> None:
        """Fill the File > Open Recent Project submenu."""
        from PyQt6.QtGui import QAction
        menu = self.ui_objs.get('menu_recent_projects') if hasattr(self, 'ui_objs') else None
        if menu is None:
            return

        menu.clear()
        recent = list(getattr(self, 'recent_projects', []))
        if not recent:
            empty = QAction(trans.t('menu_recent_projects_empty'), menu)
            empty.setEnabled(False)
            menu.addAction(empty)
            return

        for path in recent:
            action = QAction(path, menu)
            action.triggered.connect(
                lambda checked=False, p=path: self._open_recent_project(p))
            menu.addAction(action)

        menu.addSeparator()
        clear_action = QAction(trans.t('menu_recent_projects_clear'), menu)
        clear_action.triggered.connect(self._clear_recent_projects)
        menu.addAction(clear_action)

    def _open_recent_project(self, path: str) -> None:
        if not os.path.exists(path):
            show_warning_box(self, trans.t('msg_recent_missing_title'),
                             trans.t('msg_recent_project_missing'))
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
        """Fill the File > Open Recent submenu from self.recent_files."""
        from PyQt6.QtGui import QAction
        menu = self.ui_objs.get('menu_recent') if hasattr(self, 'ui_objs') else None
        if menu is None:
            return

        menu.clear()
        restore = QAction(trans.t('action_restore_last_stack_now'), menu)
        restore.setEnabled(False)
        restore.triggered.connect(lambda: self.source_manager.restore_last_stack(manual=True))
        menu.addAction(restore)
        menu.addSeparator()
        self.ui_objs['action_restore_last_stack_now'] = restore
        recent = list(getattr(self, 'recent_files', []))
        if not recent:
            empty = QAction(trans.t('menu_recent_empty'), menu)
            empty.setEnabled(False)
            menu.addAction(empty)
            return

        for i, entry in enumerate(recent):
            label = entry
            if isinstance(entry, dict):
                paths = entry["paths"]
                label = paths[0] if len(paths) == 1 else trans.t('menu_recent_frame_set').format(
                    path=paths[0], count=len(paths))
            label = label.replace('&', '&&')
            label = f"&{i + 1}  {label}" if i < 9 else label
            action = QAction(label, menu)
            action.triggered.connect(lambda checked=False, row=entry: self._open_recent_path(row))
            menu.addAction(action)

        menu.addSeparator()
        clear_action = QAction(trans.t('menu_recent_clear'), menu)
        clear_action.triggered.connect(self._clear_recent_files)
        menu.addAction(clear_action)

    def _refresh_last_stack_action(self) -> None:
        from utils.settings_store import has_last_stack

        self.ui_objs['action_restore_last_stack_now'].setEnabled(has_last_stack())

    def _open_recent_path(self, entry: str | dict) -> None:
        if isinstance(entry, dict):
            self.source_manager.load_frame_files(entry['paths'], linear_raw=entry['linear_raw'])
            return
        path = entry
        if not os.path.exists(path):
            show_warning_box(self, trans.t('msg_recent_missing_title'), trans.t('msg_recent_missing_text'), path)
            return
        if os.path.isdir(path):
            self.source_manager.load_image_stack(path)
        elif os.path.splitext(path)[1].lower() in _resolve_lazy('ImageStackLoader').SUPPORTED_VIDEO_FORMATS:
            self.source_manager.load_video_stack(path)
        else:
            self.source_manager.load_frame_files([path])

    def _clear_recent_files(self) -> None:
        self.recent_files = []
        self.persist_settings()
        self.rebuild_recent_menu()

    def update_ui_text(self) -> None:
        """Update all UI strings based on current language."""
        from PyQt6.QtWidgets import QMenu
        from PyQt6.QtGui import QAction
        
        # Update Menus
        if hasattr(self, 'ui_objs'):
             for key, obj in self.ui_objs.items():
                # Language entries keep their endonym. The generic loop used
                # the ui_objs key ('action_lang_zh') as a translation key, so
                # in a Japanese UI the Chinese entry rendered as
                # "中文（简体）" — the same language under a different name
                # depending on the current UI language.
                if key.startswith('action_lang_') and isinstance(obj, QAction):
                    continue
                # This action renders a {version}; the sweep would publish the
                # literal placeholder. _refresh_update_indicator formats it
                # from the staged tag at the end of this method.
                if (key == 'action_install_update'
                        or obj.property("trans_key") == 'menu_install_update'):
                    continue
                t_key = obj.property("trans_key")
                if not t_key:
                    t_key = key
                
                text = trans.t(t_key)
                if isinstance(obj, QMenu):
                    obj.setTitle(text)
                elif isinstance(obj, QAction):
                    obj.setText(text)
        from ui.menus import update_development_actions
        update_development_actions(self)
        self._refresh_account_action()
        watch_dlg = getattr(self, "_watch_folder_dialog", None)
        if watch_dlg is not None:
            try:
                watch_dlg.retranslate_ui()
            except RuntimeError:
                self._watch_folder_dialog = None
        
        # Update Right Panel
        c = self.right_panel_components
        c.method_group.setTitle(trans.t('group_fusion'))
        # Rebuild the grouped method list in the new language; headers and
        # per-method hints are regenerated together, and the selection follows
        # the method id rather than the row index.
        from ui.right_panel import alignment_items, label_recommended, ALIGN_DEFAULT
        from ui.algorithm_combo import retranslate_fusion_combo
        current_fusion = c.combo_fusion.currentData()
        include_legacy = (current_fusion
                          if (current_fusion not in (None, 'none') and fusion_is_legacy(current_fusion))
                          else None)
        retranslate_fusion_combo(c.combo_fusion, none_label="radio_no_fusion",
                                 none_hint="radio_no_fusion_hint",
                                 window=self, include_current=include_legacy)
        label_recommended(c.combo_fusion, FUSION_DEFAULT)
        # set_panel_label elides to the panel width and keeps the full string
        # in the tooltip; plain setText here re-broke the row on language
        # switch after the panel had already fitted it.
        if getattr(c, 'chk_base_correct', None) is not None:
            set_panel_label(c.chk_base_correct, trans.t('chk_base_correct'),
                            trans.t('chk_base_correct_hint'))
        if getattr(c, 'chk_exposure_match', None) is not None:
            set_panel_label(c.chk_exposure_match,
                            trans.t('chk_exposure_match'),
                            trans.t('chk_exposure_match_hint'))
        set_panel_label(c.chk_exposure_match_rgb, trans.t('chk_exposure_match_rgb'),
                        trans.t('chk_exposure_match_rgb_hint'))
        set_panel_label(c.chk_auto_defect_repair, trans.t('chk_auto_defect_repair'),
                        trans.t('chk_auto_defect_repair_hint'))
        if getattr(c, 'chk_sharpen_output', None) is not None:
            set_panel_label(c.chk_sharpen_output, trans.t('chk_sharpen_output'),
                            trans.t('chk_sharpen_output_hint'))
        if getattr(c, 'chk_reverse_order', None) is not None:
            set_panel_label(c.chk_reverse_order,
                            trans.t('chk_reverse_order'),
                            trans.t('chk_reverse_order_hint'))

        c.registration_group.setTitle(trans.t('group_registration'))
        for code, key, hint_key in alignment_items():
            index = c.combo_align.findData(code)
            if index >= 0:
                c.combo_align.setItemText(index, trans.t(key))
                if hint_key:
                    c.combo_align.setItemData(
                        index, trans.t(hint_key), Qt.ItemDataRole.ToolTipRole)
        label_recommended(c.combo_align, ALIGN_DEFAULT)
        
        self.refresh_algorithm_parameters()
        self.refresh_registration_parameters()
        c.btn_reset.setText(trans.t('btn_reset'))
        c.btn_reset.setToolTip(
            f"{trans.t('btn_reset')}\n{trans.t('ctx_help_btn_reset_hint')}")
        c.btn_render_settings.setText(trans.t('render_settings_title'))
        c.btn_render_settings.setToolTip(
            f"{trans.t('render_settings_title')}\n{trans.t('ctx_help_btn_render_settings_hint')}")
        if getattr(c, 'btn_context_help', None) is not None:
            c.btn_context_help.retranslate()
            corner = getattr(self, "_menubar_help_corner", None)
            if corner is not None and not sip.isdeleted(corner):
                c.btn_context_help.adjustSize()
                corner.adjustSize()
                menubar = self.menuBar() if hasattr(self, "menuBar") else None
                if menubar is not None:
                    menubar.setCornerWidget(corner, Qt.Corner.TopRightCorner)
                    menubar.updateGeometry()
        if getattr(c, 'btn_render_more', None) is not None:
            c.btn_render_more.setText(trans.t('ctx_help_btn_menu_more'))
            c.btn_render_more.setToolTip(
                f"{trans.t('ctx_help_btn_menu_more')}\n{trans.t('ctx_help_btn_menu_more_hint')}")
        if getattr(c, 'btn_live_preview', None) is not None:
            c.btn_live_preview.setText(trans.t('btn_live_preview'))
            c.btn_live_preview.setToolTip(
                f"{trans.t('btn_live_preview')}\n{trans.t('btn_live_preview_hint')}")
        live_preview = getattr(self, '_live_preview_dialog', None)
        if live_preview is not None:
            try:
                live_preview.retranslate()
            except RuntimeError:
                self._live_preview_dialog = None
        if getattr(c, 'btn_enqueue', None) is not None:
            c.btn_enqueue.setText(trans.t('btn_enqueue'))
            c.btn_enqueue.setToolTip(
                f"{trans.t('btn_enqueue')}\n{trans.t('btn_enqueue_hint')}")
        self._refresh_render_queue_badge()
        queue_dialog = getattr(self, '_render_queue_dialog', None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.retranslate()
        self.source_manager.decorate_source_items()
        self.source_manager.refresh_exposure_reference_badge()
        # Keep the cancel/progress affordance while a render or comparison
        # runs — the retranslation must not reset "Cancel render"/"Cancel" to
        # the idle labels, and a language switch must not re-arm Compare-all
        # while a single render holds the pipeline.
        refresh_actions = getattr(self.render_manager,
                                  "refresh_action_labels", None)
        if callable(refresh_actions):
            refresh_actions()
        else:
            busy = (getattr(self.render_manager, 'worker', None) is not None
                    and self.render_manager.worker.isRunning())
            if not busy:
                c.btn_render.setText(trans.t('btn_render'))
                c.btn_compare.setText(trans.t('btn_compare_all'))
                c.btn_compare.setToolTip(
                    f"{trans.t('btn_compare_all')}\n"
                    f"{trans.t('btn_compare_all_hint')}")
        # Panel titles are QLabels built once at startup; without this they
        # kept the language the app was launched in ("Source Stack"/"Output"
        # stayed English after switching to Polish).
        if hasattr(self, 'lbl_source_title'):
            self._update_source_title_text()
        if hasattr(self, 'lbl_result_title'):
            self.lbl_result_title.setText(trans.t('panel_output'))
        dialog = getattr(self, '_render_settings_dialog', None)
        if dialog is not None:
            dialog.retranslate()
        
        # ROI, Alignment Area & Show Aligned Buttons
        if hasattr(self, 'btn_preview_roi'):
            self.btn_preview_roi.setText(trans.t('btn_roi'))
            self.btn_preview_roi.setToolTip(trans.t('btn_roi_hint'))
        if hasattr(self, 'btn_align_area'):
            self.btn_align_area.setText(trans.t('btn_align_area'))
            self.btn_align_area.setToolTip(trans.t('btn_align_area_hint'))
        if hasattr(self, 'btn_clear_align_area'):
            self.btn_clear_align_area.setToolTip(trans.t('btn_clear_align_area_hint'))
        if hasattr(self, 'btn_show_aligned'):
            worker = getattr(self, '_aligned_preview_worker', None)
            computing = worker is not None and worker.isRunning()
            self.btn_show_aligned.setText(
                trans.t('btn_show_aligned_computing' if computing else 'btn_show_aligned'))
            self.btn_show_aligned.setToolTip(trans.t('btn_show_aligned_hint'))
        if hasattr(self, 'btn_fusion_mask'):
            self.btn_fusion_mask.setText(trans.t('fusion_mask_tool'))
            self.btn_fusion_mask.setAccessibleName(trans.t('fusion_mask_tool'))
            self.btn_fusion_mask.setToolTip(trans.t('fusion_mask_tool_hint'))
            self.fusion_mask_editor.retranslate()
        if getattr(c, 'lbl_reg_align_area', None) is not None:
            c.lbl_reg_align_area.setText(trans.t('label_align_area'))
            c.lbl_reg_align_area.setToolTip(trans.t('btn_align_area_hint'))
        if getattr(c, 'btn_reg_align_area', None) is not None:
            c.btn_reg_align_area.setText(trans.t('btn_align_area'))
            c.btn_reg_align_area.setToolTip(trans.t('btn_align_area_hint'))
        if getattr(c, 'btn_reg_clear_align_area', None) is not None:
            c.btn_reg_clear_align_area.setText(trans.t('btn_clear_align_area'))
            c.btn_reg_clear_align_area.setToolTip(trans.t('btn_clear_align_area_hint'))
        if hasattr(self, 'lbl_source_img'):
            self.lbl_source_img.update()

        # Lists labels
        count = self.file_list.count()
        try:
            c.source_images_label.setText(
                self.source_manager._source_count_text(count))
        except Exception:
            c.source_images_label.setText(
                trans.t('label_source_images').format(count))
        if hasattr(self, 'source_manager') and getattr(self.source_manager, '_review_action', None) is not None:
            self.source_manager._refresh_source_actions()
        else:
            source_hint = trans.t('source_list_interaction_hint')
            c.source_images_label.setToolTip(source_hint)
            c.file_list.setToolTip(source_hint)
        
        out_count = self.output_list.count()
        c.output_label.setText(trans.t('label_output').format(out_count))
        c.output_list.setToolTip(trans.t('output_list_interaction_hint'))
        
        # Status
        self.update_loaded_status()
        self._update_dynamic_status()
        
        # Drag hint
        if not self.stack_images:
            if hasattr(self, 'lbl_source_img'):
                self.lbl_source_img.setText(trans.t('drag_hint'))
        if getattr(self, 'fusion_result', None) is None and not getattr(
                self, 'registration_results', None) and hasattr(self, 'lbl_result_img'):
            self.lbl_result_img.setText(trans.t('result_hint'))
        elif getattr(self, 'fusion_result', None) is not None:
            self.output_manager.refresh_result_info()

        # Update language checked state. Derived from the registered actions
        # instead of a hardcoded list: a newly added pack kept its stale tick
        # because this loop only knew about four codes.
        for key, action in list(getattr(self, 'ui_objs', {}).items()):
            if key.startswith('action_lang_') and hasattr(action, 'setChecked'):
                action.setChecked(trans.current_lang == key[len('action_lang_'):])

        self.sharpness_curve.set_tooltip_base(trans.t('sharpness_curve_tooltip'))

        # Wipe controls are created outside ui_objs; retranslate them here
        if hasattr(self, 'btn_wipe'):
            self.btn_wipe.setText(trans.t('btn_wipe'))
            self.btn_wipe.setToolTip(trans.t('wipe_hint'))
            self.chk_wipe_follow_left.setText(trans.t('wipe_follow_source'))
            self.chk_wipe_follow_right.setText(trans.t('wipe_follow_latest'))
        # The tuning knobs live in the Advanced settings page now, so there are
        # no menu actions to retranslate here.
        if getattr(self, 'lbl_depth_smooth', None) is not None:
            self.lbl_depth_smooth.setText(trans.t('label_depth_smoothing'))
            self.lbl_depth_smooth.setToolTip(trans.t('label_depth_smoothing_hint'))
            self.spin_depth_smooth.setToolTip(trans.t('label_depth_smoothing_hint'))
        # The install action carries a {version} placeholder, so the trans_key
        # sweep above cannot render it; the indicator does (and hides it when
        # no build is staged).
        self._refresh_update_indicator()
        self._refresh_status_sponsor()
        banner = getattr(self, "update_banner", None)
        if banner is not None:
            banner.retranslate()
        accelerator = getattr(self, 'accelerator_banner', None)
        if accelerator is not None:
            accelerator.retranslate()
        self.rebuild_recent_menu()
        self.rebuild_recent_projects_menu()
        self.apply_experimental_features()
        self.apply_legacy_features()
        tour = getattr(self, "_onboarding_tour", None)
        if tour is not None and tour.is_active:
            tour.retranslate()
        gallery = getattr(self, "gallery_controller", None)
        if gallery is not None:
            gallery.retranslate()
        from core.developer_options import is_community_enabled
        from ui.menus import apply_community_menu_visibility
        apply_community_menu_visibility(self, is_community_enabled())


if __name__ == "__main__":


    window = OpenFocus()
    _log.info("main window ready")

    from ui.report_retry import schedule_report_retries, start_failure_capture
    start_failure_capture(window)
    from utils.app_paths import user_data_dir
    if (user_data_dir() / 'reports' / 'reports.json').exists():
        schedule_report_retries(window)

    # Establish desktop access before publishing the control channel or opening files.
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

    # ---- Local agent control channel ----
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
            # Accept lists sent by earlier OpenFocus versions as well.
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
            modal = app.activeModalWidget()
            if modal is not None:
                modal.raise_()
                modal.activateWindow()
            return True
        window.show()
        window.raise_()
        window.activateWindow()
        if isinstance(request, dict) and request.get('ai_runtime') is True:
            window.accelerator_banner.open_settings()
        return True

    def _on_new_connection() -> None:
        while _single_server.hasPendingConnections():
            _serve_instance_request(_single_server.nextPendingConnection(), _on_second_instance)

    _single_server.newConnection.connect(_on_new_connection)
    _on_new_connection()

    # ---- Update restart: restore the session the updater snapshotted ----
    # The swap script relaunches with --restore-session, so this runs before
    # (and instead of) the crash prompt: the previous exit was clean.
    from PyQt6.QtCore import QTimer
    from utils import recovery
    restore_hint = recovery.pending_restore()
    if restore_hint is None and _restore_flag:
        restore_hint = ""  # explicit request without a marker: use the snapshot
    recovered = False
    if restore_hint is not None:
        from utils.project_file import apply_project
        # Restore only the pre-restart snapshot. A saved project may predate
        # unsaved changes and must never stand in for a failed snapshot.
        state = recovery.load_snapshot_state()
        if state is not None:
            document = state.get('recovery_document')

            def _restored_ok():
                window.project_path = (document.get('project_path') or None) if document else (restore_hint or None)
                window._project_dirty = document['dirty'] if document else True
                window._update_project_title()
                recovery.clear_pending_restore()
                window._show_status_message(
                    trans.t('update_restored_session'), 8000)
                _log.info("restored the session after an update (%s)", window.project_path)

            def _restored_failed(reason: str):
                _log.warning("update restore failed: %s", reason)
                show_warning_box(window, trans.t('update_check_failed_title'),
                                 trans.t('update_restore_failed'))

            try:
                apply_project(window, state, on_loaded=_restored_ok,
                              on_error=_restored_failed)
                recovered = True
            except Exception as exc:
                _restored_failed(str(exc))
        else:
            # Nothing to restore: do not consume the user's launch arguments
            # and do not claim a restore that did not happen.
            _log.warning("update restore requested but no valid snapshot exists")
            # The snapshot file still exists (a marker without one was
            # already dropped): keep the marker so the restore is retryable.
            pass

    # Report how the previous in-place update ended (a failed swap used to
    # look exactly like the user simply closing the app).
    from utils import self_update as _self_update
    _update_results = _self_update.consume_results()
    for tag_res, ok_res, detail_res in _update_results:
        if ok_res:
            _log.info("in-place update to %s succeeded", tag_res)
            if detail_res:
                _log.info("previous installation and local files saved at %s", detail_res)
            QTimer.singleShot(900, lambda t=tag_res, path=detail_res: window._show_status_message(
                trans.t('update_applied').format(version=t) + (f"  {path}" if path else ""), 10000))
        else:
            _log.warning("in-place update to %s failed: %s", tag_res, detail_res)
            show_warning_box(window, trans.t('update_check_failed_title'),
                             trans.t('update_failed_after_restart'))

    # Crash auto-recovery: a leftover lock means the last session died
    # without a clean close. Offer the saved snapshot before anything else.
    if not recovered:
        from ui.session_recovery import restore_crash_session
        recovered = restore_crash_session(window)
    if getattr(window, '_shutting_down', False):
        app.aboutToQuit.emit()
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        sys.exit(0)
    recovery.init_lock()

    # Handle files passed via command-line (drag-to-EXE, desktop file, etc.)
    # 恢复会话与命令行参数互斥：接受恢复后再加载命令行文件夹会把同一栈
    # 追加成两倍帧数；恢复的工作区就是用户要的现场
    if len(_argv) > 0 and not recovered:
        process_command_line_args(window, _argv)
    if _shell_paths is not None:
        app.queue_import(_shell_paths, explorer=True, request_path=_shell_request)

    window.show()
    window._schedule_depth_warmup()
    if _ai_runtime_flag:
        QTimer.singleShot(0, window.accelerator_banner.open_settings)
    else:
        QTimer.singleShot(0, window.accelerator_banner.check_at_startup)
    try:
        from ui.crash_report import offer_previous_crash
        offer_previous_crash(window)
    except Exception:
        _log.exception('Could not offer the previous crash report')
    _log.info("entering event loop")

    # Background updates: reuse an already staged build, then check quietly
    # (once a day, rate-limited inside the manager) and download any newer
    # release in the background so "update now" is instant.
    QTimer.singleShot(4000, window.startup_update_check)

    # First-run quick-start guide (once ever)
    from utils.settings_store import get_settings
    if not _ai_runtime_flag and str(get_settings().value("ui/first_run_done", "") or "") != "1":
        def _show_welcome():
            # A slow cooperative close can make this timer overdue. Entering
            # exec() now would consume Qt's posted last-window Quit event.
            source = getattr(window, "source_manager", None)
            if (getattr(window, "_shutting_down", False)
                    or getattr(window, "_close_confirmation_active", False)
                    or not window.isVisible()
                    or QApplication.activeModalWidget() is not None
                    or QApplication.activePopupWidget() is not None
                    or getattr(window, "raw_images", None)
                    or getattr(source, "_load_worker", None) is not None
                    or getattr(window, "project_path", None)
                    or app._pending or app._import_queue or app._import_processing):
                return
            window.show_quick_start()
            get_settings().setValue("ui/first_run_done", "1")
        QTimer.singleShot(1500, _show_welcome)

    exit_code = app.exec()
    if getattr(window, '_shutting_down', False):
        # Destroy child widgets while QApplication is still alive, before SIP
        # tears down the application and its native event dispatcher.
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    sys.exit(exit_code)