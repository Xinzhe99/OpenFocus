"""Desktop application startup, single-instance handoff, and event-loop bootstrap."""
import hashlib
import json
import os
import sys
import tempfile
import time

from PyQt6.QtCore import QEvent, QLockFile, QThread, QTimer
from PyQt6.QtNetwork import QLocalServer, QLocalSocket
from PyQt6.QtWidgets import QApplication, QMessageBox

from ui.app import OpenFocusApplication, _serve_instance_request, process_command_line_args
from ui.qt_runtime import install_qt_bridges
install_qt_bridges()
from locales import trans
from ui._main_hooks import raise_and_focus, show_warning_box
from utils import recovery
from utils.logging_setup import get_logger
from utils.settings_store import get_settings


def acquire_single_instance(
    app: OpenFocusApplication,
    *,
    shell_paths,
    shell_request,
    ai_runtime_flag: bool,
) -> tuple[QLocalServer, QLockFile]:
    """Acquire the single-instance lock/socket or forward arguments to the running instance."""
    server_name = os.environ.get("OPENFOCUS_INSTANCE_NAME") or "OpenFocus-single-instance"
    lock_name = hashlib.sha256(server_name.encode("utf-8")).hexdigest()[:24]
    # Unix local sockets have a short pathname limit; TMPDIR itself can be long.
    if os.name != "nt" and len(os.fsencode(os.path.join(tempfile.gettempdir(), server_name))) >= 100:
        server_name = "of-" + lock_name
        if len(os.fsencode(os.path.join(tempfile.gettempdir(), server_name))) >= 100:
            socket_key = hashlib.sha256(os.fsencode(os.path.join(
                tempfile.gettempdir(), server_name))).hexdigest()[:24]
            server_name = os.path.join("/tmp", "of-" + socket_key)
    instance_lock = QLockFile(os.path.join(tempfile.gettempdir(), f"openfocus-{lock_name}.lock"))
    instance_lock.setStaleLockTime(0)
    deadline, owns_instance = time.monotonic() + 60, False
    while True:
        if not owns_instance and instance_lock.tryLock(0):
            owns_instance = True
        probe = QLocalSocket()
        probe.connectToServer(server_name)
        if probe.waitForConnected(200):
            paths = (shell_paths if shell_paths is not None else
                     [os.path.abspath(a) for a in sys.argv[1:] if not a.startswith("-")])
            wire = (json.dumps({
                "paths": paths, "explorer": shell_paths is not None,
                "request_path": shell_request, "ai_runtime": ai_runtime_flag,
            }, ensure_ascii=False) + "\n").encode("utf-8")
            sent, reply_deadline = probe.write(wire) == len(wire), time.monotonic() + 60
            if sent:
                probe.flush()
                while probe.bytesToWrite() > 0:
                    remaining = int((reply_deadline - time.monotonic()) * 1000)
                    if remaining <= 0 or not probe.waitForBytesWritten(remaining):
                        sent = False
                        break
            while sent and not probe.canReadLine():
                remaining = int((reply_deadline - time.monotonic()) * 1000)
                if remaining <= 0 or not probe.waitForReadyRead(remaining):
                    break
            accepted = sent and bytes(probe.readLine()) == b"OK\n"
            probe.disconnectFromServer()
            if not accepted:
                detail = "The running OpenFocus instance did not accept the import. Please try again."
                QMessageBox.warning(
                    None, "OpenFocus",
                    detail + (f" The selection is saved in: {shell_request}" if shell_request else ""),
                )
                sys.exit(1)
            sys.exit(0)
        if owns_instance:
            break
        if time.monotonic() >= deadline:
            detail = "OpenFocus is still starting. Please try the import again."
            QMessageBox.warning(
                None, "OpenFocus",
                detail + (f" The selection is saved in: {shell_request}" if shell_request else ""),
            )
            sys.exit(1)
        QThread.msleep(100)
    QLocalServer.removeServer(server_name)
    single_server = QLocalServer()
    single_server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    if not single_server.listen(server_name):
        QMessageBox.warning(None, "OpenFocus", single_server.errorString())
        sys.exit(1)
    app.aboutToQuit.connect(single_server.close)
    app.aboutToQuit.connect(instance_lock.unlock)
    return single_server, instance_lock


def launch_desktop_window(
    app: OpenFocusApplication,
    single_server: QLocalServer,
    openfocus_cls,
    *,
    argv: list[str],
    restore_flag: bool,
    ai_runtime_flag: bool,
    control_socket: str | None,
    shell_paths,
    shell_request,
) -> int:
    """Create and wire the main window, run recovery/startup hooks, and enter the Qt event loop."""
    log = get_logger("main")
    window = openfocus_cls()
    log.info("main window ready")
    from ui.report_retry import schedule_report_retries, start_failure_capture
    from utils.app_paths import user_data_dir
    start_failure_capture(window)
    if (user_data_dir() / "reports" / "reports.json").exists():
        schedule_report_retries(window)

    quit_on_last_window = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    try:
        admitted = window._require_account()
    finally:
        app.setQuitOnLastWindowClosed(quit_on_last_window)
    if not admitted or getattr(window, "_shutting_down", False):
        app.aboutToQuit.emit()
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        return 0
    app.set_main_window(window)
    app.show_tray_icon()

    control_server = None
    try:
        from ui.control.server import ControlServer
        control_server = ControlServer(window, socket_name=control_socket)
        app.aboutToQuit.connect(control_server.close)
        log.info("control channel: %s", control_server.socket_name)
    except Exception:
        log.exception("Could not start the control channel")

    def _on_second_instance(paths_json: str) -> bool:
        if getattr(window, "_shutting_down", False):
            return False
        try:
            request = json.loads(paths_json)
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
        raise_and_focus(window)
        if isinstance(request, dict) and request.get("ai_runtime") is True:
            window.accelerator_banner.open_settings()
        return True

    def _on_new_connection() -> None:
        while single_server.hasPendingConnections():
            _serve_instance_request(single_server.nextPendingConnection(), _on_second_instance)

    single_server.newConnection.connect(_on_new_connection)
    _on_new_connection()

    restore_hint = recovery.pending_restore()
    if restore_hint is None and restore_flag:
        restore_hint = ""
    from ui.session_recovery import restore_after_update, restore_crash_session
    recovered = restore_after_update(window, restore_hint) if restore_hint is not None else False

    from utils import self_update as _self_update
    from ui.frame_pixels import window_unavailable as _window_unavailable
    for tag_res, ok_res, detail_res in _self_update.consume_results():
        if ok_res:
            log.info("in-place update to %s succeeded", tag_res)
            if detail_res:
                log.info("previous installation and local files saved at %s", detail_res)
            QTimer.singleShot(
                900,
                lambda t=tag_res, path=detail_res: not _window_unavailable(window) and window._show_status_message(
                    trans.t("update_applied").format(version=t) + (f"  {path}" if path else ""), 10000),
            )
        else:
            log.warning("in-place update to %s failed: %s", tag_res, detail_res)
            show_warning_box(window, trans.t("update_check_failed_title"), trans.t("update_failed_after_restart"))

    if not recovered:
        recovered = restore_crash_session(window)
    if getattr(window, "_shutting_down", False):
        app.aboutToQuit.emit()
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        return 0
    recovery.init_lock()

    if len(argv) > 0 and not recovered:
        process_command_line_args(window, argv)
    if shell_paths is not None:
        app.queue_import(shell_paths, explorer=True, request_path=shell_request)

    window.show()
    QTimer.singleShot(2200, lambda: not _window_unavailable(window) and window._client_governance.start())
    if ai_runtime_flag:
        QTimer.singleShot(0, window.accelerator_banner.open_settings)
    else:
        QTimer.singleShot(2000, lambda: not _window_unavailable(window) and window.accelerator_banner.check_at_startup())
    try:
        from ui.crash_report import offer_previous_crash
        offer_previous_crash(window)
    except Exception:
        log.exception("Could not offer the previous crash report")
    log.info("entering event loop")

    QTimer.singleShot(4000, lambda: None if _window_unavailable(window) else window.startup_update_check())

    if not ai_runtime_flag and str(get_settings().value("ui/first_run_done", "") or "") != "1":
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

    from ui.shutdown_reports import quit_if_closed_before_loop
    quit_if_closed_before_loop(app, window)
    exit_code = app.exec()
    if getattr(window, "_shutting_down", False):
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return exit_code
