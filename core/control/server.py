"""Local command server that drives the live OpenFocus window.

Every command runs on the GUI thread, so it uses the same controllers and
dialogs the UI uses. Long operations return immediately; clients poll state.
"""
import faulthandler
import math
import os
import secrets
import socket
import stat
import sys
import tempfile
import threading
import time

from PyQt6 import sip
from PyQt6.QtCore import QDir, QObject, Qt, QTimer
from PyQt6.QtNetwork import QLocalServer
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QApplication, QColorDialog, QFileDialog,
                             QLineEdit, QMenu)

from constants import TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD, app_display_version, RESOURCE_PREFERENCE_DEFAULT
from core.control.color_dialogs import (install_non_native_color_dialogs,
                                        uninstall_non_native_color_dialogs)
from core.control.protocol import (
    COMMANDS as _COMMANDS, ControlError, MAX_LINE, SCHEMA, SOCKET_PREFIX,
    clear_discovery, decode, encode, error_response, ok_response,
    write_discovery,
)
from core.algorithms import (
    CROP_ONLY_ALIGNMENT,
    fusion_algorithms, get_fusion, get_registration, registration_algorithms,
    resolve_fusion_parameters, desktop_registration_parameters,
)
from core.experimental import experimental_enabled
from locales import trans
from utils.logging_setup import get_logger
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH

_log = get_logger(__name__)
MAX_MOUSE_STEPS = 1024
# Observe action dispatch without generating events for status polling or discovery.
_TELEMETRY_ACTIONS = frozenset({
    "stack.load", "stack.clear", "stack.include", "method.set", "align.set",
    "option.set", "render.start", "render.cancel", "output.select", "output.display",
    "output.export", "output.delete", "project.save", "project.open", "dialog.open",
    "dialog.close", "dialog.accept", "dialog.reject", "dialog.file", "dialog.color",
    "batch.cancel", "ui.trigger", "ui.click", "ui.set", "ui.mouse", "ui.key", "ui.type",
    "ui.menu",
})
# QLocalSocket reserves two bytes in sun_path on Linux and one on macOS.
_UNIX_SOCKET_PATH_MAX = 106 if sys.platform == 'linux' else 103

class _DeferredResponse:
    def __init__(self, start):
        self.start = start
        self.request_id = '0'
        self.started = 0.0
        self.result = None
        self.record_telemetry = False


class _ControlCancelled(ControlError):
    def __init__(self, message, hint=None):
        super().__init__("internal", message, hint)


def _record_control_response(response, *, cancelled=False):
    from utils.feature_telemetry import classify_error_code, record_feature_event

    if response["ok"]:
        outcome, error_code = "success", None
    else:
        code = response["error"]["code"]
        error_code = "cancelled" if cancelled else classify_error_code(
            "io_error" if code == "insufficient_storage" else code)
        outcome = "cancelled" if error_code == "cancelled" else "failed"
    record_feature_event(feature="other", outcome=outcome, source="control",
                         error_code=error_code)


def _arg(args, key, required=False, default=None):
    value = args.get(key, default)
    if value is None and required:
        raise ControlError("invalid_argument", f"{key} is required")
    return value


def _string(args, key, required=True, default=None, choices=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if not isinstance(value, str) or (required and not value.strip()):
        raise ControlError("invalid_argument", f"{key} must be a non-empty string")
    if choices is not None and value not in choices:
        raise ControlError("invalid_argument", f"{key} must be one of {list(choices)}")
    return value


def _integer(args, key, required=False, default=None, minimum=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not value.is_integer()):
        raise ControlError("invalid_argument", f"{key} must be an integer")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ControlError("invalid_argument", f"{key} must be >= {minimum}")
    return value


def _number(args, key, required=False, default=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ControlError("invalid_argument", f"{key} must be a number")
    return float(value)


def _boolean(args, key, required=False, default=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ControlError("invalid_argument", f"{key} must be a boolean")
    return value


def _path_list(args, key):
    value = args.get(key)
    if value is not None and (not isinstance(value, list) or not all(isinstance(item, str) and item for item in value)):
        raise ControlError("invalid_argument", f"{key} must be a list of paths")
    return value


def _dialog_candidate(widget):
    """A picker is answerable when it is visible or exec'ing modally."""
    return bool(widget.isVisible() or widget.isModal())


def _invoke(widget, method, *values):
    """Call a dialog slot without touching a SIP-restricted Python member."""
    from PyQt6.QtCore import Q_ARG, QMetaObject, Qt
    try:
        getattr(widget, method)(*values)
        return True
    except RuntimeError:
        pass
    if values:
        return QMetaObject.invokeMethod(widget, method, Qt.ConnectionType.DirectConnection, Q_ARG(str, values[0]))
    return QMetaObject.invokeMethod(widget, method, Qt.ConnectionType.DirectConnection)


def _spec_dict(spec):
    return {
        "key": spec.key, "label": spec.label_key, "default": spec.default,
        "minimum": spec.minimum, "maximum": spec.maximum, "step": spec.step,
        "decimals": spec.decimals, "choices": list(spec.choices),
    }


def _stack_info(window):
    images = list(getattr(window, "raw_images", None) or [])
    first = images[0] if images else None
    excluded = set(getattr(window, "excluded_frames", set()) or set())
    return {
        "count": len(images),
        "names": list(getattr(window, "image_filenames", None) or []),
        "included": [index for index in range(len(images)) if index not in excluded],
        "folder": getattr(window, "current_folder_path", "") or "",
        "scale": float(getattr(window, "current_scale_factor", 1.0) or 1.0),
        "shape": list(first.shape) if first is not None else None,
        "dtype": str(first.dtype) if first is not None else None,
    }


def _render_state(window):
    manager = getattr(window, "render_manager", None)
    worker = getattr(manager, "worker", None)
    worker_running = worker is not None and worker.isRunning()
    publishing = getattr(manager, 'context_worker', None) is not None
    error = getattr(manager, "last_error", None)
    last_state = getattr(manager, "last_state", None)
    active_render = worker_running or publishing or (worker is not None and last_state == 'running')
    busy = bool(active_render or getattr(manager, '_pending_storage', None) is not None)
    if busy or last_state == "running":
        state = "rendering"
    elif last_state in ("done", "cancelled", "discarded", "error"):
        state = last_state
    elif error:
        state = "error"
    elif getattr(manager, "last_result", None) is not None:
        state = "done"
    else:
        state = "idle"
    progress = getattr(manager, "_control_progress", None)
    ctx = getattr(manager, "_render_context", None) or {}
    return {
        "state": state, "busy": busy,
        "stage": getattr(manager, "_render_progress_stage", None) if active_render else None,
        "progress": {"done": int(progress[0]), "total": int(progress[1])} if progress else None,
        "method": ctx.get("algorithm") or window.current_fusion_method(),
        "preview": bool(ctx.get("preview")),
        "result": getattr(manager, "last_result", None),
        "error": error,
    }


def _view_state(window):
    source = getattr(window, "lbl_source_img", None)
    result = getattr(window, "lbl_result_img", None)
    slider = getattr(window, "stack_slider", None)
    source_index = getattr(window, "current_display_index", None)
    if source_index is None and slider is not None:
        source_index = slider.value()
    result_slider = getattr(window, "result_slider", None)
    view_stack = getattr(window, "view_stack", None)

    def zoom(widget):
        return float(getattr(widget, "_zoom_factor", 1.0) or 1.0)

    def roi(widget):
        getter = getattr(widget, "get_roi_rect", None)
        rect = getter() if callable(getter) else None
        return list(rect.getRect()) if rect is not None else None

    return {
        "source_index": int(source_index) if source_index is not None and source_index >= 0 else None,
        "result_index": int(result_slider.value()) if result_slider is not None else None,
        "source_zoom": zoom(source), "result_zoom": zoom(result),
        "result_page": int(view_stack.currentIndex()) if view_stack is not None else None,
        "wipe_active": bool(getattr(window, "wipe_active", False)),
        "roi_source": bool(getattr(source, "roi_mode", False)),
        "roi_result": bool(getattr(result, "roi_mode", False)),
        "roi_source_rect": roi(source), "roi_result_rect": roi(result),
    }


def _root_context(window):
    from ui.control_surface import root_context
    return root_context(window)


class ControlServer(QObject):
    def __init__(self, window, socket_name=None, token=None, parent=None):
        super().__init__(parent)
        self.window = window
        self.token = token or secrets.token_hex(16)
        self.socket_name = socket_name or f"{SOCKET_PREFIX}-{os.getpid()}"
        if os.name == 'posix' and not socket_name:
            temp_dir = QDir.tempPath()
            stage_path = os.path.join(temp_dir, '.of-12345678', 's')
            self.socket_name = os.path.join(temp_dir, self.socket_name)
            if max(len(os.fsencode(stage_path)),
                   len(os.fsencode(self.socket_name))) > _UNIX_SOCKET_PATH_MAX:
                self.socket_name = os.path.join('/tmp', f'ofc-{os.getpid()}')
        self._buffers, self._pending_replies, self._active_reads, self._dialogs = {}, {}, set(), {}
        self._load_id = self._load_baseline = self._render_id = 0
        self._load_error, self._load_finished, self._default_render_preview = None, True, False
        self._tracked_load_bound, self._tracked_render_bound, self._dialogs_patched = None, None, False
        self._closed = False
        self._watchdog_stop = None
        self._unix_stage = None
        self._unix_endpoint = None
        self._server = QLocalServer(self)
        self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if os.name == "posix":
            self._listen_unix()
        elif not self._server.listen(self.socket_name):
            QLocalServer.removeServer(self.socket_name)
            if not self._server.listen(self.socket_name):
                error = self._server.errorString()
                self._server.close()
                raise RuntimeError(f"Could not listen on {self.socket_name}: {error}")
        self._server.newConnection.connect(self._accept)
        try:
            self.discovery = write_discovery(
                self.socket_name, self.token, os.getpid(), app_display_version())
            self._install_tracking()
            self._dialogs_patched = install_non_native_color_dialogs()
            if os.environ.get("OPENFOCUS_CONTROL_WATCHDOG"):
                self._start_watchdog()
        except Exception:
            self.close()
            raise
        _log.info("control channel listening on %s", self.socket_name)

    def _listen_unix(self):
        path = self.socket_name
        if not path.startswith('/'):
            path = os.path.join(QDir.tempPath(), path)
        path_bytes = len(os.fsencode(path))
        if path_bytes > _UNIX_SOCKET_PATH_MAX:
            raise RuntimeError(
                f"Could not listen on {self.socket_name}: Unix socket path "
                f"exceeds {_UNIX_SOCKET_PATH_MAX}-byte limit ({path_bytes} bytes)")
        parent = os.path.dirname(path)
        listener = None
        try:
            os.makedirs(parent, mode=0o700, exist_ok=True)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            if len(os.fsencode(os.path.join(parent, '.of-12345678', 's'))) <= _UNIX_SOCKET_PATH_MAX:
                self._unix_stage = tempfile.TemporaryDirectory(prefix='.of-', dir=parent)
                staged = os.path.join(self._unix_stage.name, 's')
                listener.bind(staged)
                os.chmod(staged, 0o700)
                listener.listen(50)
                info = os.lstat(staged)
                os.link(staged, path)
                self._unix_endpoint = (path, info.st_dev, info.st_ino)
            else:
                parent_info = os.stat(parent)
                if parent_info.st_uid != os.geteuid() or parent_info.st_mode & 0o022:
                    raise PermissionError(
                        f"Direct bind requires a user-owned socket directory "
                        f"with no group or other write permission: {parent}")
                listener.bind(path)
                info = os.lstat(path)
                if not stat.S_ISSOCK(info.st_mode):
                    raise RuntimeError(f"Socket path changed during bind: {path}")
                self._unix_endpoint = (path, info.st_dev, info.st_ino)
                os.chmod(path, 0o700, follow_symlinks=False)
                listener.listen(50)
            if not self._server.listen(listener.fileno()):
                raise RuntimeError(self._server.errorString())
            listener.detach()
        except (OSError, ValueError, RuntimeError) as error:
            self._cleanup_unix_endpoint()
            if listener is not None:
                listener.close()
            if self._unix_stage is not None:
                self._unix_stage.cleanup()
                self._unix_stage = None
            raise RuntimeError(f"Could not listen on {self.socket_name}: {error}") from error

    def _cleanup_unix_endpoint(self):
        if self._unix_endpoint is None:
            return
        path, device, inode = self._unix_endpoint
        self._unix_endpoint = None
        try:
            info = os.lstat(path)
            if stat.S_ISSOCK(info.st_mode) and (info.st_dev, info.st_ino) == (device, inode):
                os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            _log.warning("Could not remove control socket %s", path, exc_info=True)

    def _start_watchdog(self):
        """Opt-in: dump the GUI thread if it stops answering for 10 s."""
        self._last_tick = time.monotonic()
        self._watchdog_stop = threading.Event()
        timer = QTimer(self)
        timer.setInterval(500)
        timer.timeout.connect(lambda: setattr(self, "_last_tick", time.monotonic()))
        timer.start()
        self._watchdog_timer = timer
        path = os.path.join(os.environ.get("TEMP", "."), "openfocus_watchdog.txt")

        def watch():
            while not self._watchdog_stop.wait(2.0):
                if (lag := time.monotonic() - self._last_tick) < 10:
                    continue
                with open(path, "a", encoding="utf-8") as stream:
                    stream.write(f"\n=== GUI stalled {lag:.1f}s ===\n")
                    faulthandler.dump_traceback(file=stream, all_threads=True)
                self._last_tick = time.monotonic()

        self._watchdog_thread = threading.Thread(target=watch, name="control-watchdog", daemon=True)
        self._watchdog_thread.start()

    def _install_tracking(self):
        """Expose loads and renders started outside the control commands."""
        if (starter := getattr(manager := getattr(self.window, "source_manager", None), "_start_load_worker", None)) is not None:
            self._original_start_load = starter
            self._tracked_load_bound = self._tracked_start_load
            manager._start_load_worker = self._tracked_load_bound
        if (start_render := getattr(renderer := getattr(self.window, "render_manager", None), "start_render", None)) is not None:
            self._original_start_render = start_render
            self._tracked_render_bound = self._tracked_start_render
            renderer.start_render = self._tracked_render_bound

    def _remove_tracking(self):
        for mgr_attr, fn_attr, bound_attr, orig_attr in (
            ("source_manager", "_start_load_worker", "_tracked_load_bound", "_original_start_load"),
            ("render_manager", "start_render", "_tracked_render_bound", "_original_start_render"),
        ):
            try:
                mgr = getattr(self.window, mgr_attr, None)
            except RuntimeError:
                mgr = None
            bound = getattr(self, bound_attr, None)
            if bound is not None and getattr(mgr, fn_attr, None) is bound:
                setattr(mgr, fn_attr, getattr(self, orig_attr))

    def _tracked_start_load(self, *args, **kwargs):
        manager = self.window.source_manager
        if getattr(manager, "_load_worker", None) is not None or manager._render_blocks_load():
            return self._original_start_load(*args, **kwargs)
        load_id, caller_on_finished = self._begin_load(), kwargs.get("on_finished")
        def _on_finished(error):
            self._finish_load(load_id, error)
            if caller_on_finished is not None:
                caller_on_finished(error)
        kwargs["on_finished"] = _on_finished
        try:
            self._original_start_load(*args, **kwargs)
        except Exception as exc:
            self._finish_load(load_id, str(exc) or "Load failed to start")
            raise
        return load_id

    def _tracked_start_render(self, *args, **kwargs):
        status = self._original_start_render(*args, **kwargs)
        if status == "started":
            self._render_id += 1
        return status

    def _begin_load(self):
        """Open a new load generation; --wait must match this id."""
        self._load_id += 1
        self._load_finished = False
        self._load_error = None
        self._load_baseline = len(getattr(self.window, "raw_images", None) or [])
        return self._load_id

    def _finish_load(self, load_id, error=None) -> None:
        if load_id != self._load_id:
            return
        self._load_finished = True
        text = str(error or "").strip()
        if text:
            self._load_error = "cancelled" if text.upper().startswith("CANCELLED") else text

    def _load_info(self) -> dict:
        active = getattr(self.window.source_manager, "_load_worker", None) is not None
        finished = self._load_finished and not active
        return {
            "id": self._load_id, "active": active, "finished": finished,
            "error": self._load_error if finished else None,
            "baseline_count": self._load_baseline,
        }

    def _accept(self):
        while self._server.hasPendingConnections():
            connection = self._server.nextPendingConnection()
            if not self._client_is_local(connection):
                connection.abort()
                connection.deleteLater()
                continue
            self._buffers[connection] = b""
            connection.setReadBufferSize(MAX_LINE + 1)
            connection.readyRead.connect(lambda c=connection: self._read(c))
            connection.disconnected.connect(lambda c=connection: self._drop(c))
            if connection.bytesAvailable():
                self._read(connection)

    @staticmethod
    def _client_is_local(connection) -> bool:
        """Reject Windows pipe clients whose machine cannot be verified."""
        if os.name != "nt":
            return True
        try:
            import ctypes
            from ctypes import wintypes
        except (ImportError, OSError):
            _log.exception('control: Windows pipe locality verifier unavailable')
            return False
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            get_client = kernel32.GetNamedPipeClientComputerNameW
            get_client.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.ULONG]
            get_client.restype = wintypes.BOOL
            get_local = kernel32.GetComputerNameW
            get_local.argtypes = [wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
            get_local.restype = wintypes.BOOL
            client_name = ctypes.create_unicode_buffer(256)
            local_name = ctypes.create_unicode_buffer(256)
            local_size = wintypes.DWORD(len(local_name))
            if (handle := int(connection.socketDescriptor())) == -1:
                return False
            ctypes.set_last_error(0)
            if not get_client(wintypes.HANDLE(handle), client_name, len(client_name)):
                if ctypes.get_last_error() == 229:
                    return True
                _log.warning("control: cannot verify pipe client locality (error %s)", ctypes.get_last_error())
                return False
            if not get_local(local_name, ctypes.byref(local_size)):
                _log.warning("control: cannot read the local computer name (error %s)", ctypes.get_last_error())
                return False
            return client_name.value.lstrip("\\").casefold() == local_name.value.casefold()
        except (OSError, AttributeError, TypeError, ValueError, OverflowError, RuntimeError, ctypes.ArgumentError):
            _log.exception("control: client locality check failed")
            return False

    def _drop(self, connection):
        worker = self._pending_replies.pop(connection, None)
        self._buffers.pop(connection, None)
        self._active_reads.discard(connection)
        if worker is not None:
            worker.cancel()
        connection.deleteLater()

    def _read(self, connection):
        buffer = self._buffers.get(connection)
        if buffer is None or connection in self._pending_replies or connection in self._active_reads:
            return
        while b'\n' in buffer or connection.bytesAvailable():
            if b'\n' not in buffer:
                chunk = bytes(connection.read(min(65536, MAX_LINE + 1 - len(buffer))))
                if not chunk:
                    break
                buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if len(line) > MAX_LINE:
                    self._reject_request(connection, "Request line is too large")
                    return
                if not line.strip():
                    continue
                self._buffers[connection] = buffer
                self._active_reads.add(connection)
                try:
                    response = self.handle_line(line, token=self.token)
                finally:
                    self._active_reads.discard(connection)
                if connection not in self._buffers:
                    return
                if isinstance(response, _DeferredResponse):
                    self._start_deferred_response(connection, response)
                    return
                elif not self._send_response(connection, response):
                    return
                buffer = self._buffers.get(connection)
                if buffer is None:
                    return
            if len(buffer) > MAX_LINE:
                self._reject_request(connection, "Request line is too large")
                return
            self._buffers[connection] = buffer

    def _start_deferred_response(self, connection, deferred):
        settled = False

        def complete(success, message):
            nonlocal settled
            if settled:
                return
            settled = True
            self._pending_replies.pop(connection, None)
            if connection not in self._buffers:
                return
            cancelled = False
            if success:
                result = message if isinstance(message, dict) else deferred.result
                reply = ok_response(deferred.request_id, result,
                                    (time.perf_counter() - deferred.started) * 1000)
            else:
                if isinstance(message, ControlError):
                    error = message
                elif not message:
                    error = _ControlCancelled('Export cancelled')
                else:
                    error = ControlError('internal', message)
                cancelled = isinstance(error, _ControlCancelled)
                reply = error_response(deferred.request_id, error)
            if self._send_response(connection, reply, record_telemetry=deferred.record_telemetry,
                                   cancelled=cancelled):
                QTimer.singleShot(0, lambda: self._read(connection))

        # Mark the request pending before subscribing, since start can settle inline.
        self._pending_replies[connection] = None
        try:
            worker = deferred.start(complete)
        except Exception as error:
            complete(False, ControlError(
                'invalid_argument' if isinstance(error, (ValueError, TypeError)) else 'internal',
                str(error) or type(error).__name__))
        else:
            if not settled:
                if connection in self._buffers:
                    self._pending_replies[connection] = worker
                elif worker is not None:
                    worker.cancel()

    def _send_response(self, connection, response, *, record_telemetry=False, cancelled=False):
        payload = self._encode_response(response, record_telemetry=record_telemetry,
                                        cancelled=cancelled)
        if payload is None or connection.bytesToWrite() + len(payload) > MAX_LINE * 2:
            connection.abort()
            return False
        if connection.write(payload) != len(payload):
            connection.abort()
            return False
        connection.flush()
        return True

    def _encode_response(self, response, *, record_telemetry=False, cancelled=False):
        """Encode one reply; a too-large payload becomes a small error.

        Without this the encode() failure escaped the Qt slot and the client
        waited for a line that would never arrive.
        """
        try:
            payload = encode(response)
        except (ControlError, TypeError, ValueError, OverflowError, RecursionError):
            try:
                request_id = str(response.get("id", "0")) if isinstance(response, dict) else "0"
                response = error_response(
                    request_id,
                    ControlError("internal", "Response is too large or cannot be encoded"))
                payload = encode(response)
                cancelled = False
            except (ControlError, TypeError, ValueError, OverflowError, RecursionError):
                return None
        if record_telemetry:
            _record_control_response(response, cancelled=cancelled)
        return payload

    def _reject_request(self, connection, message):
        self._buffers.pop(connection, None)
        if connection.bytesToWrite() > MAX_LINE:
            connection.abort()
            return
        try:
            connection.write(encode(error_response(
                "0", ControlError("bad_request", message))))
            connection.flush()
        except (ControlError, TypeError, ValueError, OSError, RuntimeError):
            connection.abort()
            return
        connection.disconnectFromServer()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._watchdog_stop is not None:
            self._watchdog_stop.set()
        self._remove_tracking()
        for dialog in list(self._dialogs.values()):
            try:
                dialog.close()
            except RuntimeError:
                pass
        self._dialogs.clear()
        for connection in list(self._buffers):
            connection.abort()
            if connection in self._buffers:
                self._drop(connection)
        self._cleanup_unix_endpoint()
        self._server.close()
        if self._unix_stage is not None:
            self._unix_stage.cleanup()
            self._unix_stage = None
        clear_discovery(os.getpid())
        if self._dialogs_patched:
            uninstall_non_native_color_dialogs()
            self._dialogs_patched = False

    def handle_line(self, line, token=None):
        request_id = "0"
        started = time.perf_counter()
        record_telemetry = False
        cancelled = False
        try:
            payload = decode(line)
            request_id = str(payload.get("id", "0"))
            if token is not None and payload.get("token") != token:
                raise ControlError("unauthorized", "Invalid control token")
            command = payload.get("cmd")
            if not isinstance(command, str) or not command:
                raise ControlError("bad_request", "cmd is required")
            args = payload.get("args") or {}
            if not isinstance(args, dict):
                raise ControlError("bad_request", "args must be an object")
            handler = getattr(self, "_cmd_" + command.replace(".", "_"), None)
            if handler is None:
                raise ControlError("not_found", f"Unknown command: {command}",
                                   f"Known commands: {', '.join(_COMMANDS)}")
            if getattr(self.window, '_shutting_down', False) and command not in self._READONLY_ON_QUIT:
                raise ControlError('busy', trans.t('msg_quit_stopping'))
            access = getattr(self.window, '_desktop_access', None)
            if command != 'ping' and access is not None and not access.workspace_available():
                raise ControlError('account_required', access.sign_in_message())
            from utils.file_dialogs import control_picker_context
            record_telemetry = command in _TELEMETRY_ACTIONS
            with control_picker_context():
                result = handler(args)
            if isinstance(result, _DeferredResponse):
                result.request_id = request_id
                result.started = started
                result.record_telemetry = record_telemetry
                return result
            response = ok_response(request_id, result, (time.perf_counter() - started) * 1000)
        except ControlError as error:
            cancelled = isinstance(error, _ControlCancelled)
            response = error_response(request_id, error)
        except KeyError as error:
            response = error_response(request_id, ControlError(
                "not_found", str(error).strip("'") or "Not found"))
        except (ValueError, TypeError) as error:
            response = error_response(request_id, ControlError(
                "invalid_argument", str(error).strip("'") or type(error).__name__))
        except Exception as error:
            _log.exception("control command failed")
            response = error_response(request_id, ControlError(
                "internal", f"{type(error).__name__}: {error}"))
        if record_telemetry:
            _record_control_response(response, cancelled=cancelled)
        return response

    _READONLY_ON_QUIT = frozenset({
        "ping", "app.info", "app.state", "stack.frames", "render.state",
        "output.list", "batch.state", "dialog.list", "ui.actions", "ui.find", "ui.tree",
    })

    _RENDER_ERRORS = {
        "confirm_storage": ("confirm_required", "Temporary storage is low for this render",
                            "Choose another directory with option.set name=storage_directory, or retry with confirm=true to continue."),
        "insufficient_storage": ("insufficient_storage", "The temporary directory cannot hold this render",
                                 "Choose another directory with option.set name=storage_directory and retry; confirm=true does not override this."),
        "busy": ("busy", "A render is already running", "Wait for render.state to leave 'rendering' or call render.cancel."),
        "loading": ("busy", "A stack is still loading", "Wait for stack.frames load.finished, then retry."),
        "confirm_ai": ("confirm_required", "The selected AI model runs on the CPU and is much slower",
                       "Retry with confirm=true to accept the warning."),
        "confirm_roi": ("confirm_required", "An ROI render needs an output decision",
                        "Pass roi_mode ('crop' or 'paste') and roi_base_index, or leave ROI mode."),
        "unavailable": ("unsupported", "The selected AI model is not available", "Install torch or pick another method."),
        "stack_changed": ("invalid_argument", "The stack changed while the ROI was active", "Reset the ROI selection and retry."),
    }

    _SIMPLE_DIALOGS = {
        "settings": ("dialogs.advanced_settings", "AdvancedSettingsDialog"),
        "render_settings": ("dialogs.render_settings", "RenderSettingsDialog"),
        "depth": ("dialogs.depthmap", "DepthMapDialog"),
        "feedback": ("dialogs.feedback", "FeedbackDialog"),
        "scalebar": ("dialogs.scalebar", "ScaleBarDialog"),
        "watermark": ("dialogs.watermark", "WatermarkDialog"),
        "converter": ("dialogs.batch_converter", "BatchConverterDialog"),
        "mosaic": ("dialogs.mosaic", "MosaicDialog"),
        "environment": ("dialogs.about", "EnvironmentInfoDialog"),
        "contact": ("dialogs.about", "ContactInfoDialog"),
    }

    def _assert_not_busy(self, manager):
        if getattr(manager, "_load_worker", None) is not None:
            raise ControlError("busy", "A stack is already loading", "Poll stack.frames, then retry.")
        if manager._render_blocks_load():
            raise ControlError("busy", "A render is still running", "Wait for render.state to finish, or cancel the render.")

    def _output_item(self, index):
        item = self.window.output_list.item(index)
        if item is None:
            raise ControlError("not_found", f"No output at index {index}")
        return item

    def _set_algorithm(self, args, *, fusion):
        method = _string(args, "id")
        self._validate_method_selection(method, args, fusion=fusion)
        if fusion:
            self.window.set_fusion_method(method)
            if "parameters" in args:
                self.window.set_fusion_parameters(method, args["parameters"])
            get_params = self.window.fusion_parameters_for
        else:
            self.window.set_alignment_method(method)
            if "parameters" in args:
                self.window.set_registration_parameters(method, args["parameters"])
            get_params = self.window.registration_parameters_for
        self.window.persist_settings()
        return {"id": method, "parameters": get_params(method)}

    def _cmd_ping(self, args):
        return {"pong": True, "version": app_display_version(), "schema": SCHEMA}

    def _cmd_app_info(self, args):
        import platform
        from importlib.util import find_spec
        from ui.algorithm_combo import desktop_fusion_lock_reason, fusion_label

        methods = []
        for spec in fusion_algorithms():
            reason = desktop_fusion_lock_reason(self.window, spec.id)
            methods.append({
                "id": spec.id, "label": fusion_label(spec), "category": spec.category,
                "experimental": spec.experimental, "legacy": spec.legacy,
                "available": not reason, "unavailable_reason": reason or None,
                "neural": spec.neural, "order_sensitive": spec.order_sensitive,
                "depth_map": spec.depth is not None, "weights": spec.weights,
                "parameters": [_spec_dict(p) for p in spec.parameters],
            })
        capabilities = {
            name: find_spec(pkg) is not None
            for name, pkg in (("torch", "torch"), ("heic", "pillow_heif"), ("raw", "rawpy"), ("dtcwt", "dtcwt"))
        }
        capabilities["pyqt"] = True
        try:
            from utils.platform_utils import cached_compute_gpu
            capabilities["gpu"] = cached_compute_gpu()
        except Exception:
            capabilities["gpu"] = None
        return {
            "version": app_display_version(), "pid": os.getpid(),
            "platform": platform.platform(), "python": sys.version.split()[0],
            "methods": methods,
            "registrations": [spec.id for spec in registration_algorithms()] + [CROP_ONLY_ALIGNMENT],
            "capabilities": capabilities,
            "control": {"schema": SCHEMA, "socket": self.socket_name,
                        "token_required": True, "commands": list(_COMMANDS)},
        }

    def _cmd_app_state(self, args):
        window = self.window
        from utils.logging_setup import debug_enabled
        from ui.algorithm_combo import desktop_fusion_lock_reason, fusion_label
        method = window.current_fusion_method()
        alignment = (CROP_ONLY_ALIGNMENT if getattr(window, 'is_crop_only_selected', lambda: False)()
                     else window.current_alignment_method())
        return {
            "stack": _stack_info(window),
            "method": {"id": method,
                       "label": fusion_label(get_fusion(method)) if method != "none" else "none",
                       "unavailable_reason": desktop_fusion_lock_reason(window, method) or None,
                       "parameters": window.fusion_parameters_for(method)},
            "alignment": {"id": alignment, "parameters": window.registration_parameters_for(alignment)},
            "options": {
                "base_correct": bool(window.chk_base_correct.isChecked()),
                "exposure_match": bool(window.chk_exposure_match.isChecked()),
                "reverse_order": bool(getattr(window, "stack_reverse_order", False)),
                "sharpen_output": bool(getattr(window, "sharpen_output", False)),
                "sharpen_strength": getattr(window, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
                "preview": self._default_render_preview,
                "thread_count": int(getattr(window, "thread_count", 0)),
                "use_gpu": bool(getattr(window, "use_gpu", False)),
                "tile_enabled": bool(getattr(window, "tile_enabled", True)),
                "tile_block_size": int(getattr(window, "tile_block_size", TILE_BLOCK_SIZE)),
                "tile_overlap": int(getattr(window, "tile_overlap", TILE_OVERLAP)),
                "tile_threshold": int(getattr(window, "tile_threshold", TILE_THRESHOLD)),
                "ai_batch_size": int(getattr(window, "ai_batch_size", 2)),
                "resource_preference": getattr(window, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
                "reg_downscale_width": int(getattr(window, "reg_downscale_width", 1024)),
                "storage_directory": getattr(window, "storage_directory", "") or "",
                "profile_performance": bool(getattr(window, "profile_performance", False)),
                "debug_logging": debug_enabled(),
            },
            "render": _render_state(window),
            "outputs": {"count": window.output_list.count(), "selected": window.output_list.currentRow()},
            "dialogs": self._dialog_list(),
            "view": _view_state(window),
            "context": _root_context(window),
        }

    def _cmd_app_quit(self, args):
        force = _boolean(args, "force", default=False)
        if force:
            self.window._force_quit = True
        QTimer.singleShot(100, self.window.close)
        return {"quitting": True, "force": force}

    def _cmd_stack_load(self, args):
        folder = _string(args, "folder", required=False)
        video = _string(args, "video", required=False)
        files = _path_list(args, "files")
        if not folder and not video and not files:
            raise ControlError("invalid_argument", "Provide folder, video or files")
        scale = _number(args, "scale", default=1.0)
        if not math.isfinite(scale) or scale <= 0:
            raise ControlError("invalid_argument", "scale must be positive")
        append = _boolean(args, "append", default=False)
        linear_raw = _boolean(args, "linear_raw", default=False)
        if linear_raw and video:
            raise ControlError("invalid_argument", "linear_raw requires a folder or files")
        manager = self.window.source_manager
        self._assert_not_busy(manager)
        kwargs = dict(scale=scale, append=append, on_error=_log.warning, non_interactive=True)
        if folder:
            load_id = manager._start_load_worker(folder=folder, linear_raw=linear_raw, **kwargs)
            source = folder
        elif video:
            load_id = manager._start_load_worker(video=video, **kwargs)
            source = video
        else:
            source = list(files)
            load_id = manager._start_load_worker(filepaths=source, linear_raw=linear_raw, **kwargs)
        return {"loading": True, "source": source, "load_id": load_id, "baseline_count": self._load_baseline}

    def _cmd_stack_frames(self, args):
        return {**_stack_info(self.window), "load": self._load_info()}

    def _cmd_stack_clear(self, args):
        self.window.source_manager.clear_image_stack()
        return {"cleared": True}

    def _cmd_stack_include(self, args):
        indices = args.get("indices")
        if not isinstance(indices, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
            raise ControlError("invalid_argument", "indices must be integers")
        include = _boolean(args, "include", default=True)
        window = self.window
        items = []
        for index in indices:
            if not 0 <= index < len(window.raw_images):
                raise ControlError("invalid_argument", f"Frame index out of range: {index}")
            item = window.file_list.item(index)
            if item is None:
                raise ControlError("not_found", f"No frame row at index {index}")
            items.append(item)
        state = Qt.CheckState.Checked if include else Qt.CheckState.Unchecked
        for item in items:
            blocked = window.file_list.blockSignals(True)
            try:
                item.setCheckState(state)
            finally:
                window.file_list.blockSignals(blocked)
            window.source_manager.on_item_changed(item)
        return _stack_info(window)

    def _cmd_method_set(self, args):
        return self._set_algorithm(args, fusion=True)

    def _cmd_method_parameters(self, args):
        method = _string(args, "id", required=False) or self.window.current_fusion_method()
        if method == "none":
            return {"id": "none", "parameters": {}, "specs": [], "depth": False}
        spec = get_fusion(method)
        return {
            "id": method, "parameters": self.window.fusion_parameters_for(method),
            "specs": [_spec_dict(p) for p in spec.parameters], "depth": spec.depth is not None,
        }

    def _cmd_align_set(self, args):
        return self._set_algorithm(args, fusion=False)

    def _validate_method_selection(self, method, args, *, fusion):
        from ui.algorithm_combo import desktop_alignment_lock_reason, desktop_fusion_lock_reason
        window = self.window
        if fusion:
            reason = desktop_fusion_lock_reason(window, method)
            if reason:
                raise ValueError(reason)
        else:
            if not getattr(window, '_restore_depth', 0) and (reason := desktop_alignment_lock_reason(window, method)):
                raise ValueError(reason)
            if method not in ('none', CROP_ONLY_ALIGNMENT):
                get_registration(method)
        combo = window.combo_fusion if fusion else window.combo_align
        if combo.findData(method) < 0:
            raise ValueError(f"{'Fusion' if fusion else 'Registration'} method is not in the selector: {method}")
        if "parameters" not in args:
            return
        values = args["parameters"]
        if not isinstance(values, dict):
            raise ControlError("invalid_argument", "parameters must be an object")
        if not fusion and method == CROP_ONLY_ALIGNMENT:
            if values:
                raise ValueError("Crop-only mode has no registration parameters")
            return
        if method == "none":
            if values:
                raise ValueError("Alignment-only output has no fusion parameters" if fusion
                                 else "Disabled registration has no parameters")
            return
        current = (window.fusion_parameters_for(method) if fusion else window.registration_parameters_for(method))
        resolver = resolve_fusion_parameters if fusion else desktop_registration_parameters
        resolver(method, {**current, **values})

    def _cmd_option_set(self, args):
        name = _string(args, "name")
        window = self.window
        boolean_options = {"base_correct", "exposure_match", "reverse_order", "use_gpu",
                           "sharpen_output", "tile_enabled", "preview", "profile_performance", "debug_logging"}
        integer_options = {"thread_count": 0, "tile_block_size": 64, "tile_overlap": 0,
                           "tile_threshold": 1, "ai_batch_size": 1, "reg_downscale_width": 64}
        if "value" not in args:
            raise ControlError("invalid_argument", "value is required")
        if name in boolean_options:
            value = _boolean(args, "value", required=True)
        elif name in integer_options:
            value = _integer(args, "value", required=True, minimum=integer_options[name])
        elif name == "sharpen_strength":
            window.set_sharpen_strength(args["value"])
            return {"name": name, "value": window.sharpen_strength}
        elif name == "resource_preference":
            value = _string(args, "value", choices=("balanced", "responsive", "maximum"))
        elif name == "storage_directory":
            value = "" if args["value"] is None else _string(args, "value", required=False)
            value = os.path.abspath(value) if value else ""
        else:
            raise ControlError("invalid_argument", f"Unknown option: {name}")

        if name in ("tile_block_size", "tile_overlap"):
            block = value if name == "tile_block_size" else window.tile_block_size
            overlap = value if name == "tile_overlap" else window.tile_overlap
            if overlap >= block:
                raise ControlError("invalid_argument", "tile_overlap must be less than tile_block_size")

        if name in ("base_correct", "exposure_match"):
            window.set_brightness_option(name, window.current_fusion_method(), value)
            window._sync_brightness_checkboxes()
            value = getattr(window, "chk_" + name).isChecked()
        elif name == "reverse_order":
            window.set_reverse_order(value)
            checkbox = getattr(window, "chk_reverse_order", None)
            if checkbox is not None:
                blocked = checkbox.blockSignals(True)
                checkbox.setChecked(value)
                checkbox.blockSignals(blocked)
            value = window.stack_reverse_order
        elif name == "sharpen_output":
            window.chk_sharpen_output.setChecked(value)
            return {"name": name, "value": window.sharpen_output}
        elif name == "use_gpu":
            window.set_use_gpu(value)
            value = window.use_gpu
        elif name == "preview":
            self._default_render_preview = value
            return {"name": name, "value": value}
        elif name == "storage_directory":
            from core.frame_storage import configure_storage_directory
            try:
                configure_storage_directory(value)
            except OSError as error:
                raise ControlError("invalid_argument", f"Temporary directory is not writable: {error}") from error
            window.storage_directory = value
        elif name == "debug_logging":
            from utils.logging_setup import set_log_level
            set_log_level("DEBUG" if value else "INFO")
        else:
            setattr(window, name, value)
            value = getattr(window, name)
        window.persist_settings()
        return {"name": name, "value": value}

    def _cmd_render_start(self, args):
        manager = self.window.render_manager
        worker = getattr(manager, "worker", None)
        if (worker is not None and worker.isRunning()) or getattr(manager, '_pending_storage', None) is not None:
            raise ControlError("busy", *self._RENDER_ERRORS["busy"][1:])
        crop_only = getattr(self.window, 'is_crop_only_selected', lambda: False)()
        preview = _boolean(args, "preview", default=self._default_render_preview and not crop_only)
        if crop_only:
            if preview:
                raise ControlError("invalid_argument", "Crop-only mode requires a full render.")
            method, alignment = "none", CROP_ONLY_ALIGNMENT
        else:
            method, alignment = self.window.current_fusion_method(), self.window.current_alignment_method()
        if method == "none" and alignment == "none":
            raise ControlError("invalid_argument", "Select a fusion method or an alignment method first",
                               "method.set id=none renders the aligned stack only; with alignment 'none' there is nothing to do.")
        confirm = _boolean(args, "confirm", default=False)
        roi_mode = _string(args, "roi_mode", required=False)
        roi_choice = None
        if roi_mode is not None:
            if roi_mode not in ("crop", "paste"):
                raise ControlError("invalid_argument", "roi_mode must be 'crop' or 'paste'")
            roi_choice = {"mode": roi_mode, "base_index": _integer(args, "roi_base_index", default=0, minimum=0)}
        before = self._render_id
        try:
            status = manager.start_render(interactive=False, confirmed=confirm, preview=preview, roi_choice=roi_choice)
        except ValueError as error:
            raise ControlError("invalid_argument", str(error)) from error
        if status == 'preflight':
            def start(complete):
                def finished(final_status):
                    try:
                        complete(True, self._render_start_response(final_status, before, method, alignment, preview))
                    except ControlError as error:
                        complete(False, error)
                return manager.set_storage_completion(finished)
            return _DeferredResponse(start)
        return self._render_start_response(status, before, method, alignment, preview)

    def _render_start_response(self, status, before, method, alignment, preview):
        manager = self.window.render_manager
        storage = getattr(manager, "last_storage_assessment", None)
        if status == "started":
            if self._render_id == before:
                self._render_id += 1
            reply = {"started": True, "render_id": self._render_id,
                     "method": method, "alignment": alignment, "preview": preview}
            if storage is not None:
                reply["storage"] = storage
            return reply
        if status == "no_frames":
            if alignment == CROP_ONLY_ALIGNMENT:
                raise ControlError("invalid_argument", trans.t('center_crop_stack_empty'))
            raise ControlError("invalid_argument", "At least two usable frames are required",
                               "Load a stack or include more frames first.")
        if status in ("sensor_history_unsupported", "sensor_roi_unsupported", "roi_outside_image"):
            raise ControlError("invalid_argument", manager.last_error)
        if status == "cancelled":
            raise _ControlCancelled("The render was cancelled before it started", "Retry render.start.")
        if status in self._RENDER_ERRORS:
            code, message, hint = self._RENDER_ERRORS[status]
            details = {"storage": storage} if status in ("confirm_storage", "insufficient_storage") else None
            raise ControlError(code, message, hint, details=details)
        raise ControlError("internal", f"Render did not start ({status})")

    def _cmd_render_cancel(self, args):
        manager = self.window.render_manager
        cancel = getattr(manager, 'cancel_storage_preflight', None)
        if callable(cancel) and cancel():
            return {"cancelling": True, "render_id": self._render_id}
        context_worker = getattr(manager, 'context_worker', None)
        if context_worker is not None:
            context_worker.cancel()
            return {"cancelling": True, "render_id": self._render_id}
        worker = getattr(manager, "worker", None)
        if worker is None:
            return {"cancelling": False}
        worker.is_cancelled = True
        return {"cancelling": True, "render_id": self._render_id}

    def _cmd_render_state(self, args):
        return {**_render_state(self.window), "render_id": self._render_id}

    def _cmd_render_result(self, args):
        state = _render_state(self.window)
        result = dict(state.get("result") or {})
        image = getattr(self.window, "fusion_result", None)
        if image is not None:
            result.setdefault("shape", list(image.shape))
            result.setdefault("dtype", str(image.dtype))
        outputs = self._cmd_output_list({})
        row = self.window.output_list.currentRow()
        result["output"] = next((r for r in outputs["records"] if r["index"] == row), None)
        report = getattr(self.window.render_manager, "performance_report", None)
        if report:
            result["performance"] = report
        return result

    def _cmd_output_list(self, args):
        window = self.window
        manager = window.output_manager
        records = []
        for row in range(window.output_list.count()):
            item = window.output_list.item(row)
            record = manager.record_for_item(item)
            image = record.image if record is not None else None
            records.append({
                "index": row, "label": item.text() if item is not None else "",
                "kind": getattr(record, "kind", None),
                "exported": bool(getattr(record, "exported", False)),
                "retouchable": bool(getattr(record, "retouchable", False)),
                "export_path": getattr(record, "export_path", None),
                "shape": list(image.shape) if image is not None else None,
                "dtype": str(image.dtype) if image is not None else None,
            })
        return {"count": len(records), "selected": window.output_list.currentRow(), "records": records}

    def _cmd_output_select(self, args):
        index = _integer(args, "index", required=True, minimum=0)
        item = self._output_item(index)
        self.window.output_list.setCurrentItem(item)
        return {"selected": index, "label": item.text()}

    def _cmd_output_display(self, args):
        index = _integer(args, "index", required=True, minimum=0)
        self.window.output_list.setCurrentItem(self._output_item(index))
        self.window.output_manager.display_current_output_row(index)
        return {"displayed": True}

    def _cmd_output_export(self, args):
        from copy import deepcopy
        from dataclasses import replace
        path = _string(args, "path")
        window = self.window
        index = _integer(args, "index", required=False, default=window.output_list.currentRow(), minimum=0)
        item = self._output_item(index)
        manager = window.output_manager
        original = manager.record_for_item(item)
        if original is None:
            raise ControlError("not_found", "Output record is unavailable")
        record = replace(original, scale_bar_config=deepcopy(original.scale_bar_config))
        target = window.export_manager.normalize_export_path(path)
        labels = window.label_manager.snapshot()
        if getattr(original, "kind", None) == "aligned":
            written = manager._export_aligned_record(record, destination=os.path.dirname(target) or None,
                                                     labels_snapshot=labels)
            if not written:
                raise ControlError("internal", "The aligned stack was not written")
            manager._mark_record_exported(original, record.image, written, manager._annotation_state(record, labels))
            return {"path": written, "written": True, "index": index, "kind": "aligned"}
        if os.path.splitext(target)[1].lower() == '.dng':
            deferred = _DeferredResponse(lambda complete: manager.start_linear_dng_export(
                record, original, target, labels, completion=complete, show_progress=False))
            deferred.result = {"path": target, "written": True, "index": index}
            return deferred
        manager._write_record(record, target, labels)
        manager._mark_record_exported(original, record.image, target, manager._annotation_state(record, labels))
        return {"path": target, "written": True, "index": index}

    def _cmd_output_delete(self, args):
        index = _integer(args, "index", required=True, minimum=0)
        force = _boolean(args, "force", default=False)
        window = self.window
        item = self._output_item(index)
        manager = window.output_manager
        record = manager.record_for_item(item)
        if record is not None and record.protected and not force:
            raise ControlError("confirm_required", "The output is an unexported retouch/compare result",
                               "Export it first, or retry with force=true to discard it.")
        manager._remove_row(index)
        count = window.output_list.count()
        if count:
            current = window.output_list.currentRow()
            new_index = max(0, min(current - 1 if current > index else current, count - 1))
            window.output_list.setCurrentRow(new_index)
            manager.display_output_image_in_result_view(window.output_list.item(new_index))
        else:
            manager._sync_output_selection_after_removal(0)
        return {"deleted": True, "index": index}

    def _cmd_project_save(self, args):
        from utils.project_file import save_project
        window = self.window
        path = _string(args, "path") if "path" in args else getattr(window, "project_path", None)
        if not path:
            raise ControlError("invalid_argument", "No path given and no project open",
                               "Pass path=... or open a project first.")
        ok, error = save_project(window, path)
        if not ok:
            raise ControlError("invalid_argument", error or "Project was not saved")
        window.project_path = path
        window._clear_project_dirty()
        return {"saved": True, "path": path}

    def _cmd_project_open(self, args):
        from utils.project_file import apply_project, validate_project
        path = _string(args, "path")
        force = _boolean(args, "force", default=False)
        window = self.window
        if getattr(window, "_project_dirty", False) and not force:
            raise ControlError("confirm_required", "The open project has unsaved changes",
                               "Save it with project.save, or retry with force=true to discard the changes.")
        ok, error, state = validate_project(path)
        if not ok:
            raise ControlError("invalid_argument", error or "Project is invalid")
        self._assert_not_busy(window.source_manager)

        def loaded():
            window.project_path = path
            window._clear_project_dirty()
            window.add_recent_project(path)

        try:
            apply_project(window, state, on_loaded=loaded, on_error=_log.warning)
        except Exception as error:
            raise ControlError("invalid_argument", str(error)) from error
        return {"loading": True, "path": path, "load_id": self._load_id, "discarded_unsaved": bool(force)}

    @staticmethod
    def _dialog_busy(dialog):
        importing_stack = (getattr(dialog, "_import_busy", False)
                           and getattr(dialog, "_import_mode", None) != "thumbnails")
        if any(getattr(dialog, attr, False) for attr in ("_source_loading", "_busy", "_close_pending")) or importing_stack:
            return True
        if getattr(dialog, "_closing", False) and (
            getattr(dialog, "_pixel_worker", None) is not None or getattr(dialog, "_region_worker", None) is not None
        ):
            return True
        if getattr(getattr(dialog, "sensor_cleanup", None), "_pending", False): return True
        return any(
            getattr(getattr(dialog, attr, None), "isRunning", lambda: False)()
            for attr in ("_worker", "worker", "_export_worker")
        )

    def _window_entries(self):
        return [(name, widget) for name, widget in self._roots().items() if name != "main"]

    def _dialog_list(self):
        managed = {id(d) for d in self._dialogs.values()}
        active_modal, active_window = QApplication.activeModalWidget(), QApplication.activeWindow()
        return [{
            "index": index, "root": name,
            "title": dialog.windowTitle() or dialog.objectName() or type(dialog).__name__,
            "class": "QFileDialog" if isinstance(dialog, QFileDialog) else type(dialog).__name__,
            "visible": True, "modal": bool(dialog.isModal()),
            "popup": name.startswith("popup["), "managed": id(dialog) in managed,
            "active": dialog is active_modal or dialog is active_window,
            "busy": self._dialog_busy(dialog),
        } for index, (name, dialog) in enumerate(self._window_entries())]

    def _existing_dialog(self, name):
        existing = self._dialogs.get(name)
        if existing is not None and not sip.isdeleted(existing):
            if existing.isVisible():
                existing.raise_()
                existing.activateWindow()
                return {"opened": True, "title": existing.windowTitle(), "existing": True}
            self._dialogs.pop(name, None)
            existing.close()
        return None

    def _open_dialog(self, name, dialog):
        if (reused := self._existing_dialog(name)) is not None:
            return reused
        dialog.setModal(False)

        def forget(*_args):
            if self._dialogs.get(name) is dialog:
                self._dialogs.pop(name, None)

        dialog.finished.connect(forget)
        dialog.destroyed.connect(forget)
        if name == "batch":
            dialog.accepted.connect(lambda d=dialog: self._start_batch(d))
        if name in ('settings', 'batch', 'feedback', 'scalebar', 'watermark', 'converter', 'mosaic', 'render_settings', 'welcome'):
            dialog.finished.connect(dialog.deleteLater)
        self._dialogs[name] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return {"opened": True, "title": dialog.windowTitle()}

    def _start_batch(self, dialog):
        try:
            self.window._start_batch_from_dialog(dialog)
        except Exception:
            _log.exception("control: batch start failed")

    def _cmd_dialog_open(self, args):
        import importlib

        name = _string(args, "name")
        window = self.window
        if name == "mosaic" and not experimental_enabled(window):
            raise ControlError("invalid_argument", trans.t("experimental_locked_hint"))
        if (reused := self._existing_dialog(name)) is not None:
            return reused
        if name in self._SIMPLE_DIALOGS:
            mod_name, cls_name = self._SIMPLE_DIALOGS[name]
            dialog = getattr(importlib.import_module(mod_name), cls_name)(window)
        elif name == "batch":
            from dialogs.batch import BatchProcessingDialog
            folders = _path_list(args, "folders")
            output_dir = args.get("output_dir")
            if output_dir is not None and (not isinstance(output_dir, str) or not output_dir):
                raise ControlError("invalid_argument", "output_dir must be a path")
            dialog = BatchProcessingDialog(window)
            if folders is not None:
                dialog.add_folders_to_list(folders)
            if output_dir is not None:
                dialog.rb_custom_folder.setChecked(True)
                dialog.custom_folder_path.setText(output_dir)
        elif name == "compare":
            if len(getattr(window, "raw_images", []) or []) < 2:
                raise ControlError("invalid_argument", "Comparison needs at least two loaded frames")
            from dialogs.compare import CompareDialog
            dialog = CompareDialog(window)
        elif name == 'dust':
            raise ControlError('invalid_argument', trans.t('development_unavailable_hint'))
        elif name == "retouch":
            dialog = self._retouch_dialog()
        elif name == "welcome":
            from dialogs.welcome import WelcomeDialog
            dialog = WelcomeDialog(window, main_window=window)
        else:
            raise ControlError("invalid_argument", f"Unknown dialog: {name}")
        return self._open_dialog(name, dialog)

    def _retouch_dialog(self):
        window = self.window
        item = window.output_list.currentItem()
        if item is None and window.output_list.count() == 1:
            item = window.output_list.item(0)
        if item is None:
            raise ControlError("invalid_argument", "Select an output first")
        record = window.output_manager.record_for_item(item)
        if record is None or not record.retouchable:
            raise ControlError("invalid_argument", "The selected output has no retouchable source")
        from dialogs.retouch import RetouchDialog
        return RetouchDialog(window, record=record, apply_callback=window._apply_retouch_output)

    def _cmd_dialog_list(self, args):
        return {"dialogs": self._dialog_list()}

    def _find_dialog(self, args):
        index = _integer(args, "index", required=False, default=None, minimum=0)
        title = _string(args, "title", required=False)
        root_name = _string(args, "root", required=False)
        entries = self._window_entries()
        if root_name is not None:
            for name, dialog in entries:
                if name == root_name:
                    return dialog
            raise ControlError("not_found", f"No window root: {root_name}")
        if index is not None:
            if index >= len(entries):
                raise ControlError("not_found", f"No window at index {index}")
            return entries[index][1]
        if title is None:
            if len(entries) == 1:
                return entries[0][1]
            if not entries:
                raise ControlError("not_found", "No dialog or popup is open")
            raise ControlError("invalid_argument", "Several windows are open; provide index or title")
        matches = [d for _n, d in entries if title.casefold() in (d.windowTitle() or "").casefold()]
        if not matches:
            raise ControlError("not_found", f"No dialog titled {title!r}")
        if len(matches) > 1:
            raise ControlError("invalid_argument", f"Several dialogs match {title!r}; provide index")
        return matches[0]

    def _cmd_dialog_close(self, args):
        return {"closed": self._find_dialog(args).close()}

    def _cmd_dialog_accept(self, args):
        from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QPushButton
        from dialogs.batch_converter import BatchConverterDialog
        dialog = self._find_dialog(args)
        title = dialog.windowTitle()
        if self._dialog_busy(dialog):
            raise ControlError("busy", "The dialog is still working", "Poll dialog.list until busy is false, then retry.")
        if isinstance(dialog, BatchConverterDialog):
            raise ControlError("unsupported", "The converter has no OK action",
                               "Use ui.click on Convert, or close it with dialog.close.")
        if not hasattr(dialog, "accept"):
            raise ControlError("unsupported", f"{type(dialog).__name__} has no accept()")
        apply_button = getattr(dialog, "btn_apply", None)
        if isinstance(apply_button, QPushButton) and apply_button.isEnabled():
            apply_button.click()
        ok_button = getattr(dialog, "btn_start", None)
        if not isinstance(ok_button, QPushButton):
            ok_button = getattr(dialog, "btn_ok", None)
        if not isinstance(ok_button, QPushButton):
            ok_button = next((b.button(QDialogButtonBox.StandardButton.Ok)
                              for b in dialog.findChildren(QDialogButtonBox)
                              if b.button(QDialogButtonBox.StandardButton.Ok) is not None), None)
        if isinstance(ok_button, QPushButton):
            if not ok_button.isEnabled():
                raise ControlError("invalid_argument", "The dialog's OK action is disabled",
                                   "Complete the dialog's inputs (see ui.tree), then retry.")
            ok_button.click()
        else:
            dialog.accept()
        try:
            still_open = dialog.isVisible()
        except RuntimeError:
            still_open = False
        if still_open:
            if getattr(dialog, "_close_result", None) == QDialog.DialogCode.Accepted:
                return {"accepted": True, "title": title}
            if self._dialog_busy(dialog):
                raise ControlError("busy", "The dialog is still working", "Poll dialog.list until busy is false, then retry.")
            raise ControlError("invalid_argument", "The dialog did not accept its inputs",
                               "Check the dialog for invalid inputs or required confirmation.")
        return {"accepted": True, "title": title}

    def _cmd_dialog_reject(self, args):
        dialog = self._find_dialog(args)
        if not hasattr(dialog, "reject"):
            raise ControlError("unsupported", f"{type(dialog).__name__} has no reject()")
        title = dialog.windowTitle()
        dialog.reject()
        return {"rejected": sip.isdeleted(dialog) or not dialog.isVisible(), "title": title}

    def _find_typed_dialog(self, args, cls, not_found_msg, wrong_type_msg, hint=None, *, prefer_active=False):
        index = _integer(args, "index", required=False, default=None, minimum=0)
        title = _string(args, "title", required=False)
        candidates = [w for w in QApplication.topLevelWidgets() if isinstance(w, cls) and _dialog_candidate(w)]
        if prefer_active and not candidates:
            active = QApplication.activeModalWidget()
            if isinstance(active, cls):
                candidates = [active]
        if prefer_active and not candidates:
            raise ControlError("not_found", not_found_msg, hint)
        if index is not None or title is not None:
            dialog = self._find_dialog({"index": index, "title": title})
            if not isinstance(dialog, cls):
                raise ControlError("invalid_argument", wrong_type_msg)
            return dialog
        if not candidates:
            raise ControlError("not_found", not_found_msg, hint)
        if prefer_active:
            active = QApplication.activeModalWidget()
            return active if active in candidates else candidates[-1]
        return candidates[-1]

    def _cmd_dialog_color(self, args):
        value = _string(args, "color")
        color = QColor(value)
        if not color.isValid():
            raise ControlError("invalid_argument", f"Not a color: {value}")
        dialog = self._find_typed_dialog(args, QColorDialog, "No color dialog is open",
                                         "The selected window is not a color dialog")
        dialog.setCurrentColor(color)
        dialog.accept()
        return {"accepted": True, "color": color.name()}

    def _cmd_dialog_file(self, args):
        """Answer a file/directory picker opened by a menu action or dialog."""
        from utils.file_dialogs import native_picker_active
        if native_picker_active():
            raise ControlError("busy", "A native file picker is open")
        path = _string(args, "path", required=False)
        cancel = _boolean(args, "cancel", default=False)
        dialog = self._find_typed_dialog(
            args, QFileDialog, "No file dialog is open",
            "The selected window is not a file dialog",
            "Trigger the action, then poll dialog.list for a QFileDialog entry.",
            prefer_active=True,
        )
        if cancel:
            _invoke(dialog, "reject")
            return {"cancelled": True}
        if not path:
            raise ControlError("invalid_argument", "path is required unless cancel")
        path = os.path.abspath(os.path.expanduser(path))
        try:
            mode = dialog.fileMode()
        except RuntimeError:
            mode = QFileDialog.FileMode.Directory if os.path.isdir(path) else QFileDialog.FileMode.ExistingFile
        if mode == QFileDialog.FileMode.Directory:
            if not os.path.isdir(path):
                raise ControlError("invalid_argument", f"Not a directory: {path}")
            _invoke(dialog, "setDirectory", path)
        else:
            try:
                edit = dialog.findChild(QLineEdit, "fileNameEdit")
            except RuntimeError:
                edit = None
            if edit is not None:
                try:
                    edit.setText(path)
                except RuntimeError:
                    _invoke(dialog, "selectFile", path)
            else:
                _invoke(dialog, "selectFile", path)
        _invoke(dialog, "accept")
        try:
            selected = list(dialog.selectedFiles())
        except RuntimeError:
            selected = [path]
        return {"accepted": True, "path": path, "mode": str(mode.name), "selected": selected}

    def _cmd_batch_state(self, args):
        manager = getattr(self.window, "batch_manager", None)
        thread = getattr(manager, "_thread", None)
        busy = bool(manager is not None and getattr(manager, "_worker", None) is not None
                    and thread is not None and thread.isRunning())
        return {"busy": busy, "results": getattr(manager, "last_results", None),
                "error": getattr(manager, "last_error", None)}

    def _cmd_batch_cancel(self, args):
        worker = getattr(getattr(self.window, "batch_manager", None), "_worker", None)
        if worker is not None:
            worker.cancel()
            return {"cancelling": True}
        return {"cancelling": False}

    def _roots(self):
        from ui.control_surface import window_roots
        return window_roots(self.window)

    def _select_roots(self, window_name):
        roots = self._roots()
        if window_name:
            if window_name not in roots:
                raise ControlError("not_found", f"Unknown window: {window_name}")
            return {window_name: roots[window_name]}
        return roots

    def _resolve_target(self, args, *, required=True, allow_focus=False):
        from ui.control_surface import resolve_path
        path = _string(args, "path", required=required)
        if path:
            return path, resolve_path(self._roots(), path)
        if allow_focus:
            widget = QApplication.focusWidget()
            if widget is None:
                raise ControlError("not_found", "No widget has focus")
            return None, widget
        return None, self._roots()["main"]

    def _schedule_trigger(self, action, *, retry_on_picker=False):
        from utils.file_dialogs import control_picker_context, native_picker_active

        def fire():
            if sip.isdeleted(action) or sip.isdeleted(self.window) or getattr(self.window, '_shutting_down', False):
                return
            if retry_on_picker and (native_picker_active() or isinstance(QApplication.activeModalWidget(), QFileDialog)):
                QTimer.singleShot(100, fire)
                return
            with control_picker_context():
                action.trigger()

        QTimer.singleShot(100, fire)

    def _cmd_ui_actions(self, args):
        from ui.control_surface import action_catalog
        return {"actions": action_catalog(self.window)}

    def _cmd_ui_trigger(self, args):
        from ui.control_surface import find_action
        from utils.file_dialogs import native_picker_active
        key = _string(args, "key")
        if native_picker_active() or isinstance(QApplication.activeModalWidget(), QFileDialog):
            raise ControlError("busy", "A file picker is open")
        action = find_action(self.window, key)
        if action is None or not hasattr(action, "trigger"):
            raise ControlError("not_found", f"Unknown action: {key}")
        if not action.isEnabled():
            raise ControlError("busy", f"Action is disabled: {key}")
        self._schedule_trigger(action, retry_on_picker=True)
        return {"scheduled": True, "key": key}

    def _cmd_ui_tree(self, args):
        from ui.control_surface import widget_tree
        window = _string(args, "window", required=False)
        depth = _integer(args, "depth", required=False, default=8)
        roots = self._select_roots(window)
        if window:
            return widget_tree(roots[window], depth, window)
        return [widget_tree(root, depth, name) for name, root in roots.items()]

    def _cmd_ui_find(self, args):
        from ui.control_surface import find_widgets
        object_name = _string(args, "control_id", required=False) or _string(args, "object_name", required=False)
        return {"matches": find_widgets(
            self._select_roots(_string(args, "window", required=False)),
            object_name, _string(args, "class", required=False), _string(args, "text", required=False),
        )}

    def _cmd_ui_click(self, args):
        from ui.control_surface import click_widget
        _, widget = self._resolve_target(args)
        return click_widget(widget, asynchronous=_boolean(args, "async", default=False))

    def _cmd_ui_set(self, args):
        from ui.control_surface import set_widget_value
        path, widget = self._resolve_target(args)
        if "value" not in args:
            raise ControlError("invalid_argument", "value is required")
        return {"path": path, "value": set_widget_value(widget, args["value"])}

    def _cmd_ui_grab(self, args):
        from ui.control_surface import grab_widget
        output = _string(args, "output")
        _, widget = self._resolve_target(args, required=False)
        return grab_widget(widget, output)

    def _cmd_ui_context(self, args):
        from ui.control_surface import root_context
        return {
            **root_context(self.window),
            "view": _view_state(self.window),
            "stack": _stack_info(self.window),
            "render": _render_state(self.window),
            "dialogs": self._dialog_list(),
        }

    def _cmd_ui_focus(self, args):
        from ui.control_surface import focus_widget
        path, widget = self._resolve_target(args)
        return {"path": path, **focus_widget(widget)}

    def _cmd_ui_menu(self, args):
        """List or trigger actions in the open context menu."""
        menu = QApplication.activePopupWidget()
        if not isinstance(menu, QMenu):
            candidates = [w for w in QApplication.topLevelWidgets() if isinstance(w, QMenu) and w.isVisible()]
            menu = candidates[-1] if candidates else None
        if menu is None:
            raise ControlError("not_found", "No context menu is open")
        menu_actions = menu.actions()
        actions = [{
            "index": i, "text": a.text(), "enabled": bool(a.isEnabled()),
            "separator": bool(a.isSeparator()), "checkable": bool(a.isCheckable()),
            "checked": bool(a.isChecked()), "submenu": a.menu() is not None,
            "shortcut": a.shortcut().toString(),
        } for i, a in enumerate(menu_actions)]
        if "action" not in args and "index" not in args:
            return {"title": menu.title(), "actions": actions}
        action = args.get("action")
        if action is not None:
            selected = next((a for a in menu_actions if a.text().casefold() == str(action).casefold()), None)
            if selected is None:
                raise ControlError("not_found", f"No menu action: {action}")
        else:
            index = _integer(args, "index", required=True, minimum=0)
            if index >= len(menu_actions):
                raise ControlError("not_found", f"No menu action at {index}")
            selected = menu_actions[index]
        if not selected.isEnabled() or selected.isSeparator():
            raise ControlError("busy", "Menu action is not usable")
        idx = menu_actions.index(selected)
        if selected.menu() is not None:
            menu.setActiveAction(selected)
            return {"opened": selected.text(), "index": idx}
        self._schedule_trigger(selected)
        return {"scheduled": True, "triggered": selected.text(), "index": idx}

    def _cmd_ui_mouse(self, args):
        from ui.control_surface import send_mouse
        steps = _integer(args, "steps", required=True, default=12, minimum=1)
        if steps > MAX_MOUSE_STEPS:
            raise ControlError("invalid_argument", f"steps must be between 1 and {MAX_MOUSE_STEPS}")
        action = _string(args, "action", choices=(
            "click", "double_click", "right_click", "middle_click",
            "press", "release", "move", "drag", "wheel"))
        _, widget = self._resolve_target(args)
        return send_mouse(
            widget, action, x=_number(args, "x", default=0), y=_number(args, "y", default=0),
            to_x=_number(args, "to_x"), to_y=_number(args, "to_y"), steps=steps,
            button=args.get("button", "left"), modifiers=args.get("modifiers"),
            delta=_number(args, "delta", default=-120),
        )

    def _cmd_ui_key(self, args):
        from ui.control_surface import send_key
        _, widget = self._resolve_target(args, required=False, allow_focus=True)
        action = _string(args, "action", required=False, default="click", choices=("click", "press", "release"))
        key, text = args.get("key"), args.get("text")
        if key is None and text is None:
            raise ControlError("invalid_argument", "Provide key or text")
        return send_key(widget, key=key, text=text, action=action, modifiers=args.get("modifiers"))

    def _cmd_ui_type(self, args):
        from ui.control_surface import send_key
        text = _string(args, "text", required=False)
        if text is None or not isinstance(text, str):
            raise ControlError("invalid_argument", "text is required")
        _, widget = self._resolve_target(args, required=False, allow_focus=True)
        result = send_key(widget, text=text)
        if _boolean(args, "submit", default=False):
            send_key(widget, key="Enter")
            result["submitted"] = True
        return result
