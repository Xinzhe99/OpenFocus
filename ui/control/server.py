"""Local command server that drives the live OpenFocus window.

Every command runs on the GUI thread, so it uses the same controllers and
dialogs the UI uses. Long operations return immediately; clients poll state.
"""
import faulthandler
import os
import secrets
import socket
import stat
import sys
import tempfile
import threading
import time

from PyQt6.QtCore import QDir, QObject, QTimer
from PyQt6.QtNetwork import QLocalServer

from constants import app_display_version
from core.control.protocol import (
    COMMANDS as _COMMANDS, ControlError, MAX_LINE, SOCKET_PREFIX,
    clear_discovery, decode, encode, error_response, ok_response,
    write_discovery,
)
from locales import trans
from ui.control._helpers import (
    _string,
    _TELEMETRY_ACTIONS,
    _ControlCancelled,
    _DeferredResponse,
    _record_control_response,
)
from ui.control._ui_handlers import _UIHandlersMixin
from ui.control._workflow_handlers import _WorkflowHandlersMixin
from ui.control.color_dialogs import (
    install_non_native_color_dialogs,
    uninstall_non_native_color_dialogs,
)
from utils.logging_setup import get_logger

_log = get_logger(__name__)
# QLocalSocket reserves two bytes in sun_path on Linux and one on macOS.
_UNIX_SOCKET_PATH_MAX = 106 if sys.platform == 'linux' else 103


class ControlServer(_WorkflowHandlersMixin, _UIHandlersMixin, QObject):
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
                os.chmod(path, 0o700, **({"follow_symlinks": False} if os.chmod in getattr(os, "supports_follow_symlinks", (os.chmod,)) else {}))
                listener.listen(50)
            if not self._server.listen(listener.fileno()):
                raise RuntimeError(self._server.errorString())
            listener.detach()
        except BaseException as error:
            self._cleanup_unix_endpoint()
            if listener is not None:
                listener.close()
            if self._unix_stage is not None:
                self._unix_stage.cleanup()
                self._unix_stage = None
            if isinstance(error, (OSError, ValueError, RuntimeError)):
                raise RuntimeError(f"Could not listen on {self.socket_name}: {error}") from error
            raise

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
            from ui.file_dialogs import control_picker_context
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
