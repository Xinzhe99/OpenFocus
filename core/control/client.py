"""Client side of the GUI control channel.

Uses pure Python standard-library local IPC (Unix domain sockets on POSIX and
Win32 named pipes on Windows) so ``openfocus ctl`` works even in headless PyPI
installations without PyQt6.
"""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

from core.control.protocol import (
    ControlError, MAX_LINE, decode, discovery_path, encode,
    read_discovery, request_payload,
)

_PATH_ARG_KEYS = ("path", "folder", "video", "file", "output", "output_dir")
_PATH_LIST_KEYS = ("files", "folders")


def _resolve_paths(args: Any, cmd: str | None = None) -> Any:
    if not isinstance(args, dict):
        return args

    def absolute(value: Any) -> Any:
        if not isinstance(value, str) or not value:
            return value
        if "://" in value:
            return value
        return os.path.abspath(os.path.expanduser(value))

    resolved = dict(args)
    widget_path = isinstance(cmd, str) and cmd.startswith("ui.")
    for key in _PATH_ARG_KEYS:
        if key in resolved:
            if key == "path" and widget_path:
                continue
            resolved[key] = absolute(resolved[key])
    for key in _PATH_LIST_KEYS:
        value = resolved.get(key)
        if isinstance(value, list):
            resolved[key] = [absolute(item) for item in value]
    return resolved


def _posix_socket_candidates(socket_name: str) -> list[str]:
    if "/" in socket_name:
        return [socket_name]
    candidates = [os.path.join(tempfile.gettempdir(), socket_name)]
    tmp_fallback = f"/tmp/{socket_name}"
    if tmp_fallback not in candidates:
        candidates.append(tmp_fallback)
    return candidates


class _PosixLocalStream:
    """Blocking Unix domain socket stream compatible with Qt QLocalServer."""

    def __init__(self) -> None:
        self._sock: socket.socket | None = None

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self, socket_name: str, timeout: float, verb: str = "connect to") -> None:
        self.close()
        deadline = time.monotonic() + max(0.05, float(timeout))
        candidates = _posix_socket_candidates(socket_name)
        last_error: OSError | None = None
        af_unix = getattr(socket, "AF_UNIX", None)
        if af_unix is None:
            raise ControlError("unsupported", "Unix domain sockets are unavailable on this platform")
        while True:
            for candidate in candidates:
                sock = socket.socket(af_unix, socket.SOCK_STREAM)
                remaining = max(0.05, deadline - time.monotonic())
                sock.settimeout(remaining)
                try:
                    sock.connect(candidate)
                    self._sock = sock
                    return
                except OSError as exc:
                    sock.close()
                    last_error = exc
            if time.monotonic() >= deadline or (
                last_error is not None and last_error.errno not in (errno.EAGAIN, errno.EINTR)
            ):
                break
            time.sleep(0.01)
        detail = str(last_error) if last_error is not None else "connection failed"
        raise ControlError(
            "not_running",
            f"Could not {verb} {socket_name}: {detail}",
            "The GUI may have exited; launch it with `openfocus gui`.",
        )

    def send_all(self, data: bytes, timeout: float) -> bool:
        sock = self._sock
        if sock is None:
            return False
        sock.settimeout(max(0.05, float(timeout)))
        try:
            sock.sendall(data)
            return True
        except OSError:
            return False

    def recv_chunk(self, max_bytes: int, timeout: float) -> bytes | None:
        """Read up to ``max_bytes``; returns ``b''`` on EOF or ``None`` on timeout."""
        sock = self._sock
        if sock is None:
            return b""
        sock.settimeout(max(0.01, float(timeout)))
        try:
            return sock.recv(max_bytes)
        except socket.timeout:
            return None
        except OSError:
            return b""

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


class _WindowsNamedPipeStream:
    """Win32 named-pipe client compatible with Qt QLocalServer on Windows."""

    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _OPEN_EXISTING = 3
    _INVALID_HANDLE_VALUE = -1
    _ERROR_PIPE_BUSY = 231

    def __init__(self) -> None:
        self._handle: int | None = None

    @property
    def connected(self) -> bool:
        return self._handle is not None

    @staticmethod
    def _kernel32() -> Any:
        import ctypes
        from ctypes import wintypes

        kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        kernel.CreateFileW.restype = ctypes.c_ssize_t
        kernel.WaitNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
        kernel.WaitNamedPipeW.restype = wintypes.BOOL
        kernel.WriteFile.argtypes = [
            ctypes.c_ssize_t, ctypes.c_void_p, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        kernel.WriteFile.restype = wintypes.BOOL
        kernel.PeekNamedPipe.argtypes = [
            ctypes.c_ssize_t, ctypes.c_void_p, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel.PeekNamedPipe.restype = wintypes.BOOL
        kernel.ReadFile.argtypes = [
            ctypes.c_ssize_t, ctypes.c_void_p, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        kernel.ReadFile.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [ctypes.c_ssize_t]
        kernel.CloseHandle.restype = wintypes.BOOL
        return kernel

    def connect(self, socket_name: str, timeout: float, verb: str = "connect to") -> None:
        import ctypes

        self.close()
        pipe_name = socket_name if socket_name.startswith("\\\\.\\pipe\\") else f"\\\\.\\pipe\\{socket_name}"
        kernel = self._kernel32()
        deadline = time.monotonic() + max(0.05, float(timeout))
        last_error = 0
        while True:
            handle = kernel.CreateFileW(
                pipe_name, self._GENERIC_READ | self._GENERIC_WRITE, 0, None, self._OPEN_EXISTING, 0, None,
            )
            if handle != self._INVALID_HANDLE_VALUE:
                self._handle = int(handle)
                return
            last_error = int(getattr(ctypes, "get_last_error")())
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if last_error == self._ERROR_PIPE_BUSY and remaining_ms > 0:
                kernel.WaitNamedPipeW(pipe_name, min(remaining_ms, 250))
                continue
            break
        raise ControlError(
            "not_running",
            f"Could not {verb} {socket_name}: WinError {last_error}",
            "The GUI may have exited; launch it with `openfocus gui`.",
        )

    def send_all(self, data: bytes, timeout: float) -> bool:
        import ctypes
        from ctypes import wintypes

        handle = self._handle
        if handle is None:
            return False
        kernel = self._kernel32()
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            chunk = bytes(view[sent:])
            written = wintypes.DWORD(0)
            if not kernel.WriteFile(handle, chunk, len(chunk), ctypes.byref(written), None):
                return False
            if written.value <= 0:
                return False
            sent += written.value
        return True

    def recv_chunk(self, max_bytes: int, timeout: float) -> bytes | None:
        import ctypes
        from ctypes import wintypes

        handle = self._handle
        if handle is None:
            return b""
        kernel = self._kernel32()
        deadline = time.monotonic() + max(0.01, float(timeout))
        while True:
            avail = wintypes.DWORD(0)
            if not kernel.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None):
                return b""
            if avail.value > 0:
                to_read = min(max_bytes, int(avail.value))
                buf = ctypes.create_string_buffer(to_read)
                read = wintypes.DWORD(0)
                if not kernel.ReadFile(handle, buf, to_read, ctypes.byref(read), None):
                    return b""
                return buf.raw[: read.value]
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                self._kernel32().CloseHandle(handle)
            except OSError:
                pass


def _new_stream() -> _PosixLocalStream | _WindowsNamedPipeStream:
    return _WindowsNamedPipeStream() if sys.platform == "win32" else _PosixLocalStream()


def _exchange(stream: _PosixLocalStream | _WindowsNamedPipeStream, buffer: bytes,
              cmd: str, args: Any, token: str | None, request_id: str,
              timeout: float, timeout_hint: str, on_reset: Any = None) -> tuple[dict[str, Any], bytes]:
    def fail(message: str, hint: str | None = None, reset: bool = True) -> None:
        if reset and on_reset is not None:
            on_reset()
        raise ControlError("internal", message, hint)

    payload = request_payload(cmd, _resolve_paths(args, cmd), token=token, request_id=request_id)
    if not stream.send_all(encode(payload), timeout):
        fail(f"Could not send {cmd}")
    deadline = time.monotonic() + timeout
    while True:
        if b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if len(line) > MAX_LINE:
                fail("Response is too large")
            if not line.strip():
                continue
            response = decode(line)
            if str(response.get("id")) != request_id:
                continue
            return response, buffer
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            fail(f"Timed out waiting for {cmd}", timeout_hint)
        chunk = stream.recv_chunk(MAX_LINE + 1 - len(buffer), remaining)
        if chunk is None:
            continue
        if not chunk:
            fail("The GUI closed the connection", reset=False)
        buffer += chunk
        if len(buffer) > MAX_LINE and b"\n" not in buffer:
            fail("Response is too large")


def request(cmd: str, args: Any = None, *, timeout: float = 60.0,
            discovery: dict[str, Any] | None = None, token: str | None = None) -> dict[str, Any]:
    """Send one command and return its parsed response."""
    discovery = discovery or read_discovery()
    stream = _new_stream()
    stream.connect(discovery["socket"], timeout)
    request_id = f"{os.getpid()}-{time.monotonic_ns()}"
    try:
        response, _ = _exchange(
            stream, b"", cmd, args, token or discovery.get("token"), request_id, timeout,
            "Increase --timeout; a modal dialog may be waiting for input.",
        )
        return response
    finally:
        stream.close()


def require_ok(response: dict[str, Any]) -> Any:
    if not response.get("ok"):
        error = response.get("error") or {}
        raise ControlError(error.get("code", "internal"),
                           error.get("message", "Command failed"),
                           error.get("hint"), error.get("details"))
    return response.get("result")


def wait_for(cmd: str, predicate: Any, *, timeout: float = 1800.0, interval: float = 0.25,
             discovery: dict[str, Any] | None = None, should_stop: Any = None) -> Any:
    """Poll one command until predicate(result) is true."""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        if should_stop is not None and should_stop():
            break
        try:
            last = require_ok(request(cmd, {}, timeout=30, discovery=discovery))
        except ControlError as error:
            if error.code == "not_running":
                raise
            last = {"error": error.as_dict()}
        if predicate(last):
            return last
        time.sleep(interval)
    raise ControlError("internal", f"Timed out waiting for {cmd}",
                       f"Last state: {json.dumps(last, ensure_ascii=False)[:500]}")


def _launch_command(socket_name: str | None = None, paths: Any = ()) -> list[str]:
    if getattr(sys, "frozen", False):
        command = [sys.executable]
    else:
        entry = Path(__file__).resolve().parents[2] / "main.py"
        if not entry.is_file():
            raise ControlError(
                "unsupported",
                "This install does not ship the desktop app (no main.py)",
                "The pip wheel is headless-only: install the desktop build "
                "or run from a source checkout.")
        command = [sys.executable, str(entry)]
    if socket_name:
        command.extend(["--control-socket", socket_name])
    command.extend(os.path.abspath(os.path.expanduser(str(path))) for path in paths)
    return command


def launch_gui(socket_name: str | None = None, timeout: float = 45.0, paths: Any = (), *,
               env: dict[str, str] | None = None, process_factory: Any = None) -> dict[str, Any]:
    """Start a detached GUI and wait for its control discovery file.

    ``process_factory`` accepts the same arguments as ``subprocess.Popen``
    and returns a subprocess owned by this launch until discovery succeeds.
    """
    before = None
    child_env = os.environ.copy() if env is None else env.copy()
    override = child_env.get("OPENFOCUS_CONTROL_FILE")
    path = Path(override).expanduser().absolute() if override else discovery_path()
    try:
        before = path.stat().st_mtime_ns
    except OSError:
        before = None
    creation = 0
    if sys.platform == "win32":
        creation = 0x00000008 | 0x00000200
    if override:
        child_env["OPENFOCUS_CONTROL_FILE"] = str(path)
    launch_cwd = (str(Path(sys.executable).resolve().parent)
                  if getattr(sys, "frozen", False)
                  else str(Path(__file__).resolve().parents[2]))
    process = (subprocess.Popen if process_factory is None else process_factory)(
        _launch_command(socket_name, paths), cwd=launch_cwd, env=child_env,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=creation,
        start_new_session=sys.platform != "win32",
    )
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None and process.returncode != 0:
                raise ControlError(
                    "internal", f"OpenFocus exited during startup ({process.returncode})",
                    "Start it manually with `openfocus gui` to see the error.")
            try:
                payload = read_discovery(path)
                matching = socket_name is None or payload["socket"] == socket_name
                fresh = before is None or path.stat().st_mtime_ns != before
                if matching and fresh:
                    return payload
                if matching and process.poll() == 0:
                    if require_ok(request("ping", discovery=payload, timeout=2)).get("pong"):
                        return payload
            except (ControlError, OSError):
                pass
            time.sleep(0.25)
        raise ControlError(
            "internal", "OpenFocus did not open the control channel in time",
            "For a new profile, run `openfocus gui` and finish signing in first.")
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


class Session:
    """One persistent local connection for a sequence of commands.

    Reusing one connection avoids named-pipe accept churn and keeps responses
    ordered while dialogs are open.
    """

    def __init__(self, *, discovery: dict[str, Any] | None = None, timeout: float = 60.0) -> None:
        if not isinstance(discovery, dict):
            discovery = read_discovery()
        self.discovery = discovery
        self.timeout = timeout
        self._sequence = 0
        self._stream = _new_stream()
        self._stream.connect(self.discovery["socket"], timeout)
        self.buffer = b""

    def _ensure_connected(self, timeout: float) -> None:
        if self._stream.connected:
            return
        self._reset()
        self._stream.connect(self.discovery["socket"], timeout, verb="reconnect to")

    def _reset(self) -> None:
        self.buffer = b""
        self._stream.close()

    def request(self, cmd: str, args: Any = None, *, timeout: float | None = None) -> dict[str, Any]:
        eff_timeout = self.timeout if timeout is None else timeout
        self._ensure_connected(eff_timeout)
        self._sequence += 1
        request_id = f"{os.getpid()}-{self._sequence}"
        try:
            response, self.buffer = _exchange(
                self._stream, self.buffer, cmd, args, self.discovery.get("token"),
                request_id, eff_timeout,
                "Check ui.context; the GUI may be in a modal dialog. "
                "The socket was reset and the next request reconnects.",
                on_reset=self._reset,
            )
            return response
        except ControlError:
            self.buffer = b""
            raise

    def call(self, cmd: str, args: Any = None, *, timeout: float | None = None) -> Any:
        return require_ok(self.request(cmd, args, timeout=timeout))

    def close(self) -> None:
        self._stream.close()


def tool_session(timeout: float = 60.0, launch: bool = False, allow_existing: bool = False,
                 launch_timeout: float = 60.0, *, account_profile: Any = None) -> Session:
    """Session for tool runs (smoke, sweep).

    These tools clear stacks, answer prompts and trigger renders, so they
    must never land on a user's live session by accident: attaching
    requires ``allow_existing``, and ``launch`` starts a private instance
    with its own discovery file and socket that cannot see the user's.
    The launch reads a saved account session from ``account_profile`` or the
    current desktop profile. The private copy is removed once startup ends.
    """
    if launch:
        import shutil

        from utils._ini_settings import IniSettings
        from utils.account_client import TokenStore
        from utils.settings_store import REPORTS_AUTO_SEND_KEY
        from utils.usage_analytics import ENABLED_KEY

        account = TokenStore(profile=account_profile).load()
        if account is None and account_profile is not None:
            raise ControlError(
                "confirm_required",
                "Sign in to OpenFocus before using --launch. For a separate "
                "signed-in desktop profile, pass --account-profile DIRECTORY.")

        root = Path(tempfile.mkdtemp(prefix="openfocus-tool-"))
        settings = IniSettings(root / "settings.ini")
        for key, value in (
            ("ui/first_run_done", "1"),
            ("updates/last_check_epoch", 9999999999),
            ("ui/ask_load_scale", False),
            ("rendering/use_gpu", False),
            ("rendering/ai_cpu_warning_dismissed", True),
            ("ui/experimental_features", True),
            (REPORTS_AUTO_SEND_KEY, False),
            (ENABLED_KEY, False),
        ):
            settings.setValue(key, value)
        settings.sync()
        if settings.status() != IniSettings.NO_ERROR:
            shutil.rmtree(root)
            raise ControlError("internal", "Could not initialize private settings")
        env = os.environ.copy()
        env["OPENFOCUS_DATA_DIR"] = str(root)
        env["OPENFOCUS_CONTROL_FILE"] = str(root / "control.json")
        env["OPENFOCUS_INSTANCE_NAME"] = f"OpenFocus-tool-instance-{root.name}"
        env.pop("OPENFOCUS_LOG_DIR", None)
        socket_name = (f"/tmp/ofc-{root.name}" if os.name == "posix"
                       else f"OpenFocus-tool-control-{root.name}")
        private_account = TokenStore(profile=root) if account is not None else None
        launched = False
        try:
            try:
                if private_account is not None:
                    private_account.save(account)
                discovery = launch_gui(socket_name, timeout=launch_timeout, env=env)
                launched = True
            finally:
                if private_account is not None:
                    private_account.clear()
        except BaseException:
            if not launched:
                shutil.rmtree(root)
            raise
        return Session(discovery=discovery, timeout=timeout)
    if not allow_existing and discovery_path().exists():
        raise ControlError(
            "confirm_required", "A GUI control session is already running",
            "This tool is destructive; pass allow_existing=True to use the "
            "live session anyway, or launch=True for a private instance.")
    return Session(timeout=timeout)
