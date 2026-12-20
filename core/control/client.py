"""Client side of the GUI control channel.

PyQt is imported lazily: the headless CLI must still import without Qt, and
only the ``ctl``/``gui`` commands need this module.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from core.control.protocol import (
    ControlError, MAX_LINE, decode, discovery_path, encode,
    read_discovery, request_payload,
)


_QT_APP = None

_PATH_ARG_KEYS = ("path", "folder", "video", "file", "output", "output_dir")
_PATH_LIST_KEYS = ("files", "folders")


def _resolve_paths(args, cmd=None):
    if not isinstance(args, dict):
        return args

    def absolute(value):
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


def _qt_core():
    """Keep a created QCoreApplication alive for the process lifetime."""
    global _QT_APP
    from PyQt6.QtCore import QCoreApplication
    instance = QCoreApplication.instance()
    if instance is None:
        _QT_APP = QCoreApplication([])
        instance = _QT_APP
    return instance


def _connect_socket(socket, socket_name, timeout, verb="connect to"):
    socket.setReadBufferSize(MAX_LINE + 1)
    socket.connectToServer(socket_name)
    if not socket.waitForConnected(int(timeout * 1000)):
        raise ControlError(
            "not_running",
            f"Could not {verb} {socket_name}: {socket.errorString()}",
            "The GUI may have exited; launch it with `openfocus gui`.",
        )


def _exchange(socket, buffer, cmd, args, token, request_id, timeout, timeout_hint, on_reset=None):
    from PyQt6.QtNetwork import QLocalSocket

    def fail(message, hint=None, reset=True):
        if reset and on_reset is not None:
            on_reset()
        raise ControlError("internal", message, hint)

    payload = request_payload(cmd, _resolve_paths(args, cmd), token=token, request_id=request_id)
    if socket.write(encode(payload)) < 0 or (
        socket.bytesToWrite() and not socket.waitForBytesWritten(int(timeout * 1000))
    ):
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
        if (
            not socket.bytesAvailable()
            and not socket.waitForReadyRead(int(remaining * 1000) + 1)
            and not socket.bytesAvailable()
        ):
            if socket.state() == QLocalSocket.LocalSocketState.UnconnectedState:
                fail("The GUI closed the connection", reset=False)
            continue
        buffer += bytes(socket.read(MAX_LINE + 1 - len(buffer)))
        if len(buffer) > MAX_LINE and b"\n" not in buffer:
            fail("Response is too large")


def request(cmd, args=None, *, timeout=60.0, discovery=None, token=None):
    """Send one command and return its parsed response."""
    try:
        from PyQt6.QtNetwork import QLocalSocket
    except ImportError as exc:
        raise _no_pyqt_error(exc) from None

    discovery = discovery or read_discovery()
    _qt_core()
    socket = QLocalSocket()
    _connect_socket(socket, discovery["socket"], timeout)
    request_id = f"{os.getpid()}-{time.monotonic_ns()}"
    try:
        response, _ = _exchange(
            socket, b"", cmd, args, token or discovery.get("token"), request_id, timeout,
            "Increase --timeout; a modal dialog may be waiting for input.",
        )
        return response
    finally:
        socket.abort()


def require_ok(response):
    if not response.get("ok"):
        error = response.get("error") or {}
        raise ControlError(error.get("code", "internal"),
                           error.get("message", "Command failed"),
                           error.get("hint"), error.get("details"))
    return response.get("result")


def wait_for(cmd, predicate, *, timeout=1800.0, interval=0.25,
             discovery=None, should_stop=None):
    """Poll one command until predicate(result) is true."""
    deadline = time.monotonic() + timeout
    last = None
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


def _no_pyqt_error(exc):
    return ControlError(
        "unsupported",
        f"The control client needs PyQt6, which is unavailable ({exc})",
        "pip install PyQt6, or use the desktop build where the client "
        "is bundled.")


def _launch_command(socket_name=None, paths=()):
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


def launch_gui(socket_name=None, timeout=45.0, paths=(), *, env=None, process_factory=None):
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

    A new QLocalSocket per request works for one-shot CLI calls, but a long
    agent session creates hundreds of short-lived connections. Reusing one
    connection avoids Windows named-pipe accept churn and keeps responses
    ordered while dialogs are open.
    """


    def __init__(self, *, discovery=None, timeout=60.0):
        try:
            from PyQt6.QtNetwork import QLocalSocket
        except ImportError as exc:
            raise _no_pyqt_error(exc) from None

        if not isinstance(discovery, dict):
            discovery = read_discovery()
        self.discovery = discovery
        self.timeout = timeout
        self._sequence = 0
        _qt_core()
        self.socket = QLocalSocket()
        _connect_socket(self.socket, self.discovery["socket"], timeout)
        self.buffer = b""

    def _ensure_connected(self, timeout):
        from PyQt6.QtNetwork import QLocalSocket

        if self.socket.state() == QLocalSocket.LocalSocketState.ConnectedState:
            return
        self._reset()
        _connect_socket(self.socket, self.discovery["socket"], timeout, verb="reconnect to")

    def _reset(self):
        self.buffer = b""
        self.socket.abort()

    def request(self, cmd, args=None, *, timeout=None):
        timeout = self.timeout if timeout is None else timeout
        self._ensure_connected(timeout)
        self._sequence += 1
        request_id = f"{os.getpid()}-{self._sequence}"
        try:
            response, self.buffer = _exchange(
                self.socket, self.buffer, cmd, args, self.discovery.get("token"),
                request_id, timeout,
                "Check ui.context; the GUI may be in a modal dialog. "
                "The socket was reset and the next request reconnects.",
                on_reset=self._reset,
            )
            return response
        except ControlError:
            self.buffer = b""
            raise

    def call(self, cmd, args=None, *, timeout=None):
        return require_ok(self.request(cmd, args, timeout=timeout))

    def close(self):
        self.socket.abort()
        self.socket.deleteLater()


def tool_session(timeout=60.0, launch=False, allow_existing=False,
                 launch_timeout=60.0, *, account_profile=None):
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
        import tempfile

        from PyQt6.QtCore import QSettings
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
        settings = QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat)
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
        if settings.status() != QSettings.Status.NoError:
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
