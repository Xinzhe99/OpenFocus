"""Exception/crash capture for executable entry points, independent of Qt."""
import atexit
from contextlib import contextmanager
import faulthandler
import os
import re
import sys
import threading
import time

from utils import logging_setup
from utils.logging_setup import get_logger, session_id, session_log_path

_logger = get_logger(__name__)
_lock = threading.RLock()
_hooks = _crash_stream = _crash_path = None
_owns_faulthandler = _restore_stderr_faulthandler = _atexit_registered = False
_faulthandler_suspend_depth = 0
_NATIVE_HEADERS = ('Fatal Python error:', 'Windows fatal exception:')
_FATAL_PYTHON = 'fatal unhandled main-thread exception'
_CRASH_RECORD = re.compile(
    r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{6})? session=([^ ]+) (.+)'
)


def __getattr__(name):
    if name == "tempfile":
        import tempfile
        return tempfile
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _faulthandler_all_threads() -> bool:
    # Windows VEH fires on handled COM SEH from native threads; dump faulting thread only.
    return sys.platform != "win32"


@contextmanager
def suspend_native_faulthandler():
    """Temporarily pause OpenFocus-owned faulthandler during Windows COM/Shell modal calls."""
    global _faulthandler_suspend_depth
    if sys.platform != "win32":
        yield
        return
    entered = False
    with _lock:
        if _owns_faulthandler and _crash_stream is not None:
            entered = True
            if _faulthandler_suspend_depth == 0:
                try:
                    faulthandler.disable()
                except (OSError, RuntimeError, ValueError):
                    pass
            _faulthandler_suspend_depth += 1
    try:
        yield
    finally:
        if entered:
            with _lock:
                _faulthandler_suspend_depth = max(0, _faulthandler_suspend_depth - 1)
                if _faulthandler_suspend_depth == 0 and _owns_faulthandler and _crash_stream is not None:
                    try:
                        faulthandler.enable(_crash_stream, all_threads=_faulthandler_all_threads())
                    except (OSError, RuntimeError, ValueError):
                        pass


def crash_log_path():
    """The actual crash report, including a temporary-directory fallback."""
    return _crash_path


def fallback_crash_dir():
    """Return this profile's private temporary crash directory, or None."""
    import hashlib
    from pathlib import Path
    import stat
    import tempfile

    try:
        profile = os.path.normcase(os.path.realpath(os.fspath(logging_setup.logs_dir())))
        root = Path(tempfile.gettempdir()) / 'openfocus-crashes'
        directory = root / hashlib.sha256(os.fsencode(profile)).hexdigest()
        for path in (root, directory):
            try:
                path.mkdir(mode=0o700)
            except FileExistsError:
                pass
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode):
                return None
            if os.name != 'nt' and (info.st_uid != os.getuid() or info.st_mode & 0o077):
                return None
        _prune_fallback_crashes(directory)
        return directory
    except OSError:
        return None


def _prune_fallback_crashes(directory):
    cutoff, active = time.time() - logging_setup.RETENTION_DAYS * 86400, {os.getpid(): True}
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                match = logging_setup._SESSION_FILE.fullmatch(entry.name)
                if not match or not entry.name.endswith('.crash.txt') or entry.is_symlink():
                    continue
                try:
                    if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                        continue
                    pid = int(match.group(1))
                    if pid not in active:
                        active[pid] = logging_setup._process_alive(pid)
                    if not active[pid]:
                        os.unlink(entry.path)
                except OSError:
                    continue
    except OSError:
        pass


def system_facts() -> dict:
    """Collect versions without importing optional GUI/ML packages."""
    import datetime
    from importlib import metadata
    import platform
    from constants import app_display_version
    from utils import memory
    from utils.platform_utils import cached_compute_gpu, physical_core_count
    from utils.runtime_limits import NATIVE_THREAD_ENV_VARS
    gpu = cached_compute_gpu()
    try:
        physical_cores = physical_core_count()
    except Exception:
        physical_cores = 0
    facts = {
        "OpenFocus": app_display_version(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "session": session_id(), "pid": os.getpid(),
        "platform": platform.platform(), "machine": platform.machine(),
        "python": sys.version.split()[0], "frozen": bool(getattr(sys, "frozen", False)),
        "cpu_count": os.cpu_count(), "physical_cores": physical_cores,
        "native_thread_env": {name: os.environ[name] for name in NATIVE_THREAD_ENV_VARS if name in os.environ},
        "log": str(session_log_path()),
        "ram": (f"{memory.total_memory_bytes() / 1024 ** 3:.1f} GB total, "
                f"{memory.available_memory_bytes() / 1024 ** 3:.1f} GB free"),
        "gpu (neural acceleration)": gpu if gpu is not None else "not checked",
    }
    distributions = (
        ("numpy", "numpy", "__version__"), ("opencv-python", "cv2", "__version__"),
        ("opencv-python-headless", "cv2", "__version__"),
        ("torch", "torch", "__version__"), ("PyQt6", "PyQt6.QtCore", "PYQT_VERSION_STR"),
        ("Pillow", "PIL", "__version__"),
    )
    for dist, module, attr in distributions:
        try:
            facts[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            ver = getattr(sys.modules.get(module), attr, None)
            facts[dist] = str(ver) if ver is not None else "version unavailable"
    return facts


def previous_failure_text(text, session):
    """Select the last fatal record, keeping later nonfatal tracebacks out of it."""
    lines = text.splitlines(keepends=True)
    start = end = None
    for index, line in enumerate(lines):
        if line.startswith(_NATIVE_HEADERS):
            start, end = index, None
        elif (header := _CRASH_RECORD.fullmatch(line.rstrip('\r\n'))) is not None and header[1] == session:
            if header[2] == _FATAL_PYTHON:
                start, end = index, None
            elif start is not None and end is None:
                end = index
    return ''.join(lines[start:end]) if start is not None else ''


def _report(kind, exc_info, *, fatal=False):
    import datetime
    import traceback
    from utils.logging_setup import mark_session_error
    mark_session_error()
    _logger.critical("%s", kind, exc_info=exc_info, extra={'report_previous_crash': True} if fatal else None)
    with _lock:
        if _crash_stream is not None:
            try:
                header = _FATAL_PYTHON if fatal else ' '.join(kind.splitlines())
                _crash_stream.write(f"\n{datetime.datetime.now().isoformat()} session={session_id()} {header}\n")
                for block in traceback.format_exception(*exc_info):
                    for line in block.splitlines(keepends=True):
                        if line.startswith(_NATIVE_HEADERS) or _CRASH_RECORD.fullmatch(line.rstrip('\r\n')):
                            _crash_stream.write(' ')
                        _crash_stream.write(line)
                _crash_stream.flush()
            except (OSError, ValueError):
                pass


class _ExceptionHooks:
    """One installation owns its predecessor chain, even after deactivation."""

    def __init__(self):
        self.targets = ((sys, "excepthook"), (threading, "excepthook"), (sys, "unraisablehook"))
        self.previous = tuple(getattr(module, name) for module, name in self.targets)
        self.callbacks = (self.main_exception, self.thread_exception, self.unraisable_exception)
        self.active = True

    def install(self):
        for (module, name), callback in zip(self.targets, self.callbacks):
            setattr(module, name, callback)

    def restore(self):
        self.active = False
        for (module, name), callback, previous in zip(self.targets, self.callbacks, self.previous):
            if getattr(module, name) is callback:
                setattr(module, name, previous)

    def main_exception(self, exc_type, value, tb):
        if self.active and not issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            fatal = threading.current_thread() is threading.main_thread() and sys._getframe().f_back is None
            _report("unhandled exception", (exc_type, value, tb), fatal=fatal)
        self.previous[0](exc_type, value, tb)

    def thread_exception(self, args):
        if self.active and args.exc_type is not SystemExit:
            name = args.thread.name if args.thread is not None else "unknown"
            _report(f"unhandled thread exception: {name}", (args.exc_type, args.exc_value, args.exc_traceback))
        self.previous[1](args)

    def unraisable_exception(self, args):
        if self.active:
            _report(f"unraisable exception: {args.err_msg or 'object finalizer'}",
                    (args.exc_type, args.exc_value, args.exc_traceback))
        self.previous[2](args)


def install_exception_hooks(claim_inherited_faulthandler: bool = False):
    """Capture full tracebacks and native faults once; preserve console hooks."""
    global _hooks, _crash_stream, _crash_path
    global _owns_faulthandler, _faulthandler_suspend_depth, _restore_stderr_faulthandler, _atexit_registered
    with _lock:
        if _hooks is not None:
            return _crash_path
        _crash_path = None
        target = session_log_path().with_suffix(".crash.txt")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            _crash_stream = target.open("a", encoding="utf-8")
            _crash_path = target
        except OSError:
            if (directory := fallback_crash_dir()) is not None:
                try:
                    _crash_path = directory / target.name
                    _crash_stream = _crash_path.open("a", encoding="utf-8")
                except OSError:
                    _crash_path = None
        was_enabled = faulthandler.is_enabled()
        inherited = was_enabled and claim_inherited_faulthandler and bool(
            os.environ.get("PYTHONFAULTHANDLER") or "faulthandler" in getattr(sys, "_xoptions", {}))
        if _crash_stream is not None and (inherited or not was_enabled):
            try:
                faulthandler.enable(_crash_stream, all_threads=_faulthandler_all_threads())
                _owns_faulthandler, _faulthandler_suspend_depth, _restore_stderr_faulthandler = True, 0, inherited
            except (OSError, RuntimeError):
                _logger.warning("native crash capture unavailable", exc_info=True)
        _hooks = _ExceptionHooks()
        _hooks.install()
        if not _atexit_registered:
            atexit.register(shutdown_exception_hooks)
            _atexit_registered = True
        _logger.info("exception diagnostics active: %s", _crash_path)
        return _crash_path


def shutdown_exception_hooks() -> None:
    """Restore only hooks still owned by us and close the native fault file."""
    global _hooks, _crash_stream, _owns_faulthandler, _faulthandler_suspend_depth, _restore_stderr_faulthandler
    with _lock:
        if _hooks is not None:
            _hooks.restore()
            _hooks = None
        if _owns_faulthandler:
            faulthandler.disable()
            if _restore_stderr_faulthandler and sys.__stderr__ is not None:
                try:
                    faulthandler.enable(sys.__stderr__, all_threads=_faulthandler_all_threads())
                except (OSError, RuntimeError, ValueError):
                    pass
            _owns_faulthandler = _restore_stderr_faulthandler = False
        _faulthandler_suspend_depth = 0
        if _crash_stream is not None:
            _crash_stream.close()
            _crash_stream = None
