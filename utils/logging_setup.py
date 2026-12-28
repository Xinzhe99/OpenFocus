"""Process-isolated rotating logs and task diagnostics shared by GUI and CLI.

No Qt or algorithm imports: diagnostic setup must also work in headless builds.
"""
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from constants import app_display_version

LOG_DIR_NAME = "logs"
MAX_BYTES = 1_000_000
BACKUP_COUNT = 3
RETENTION_DAYS = 14
FEEDBACK_MAX_LOG_BYTES = 20_000_000
FEEDBACK_MAX_LOG_FILES = 40

_logger = logging.getLogger("openfocus")
_logger.addHandler(logging.NullHandler())
_lock = threading.RLock()
_handler = None
_propagate_before_setup = None
_directory = None
_session_marker = None
_session_started = False
_session_had_error = False
_runtime_level = None
_context = ContextVar("openfocus_operation", default=None)
_SESSION_FILE = re.compile(
    r"openfocus-\d{8}T\d{6}_\d{6}-(\d+)\.(?:log(?:\.\d+)?|crash\.txt)$")


def session_id() -> str:
    """Stable identity for this process, also used in diagnostic filenames."""
    import datetime
    global _session_marker
    with _lock:
        if _session_marker is None:
            stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
            _session_marker = f"{stamp}-{os.getpid()}"
        return _session_marker


def logs_dir() -> Path:
    """Actual configured directory, or the portable/profile default."""
    if _directory is not None:
        return _directory
    override = os.environ.get("OPENFOCUS_LOG_DIR")
    if override:
        return Path(override).expanduser()
    from utils.app_paths import user_data_dir
    return user_data_dir() / LOG_DIR_NAME


def session_log_path() -> Path:
    return logs_dir() / f"openfocus-{session_id()}.log"


def mark_session_error() -> None:
    """Retain an error trigger even if its log entry is later rotated out."""
    global _session_had_error
    with _lock:
        _session_had_error = True


def session_had_error() -> bool:
    with _lock:
        return _session_had_error


class _RotatingFileHandler(logging.FileHandler):
    """Append-only file handler with bounded rotated backups.

    ``logging.handlers`` imports socket support for remote handlers; keeping
    the rotation logic here avoids that startup cost for local session logs.
    """

    def __init__(self, filename, *, max_bytes=0, backup_count=0, encoding="utf-8"):
        super().__init__(filename, mode="a", encoding=encoding)
        self.max_bytes, self.backup_count = int(max_bytes), int(backup_count)

    def shouldRollover(self, record):
        if self.stream is None:
            self.stream = self._open()
        if self.max_bytes > 0:
            pos = self.stream.tell()
            if not pos:
                return False
            message = f"{self.format(record)}\n"
            if pos + len(message.encode(self.encoding or "utf-8")) >= self.max_bytes:
                return os.path.exists(self.baseFilename) and os.path.isfile(self.baseFilename)
        return False

    def doRollover(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.backup_count > 0:
            for index in range(self.backup_count - 1, 0, -1):
                source = f"{self.baseFilename}.{index}"
                target = f"{self.baseFilename}.{index + 1}"
                if os.path.exists(source):
                    if os.path.exists(target):
                        os.remove(target)
                    os.rename(source, target)
            target = f"{self.baseFilename}.1"
            if os.path.exists(target):
                os.remove(target)
            if os.path.exists(self.baseFilename):
                os.rename(self.baseFilename, target)
        self.stream = self._open()

    def emit(self, record):
        try:
            if self.shouldRollover(record):
                self.doRollover()
            logging.FileHandler.emit(self, record)
        except Exception:
            self.handleError(record)


class _ContextFilter(logging.Filter):
    def filter(self, record):
        if record.levelno >= logging.ERROR:
            mark_session_error()
        context = _context.get()
        record.session_id = session_id()
        if not hasattr(record, "operation_id"):
            record.operation_id = context.operation_id if context else "-"
        return True


def _process_alive(pid):
    """Conservatively keep logs from running processes, including on Windows."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def _prune_old_logs(directory):
    cutoff = time.time() - RETENTION_DAYS * 86400
    active = {os.getpid(): True}
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                match = _SESSION_FILE.fullmatch(entry.name)
                if not match or entry.is_symlink():
                    continue
                try:
                    if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                        continue
                    pid = int(match.group(1))
                    if pid not in active:
                        active[pid] = _process_alive(pid)
                    if not active[pid]:
                        os.unlink(entry.path)
                except OSError:
                    continue
    except OSError:
        pass


def _resolve_level(level=None) -> int:
    """Prefer an explicit level, a process override, then the environment."""
    if level is None:
        level = _runtime_level
    if level is None:
        level = os.environ.get("OPENFOCUS_LOG_LEVEL", "DEBUG")
    if isinstance(level, str):
        level = logging.getLevelName(level.strip().upper())
    return level if isinstance(level, int) and not isinstance(level, bool) else logging.DEBUG


def debug_enabled() -> bool:
    """True when DEBUG detail is recorded; guard costly diagnostics with it."""
    return _logger.isEnabledFor(logging.DEBUG)


def set_log_level(level) -> int:
    """Change the level of the running process and return the level applied.

    ``None`` returns to the default (OPENFOCUS_LOG_LEVEL, else DEBUG). The
    choice is per process: a caller that starts a worker process passes it on,
    as the render process does. Changes are recorded so a log shows where its
    detail starts and stops.
    """
    global _runtime_level
    with _lock:
        previous = _logger.getEffectiveLevel()
        _runtime_level = None if level is None else _resolve_level(level)
        applied = _resolve_level()
        if applied != previous:
            detailed = min(applied, previous)
            _logger.setLevel(detailed)
            _event("log_level.changed", {"level": logging.getLevelName(applied),
                                         "previous": logging.getLevelName(previous)},
                   level=max(detailed, logging.INFO))
        _logger.setLevel(applied)
        return applied


def setup_logging(log_dir=None, level=None) -> Path:
    """Install one owned rotating handler without duplicating log records."""
    global _handler, _directory, _session_started, _runtime_level, _propagate_before_setup
    with _lock:
        directory = Path(log_dir) if log_dir is not None else logs_dir()
        selected_level = _resolve_level(level)
        if _handler is not None and directory == _directory:
            _logger.setLevel(selected_level)
            return directory
        runtime_level = _runtime_level
        shutdown_logging()
        _runtime_level = runtime_level
        _directory = directory
        try:
            directory.mkdir(parents=True, exist_ok=True)
            handler = _RotatingFileHandler(
                session_log_path(), max_bytes=MAX_BYTES, backup_count=BACKUP_COUNT, encoding="utf-8")
        except OSError:
            return directory
        handler.addFilter(_ContextFilter())
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s pid=%(process)d thread=%(threadName)s "
            "session=%(session_id)s operation=%(operation_id)s %(name)s: %(message)s"))
        _logger.addHandler(handler)
        _handler = handler
        _logger.setLevel(selected_level)
        _propagate_before_setup = _logger.propagate
        _logger.propagate = False
        _session_started = False
        _prune_old_logs(directory)
        return directory


def shutdown_logging() -> None:
    """Close only OpenFocus's handler and restore propagation."""
    global _handler, _directory, _session_started, _runtime_level, _propagate_before_setup
    with _lock:
        if _handler is not None:
            _logger.removeHandler(_handler)
            _handler.close()
            _handler = None
        if _propagate_before_setup is not None:
            _logger.propagate = _propagate_before_setup
            _propagate_before_setup = None
        _directory, _session_started, _runtime_level = None, False, None


def get_logger(name: str = "openfocus") -> logging.Logger:
    """Return a logger under the ``openfocus`` namespace."""
    if name != "openfocus" and not name.startswith("openfocus."):
        name = f"openfocus.{name}"
    return logging.getLogger(name)


def _event(event, details, *, level=logging.INFO, exc_info=None, extra=None):
    import json
    if event.endswith('.failed'):
        mark_session_error()
    context = _context.get()
    try:
        payload = json.dumps(details, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = '{"details_unavailable": true}'
    record_extra = {"event": event, "session_id": session_id(),
                    "operation_id": context.operation_id if context else "-"}
    if extra:
        record_extra.update(extra)
    _logger.log(level, "event=%s %s", event, payload, exc_info=exc_info, extra=record_extra)


def log_action(event: str, **details) -> None:
    """Record a user action as escaped JSON fields."""
    _event(event, details)


def log_debug(event: str, **details) -> None:
    """Record a diagnostic event only when DEBUG detail is enabled."""
    if _logger.isEnabledFor(logging.DEBUG):
        _event(event, details, level=logging.DEBUG)


def log_session_start() -> None:
    """Emit one banner even when multiple windows/entry points initialize."""
    global _session_started
    with _lock:
        if _session_started or _handler is None:
            return
        _session_started = True
        log_action("session.started", version=app_display_version(), python=sys.version.split()[0],
                   platform=sys.platform, frozen=bool(getattr(sys, "frozen", False)),
                   log_level=logging.getLevelName(_logger.level))


def frame_details(images) -> dict:
    """Describe a stack without copying, inspecting pixels or logging arrays."""
    try:
        count = len(images) if images is not None else 0
    except TypeError:
        return {"frame_count": None}
    details: dict = {"frame_count": count}
    if not count:
        return details
    first = images[0]
    shape, dtype = getattr(first, "shape", None), getattr(first, "dtype", None)
    details.update(first_shape=tuple(shape) if shape is not None else None,
                   first_dtype=str(dtype) if dtype is not None else None)
    shapes: dict = {}
    total_bytes, sizes_known = 0, True
    for frame in images:
        s, d = getattr(frame, "shape", None), getattr(frame, "dtype", None)
        key = (tuple(s) if s is not None else None, str(d) if d is not None else None)
        shapes[key] = shapes.get(key, 0) + 1
        size = getattr(frame, "nbytes", None)
        if isinstance(size, int) and size >= 0:
            total_bytes += size
        else:
            sizes_known = False
    details["frame_shapes"] = [{"shape": s, "dtype": d, "count": n} for (s, d), n in shapes.items()]
    if sizes_known:
        details["total_bytes"] = total_bytes
    return details


def image_result_details(image) -> dict:
    """Fingerprint final pixels in C row order without allocating a full copy."""
    import hashlib
    digest = hashlib.sha256()
    if image.flags.c_contiguous:
        digest.update(memoryview(image).cast("B"))
    else:
        import numpy as np
        for row in image:
            digest.update(memoryview(np.ascontiguousarray(row)).cast("B"))
    return {"shape": tuple(image.shape), "dtype": str(image.dtype), "sha256": digest.hexdigest()}


class _Operation:
    def __init__(self, name, parent=None):
        from uuid import uuid4
        self.name = name
        self.operation_id = uuid4().hex[:12]
        self.status = "completed"
        self.exc_info = None
        self.details = {}
        self._parent = parent
        self._reported_errors = set()
        self._child_failed = False

    def cancel(self):
        if self.status != "failed":
            self.status = "cancelled"

    def fail(self, error=None, **details):
        self.status = "failed"
        if details:
            self.details.update(details)
        info = (type(error), error, error.__traceback__) if error is not None else sys.exc_info()
        if info[0] is not None:
            self.exc_info = info

    def _note_child_failure(self, exc=None):
        current = self
        while current is not None:
            current._child_failed = True
            if exc is not None:
                current._reported_errors.add(exc)
            current = current._parent

    def _already_reported_by_child(self):
        if self.exc_info is not None and self.exc_info[1] is not None:
            exc = self.exc_info[1]
            while exc is not None:
                if exc in self._reported_errors:
                    return True
                exc = getattr(exc, "__cause__", None)
            return False
        return self._child_failed and not self.details


@contextmanager
def log_operation(name: str, *, cancel_on=(), **details):
    """Correlate nested task logs; record one terminal outcome and elapsed time."""
    parent = _context.get()
    operation = _Operation(name, parent=parent)
    token = _context.set(operation)
    started = time.perf_counter()
    try:
        if parent is not None:
            details = {**details, "parent_operation_id": parent.operation_id}
        _event(f"{name}.started", details)
        try:
            yield operation
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, *(cancel_on if isinstance(cancel_on, tuple) else (cancel_on,)))):
                operation.cancel()
            elif isinstance(exc, SystemExit):
                operation.status = "completed" if exc.code in (None, 0) else "failed"
            elif operation.status != "cancelled":
                operation.fail()
            raise
        finally:
            terminal_details = {"elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}
            extra = None
            if operation.status == "failed":
                if operation.details:
                    terminal_details = {**operation.details, **terminal_details}
                error = operation.exc_info[1] if operation.exc_info is not None else None
                if type(code := getattr(error, "errno", None)) is int:
                    terminal_details["os_errno"] = code
                extra = {}
                if operation.details:
                    extra["report_event_details"] = dict(operation.details)
                if operation._already_reported_by_child():
                    extra["report_skip_auto"] = True
                extra = extra or None
            _event(f"{name}.{operation.status}", terminal_details,
                   level=logging.ERROR if operation.status == "failed" else logging.INFO,
                   exc_info=operation.exc_info, extra=extra)
            if operation.status == "failed" and parent is not None:
                parent._note_child_failure(
                    operation.exc_info[1] if operation.exc_info is not None else None)
    finally:
        operation.exc_info = None
        operation._reported_errors.clear()
        operation._parent = None
        _context.reset(token)


def _flush():
    with _lock:
        if _handler is not None:
            _handler.flush()


def all_log_files():
    """Current/retained session logs, native crash reports and legacy logs."""
    try:
        files = []
        with os.scandir(logs_dir()) as entries:
            for entry in entries:
                if ((_SESSION_FILE.fullmatch(entry.name)
                     or re.fullmatch(r"openfocus\.log(?:\.\d+)?", entry.name)) and entry.is_file()):
                    try:
                        files.append((entry.stat().st_mtime, Path(entry.path)))
                    except OSError:
                        continue
        return [path for _, path in sorted(files, key=lambda pair: pair[0], reverse=True)]
    except OSError:
        return []


def session_log_excerpt(max_bytes: int = 60_000) -> str:
    """Read a bounded tail across this process's rotations, newest lines last."""
    _flush()
    return read_log_tail(session_log_path(), max_bytes)


def read_log_tail(path: Path, max_bytes: int) -> str:
    """Return a bounded, chronological tail for a specific process log."""
    if max_bytes <= 0:
        return ""
    parts, remaining, trimmed = [], max_bytes, False
    for candidate in (path, *(Path(f"{path}.{i}") for i in range(1, BACKUP_COUNT + 1))):
        try:
            with candidate.open("rb") as stream:
                size = stream.seek(0, os.SEEK_END)
                count = min(size, remaining)
                if count:
                    stream.seek(-count, os.SEEK_END)
                    parts.append(stream.read(count))
                    remaining -= count
                trimmed |= size > count
        except OSError:
            continue
    if not parts:
        return "(log unavailable)"
    prefix = "...(older lines trimmed; export recent log tails for more context)...\n" if trimmed else ""
    return prefix + b"".join(reversed(parts)).decode("utf-8", errors="replace")


def export_feedback_package(dest_path, description: str = "", include_all_logs: bool = True) -> Path:
    """Atomically export bounded diagnostics, tolerating vanished old logs."""
    import tempfile
    import zipfile
    from utils.diagnostics import crash_log_path, system_facts
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with log_operation("feedback.export", path=str(dest), include_all_logs=include_all_logs):
        _flush()
        facts = system_facts()
        fd, temporary = tempfile.mkstemp(prefix=".feedback-", suffix=".zip", dir=dest.parent)
        os.close(fd)
        try:
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("description.txt", (description or "")[:60_000])
                archive.writestr("system.txt", "\n".join(f"{k}: {v}" for k, v in facts.items()) + "\n")
                archive.writestr("session_log.txt", session_log_excerpt(200_000))
                paths = all_log_files() if include_all_logs else []
                if (crash := crash_log_path()) is not None:
                    paths = [crash, *(p for p in paths if p != crash)]
                index = [
                    f"OpenFocus {app_display_version()}; session {session_id()}",
                    "Read session_log.txt for the current session, then logs/ for retained history.",
                    "Match operation=<id> to follow a task; parent_operation_id links nested stages.",
                    "Events end in .started, .completed, .failed or .cancelled; elapsed_ms is duration.",
                    "Failures include tracebacks when available. Session logs include DEBUG detail by default.",
                    "These local records may contain file paths. Review before manually sharing; nothing is uploaded.",
                    f"Log tails: at most {MAX_BYTES} bytes each, {FEEDBACK_MAX_LOG_BYTES} bytes total, {FEEDBACK_MAX_LOG_FILES} files.",
                    "",
                ]
                remaining, included = FEEDBACK_MAX_LOG_BYTES, 0
                if len(paths) > FEEDBACK_MAX_LOG_FILES:
                    index.append(f"Omitted {len(paths) - FEEDBACK_MAX_LOG_FILES} older log files (file limit).")
                for pos, path in enumerate(paths[:FEEDBACK_MAX_LOG_FILES]):
                    if remaining <= 0:
                        index.append(f"Omitted {min(len(paths), FEEDBACK_MAX_LOG_FILES) - pos} log files (byte limit).")
                        break
                    try:
                        with path.open("rb") as stream:
                            size = stream.seek(0, os.SEEK_END)
                            count = min(size, MAX_BYTES, remaining)
                            stream.seek(size - count)
                            data = stream.read(count)
                    except OSError:
                        index.append(f"Unavailable: {path.name} (removed, rotated or unreadable).")
                        continue
                    archive.writestr(f"logs/{path.name}", data)
                    remaining -= len(data)
                    included += 1
                    trim_note = " (older bytes trimmed)" if len(data) < size else ""
                    index.append(f"{path.name}: {len(data)} of {size} bytes{trim_note}")
                archive.writestr("diagnostic_index.txt", "\n".join(index) + "\n")
            os.replace(temporary, dest)
            log_action("feedback.exported", log_files=included, log_bytes=FEEDBACK_MAX_LOG_BYTES - remaining)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return dest
