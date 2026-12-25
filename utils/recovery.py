"""Crash auto-recovery: per-instance OS-locked session snapshots plus dirty-exit detection."""
import atexit
import os
import sys
from typing import Optional
import uuid

from utils import app_paths
from utils.file_modes import atomic_temp_write
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

RECOVERY_DIR_NAME = "recovery"
SESSIONS_DIR_NAME = "sessions"
SESSION_FILE = "session.ofproj"
LOCK_FILE = "session.lock"
PENDING_RESTORE_FILE = "restore_pending.txt"
_WINDOWS_LOCK_OFFSET = 0x7FFFFFF0

_session_slot: Optional[str] = None
_lock_handle = None
_owned_lock_path: Optional[str] = None


def _try_lock_handle(handle) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(_WINDOWS_LOCK_OFFSET)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False
    finally:
        try:
            handle.seek(0)
        except (OSError, ValueError):
            pass


def _unlock_and_close(handle) -> None:
    if handle is None:
        return
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(_WINDOWS_LOCK_OFFSET)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (OSError, ValueError):
        pass
    try:
        handle.close()
    except OSError:
        pass


def _release_lock_handle() -> None:
    global _lock_handle, _owned_lock_path
    handle, _lock_handle, _owned_lock_path = _lock_handle, None, None
    _unlock_and_close(handle)


atexit.register(_release_lock_handle)


def _base_dir() -> str:
    """Directory holding settings, matching portable/data-dir resolution."""
    if os.environ.get("OPENFOCUS_DATA_DIR"):
        return str(app_paths.user_data_dir())
    if app_paths.is_portable_mode():
        return app_paths.portable_data_dir()
    from utils.settings_store import get_settings
    return os.path.dirname(str(get_settings().fileName()))


def recovery_dir() -> str:
    return os.path.join(_base_dir(), RECOVERY_DIR_NAME)


def sessions_dir() -> str:
    return os.path.join(recovery_dir(), SESSIONS_DIR_NAME)


def use_isolated_session_slot(slot_name: Optional[str] = None) -> str:
    """Assign an isolated per-instance recovery slot so secondary windows never clobber Primary."""
    global _session_slot
    _release_lock_handle()
    _session_slot = str(slot_name) if slot_name else f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    return _session_slot


def reset_session_slot() -> None:
    """Restore default primary recovery slot (used in tests and teardown)."""
    global _session_slot
    _release_lock_handle()
    _session_slot = None


def session_path() -> str:
    if _session_slot:
        return os.path.join(sessions_dir(), f"{_session_slot}.ofproj")
    return os.path.join(recovery_dir(), SESSION_FILE)


def lock_path() -> str:
    if _session_slot:
        return os.path.join(sessions_dir(), f"{_session_slot}.lock")
    return os.path.join(recovery_dir(), LOCK_FILE)


def pending_restore_path() -> str:
    return os.path.join(recovery_dir(), PENDING_RESTORE_FILE)


def _is_live_other_process_lock(path: str) -> bool:
    """Return True when ``path`` is currently OS-locked by another live process."""
    if not os.path.exists(path):
        return False
    if _owned_lock_path is not None and os.path.normcase(os.path.abspath(path)) == os.path.normcase(_owned_lock_path):
        return False
    try:
        handle = open(path, "r+b")
    except OSError:
        return True
    try:
        if _try_lock_handle(handle):
            _unlock_and_close(handle)
            return False
        handle.close()
        return True
    except OSError:
        try:
            handle.close()
        except OSError:
            pass
        return True


def init_lock() -> None:
    """Create the recovery dir and acquire an OS lock marking this session as live."""
    global _lock_handle, _owned_lock_path
    _release_lock_handle()
    target = lock_path()
    try:
        os.makedirs(os.path.dirname(target), mode=0o700, exist_ok=True)
        handle = open(target, "a+b")
        handle.seek(0)
        if not handle.read(1):
            handle.write(f"{os.getpid()}".encode("ascii"))
            handle.flush()
        if not _try_lock_handle(handle):
            handle.close()
            _lock_handle = None
            _owned_lock_path = None
            return
        _lock_handle = handle
        _owned_lock_path = os.path.abspath(target)
    except OSError:
        pass


def mark_clean_exit() -> None:
    """Release the lock on a normal shutdown (primary snapshot is kept; isolated slot is cleaned)."""
    target_lock = lock_path()
    isolated = bool(_session_slot)
    target_snap = session_path()
    owned = _lock_handle is not None and _owned_lock_path == os.path.abspath(target_lock)
    _release_lock_handle()
    try:
        if owned and os.path.exists(target_lock):
            os.remove(target_lock)
    except OSError:
        pass
    if isolated:
        try:
            from utils.project_file import remove_project_snapshot
            remove_project_snapshot(target_snap)
        except OSError:
            pass


def write_snapshot(window) -> bool:
    """Persist the current session to this instance's recovery slot (best-effort)."""
    if not getattr(window, "raw_images", None):
        try:
            from utils.project_file import remove_project_snapshot
            remove_project_snapshot(session_path())
            return True
        except OSError:
            return False
    try:
        from utils.project_file import save_project
        target = session_path()
        os.makedirs(os.path.dirname(target), mode=0o700, exist_ok=True)
        document = {
            "version": 1,
            "project_path": str(getattr(window, "project_path", "") or ""),
            "dirty": bool(getattr(window, "_project_dirty", False)),
        }
        ok, _err = save_project(window, target, recovery_document=document, private=True)
        return bool(ok)
    except Exception:
        _logger.debug("Recovery snapshot write failed", exc_info=True)
        return False


def load_snapshot_state(path: Optional[str] = None, *, should_cancel=None) -> Optional[dict]:
    """Validated project state from the recovery snapshot, lock ignored."""
    try:
        target = session_path() if path is None else path
        if not os.path.isfile(target):
            return None
        from utils.project_file import validate_project
        ok, _err, state = validate_project(target, should_cancel=should_cancel)
        return state if ok else None
    except Exception:
        _logger.debug("Recovery snapshot validation failed", exc_info=True)
        return None


def mark_pending_restore(window) -> bool:
    """Snapshot the session and ask the next launch to restore it silently."""
    global _session_slot
    try:
        if not getattr(window, "raw_images", None):
            if not write_snapshot(window):
                return False
            clear_pending_restore()
            return True
        saved_slot = _session_slot
        if saved_slot is not None:
            _session_slot = None
        try:
            if not write_snapshot(window):
                return False
        finally:
            if saved_slot is not None:
                _session_slot = saved_slot
        os.makedirs(recovery_dir(), mode=0o700, exist_ok=True)
        project_path = str(getattr(window, "project_path", "") or "")
        atomic_temp_write(
            pending_restore_path(), lambda stream, _tmp: stream.write(project_path),
            suffix=".pending.tmp", mode="w", encoding="utf-8", apply_mode=False,
        )
        return True
    except Exception:
        _logger.debug("Pending-restore marker write failed", exc_info=True)
        return False


def pending_restore():
    """None when no update-restart is pending; otherwise the project path to reopen."""
    try:
        path = pending_restore_path()
        if not os.path.isfile(path):
            return None
        if not os.path.isfile(os.path.join(recovery_dir(), SESSION_FILE)):
            clear_pending_restore()
            return None
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except Exception:
        _logger.debug("Pending-restore read failed", exc_info=True)
        return None


def clear_pending_restore() -> None:
    try:
        os.remove(pending_restore_path())
    except OSError:
        pass


def crash_snapshot_path() -> Optional[str]:
    """Locate the newest un-locked crashed snapshot without probing any of its source files."""
    candidates: list[tuple[float, str]] = []
    try:
        directory = recovery_dir()
        primary_lock = os.path.join(directory, LOCK_FILE)
        primary_snap = os.path.join(directory, SESSION_FILE)
        if os.path.exists(primary_lock) and os.path.isfile(primary_snap) and not _is_live_other_process_lock(primary_lock):
            candidates.append((os.path.getmtime(primary_snap), primary_snap))
        sdir = sessions_dir()
        if os.path.isdir(sdir):
            with os.scandir(sdir) as entries:
                for entry in entries:
                    if not entry.is_file() or not entry.name.endswith(".lock"):
                        continue
                    lp = entry.path
                    if _is_live_other_process_lock(lp):
                        continue
                    snap = lp[:-5] + ".ofproj"
                    if os.path.isfile(snap):
                        candidates.append((os.path.getmtime(snap), snap))
    except OSError:
        pass
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def clear_stale_crash_sessions(*, preserve_path: Optional[str] = None) -> None:
    """Remove orphaned dead secondary session locks/snapshots after startup recovery finishes."""
    try:
        sdir = sessions_dir()
        if not os.path.isdir(sdir):
            return
        preserved = os.path.normcase(os.path.abspath(preserve_path)) if preserve_path else None
        from utils.project_file import remove_project_snapshot
        with os.scandir(sdir) as entries:
            for entry in entries:
                if not entry.is_file() or not entry.name.endswith(".lock"):
                    continue
                lp = entry.path
                if _owned_lock_path is not None and os.path.normcase(os.path.abspath(lp)) == os.path.normcase(_owned_lock_path):
                    continue
                if _is_live_other_process_lock(lp):
                    continue
                snap = lp[:-5] + ".ofproj"
                if preserved is not None and os.path.normcase(os.path.abspath(snap)) == preserved:
                    continue
                try:
                    os.remove(lp)
                except OSError:
                    pass
                try:
                    remove_project_snapshot(snap)
                except OSError:
                    pass
    except OSError:
        pass


def snapshot_frame_count(state: Optional[dict]) -> int:
    if not state:
        return 0
    return len(state.get("frame_order") or state.get("resolved_sources") or state.get("sources") or [])
