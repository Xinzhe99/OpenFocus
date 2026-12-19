"""Crash auto-recovery: session snapshots plus a dirty-exit lock."""
import os
from typing import Optional

from utils import app_paths
from utils.file_modes import atomic_temp_write
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

RECOVERY_DIR_NAME = "recovery"
SESSION_FILE = "session.ofproj"
LOCK_FILE = "session.lock"
PENDING_RESTORE_FILE = "restore_pending.txt"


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


def session_path() -> str:
    return os.path.join(recovery_dir(), SESSION_FILE)


def lock_path() -> str:
    return os.path.join(recovery_dir(), LOCK_FILE)


def pending_restore_path() -> str:
    return os.path.join(recovery_dir(), PENDING_RESTORE_FILE)


def init_lock() -> None:
    """Create the recovery dir and mark the session as live."""
    try:
        os.makedirs(recovery_dir(), mode=0o700, exist_ok=True)
        with open(lock_path(), "w", encoding="utf-8") as f:
            f.write("live")
    except OSError:
        pass


def mark_clean_exit() -> None:
    """Remove the lock on a normal shutdown (snapshot is kept)."""
    try:
        if os.path.exists(lock_path()):
            os.remove(lock_path())
    except OSError:
        pass


def write_snapshot(window) -> bool:
    """Persist the current session to the recovery slot (best-effort)."""
    if not getattr(window, "raw_images", None):
        try:
            from utils.project_file import remove_project_snapshot
            remove_project_snapshot(session_path())
            return True
        except OSError:
            return False
    try:
        from utils.project_file import save_project
        os.makedirs(recovery_dir(), mode=0o700, exist_ok=True)
        document = {
            "version": 1,
            "project_path": str(getattr(window, "project_path", "") or ""),
            "dirty": bool(getattr(window, "_project_dirty", False)),
        }
        ok, _err = save_project(window, session_path(), recovery_document=document, private=True)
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
    try:
        if not write_snapshot(window):
            return False
        if not getattr(window, "raw_images", None):
            clear_pending_restore()
            return True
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
        if not os.path.isfile(session_path()):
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
    """Locate a crash snapshot without probing any of its source files."""
    try:
        directory = recovery_dir()
        if os.path.exists(os.path.join(directory, LOCK_FILE)):
            path = os.path.join(directory, SESSION_FILE)
            if os.path.isfile(path):
                return path
    except OSError:
        pass
    return None


def snapshot_frame_count(state: Optional[dict]) -> int:
    if not state:
        return 0
    return len(state.get("frame_order") or state.get("resolved_sources") or state.get("sources") or [])
