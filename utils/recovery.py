"""Crash auto-recovery: session snapshots plus a dirty-exit lock.

A project snapshot (.ofproj) is rewritten after every meaningful state
change (stack loaded, render finished) into a fixed recovery slot next to
the user's settings, and a lock file marks the session as live. A lock
left behind at startup means the previous session died without a clean
closeEvent (crash, kill, power loss) — the user is then offered a
one-click restore of that snapshot.
"""
import os
import tempfile
from typing import Optional

from utils import app_paths

RECOVERY_DIR_NAME = "recovery"
SESSION_FILE = "session.ofproj"
LOCK_FILE = "session.lock"
# Left behind when the app quits to install an update: the relaunched build
# reads it and silently restores the session instead of showing the crash
# prompt (an update restart is a clean exit, so the lock is gone).
PENDING_RESTORE_FILE = "restore_pending.txt"


def _base_dir() -> str:
    """Directory holding settings — portable-aware, so recovery data
    travels with a portable install exactly like the settings do."""
    if os.environ.get("OPENFOCUS_DATA_DIR"):
        return str(app_paths.user_data_dir())
    if app_paths.is_portable_mode():
        return app_paths.portable_data_dir()
    from utils.settings_store import get_settings
    ini = get_settings().fileName()
    return os.path.dirname(str(ini))


def recovery_dir() -> str:
    return os.path.join(_base_dir(), RECOVERY_DIR_NAME)


def session_path() -> str:
    return os.path.join(recovery_dir(), SESSION_FILE)


def lock_path() -> str:
    return os.path.join(recovery_dir(), LOCK_FILE)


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
    """Persist the current session to the recovery slot. Best-effort:
    never raises into callers (render/load handlers).

    An empty workspace is a real state: it removes any older snapshot so a
    restart cannot resurrect a session the user had already cleared, and
    reports success because there is nothing to save.

    Path-backed stacks store page, scale and transform metadata through the
    project serializer. Legacy pathless arrays use project sidecars written
    by a pixel worker; recovery never converts descriptors into a RAM stack.
    """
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
        document = {"version": 1, "project_path": str(getattr(window, "project_path", "") or ""),
                    "dirty": bool(getattr(window, "_project_dirty", False))}
        ok, _err = save_project(window, session_path(), recovery_document=document,
                                private=True)
        return bool(ok)
    except Exception:
        return False


def pending_restore_path() -> str:
    return os.path.join(recovery_dir(), PENDING_RESTORE_FILE)


def load_snapshot_state(path: Optional[str] = None, *, should_cancel=None) -> Optional[dict]:
    """Validated project state from the recovery snapshot, lock ignored."""
    try:
        if path is None:
            path = session_path()
        if not os.path.isfile(path):
            return None
        from utils.project_file import validate_project
        ok, _err, state = validate_project(path, should_cancel=should_cancel)
        return state if ok else None
    except Exception:
        return None


def mark_pending_restore(window) -> bool:
    """Snapshot the session and ask the next launch to restore it silently.

    Restore the freshly written snapshot; the marker retains only the saved
    document association. An empty workspace has nothing to restore and
    leaves no marker: one left without a snapshot would restore whatever
    session a later launch saves.
    """
    try:
        if not write_snapshot(window):
            # A snapshot that did not reach disk must not be promised as a
            # restore target: the relaunched build would reopen stale state.
            return False
        if not getattr(window, "raw_images", None):
            clear_pending_restore()
            return True
        os.makedirs(recovery_dir(), mode=0o700, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=recovery_dir(), suffix=".pending.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(str(getattr(window, "project_path", "") or ""))
            os.replace(temporary, pending_restore_path())
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return True
    except Exception:
        return False


def pending_restore():
    """None when no update-restart is pending; otherwise the project path to
    reopen ('' means "restore the session snapshot").

    A marker whose snapshot no longer exists is removed: kept, it would
    silently restore the snapshot of whichever session exits next.
    """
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
