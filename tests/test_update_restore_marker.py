"""The update-restore marker never outlives the snapshot it was written for."""

from types import SimpleNamespace

import pytest

from utils import recovery


@pytest.fixture
def slot(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "recovery_dir", lambda: str(tmp_path))
    return tmp_path


def _write_snapshot_as(slot, monkeypatch, content):
    def write(window):
        (slot / recovery.SESSION_FILE).write_text(content, encoding="utf-8")
        return True
    monkeypatch.setattr(recovery, "write_snapshot", write)


def test_empty_workspace_leaves_no_marker(slot):
    (slot / recovery.PENDING_RESTORE_FILE).write_text("", encoding="utf-8")
    (slot / recovery.SESSION_FILE).write_text("older session", encoding="utf-8")
    assert recovery.mark_pending_restore(SimpleNamespace(project_path="p.ofproj", raw_images=[]))
    assert not (slot / recovery.SESSION_FILE).exists()
    assert recovery.pending_restore() is None
    assert not (slot / recovery.PENDING_RESTORE_FILE).exists()


def test_marker_without_a_snapshot_is_dropped(slot):
    (slot / recovery.PENDING_RESTORE_FILE).write_text("", encoding="utf-8")
    assert recovery.pending_restore() is None
    assert not (slot / recovery.PENDING_RESTORE_FILE).exists()
    # A later session's snapshot is not restored by the stale marker.
    (slot / recovery.SESSION_FILE).write_text("later session", encoding="utf-8")
    assert recovery.pending_restore() is None


def test_marker_with_its_snapshot_restores(slot, monkeypatch):
    _write_snapshot_as(slot, monkeypatch, "update session")
    assert recovery.mark_pending_restore(
        SimpleNamespace(project_path="saved.ofproj", raw_images=[object()]))
    assert recovery.pending_restore() == "saved.ofproj"
    assert recovery.pending_restore() == "saved.ofproj"


class _Window(SimpleNamespace):
    def __init__(self):
        super().__init__(project_path=None, _project_dirty=False, statuses=[])

    def _update_project_title(self):
        pass

    def _show_status_message(self, text, _ms):
        self.statuses.append(text)


@pytest.fixture
def restore(slot, monkeypatch):
    from ui import session_recovery
    warnings = []
    monkeypatch.setattr(session_recovery, "show_warning_box", lambda *args: warnings.append(args))
    (slot / recovery.PENDING_RESTORE_FILE).write_text("saved.ofproj", encoding="utf-8")
    (slot / recovery.SESSION_FILE).write_text("update session", encoding="utf-8")
    return session_recovery.restore_after_update, warnings


def _apply_with(monkeypatch, behaviour):
    from utils import project_file
    monkeypatch.setattr(recovery, "load_snapshot_state", lambda *a, **k: {"recovery_document": None})
    monkeypatch.setattr(project_file, "apply_project", behaviour)


def test_unloadable_snapshot_drops_the_marker(slot, restore):
    restore_after_update, warnings = restore
    # The snapshot file exists but does not validate (for example, its sources are gone).
    assert recovery.load_snapshot_state() is None
    assert restore_after_update(_Window(), "saved.ofproj") is False
    assert not (slot / recovery.PENDING_RESTORE_FILE).exists()
    # A later session's snapshot is not restored as if an update had just been applied.
    (slot / recovery.SESSION_FILE).write_text("later session", encoding="utf-8")
    assert recovery.pending_restore() is None
    assert warnings == []


def test_failed_restore_drops_the_marker(slot, restore, monkeypatch):
    restore_after_update, warnings = restore
    _apply_with(monkeypatch, lambda window, state, on_loaded, on_error: on_error("sources missing"))
    assert restore_after_update(_Window(), "saved.ofproj") is True
    assert not (slot / recovery.PENDING_RESTORE_FILE).exists()
    assert len(warnings) == 1


def test_restore_that_raises_drops_the_marker(slot, restore, monkeypatch):
    restore_after_update, warnings = restore

    def boom(*_args, **_kwargs):
        raise RuntimeError("bad state")

    _apply_with(monkeypatch, boom)
    assert restore_after_update(_Window(), "saved.ofproj") is False
    assert not (slot / recovery.PENDING_RESTORE_FILE).exists()
    assert len(warnings) == 1


def test_cancelled_async_restore_leaves_no_marker_for_a_later_session(slot, restore, monkeypatch):
    restore_after_update, warnings = restore
    snapshot = slot / recovery.SESSION_FILE
    callbacks = []

    def start_load(window, state, on_loaded, on_error):
        callbacks.extend((on_loaded, on_error))

    _apply_with(monkeypatch, start_load)
    assert restore_after_update(_Window(), "saved.ofproj") is True
    assert len(callbacks) == 2
    assert snapshot.read_text(encoding="utf-8") == "update session"
    snapshot.write_text("later session", encoding="utf-8")
    assert recovery.pending_restore() is None
    assert warnings == []


def test_successful_restore_clears_the_marker_and_says_so(slot, restore, monkeypatch):
    restore_after_update, warnings = restore
    _apply_with(monkeypatch, lambda window, state, on_loaded, on_error: on_loaded())
    window = _Window()
    assert restore_after_update(window, "saved.ofproj") is True
    assert not (slot / recovery.PENDING_RESTORE_FILE).exists()
    assert window.project_path == "saved.ofproj" and window._project_dirty is True
    assert len(window.statuses) == 1 and warnings == []
