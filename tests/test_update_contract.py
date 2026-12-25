"""Offline update state, handoff, cancellation and archive regressions."""
import io
import os
import threading
import time
import zipfile
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QThread

from controllers import update_manager as um
from tests._support import isolated_update_manager as manager
from utils import self_update, updater


def test_check_deduplicates_and_hops_to_gui_before_notification(manager, qapp, monkeypatch):
    callbacks = []
    monkeypatch.setattr(updater, "check_async", lambda version, callback, **kwargs: callbacks.append(callback))
    manager.check(quiet=True)
    manager.check(quiet=False)
    assert len(callbacks) == 1
    assert manager.manual_check
    observed = []
    manager.check_finished.connect(lambda *args: observed.append((manager.tag, manager.notes, QThread.currentThread())))
    entries = [{"tag_name": "v999", "body": "notes"}]
    worker = threading.Thread(target=lambda: callbacks[0]("update", "v999", "page", "zip", "setup", "digest", entries))
    worker.start()
    worker.join()
    assert not observed
    qapp.processEvents()
    assert len(observed) == 1
    assert observed[0][0] == "v999" and "notes" in observed[0][1]
    assert observed[0][2] == qapp.thread()
    assert not manager._checking


def test_installer_offer_survives_cache_only_with_size_and_digest(manager, qapp, monkeypatch):
    import json
    from utils.settings_store import get_settings

    monkeypatch.setattr(updater, 'platform_asset_kinds', lambda: ('windows-zip', 'windows-setup'))
    tag = 'v999.0.0'
    url = f'{updater.RELEASE_DOWNLOAD_URL}/{tag}/windows-setup'
    offer = updater.InstallerOffer(tag, url, 'sha256:' + 'a' * 64, 1024)
    manager._on_check_result('update', tag, updater.RELEASES_PAGE_URL, setup_url=url, installer=offer)
    assert manager.installer_for(tag, url) == offer
    assert manager.installer_for('v998.0.0', url) is None

    restored = um.UpdateManager(manager._window)
    assert restored.installer_for(tag, url) == offer
    restored.deleteLater()

    settings = get_settings()
    cached = json.loads(settings.value(um.NOTES_CACHE_KEY))
    del cached['setup_digest']
    settings.setValue(um.NOTES_CACHE_KEY, json.dumps(cached))
    restored = um.UpdateManager(manager._window)
    assert restored.setup_url == '' and restored.installer_for(tag, url) is None
    restored.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("state", ["latest", "error", "update"])
@pytest.mark.parametrize("mode", ["quiet", "manual", "joined"])
def test_check_result_respects_manual_intent(manager, qapp, monkeypatch, state, mode):
    import main
    from PyQt6 import QtWidgets

    callbacks, messages, banners, dialogs = [], [], [], []
    monkeypatch.setattr(updater, "check_async", lambda version, callback, **kwargs: callbacks.append(callback))
    monkeypatch.setattr(manager, "can_self_update", lambda: False)
    monkeypatch.setattr(main.trans, "t", lambda key: key)
    monkeypatch.setattr(main, "show_message_box", lambda *args, **kwargs: messages.append((args, kwargs)))
    monkeypatch.setattr(main, "style_message_box", lambda box: None)

    real_box = QtWidgets.QMessageBox

    class FakeBox:
        Icon = real_box.Icon
        ButtonRole = real_box.ButtonRole

        def __init__(self, parent):
            dialogs.append(self)

        def setIcon(self, icon):
            pass

        def setWindowTitle(self, title):
            pass

        def setText(self, text):
            pass

        def addButton(self, text, role):
            return object()

        def exec(self):
            pass

        def clickedButton(self):
            return None

    monkeypatch.setattr(QtWidgets, "QMessageBox", FakeBox)
    host = SimpleNamespace(
        _update_manager=lambda: manager,
        update_manager=manager,
        _show_update_banner=lambda tag, ready: banners.append((tag, ready)),
    )
    manager.check_finished.connect(lambda *args: main.OpenFocus._show_update_result(host, *args))
    manager.check(quiet=mode != "manual")
    if mode == "joined":
        manager.check(quiet=False)
    assert len(callbacks) == 1
    callbacks[0](state, "v999", "page")
    qapp.processEvents()

    if state == "update":
        assert banners == [("v999", False)]
        assert len(dialogs) == (mode != "quiet")
        assert not messages
    else:
        assert not banners and not dialogs
        assert len(messages) == (mode != "quiet")
        if messages:
            title = "update_up_to_date_title" if state == "latest" else "update_check_failed_title"
            assert messages[0][0][1] == title


def test_check_result_cannot_rebind_active_download(manager):
    manager.tag, manager.zip_url, manager.zip_digest = "v999", "old.zip", "old-digest"
    manager.state = um.STATE_DOWNLOADING
    manager._on_check_result("update", "v1000", "page", "new.zip", "", "new-digest",
                             [{"tag_name": "v1000", "body": "new"}])
    assert (manager.tag, manager.zip_url, manager.zip_digest) == ("v999", "old.zip", "old-digest")
    assert manager.state == um.STATE_DOWNLOADING


def test_shutdown_ignores_late_checks(manager):
    manager._shutting_down = True
    manager._on_check_result("update", "v999", "page", "zip")
    assert manager.tag == ""
    assert not manager._idle_timer.isActive()


def test_auto_download_defaults_on_and_preserves_opt_out(manager):
    assert manager.auto_download is True
    manager.set_auto_download(False)
    restored = um.UpdateManager(manager._window)
    try:
        assert restored.auto_download is False
    finally:
        restored._idle_timer.stop()
        restored.deleteLater()


def test_beta_preference_persists_and_invalidates_inflight_check(manager, qapp, monkeypatch):
    calls, results = [], []
    monkeypatch.setattr(updater, "check_async", lambda version, callback, include_beta, **kwargs:
                        calls.append((callback, include_beta)))
    manager.check_finished.connect(lambda *args: results.append(args))
    assert manager.include_beta is False
    manager.set_include_beta(True)
    restored = um.UpdateManager(manager._window)
    assert restored.include_beta is True
    restored.deleteLater()
    manager.check()
    assert calls[0][1] is True
    manager.set_include_beta(False)
    calls[0][0]("update", "v999-beta.1", "page", "zip")
    qapp.processEvents()
    assert not results and not manager.tag and not manager._idle_timer.isActive()
    manager.check()
    assert calls[1][1] is False
    calls[1][0]("update", "v999-beta.1", "page", "zip")
    qapp.processEvents()
    assert not manager.tag and results[-1][0] == "error"


def test_running_app_rechecks_the_selected_channel(manager, qapp, monkeypatch):
    calls, results = [], []
    monkeypatch.setattr(updater, "check_async", lambda version, callback, include_beta, **kwargs:
                        calls.append((callback, include_beta)))
    manager.check_finished.connect(lambda state, tag, *_: results.append((state, tag)))
    manager.start_idle()
    manager.set_include_beta(True)
    calls[0][0]("update", "v999", updater.RELEASES_PAGE_URL)
    qapp.processEvents()
    assert [include for _, include in calls] == [False, True]
    assert not results
    calls[1][0]("update", "v1000-beta.1", updater.RELEASES_PAGE_URL)
    qapp.processEvents()
    assert results == [("update", "v1000-beta.1")]
    manager.set_include_beta(False)
    assert manager.tag == "" and manager.notes == ""
    assert [include for _, include in calls] == [False, True, False]
    calls[2][0]("update", "v999", updater.RELEASES_PAGE_URL)
    qapp.processEvents()
    assert manager.tag == "v999"


def test_idle_reuses_cached_download_and_checks_its_digest(manager, qapp, monkeypatch, tmp_path):
    import hashlib
    from utils import settings_store

    monkeypatch.setattr(um.sys, "platform", "win32")
    monkeypatch.setattr(self_update, "is_frozen", lambda: True)
    monkeypatch.setattr(self_update, "gpu_variant", lambda: {})
    monkeypatch.setattr(self_update, "staging_root_for", lambda tag: str(tmp_path / tag))
    package = tmp_path / "update.zip"
    monkeypatch.setattr(self_update, "portable_zip_path", lambda tag: str(package))
    requests = []
    monkeypatch.setattr(updater, "check_async", lambda *a, **kw: requests.append("metadata"))
    monkeypatch.setattr(updater, "download_to_file", lambda *a, **kw: requests.append("archive"))
    tag = "v999"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("OpenFocus/OpenFocus.exe", b"MZ")
        archive.writestr("OpenFocus/version.txt", b"999")
    digest = "sha256:" + hashlib.sha256(package.read_bytes()).hexdigest()
    manager._on_check_result("update", tag, updater.RELEASES_PAGE_URL,
                             f"{updater.RELEASE_DOWNLOAD_URL}/{tag}/windows-zip", zip_digest=digest)
    settings_store.get_settings().setValue(settings_store.LAST_UPDATE_CHECK_KEY, 9999999999)
    restored = um.UpdateManager(manager._window)
    try:
        restored.start_idle()
        restored._window._has_work_in_flight = lambda: True
        restored._maybe_idle_download()
        assert not self_update.staged_ready(tag)
        restored._window._has_work_in_flight = lambda: False
        restored._maybe_idle_download()
        assert restored._stage is not None and restored._stage.wait(5000)
        qapp.processEvents()
        assert restored.staged_tag() == tag
        assert (tmp_path / tag / "OpenFocus" / "version.txt").read_text() == "999"
        assert not requests
    finally:
        restored.shutdown()
        restored.deleteLater()


@pytest.mark.parametrize("scenario", ["manual", "idle", "wrong-base", "unavailable", "bad-bytes", "cancel"])
def test_desktop_update_consumes_exact_patch_before_full(manager, qapp, monkeypatch, tmp_path, scenario):
    import hashlib
    import random
    from tools.build_update_delta import build_delta
    from utils import release_delta

    monkeypatch.setattr(um.sys, "platform", "win32")
    monkeypatch.setattr(release_delta, "platform_key", lambda: "windows-x64")
    monkeypatch.setattr(self_update.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(self_update, "is_frozen", lambda: True)
    monkeypatch.setattr(self_update, "gpu_variant", lambda: {})
    installed = tmp_path / "installed"
    target = tmp_path / "target"
    unchanged = random.Random(7).randbytes(32768)
    for root, entry in ((installed, b"old-entry"), (target, b"new-entry")):
        (root / "_internal").mkdir(parents=True)
        (root / "_internal" / "unchanged").write_bytes(unchanged)
        (root / "OpenFocus.exe").write_bytes(entry)
    (installed / "OpenFocusData").mkdir()
    (installed / "OpenFocusData" / "settings.ini").write_bytes(b"local settings")
    monkeypatch.setattr(self_update, "app_install_dir", lambda: str(installed))
    tag, base, platform = "v2.0.1", "v2.0.0", "windows-x64"
    monkeypatch.setattr("constants.app_display_version", lambda: base[1:])
    patch_name = release_delta.delta_name(tag, base, platform)
    patch = tmp_path / "prepared-patch.zip"
    build_delta(installed, target, patch, base_tag=base, target_tag=tag, platform=platform)
    if scenario == "wrong-base":
        (installed / "OpenFocus.exe").write_bytes(b"customized executable")
    full = tmp_path / "prepared-full.zip"
    with zipfile.ZipFile(full, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in target.rglob("*"):
            if path.is_file():
                archive.write(path, "OpenFocus/" + path.relative_to(target).as_posix())

    def metadata(path, name):
        return {"name": name, "size": path.stat().st_size,
                "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}

    monkeypatch.setattr(updater, "_api_get", lambda url: {
        "tag": tag, "assets": {"windows-zip": metadata(full, f"OpenFocus-{tag}-windows-x64.zip")},
        "deltas": [{**metadata(patch, patch_name), "from": base, "platform": platform}],
    })
    full_url = f"{updater.RELEASE_DOWNLOAD_URL}/{tag}/windows-zip"
    patch_url = f"{updater.RELEASE_DOWNLOAD_URL}/{tag}/delta/{base}/{platform}"
    requests = []

    class Response(io.BytesIO):
        headers = {}

    def urlopen(request, **kwargs):
        url = request.full_url
        requests.append(url)
        if url == patch_url:
            if scenario == "unavailable":
                raise OSError("patch unavailable")
            payload = patch.read_bytes()
            return Response(b"X" + payload[1:] if scenario == "bad-bytes" else payload)
        assert url == full_url
        return Response(full.read_bytes())

    monkeypatch.setattr(updater.urllib.request, "urlopen", urlopen)
    hold_prepare = threading.Event()
    if scenario == "cancel":
        prepare = release_delta.stage_delta

        def cancel_during_stage(*args, should_cancel, **kwargs):
            hold_prepare.set()
            deadline = time.monotonic() + 5
            while not should_cancel() and time.monotonic() < deadline:
                time.sleep(0.01)
            return prepare(*args, should_cancel=should_cancel, **kwargs)

        monkeypatch.setattr(release_delta, "stage_delta", cancel_during_stage)

    def wait_for(condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert condition()

    try:
        manager.check()
        wait_for(lambda: manager.zip_url == full_url)
        assert manager._offer.delta.url == patch_url
        if scenario == "idle":
            manager._maybe_idle_download()
        else:
            assert manager.download_and_apply(tag, full_url)
        if scenario == "cancel":
            wait_for(hold_prepare.is_set)
            manager.cancel_download()
            wait_for(lambda: manager.state == um.STATE_CANCELLED)
            assert requests == [patch_url]
            assert not self_update.staged_ready(tag)
            return
        wait_for(lambda: manager.state in {um.STATE_READY, um.STATE_FAILED})
        assert manager.staged_tag() == tag
        assert requests == ([patch_url] if scenario in {"manual", "idle"} else [patch_url, full_url])
        staged = tmp_path / f"OpenFocus_update_{tag}" / "OpenFocus"
        assert (staged / "OpenFocus.exe").read_bytes() == b"new-entry"
        assert (staged / "_internal" / "unchanged").read_bytes() == unchanged
        assert not (staged / "OpenFocusData").exists()
        assert (installed / "OpenFocusData" / "settings.ini").read_bytes() == b"local settings"
    finally:
        manager.shutdown()


def test_disabling_beta_cancels_active_stage_and_hides_it(manager, monkeypatch):
    manager.set_include_beta(True)
    manager.tag = "v999-beta.1"
    manager.zip_url = "zip"
    manager.state = um.STATE_STAGING
    calls = []
    manager._stage = SimpleNamespace(isRunning=lambda: True, cancel=lambda: calls.append("cancel"))
    monkeypatch.setattr(self_update, "discard_staging", lambda tag: calls.append(tag))
    manager.set_include_beta(False)
    assert calls == ["cancel"] and not manager.tag and not manager.zip_url
    manager.set_include_beta(True)
    manager._on_staged(True, "", "zip", "root", "v999-beta.1", generation=1)
    assert calls == ["cancel", "v999-beta.1"]
    assert manager.state == um.STATE_IDLE
    manager._stage = None

def test_disable_auto_download_stops_schedule_without_cancelling_work(manager):
    manager._idle_timer.start(10000)
    calls = []
    manager._download = SimpleNamespace(cancel=lambda: calls.append("cancel"))
    manager.set_auto_download(False)
    assert manager.auto_download is False
    assert not manager._idle_timer.isActive()
    assert not calls


def test_unknown_download_size_has_indeterminate_progress(manager):
    manager._on_download_progress(500, 0)
    assert manager.state == um.STATE_DOWNLOADING
    assert manager.percent == -1


def test_stage_cancellation_cannot_publish_ready(manager, monkeypatch):
    manager.tag = "v999"
    manager.state = um.STATE_CANCELLING
    marked = []
    monkeypatch.setattr(self_update, "discard_staging", lambda tag: None)
    monkeypatch.setattr(self_update, "mark_staging_complete", lambda tag: marked.append(tag))
    manager._on_staged(True, "root", "zip", "root")
    assert manager.state == um.STATE_CANCELLED
    assert not marked


def test_download_completion_never_restarts(manager, monkeypatch):
    manager.tag = "v999"
    calls = []
    monkeypatch.setattr(self_update, "mark_staging_complete", lambda tag: True)
    monkeypatch.setattr(manager, "apply_and_restart", lambda: calls.append("restart"))
    manager._on_staged(True, "root", "zip", "root")
    assert manager.state == um.STATE_READY
    assert not calls


@pytest.mark.parametrize("snapshot_ok", [False, True])
def test_restore_marker_precedes_launcher(manager, monkeypatch, tmp_path, snapshot_ok):
    from utils import recovery
    monkeypatch.setattr(um.sys, "platform", "win32")
    monkeypatch.setattr(manager, "can_self_update", lambda: True)
    monkeypatch.setattr(manager, "install_is_writable", lambda: True)
    stage = tmp_path / "stage"
    monkeypatch.setattr(self_update, "staging_root_for", lambda tag: str(stage))
    monkeypatch.setattr(self_update, "staged_ready", lambda tag: True)
    monkeypatch.setattr(self_update, "find_staged_app_dir", lambda root: root)
    monkeypatch.setattr(self_update, "app_install_dir", lambda: str(tmp_path / "install"))
    monkeypatch.setattr(self_update, "mac_app_bundle", lambda: None)
    monkeypatch.setattr(self_update, "verify_update_candidate", lambda *a, **kw: True)
    order = []
    manager._window.prepare_for_update_restart = lambda: order.append("protect") or True
    monkeypatch.setattr(recovery, "mark_pending_restore", lambda window: order.append("snapshot") or snapshot_ok)
    monkeypatch.setattr(self_update, "write_apply_script_windows", lambda *a, **kw: order.append("script") or "script.bat")
    monkeypatch.setattr(self_update, "launch_detached_windows", lambda script: order.append("launch"))
    assert manager.stage_and_handoff("zip", str(stage), "v999") is snapshot_ok
    assert order == (["protect", "snapshot", "script", "launch"] if snapshot_ok else ["protect", "snapshot"])
    assert getattr(manager._window, "_restart_for_update", False) is snapshot_ok


def test_old_candidate_never_runs_work_protection(manager, monkeypatch):
    monkeypatch.setattr(manager, "can_self_update", lambda: True)
    calls = []
    manager._window.prepare_for_update_restart = lambda: calls.append("protect")
    manager.tag = "v0.1"
    assert manager.apply_and_restart() is False
    assert not calls


def test_unknown_length_download_reports_bytes_and_cancel_cleans_part(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        headers = {}

    monkeypatch.setattr(updater.urllib.request, "urlopen", lambda *a, **kw: Response(b"payload"))
    progress = []
    path = str(tmp_path / "update.zip")
    updater.download_to_file("https://invalid.test", path, lambda *args: progress.append(args))
    assert progress == [(7, 0)]
    cancelled = []

    def on_progress(*args):
        cancelled.append(True)

    with pytest.raises(updater.DownloadCancelled):
        updater.download_to_file("https://invalid.test", path, on_progress,
                                 should_cancel=lambda: bool(cancelled))
    assert not os.path.exists(path + ".part")
    assert (tmp_path / "update.zip").read_bytes() == b"payload"


def test_extract_cancel_never_marks_complete(tmp_path):
    package = tmp_path / "payload.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("OpenFocus/OpenFocus.exe", b"MZ")
        archive.writestr("OpenFocus/library", b"library")
    progress = []
    with pytest.raises(updater.DownloadCancelled):
        self_update.extract_zip(str(package), str(tmp_path / "stage"),
                                on_progress=lambda *a: progress.append(a),
                                should_cancel=lambda: bool(progress))
    assert not (tmp_path / "stage" / ".staging_complete").exists()
    assert not (tmp_path / "stage" / "OpenFocus" / "library").exists()


def test_extract_cancels_inside_member_before_writing_returned_block(tmp_path, monkeypatch):
    package = tmp_path / "payload.zip"
    block = 256 * 1024
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("large", b"a" * (block * 4))
    original_open = zipfile.ZipFile.open
    state = {"reads": 0, "cancel": False, "source": None}

    class Source:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True
            self.wrapped.close()

        def read(self, size):
            state["reads"] += 1
            data = self.wrapped.read(size)
            if state["reads"] == 2:
                state["cancel"] = True
            return data

    def open_source(archive, *args, **kwargs):
        state["source"] = Source(original_open(archive, *args, **kwargs))
        return state["source"]

    monkeypatch.setattr(zipfile.ZipFile, "open", open_source)
    progress = []
    with pytest.raises(updater.DownloadCancelled):
        self_update.extract_zip(str(package), str(tmp_path / "stage"),
                                on_progress=lambda *p: progress.append(p),
                                should_cancel=lambda: state["cancel"])
    assert (tmp_path / "stage" / "large").read_bytes() == b"a" * block
    assert state["reads"] == 2 and state["source"].closed
    assert not progress


@pytest.mark.parametrize("size", [0, 256 * 1024, 256 * 1024 + 19])
def test_extract_preserves_member_bytes_at_block_boundaries(tmp_path, size):
    payload = b"x" * size
    package = tmp_path / "payload.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("member", payload)
    self_update.extract_zip(str(package), str(tmp_path / "stage"))
    assert (tmp_path / "stage" / "member").read_bytes() == payload


def test_extract_rejects_oversized_symlink(tmp_path):
    import stat
    package = tmp_path / "payload.zip"
    entry = zipfile.ZipInfo("link")
    entry.create_system = 3
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(entry, b"a" * 4097)
    with pytest.raises(ValueError, match="too long"):
        self_update.extract_zip(str(package), str(tmp_path / "stage"))
    assert not (tmp_path / "stage" / "link").exists()


def test_extract_rejects_actual_oversized_link_with_short_reads(tmp_path, monkeypatch):
    import stat
    entry = SimpleNamespace(filename="link", external_attr=(stat.S_IFLNK | 0o777) << 16,
                            file_size=1, is_dir=lambda: False)
    reads = []
    source = io.BytesIO(b"a" * 4097)

    class Archive:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def infolist(self):
            return [entry]

        def open(self, member):
            return source

    original_read = source.read

    def short_read(size):
        reads.append(size)
        return original_read(min(size, 1000))

    source.read = short_read
    monkeypatch.setattr(self_update.zipfile, "ZipFile", lambda path: Archive())
    with pytest.raises(ValueError, match="too long"):
        self_update.extract_zip("ignored", str(tmp_path / "stage"))
    assert source.closed and reads == [4097, 3097, 2097, 1097, 97]
    assert not (tmp_path / "stage" / "link").exists()


@pytest.mark.parametrize("target,allowed", [("Versions/Current/Library", True),
                                             ("../../../../../outside", False)])
def test_extract_framework_symlink_stays_inside_bundle(tmp_path, monkeypatch, target, allowed):
    import stat
    package = tmp_path / "payload.zip"
    entry = zipfile.ZipInfo("OpenFocus.app/Contents/Frameworks/Library.framework/Library")
    entry.create_system = 3
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(entry, target)
    links = []
    monkeypatch.setattr(self_update.os, "symlink", lambda source, dest: links.append((source, dest)))
    if allowed:
        self_update.extract_zip(str(package), str(tmp_path / "stage"))
        assert len(links) == 1 and links[0][0] == target
    else:
        with pytest.raises(ValueError, match="escapes"):
            self_update.extract_zip(str(package), str(tmp_path / "stage"))
        assert not links


@pytest.mark.parametrize("cancel", [True, False])
def test_stage_member_interruption_cleans_incomplete_build(manager, tmp_path, monkeypatch, cancel):
    package = tmp_path / "payload.zip"
    root = tmp_path / "stage"
    install = tmp_path / "install"
    install.mkdir()
    (install / "OpenFocus.exe").write_bytes(b"old")
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("OpenFocus/OpenFocus.exe", b"x" * (4 * 256 * 1024))
    monkeypatch.setattr(self_update, "staging_root_for", lambda tag: str(root))
    worker = um._StageThread(str(package), str(root))
    original_open = zipfile.ZipFile.open

    class InterruptedSource:
        def __init__(self, source):
            self.source, self.reads = source, 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.source.close()

        def read(self, size):
            self.reads += 1
            if self.reads == 2:
                if cancel:
                    worker.cancel()
                else:
                    raise OSError("disk read failed")
            return self.source.read(size)

    monkeypatch.setattr(zipfile.ZipFile, "open", lambda archive, *a, **kw:
                        InterruptedSource(original_open(archive, *a, **kw)))
    manager.tag = "v999"
    manager._manual = False
    manager._set_state(um.STATE_STAGING, manager.tag, 0)
    worker.done.connect(lambda ok, detail: manager._on_staged(ok, detail, str(package), str(root)))
    worker.run()
    assert manager.state == (um.STATE_CANCELLED if cancel else um.STATE_FAILED)
    assert not root.exists()
    assert (install / "OpenFocus.exe").read_bytes() == b"old"
    worker.deleteLater()


def test_extract_rejects_paths_outside_stage(tmp_path):
    package = tmp_path / "payload.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("../outside", b"escape")
    with pytest.raises(ValueError, match="escapes"):
        self_update.extract_zip(str(package), str(tmp_path / "stage"))
    assert not (tmp_path / "outside").exists()


def test_mac_missing_executable_is_not_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(self_update.sys, "platform", "darwin")
    (tmp_path / "OpenFocus.app" / "Contents" / "MacOS").mkdir(parents=True)
    assert not self_update.verify_staged_app(str(tmp_path))


@pytest.mark.parametrize("platform", ["macos-arm64", "macos-x86_64"])
def test_macos_patch_requires_valid_code_signature(tmp_path, monkeypatch, platform):
    bundle = str(tmp_path / "OpenFocus.app")
    monkeypatch.setattr(self_update, "_valid_macos_bundle", lambda path: path == bundle)
    calls = []

    def verify(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(self_update.subprocess, "run", verify)
    assert self_update.verify_update_candidate(bundle, platform)
    assert not calls
    assert not self_update.verify_update_candidate(bundle, platform, patch=True)
    assert calls == [["/usr/bin/codesign", "--verify", "--deep", "--strict", bundle]]


@pytest.mark.skipif(self_update.sys.platform != "darwin", reason="uses the macOS ditto command")
def test_mac_retry_uses_a_fresh_candidate_directory(tmp_path, monkeypatch):
    import platform
    import plistlib
    import struct
    import subprocess

    install = tmp_path / "OpenFocus.app"
    install.mkdir()
    (install / "old-version").write_text("old", encoding="utf-8")
    leftover = tmp_path / "OpenFocus.app.new"
    leftover.mkdir()
    (leftover / "obsolete-library").write_text("partial earlier copy", encoding="utf-8")
    stage = tmp_path / "stage"
    bundle = stage / "OpenFocus.app"
    contents = bundle / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    with (contents / "Info.plist").open("wb") as stream:
        plistlib.dump({"CFBundleExecutable": "OpenFocus"}, stream)
    cpu = 0x0100000C if platform.machine().lower() in ("arm64", "aarch64") else 0x01000007
    executable = contents / "MacOS" / "OpenFocus"
    executable.write_bytes(b"\xcf\xfa\xed\xfe" + struct.pack("<I", cpu))
    executable.chmod(0o755)
    # Execute the real copy/swap commands only inside this temporary tree.
    # Suppress the external GUI launch after the disposable bundle is copied.
    commands = tmp_path / "commands"
    commands.mkdir()
    opener = commands / "open"
    opener.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    opener.chmod(0o755)
    monkeypatch.setattr(self_update.tempfile, "gettempdir", lambda: str(tmp_path))
    script = self_update.write_apply_script_macos(str(install), str(bundle), "v999",
                                                staging_root=str(stage))
    result = subprocess.run(["/bin/bash", script], env={**os.environ,
                            "PATH": str(commands) + os.pathsep + os.environ["PATH"]},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (install / "Contents" / "MacOS" / "OpenFocus").is_file()
    assert not (install / "obsolete-library").exists()
    assert not (install / "old-version").exists()
    assert (leftover / "obsolete-library").is_file()  # The new transaction owns only its unique sibling.
    assert self_update.consume_results() == [("v999", True, "")]


def test_windows_script_preserves_install_mode_and_user_data(tmp_path, monkeypatch):
    monkeypatch.setattr(self_update.sys, "platform", "win32")
    stage = tmp_path / "stage"
    stage.mkdir()
    script = self_update.write_apply_script_windows(str(tmp_path / "install"), str(stage), "v999", staging_root=str(stage))
    with open(script, encoding="utf-8-sig") as stream:
        text = stream.read()
    assert "/XF OpenFocus.portable unins*.exe unins*.dat unins*.msg /XD OpenFocusData" in text
    assert "Join-Path $backup $name" in text
    assert "rollback failed; backup:" in text


def test_intel_mac_does_not_offer_unqualified_arm_installer(monkeypatch):
    import platform
    monkeypatch.setattr(updater.sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    release = {"tag": "v9.9", "assets": {"macos-dmg": {
        "name": "OpenFocus-v9.9-macos.dmg", "size": 1}}}
    assert updater.find_installer_asset(release) is None


@pytest.mark.parametrize("cleanup_fails", [False, True], ids=["deleted", "locked"])
def test_digest_failure_never_extracts_and_removes_bad_zip(tmp_path, monkeypatch, cleanup_fails):
    import hashlib
    package = tmp_path / "update.zip"
    package.write_bytes(b"changed payload")
    digest = "sha256:" + hashlib.sha256(b"expected payload").hexdigest()
    extracted = []
    monkeypatch.setattr(self_update, "extract_zip", lambda *a, **kw: extracted.append(a))
    worker = um._StageThread(str(package), str(tmp_path / "stage"), digest)
    outcomes = []
    worker.done.connect(lambda *args: outcomes.append(args))

    def locked(_path):
        raise PermissionError("locked")

    with monkeypatch.context() as cleanup:
        if cleanup_fails:
            cleanup.setattr(os, "remove", locked)
        worker.run()
    assert len(outcomes) == 1
    ok, message, *_ = outcomes[0]
    assert not ok and message and "locked" not in message
    assert not extracted
    assert package.exists() is cleanup_fails
    worker.deleteLater()


def test_stage_retry_reuses_downloaded_zip(manager, monkeypatch, tmp_path):
    package = tmp_path / "complete.zip"
    package.write_bytes(b"complete ZIP retained after a preparation failure")
    manager.tag, manager.zip_url = "v999", "https://invalid.test/payload.zip"
    manager.zip_digest = "sha256:" + "a" * 64
    manager._staged_zip = str(package)
    monkeypatch.setattr(manager, "can_self_update", lambda: True)
    monkeypatch.setattr(manager, "install_is_writable", lambda **kw: True)
    monkeypatch.setattr(self_update, "full_package_path", lambda tag: str(package))
    monkeypatch.setattr(self_update, "staging_root_for", lambda tag: str(tmp_path / "stage"))
    monkeypatch.setattr(self_update, "staged_ready", lambda tag: False)
    prepared = []
    monkeypatch.setattr(manager, "_stage_zip", lambda *args: prepared.append(args))
    assert manager.download(manager.tag, manager.zip_url)
    assert prepared[0][0] == str(package)
    assert manager._download is None


@pytest.mark.parametrize("url_source", ["other_url", "known_url_without_digest",
                                        "same_url_other_tag", "malformed_digest"])
def test_download_refuses_package_without_sha256(manager, monkeypatch, tmp_path, url_source):
    """A package whose SHA-256 is unknown must never be downloaded or staged.

    Offers from the release feed always carry a digest, but download() used to
    accept any tag/URL pair and then skip the integrity check when it had no
    digest for it."""
    manager.tag, manager.zip_url = "v999", "https://invalid.test/known.zip"
    manager.zip_digest = "sha256:" + "a" * 64 if url_source != "known_url_without_digest" else ""
    if url_source == "malformed_digest":
        manager.zip_digest = "not-a-sha256-digest"
    url = "https://invalid.test/other.zip" if url_source == "other_url" else manager.zip_url
    tag = "v1000" if url_source == "same_url_other_tag" else "v999"
    pairing = (manager.tag, manager.zip_url, manager.zip_digest)
    monkeypatch.setattr(manager, "can_self_update", lambda: True)
    monkeypatch.setattr(manager, "install_is_writable", lambda **kw: True)
    monkeypatch.setattr(self_update, "staging_root_for", lambda tag: str(tmp_path / "stage"))
    monkeypatch.setattr(self_update, "staged_ready", lambda tag: False)
    started, failures = [], []
    monkeypatch.setattr(manager, "_start_package", lambda *a, **k: started.append(a))
    monkeypatch.setattr(manager, "_fail", lambda key, detail="": failures.append(key))
    assert manager.download(tag, url, manual=True) is False
    assert not started
    assert failures == ["msg_update_stage_failed"]
    assert manager.state == um.STATE_FAILED
    assert (manager.tag, manager.zip_url, manager.zip_digest) == pairing
    assert not (tmp_path / "stage").exists()


def test_download_uses_full_offer_when_delta_digest_is_missing(manager, monkeypatch, tmp_path):
    """A delta without a digest must not be selected over the verified full package."""
    full_url = "https://invalid.test/full.zip"
    valid_digest = "sha256:" + "b" * 64
    delta = updater.DeltaOffer("delta.zip", "https://invalid.test/delta.zip", 128, "", "v2.0.0", "windows-x64")
    manager._offer = updater.UpdateOffer("v999", full_url, valid_digest, 1024, delta)
    monkeypatch.setattr(manager, "can_self_update", lambda: True)
    monkeypatch.setattr(manager, "install_is_writable", lambda **kw: True)
    monkeypatch.setattr(self_update, "staging_root_for", lambda tag: str(tmp_path / "stage"))
    monkeypatch.setattr(self_update, "staged_ready", lambda tag: False)
    monkeypatch.setattr(self_update, "installed_update_root", lambda: str(tmp_path))
    monkeypatch.setattr(self_update, "full_package_path",
                        lambda tag: str(tmp_path / "full.zip"))
    launched = []
    monkeypatch.setattr(manager, "_launch_worker",
                        lambda attr, thread, state, tag: launched.append((thread, state)))
    assert manager.download("v999", full_url, manual=False) is True
    assert len(launched) == 1
    thread, state = launched[0]
    assert thread._url == full_url
    assert thread._digest == valid_digest
    assert thread._size == 1024
    assert state == um.STATE_DOWNLOADING


def test_notes_follow_language_changed_during_and_after_background_check(manager, qapp, monkeypatch):
    from locales import trans
    from utils.release_notes import LANGUAGES, RELEASE_NOTES
    import constants

    monkeypatch.setattr(constants, "APP_VERSION", "1.75")
    monkeypatch.setattr(trans, "current_lang", "en")
    monkeypatch.setattr(manager, "can_self_update", lambda: False)
    callbacks = []
    monkeypatch.setattr(updater, "check_async", lambda version, callback, **kwargs: callbacks.append(callback))
    manager.check(quiet=True)
    worker = threading.Thread(target=lambda: callbacks[0](
        "update", "v1.76.0", updater.RELEASES_PAGE_URL, "", "", "",
        [{"tag_name": "v1.76.0", "body": "Old English mirror body"}]))
    worker.start()
    worker.join()
    trans.set_language("fr")
    qapp.processEvents()
    assert "Choisissez" in manager.notes
    assert "Old English mirror body" not in manager.notes
    observed = []
    manager.notes_changed.connect(observed.append)
    for language in LANGUAGES:
        trans.set_language(language)
        expected = RELEASE_NOTES["1.76.0"][language].splitlines()[0][2:]
        assert expected in manager.notes
        assert observed[-1] == manager.notes


def test_staged_notes_restore_offline_and_reselect_language(manager, monkeypatch):
    from locales import trans
    from utils import settings_store
    import constants

    monkeypatch.setattr(constants, "APP_VERSION", "1.75")
    monkeypatch.setattr(trans, "current_lang", "en")
    monkeypatch.setattr(manager, "can_self_update", lambda: False)
    manager._on_check_result("update", "v1.76.0", updater.RELEASES_PAGE_URL,
                             notes=[{"tag_name": "v1.76.0", "body": "legacy"}])
    settings_store.get_settings().sync()
    restored = um.UpdateManager(manager._window)
    try:
        monkeypatch.setattr(restored, "can_self_update", lambda: True)
        monkeypatch.setattr(self_update, "staged_ready", lambda tag: True)
        assert restored._restore_staged_state()
        assert restored.state == um.STATE_READY
        restored._on_check_result("error", "", "")
        trans.set_language("ja")
        assert "読み込んだフレーム" in restored.notes
        trans.set_language("pl")
        assert "Wybierz katalog tymczasowy" in restored.notes
        assert "https://github.com/Xinzhe99/OpenFocus/releases/tag/v1.76.0" in restored.notes
        # An external installation of this release makes old cached notes obsolete.
        monkeypatch.setattr(constants, "APP_VERSION", "1.76.0")
        assert restored.notes == ""
    finally:
        restored._idle_timer.stop()
        restored.deleteLater()


@pytest.mark.parametrize("raw", ["not json", "[]", '{"tag": 7}', '{"tag": "bad", "releases": [null]}'])
def test_corrupt_note_cache_does_not_break_update_startup(manager, monkeypatch, raw):
    from utils import settings_store
    settings_store.get_settings().setValue(um.NOTES_CACHE_KEY, raw)
    restored = um.UpdateManager(manager._window)
    try:
        assert restored.notes == ""
    finally:
        restored._idle_timer.stop()
        restored.deleteLater()


def test_failed_quiet_check_does_not_poison_cooldown_and_schedules_retry(manager, qapp, monkeypatch):
    from utils import settings_store

    callbacks = []
    monkeypatch.setattr(updater, "check_async", lambda version, callback, **kwargs: callbacks.append(callback))
    manager.start_idle()
    assert len(callbacks) == 1
    assert settings_store.get_settings().value(settings_store.LAST_UPDATE_CHECK_KEY, None) is None

    callbacks[0]("error", "", updater.RELEASES_PAGE_URL)
    qapp.processEvents()
    assert settings_store.get_settings().value(settings_store.LAST_UPDATE_CHECK_KEY, None) is None
    assert manager._check_timer.isActive()
    assert manager._check_timer.interval() == um.ERROR_RETRY_S * 1000

    # Because the failed check did not stamp the cooldown, a subsequent quiet check runs immediately.
    manager.check(quiet=True)
    assert len(callbacks) == 2
    callbacks[1]("latest", "", updater.RELEASES_PAGE_URL)
    qapp.processEvents()
    assert float(settings_store.get_settings().value(settings_store.LAST_UPDATE_CHECK_KEY, 0) or 0) > 0
    assert manager._check_timer.interval() == um.CHECK_INTERVAL_S * 1000


def test_throttled_startup_check_schedules_remaining_cooldown(manager, monkeypatch):
    from utils import settings_store

    now = 1_800_000_000.0
    remaining = 1800.0
    settings_store.get_settings().setValue(
        settings_store.LAST_UPDATE_CHECK_KEY, now - (um.CHECK_INTERVAL_S - remaining),
    )
    calls = []
    monkeypatch.setattr(updater, "check_async", lambda *a, **kw: calls.append(a))
    monkeypatch.setattr(time, "time", lambda: now)
    manager.start_idle()
    assert calls == []
    assert manager._check_timer.isActive()
    assert abs(manager._check_timer.interval() - int((remaining + 1.0) * 1000)) <= 1000
