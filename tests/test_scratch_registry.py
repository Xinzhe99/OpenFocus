"""Scratch stranded by crashed processes is removed; live scratch never is."""
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from core import frame_storage, scratch_registry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def registry(tmp_path, monkeypatch):
    directory = tmp_path / "registry"
    monkeypatch.setattr(scratch_registry, "_directory_override", directory)
    monkeypatch.setattr(scratch_registry, "_handle", None)
    monkeypatch.setattr(scratch_registry, "_handle_path", None)
    monkeypatch.setattr(scratch_registry, "_disabled", False)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # Legacy sweeping looks at the system temp folder; point it at the test's.
    monkeypatch.setattr(scratch_registry.tempfile, "gettempdir", lambda: str(scratch))
    yield directory, scratch
    scratch_registry._close_at_exit()


def sweep(*extra):
    return scratch_registry.sweep_abandoned(extra)


def child(registry_dir, body, *, wait=False):
    """Run a process that records scratch, then crashes, waits or exits."""
    code = textwrap.dedent(f"""
        import os, sys, time
        sys.path.insert(0, {ROOT!r})
        from core import scratch_registry
        scratch_registry._directory_override = {str(registry_dir)!r}
    """) + textwrap.dedent(body)
    if wait:
        code += "\nprint('ready', flush=True)\nsys.stdin.readline()\nos._exit(0)\n"
    process = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, text=True,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    if wait:
        assert process.stdout.readline().strip() == "ready"
        return process
    process.communicate(timeout=60)
    return process


def make(path, size=4096):
    path.write_bytes(b"\0" * size)
    return path


def test_crashed_process_scratch_is_removed(registry):
    directory, scratch = registry
    frame = scratch / "openfocus-frame-crash.bin"
    folder = scratch / "openfocus-abcd"
    child(directory, f"""
        import pathlib
        folder = pathlib.Path({str(folder)!r}); folder.mkdir()
        scratch_registry.register(folder)
        inner = folder / "openfocus-frame-inner.bin"
        inner.write_bytes(b"x" * 100)
        scratch_registry.register(inner)
        frame = pathlib.Path({str(frame)!r}); frame.write_bytes(b"x" * 5000)
        scratch_registry.register(frame)
        os._exit(-7)   # no finalizers or atexit, like SIGBUS
    """)
    assert frame.exists() and folder.exists()
    assert len(list(directory.glob("*.scratch"))) == 1

    removed, freed = sweep()

    assert not frame.exists() and not folder.exists()
    assert removed == 3 and freed >= 5100
    assert not list(directory.glob("*.scratch"))


def test_sweep_keeps_nonempty_job_directory_and_user_file(registry):
    directory, scratch = registry
    folder = scratch / "openfocus-job-with-user-data"
    folder.mkdir()
    user_file = make(folder / "photo.tif")
    child(directory, f"scratch_registry.register({str(folder)!r})\nos._exit(1)")
    sweep()
    assert user_file.exists() and folder.exists()
    assert list(directory.glob("*.scratch"))


def test_video_frames_require_registered_video_directory(registry):
    directory, scratch = registry
    folder = scratch / "openfocus_video_job"
    folder.mkdir()
    frame = folder / "video_00000.png"
    unrelated = make(scratch / "video_00001.png")
    child(directory, f"""
        scratch_registry.register({str(folder)!r})
        scratch_registry.register({str(frame)!r})
        scratch_registry.register({str(unrelated)!r})
        open({str(frame)!r}, 'wb').write(b'video')
        os._exit(1)
    """)
    sweep()
    assert not frame.exists() and not folder.exists()
    assert unrelated.exists()


def test_running_process_scratch_is_kept(registry):
    directory, scratch = registry
    frame = scratch / "openfocus-frame-live.bin"
    process = child(directory, f"""
        import pathlib
        path = pathlib.Path({str(frame)!r}); path.write_bytes(b"x" * 10)
        scratch_registry.register(path)
    """, wait=True)
    try:
        assert sweep() == (0, 0)
        assert frame.exists()
    finally:
        process.stdin.write("\n")
        process.stdin.close()
        process.wait(timeout=60)
    sweep()
    assert not frame.exists()


def test_clean_exit_leaves_no_registry(registry):
    directory, scratch = registry
    frame = scratch / "openfocus-frame-clean.bin"
    child(directory, f"""
        import pathlib
        path = pathlib.Path({str(frame)!r}); path.write_bytes(b"x")
        scratch_registry.register(path)
        path.unlink()
    """)
    assert not list(directory.glob("*.scratch"))


def test_registry_cannot_remove_unexpected_paths(registry, tmp_path):
    directory, scratch = registry
    precious = make(tmp_path / "my-photo.tif")
    target = make(tmp_path / "openfocus-frame-target.bin")
    link = scratch / "openfocus-frame-link.bin"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    child(directory, f"""
        for path in ({str(precious)!r}, {str(link)!r}, "relative/openfocus-frame-x.bin"):
            scratch_registry.register(path)
        os._exit(1)
    """)
    sweep()
    assert precious.exists() and target.exists() and link.is_symlink()


def test_frame_storage_records_scratch(registry):
    directory, scratch = registry
    frame_storage.configure_storage_directory(str(scratch))
    try:
        mapped = frame_storage.create_frame((8, 8), np.uint16)
        stored = frame_storage.store_frame(np.ones((4, 4), np.uint8), prefer_ram=False)
        lines = scratch_registry._handle_path.read_text().splitlines()
        assert os.path.abspath(mapped.filename) in lines
        assert os.path.abspath(stored.filename) in lines
        # A running process's mapped frames survive a concurrent sweep.
        assert sweep() == (0, 0)
        assert os.path.exists(mapped.filename)
        del mapped, stored
    finally:
        frame_storage.configure_storage_directory(None)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses /proc")
def test_legacy_frames_removed_only_when_no_process_uses_them(registry, monkeypatch):
    directory, scratch = registry
    # Backdated frames must not also look older than the last boot, which
    # removes them whatever the process scan finds.
    monkeypatch.setattr(scratch_registry, "_boot_time",
                        lambda: time.time() - 10 * scratch_registry._UNUSED_FRAME_MIN_AGE)
    stale = make(scratch / "openfocus-frame-old.bin")
    mapped = make(scratch / "openfocus-frame-mapped.bin")
    other = make(scratch / "unrelated-frame.bin")
    recent = make(scratch / "openfocus-frame-recent.bin")
    old = time.time() - 2 * scratch_registry._UNUSED_FRAME_MIN_AGE
    for path in (stale, mapped, other):
        os.utime(path, (old, old))
    process = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import mmap, sys
            handle = open({str(mapped)!r}, "r+b")
            view = mmap.mmap(handle.fileno(), 0); handle.close()
            print("ready", flush=True); sys.stdin.readline()
        """)], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert process.stdout.readline().strip() == "ready"
        if scratch_registry._open_by_any_process() is None:
            pytest.skip("process mappings are not fully visible")
        sweep()
        assert not stale.exists()
        # A new frame is briefly neither open nor mapped while it is set up.
        assert mapped.exists() and other.exists() and recent.exists()
    finally:
        process.communicate("\n", timeout=60)


@pytest.mark.skipif(not sys.platform.startswith("linux") or os.getuid() == 0,
                    reason="needs /proc and an unprivileged user")
def test_open_file_scan_sees_past_processes_of_other_users():
    """init and other users' processes are never inspectable by a normal
    user. The scan must not give up because of them, or frames of killed
    renders stay in a tmpfs temp folder until the next reboot."""
    if os.stat("/proc/1/fd").st_uid == os.getuid():
        pytest.skip("init runs as this user (a container, for example)")
    assert scratch_registry._open_by_any_process() is not None


def _fake_process(root, name, *, fd_owner_is_us=True, capabilities=0):
    base = root / name
    (base / "fd").mkdir(parents=True)
    (base / "status").write_text(f"Name:\t{name}\nCapPrm:\t{capabilities:016x}\n")
    return str(base)


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX process ownership")
def test_uninspectable_processes_are_skipped_only_when_they_cannot_be_openfocus(
        tmp_path, monkeypatch):
    ours = _fake_process(tmp_path, "self")
    plain = _fake_process(tmp_path, "plain")
    privileged = _fake_process(tmp_path, "privileged", capabilities=1 << 35)
    real_uid = os.getuid()
    assert not scratch_registry._cannot_be_openfocus(plain, 0)
    assert scratch_registry._cannot_be_openfocus(privileged, 0)
    assert not scratch_registry._cannot_be_openfocus(privileged, 1 << 35)
    assert not scratch_registry._cannot_be_openfocus(privileged, None)
    assert scratch_registry._cannot_be_openfocus(str(tmp_path / "exited"), 0)
    assert scratch_registry._permitted_capabilities(ours) == 0
    # Open files shown as another user's: another user's process, or one of
    # ours that is setuid or non-dumpable.
    monkeypatch.setattr(scratch_registry.os, "getuid", lambda: real_uid + 1, raising=False)
    assert scratch_registry._cannot_be_openfocus(plain, 0)


def test_legacy_previews_need_a_reboot(registry, monkeypatch):
    directory, scratch = registry
    boot = time.time() - 3600
    monkeypatch.setattr(scratch_registry, "_boot_time", lambda: boot)
    recent = make(scratch / "openfocus-preview-recent")
    old = make(scratch / "openfocus-preview-old")
    old_frame = make(scratch / "openfocus-frame-before-boot.bin")
    os.utime(old, (boot - 600, boot - 600))
    os.utime(old_frame, (boot - 600, boot - 600))
    monkeypatch.setattr(scratch_registry, "_open_by_any_process", lambda: None)

    sweep()

    assert recent.exists()   # might belong to an older build that is running
    assert not old.exists() and not old_frame.exists()


def test_legacy_sweep_skips_paths_recorded_by_a_live_process(registry, monkeypatch):
    directory, scratch = registry
    frame = scratch / "openfocus-frame-recorded.bin"
    process = child(directory, f"""
        import pathlib
        path = pathlib.Path({str(frame)!r}); path.write_bytes(b"x")
        scratch_registry.register(path)
    """, wait=True)
    try:
        # Not open anywhere and older than boot, but its owner is alive.
        monkeypatch.setattr(scratch_registry, "_open_by_any_process", lambda: set())
        monkeypatch.setattr(scratch_registry, "_boot_time", lambda: time.time() + 3600)
        sweep()
        assert frame.exists()
    finally:
        process.communicate("\n", timeout=60)


def test_legacy_sweep_keeps_a_frame_recorded_during_the_sweep(registry, monkeypatch):
    directory, scratch = registry
    frame = scratch / "openfocus-frame-new.bin"
    process = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import pathlib, sys
        sys.path.insert(0, {ROOT!r})
        from core import scratch_registry
        scratch_registry._directory_override = {str(directory)!r}
        scratch_registry.register({str(scratch / "placeholder")!r})  # live, locked registry
        print("ready", flush=True)
        sys.stdin.readline()
        path = pathlib.Path({str(frame)!r}); path.write_bytes(b"x")
        scratch_registry.register(path)
        print("created", flush=True)
        sys.stdin.readline()
    """)], cwd=ROOT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert process.stdout.readline().strip() == "ready"
        sweep_stale = scratch_registry._sweep_stale_registries

        def owner_creates_a_frame(*args, **kwargs):
            # After the sweep has read the live registries, before it lists
            # the folders: the owner creates and records a new frame.
            result = sweep_stale(*args, **kwargs)
            process.stdin.write("\n")
            process.stdin.flush()
            assert process.stdout.readline().strip() == "created"
            return result

        monkeypatch.setattr(scratch_registry, "_sweep_stale_registries", owner_creates_a_frame)
        # The process scan lands after the frame's descriptor is closed and
        # before it is mapped, so the frame looks open nowhere.
        monkeypatch.setattr(scratch_registry, "_open_by_any_process", lambda: set())
        sweep()
        assert frame.exists()
    finally:
        process.communicate("\n", timeout=60)


def test_unavailable_registry_never_blocks_processing(registry, tmp_path, monkeypatch):
    blocker = tmp_path / "blocked"
    blocker.write_text("not a folder")
    monkeypatch.setattr(scratch_registry, "_directory_override", blocker / "registry")
    scratch_registry.register(tmp_path / "openfocus-frame-x.bin")
    assert scratch_registry._disabled
    assert sweep() == (0, 0)


def test_boot_time_is_in_the_past():
    boot = scratch_registry._boot_time()
    if boot is not None:
        assert 0 < boot < time.time()


@pytest.mark.skipif(os.name == "nt", reason="POSIX byte-path names")
def test_undecodable_path_names_are_recorded_and_removed(registry):
    directory, scratch = registry
    # A job folder, which only the registry (never the legacy sweep) removes.
    raw = os.path.join(os.fsencode(scratch), b"openfocus-\xff\xfe")
    try:
        os.mkdir(raw)
    except OSError:
        pytest.skip("filesystem rejects non-UTF-8 names")
    process = child(directory, f"""
        scratch_registry.register(os.fsdecode({raw!r}))
        assert not scratch_registry._disabled
        os._exit(9)
    """)
    assert process.returncode == 9   # recording raised nothing
    sweep()
    assert not os.path.exists(raw)
    assert not list(directory.glob("*.scratch"))


def test_stale_registry_is_kept_until_its_scratch_is_gone(registry, monkeypatch):
    directory, scratch = registry
    frame = scratch / "openfocus-frame-locked.bin"
    child(directory, f"""
        import pathlib
        path = pathlib.Path({str(frame)!r}); path.write_bytes(b"x" * 10)
        scratch_registry.register(path)
        os._exit(3)
    """)
    # e.g. a Windows sharing violation or an antivirus lock
    monkeypatch.setattr(scratch_registry, "_remove", lambda target: 0)
    assert sweep() == (0, 0)
    assert frame.exists() and len(list(directory.glob("*.scratch"))) == 1
    monkeypatch.undo()
    monkeypatch.setattr(scratch_registry, "_directory_override", directory)
    monkeypatch.setattr(scratch_registry.tempfile, "gettempdir", lambda: str(scratch))
    sweep()
    assert not frame.exists() and not list(directory.glob("*.scratch"))


def test_cli_render_survives_a_failing_sweep(tmp_path, monkeypatch):
    import cv2
    from core.cli import run_cli

    def broken(extra_directories=()):
        raise RuntimeError("registry corrupt")
    monkeypatch.setattr(scratch_registry, "sweep_abandoned", broken)
    stack = tmp_path / "stack"
    stack.mkdir()
    for i in range(3):
        cv2.imwrite(str(stack / f"f{i}.png"), np.full((24, 24, 3), 40 * i, np.uint8))
    out = tmp_path / "out.png"
    assert run_cli(["-i", str(stack), "-o", str(out), "--experimental", "-m", "guided_filter", "-a", "none"]) == 0
    assert out.exists()


def test_scratch_handed_to_another_process_is_not_swept(registry):
    """A render worker hands its results to the window and exits cleanly.
    Its registry stays (the files still exist) but must not list what the
    window now owns, or a later startup would delete scratch in use."""
    directory, scratch = registry
    kept = make(scratch / "openfocus-frame-worker-only.bin")
    handed = make(scratch / "openfocus-frame-handed-over.bin")
    child(directory, f"""
        scratch_registry.register({str(kept)!r})
        scratch_registry.register({str(handed)!r})
        scratch_registry.forget([{str(handed)!r}])
    """)
    assert list(directory.glob("*.scratch"))          # kept: it still lists a file
    scratch_registry.register(handed)                  # this process (the window) adopted it
    sweep()
    assert not kept.exists()
    assert handed.exists()


def test_stale_registry_never_removes_scratch_a_live_process_owns(registry):
    """forget() can fail after a handover; the window's live registry still
    owns the files (directly, or through a folder that contains them)."""
    directory, scratch = registry
    handed = make(scratch / "openfocus-frame-handed.bin")
    folder = scratch / "openfocus-job"
    folder.mkdir()
    inner = make(folder / "openfocus-frame-inner.bin")
    gone = make(scratch / "openfocus-frame-worker-only.bin")
    # The worker exited cleanly but never forgot what it handed over.
    child(directory, f"""
        for path in ({str(handed)!r}, {str(inner)!r}, {str(gone)!r}):
            scratch_registry.register(path)
    """)
    owner = child(directory, f"""
        scratch_registry.register({str(handed)!r})
        scratch_registry.register({str(folder)!r})
    """, wait=True)
    try:
        sweep()
        assert handed.exists() and inner.exists()
        assert not gone.exists()
        # The stale registry is finished with: the live owner records the rest.
        assert len(list(directory.glob("*.scratch"))) == 1
    finally:
        owner.communicate("\n", timeout=60)


def test_windows_uptime_is_read_as_unsigned_64_bit():
    """GetTickCount64 after 30 days: with ctypes' default signed 32-bit
    return type the value is negative and boot lands in the future."""
    import ctypes
    ticks = 30 * 24 * 3600 * 1000

    class Function:
        restype = ctypes.c_int
        argtypes = None

        def __call__(self):
            if self.restype is ctypes.c_ulonglong:
                return ticks
            return ctypes.c_int32(ticks & 0xFFFFFFFF).value

    kernel32 = type("Kernel32", (), {"GetTickCount64": Function()})()
    boot = scratch_registry._windows_boot_time(kernel32)
    assert abs(boot - (time.time() - ticks / 1000.0)) < 5
    assert boot < time.time()


@pytest.mark.skipif(os.name == "nt", reason="POSIX unlink-while-open race")
def test_registry_removed_by_a_concurrent_sweep_is_replaced(registry, monkeypatch):
    """Another process's sweep can find a new registry before it is locked
    and delete it; recording must continue in a registry that still exists."""
    directory, scratch = registry
    real_lock = scratch_registry._try_lock
    raced = []

    def lock_after_a_sweep(handle):
        if not raced:
            raced.append(handle.name)
            os.unlink(handle.name)        # the other sweep removed it first
        return real_lock(handle)

    monkeypatch.setattr(scratch_registry, "_try_lock", lock_after_a_sweep)
    frame = make(scratch / "openfocus-frame-after-race.bin")
    scratch_registry.register(frame)
    assert raced and not os.path.exists(raced[0])
    path = scratch_registry._handle_path
    assert path is not None and path.exists() and str(path) != raced[0]
    assert str(frame) in path.read_text()


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot delete an open file")
def test_sweep_deletes_a_stale_registry_while_still_holding_its_lock(registry, monkeypatch):
    """Releasing the lock first would let a new owner lock the file in the
    gap and then lose it."""
    import fcntl
    from pathlib import Path
    directory, scratch = registry
    child(directory, f"scratch_registry.register({str(make(scratch / 'openfocus-frame-x.bin'))!r})\nos._exit(9)")
    stale = next(directory.glob("*.scratch"))
    locked_at_unlink = []
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self == stale:
            with open(self, "r") as other:
                try:
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked_at_unlink.append(False)
                except OSError:
                    locked_at_unlink.append(True)
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    sweep()
    assert locked_at_unlink == [True]
    assert not stale.exists()
