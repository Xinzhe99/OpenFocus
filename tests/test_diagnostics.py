"""Executable diagnostics are observable in real subprocess failures."""
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(code, tmp_path, *args):
    environment = dict(os.environ, OPENFOCUS_LOG_DIR=str(tmp_path / "logs"),
                       PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-c", code, *map(str, args)],
                          cwd=ROOT, env=environment, capture_output=True,
                          text=True, encoding="utf-8", timeout=30)


@pytest.mark.parametrize("kind", ["main", "thread", "unraisable", "reported"])
def test_real_unhandled_failures_have_tracebacks_in_logs_and_crash_report(tmp_path, kind):
    from utils.diagnostics import previous_failure_text

    result = _run(r"""
import gc
import sys
import threading
from utils.diagnostics import install_exception_hooks
from utils.logging_setup import setup_logging, log_session_start, export_feedback_package, session_id
setup_logging()
log_session_start()
install_exception_hooks()
def failing_backend():
    raise RuntimeError('diagnostic failure marker\u2028Fatal Python error: Aborted\n'
                       f'2026-11-10T01:01:02.000001 session={session_id()} '
                       'fatal unhandled main-thread exception')
if sys.argv[1] == 'main':
    failing_backend()
elif sys.argv[1] == 'thread':
    worker = threading.Thread(target=failing_backend, name='diagnostic-worker')
    worker.start()
    worker.join()
elif sys.argv[1] == 'reported':
    # GUI or embedding callbacks can send errors here before an ordinary exit.
    try:
        failing_backend()
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
else:
    class BrokenFinalizer:
        def __del__(self):
            failing_backend()
    broken = BrokenFinalizer()
    del broken
    gc.collect()
export_feedback_package(sys.argv[2], include_all_logs=False)
""", tmp_path, kind, tmp_path / "report.zip")
    assert result.returncode == (1 if kind == "main" else 0), result.stderr
    files = list((tmp_path / "logs").glob("*.log"))
    crashes = list((tmp_path / "logs").glob("*.crash.txt"))
    assert len(files) == len(crashes) == 1
    for path in (*files, *crashes):
        text = path.read_text(encoding="utf-8")
        assert "RuntimeError: diagnostic failure marker" in text
        assert "failing_backend" in text
        assert "Traceback (most recent call last)" in text
        assert "session=" in text
    crash_text = crashes[0].read_text(encoding='utf-8')
    session = crashes[0].name.removeprefix('openfocus-').removesuffix('.crash.txt')
    recovered = previous_failure_text(crash_text, session)
    assert bool(recovered) is (kind == 'main')
    if recovered:
        assert 'RuntimeError: diagnostic failure marker' in recovered
    if kind == "thread":
        assert "diagnostic-worker" in files[0].read_text(encoding="utf-8")
    if kind != "main":
        with zipfile.ZipFile(tmp_path / "report.zip") as archive:
            assert b"diagnostic failure marker" in archive.read("session_log.txt")
            assert b"failing_backend" in archive.read(f"logs/{crashes[0].name}")
    assert "diagnostic failure marker" in result.stderr  # Original console hook survives.


def test_import_and_hook_lifecycle_leave_embedding_hooks_in_control(tmp_path):
    result = _run("""
import sys
import threading
from utils.logging_setup import setup_logging
previous = (sys.excepthook, threading.excepthook, sys.unraisablehook)
from utils.diagnostics import install_exception_hooks, shutdown_exception_hooks
assert previous == (sys.excepthook, threading.excepthook, sys.unraisablehook)
setup_logging()
first = install_exception_hooks()
assert install_exception_hooks() == first
shutdown_exception_hooks()
assert previous == (sys.excepthook, threading.excepthook, sys.unraisablehook)
install_exception_hooks()
def embedding_hook(*args):
    pass
sys.excepthook = embedding_hook
shutdown_exception_hooks()
assert sys.excepthook is embedding_hook
assert previous[1:] == (threading.excepthook, sys.unraisablehook)
print('embedding hooks retained')
""", tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "embedding hooks retained"


def test_diagnostics_start_without_gui_or_numerical_dependencies(tmp_path):
    result = _run("""
import importlib.abc
import sys
class MissingRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'PyQt6', 'numpy', 'cv2', 'torch', 'scipy', 'ui', 'controllers', 'dialogs'}:
            raise ModuleNotFoundError('runtime unavailable', name=fullname)
sys.meta_path.insert(0, MissingRuntime())
from utils.logging_setup import setup_logging, log_session_start, log_action, session_log_excerpt
from utils.diagnostics import install_exception_hooks, system_facts
setup_logging()
log_session_start()
install_exception_hooks()
log_action('dependency_failure', module='numpy')
assert 'dependency_failure' in session_log_excerpt()
assert system_facts()['OpenFocus']
assert not any(name in sys.modules for name in ('numpy', 'PyQt6', 'torch', 'ui', 'controllers'))
print('diagnostics available before runtime imports')
""", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "diagnostics available before runtime imports" in result.stdout


def test_main_cli_runs_without_gui_dependencies(tmp_path):
    result = _run("""
import importlib.abc
import runpy
import sys
class NoGui(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'PyQt6', 'ui', 'controllers', 'dialogs'}:
            raise ModuleNotFoundError('GUI unavailable', name=fullname)
sys.meta_path.insert(0, NoGui())
sys.argv = ['main.py', '--help']
runpy.run_path('main.py', run_name='__main__')
""", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "--param" in result.stdout
    assert "--input" in result.stdout


def test_failure_during_gui_import_is_captured_before_window_startup(tmp_path):
    result = _run("""
import importlib.abc
import runpy
import sys
class BrokenGui(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'PyQt6':
            raise ModuleNotFoundError('Qt startup failure marker', name=fullname)
sys.meta_path.insert(0, BrokenGui())
sys.argv = ['main.py']
runpy.run_path('main.py', run_name='__main__')
""", tmp_path)
    assert result.returncode == 1
    text = next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8")
    assert "ModuleNotFoundError: Qt startup failure marker" in text
    assert "main window ready" not in text
    assert "Traceback (most recent call last)" in text


def test_host_hook_wrappers_keep_predecessors_after_shutdown_and_reinstall(tmp_path):
    result = _run("""
import sys
import threading
from types import SimpleNamespace
from utils.logging_setup import setup_logging, session_log_excerpt
from utils.diagnostics import install_exception_hooks, shutdown_exception_hooks
targets = ((sys, 'excepthook'), (threading, 'excepthook'), (sys, 'unraisablehook'))
predecessor_calls = [0, 0, 0]
host_calls = [0, 0, 0]
for index, (module, name) in enumerate(targets):
    def predecessor(*args, i=index):
        predecessor_calls[i] += 1
    setattr(module, name, predecessor)
setup_logging()
install_exception_hooks()
callbacks = tuple(getattr(module, name) for module, name in targets)
for index, (module, name) in enumerate(targets):
    def host(*args, i=index):
        host_calls[i] += 1
        callbacks[i](*args)
    setattr(module, name, host)
error = RuntimeError('hook chain marker')
thread_args = threading.ExceptHookArgs((RuntimeError, error, None, None))
unraisable = SimpleNamespace(exc_type=RuntimeError, exc_value=error,
                            exc_traceback=None, err_msg=None)
def report_all():
    sys.excepthook(RuntimeError, error, None)
    threading.excepthook(thread_args)
    sys.unraisablehook(unraisable)
shutdown_exception_hooks()
before = session_log_excerpt()
report_all()
assert predecessor_calls == [1, 1, 1]
assert session_log_excerpt() == before
install_exception_hooks()
report_all()
assert predecessor_calls == [2, 2, 2]
assert host_calls == [2, 2, 2]
assert session_log_excerpt().count('RuntimeError: hook chain marker') == 3
shutdown_exception_hooks()
print('hook delegation retained exactly once')
""", tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "hook delegation retained exactly once"


def test_cli_interrupt_during_decode_keeps_exit_message_and_cancel_outcome(tmp_path):
    result = _run("""
from pathlib import Path
import sys
import numpy as np
import core.cli as cli
from utils.image_utils import imwrite_auto
source = Path(sys.argv[1]) / 'input'
source.mkdir()
for index in range(2):
    assert imwrite_auto(str(source / f'{index}.png'), np.zeros((12, 16, 3), np.uint8))
def interrupt(*args, **kwargs):
    raise KeyboardInterrupt()
cli._load_images = interrupt
assert cli.run_cli(['-i', str(source), '-o', str(source / 'out.png'), '--experimental', '-m', 'dct']) == 1
assert not (source / 'out.png').exists()
""", tmp_path, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "interrupted" in result.stderr
    assert "Loaded" in result.stdout  # ordinary progress stays on stdout
    text = next((tmp_path / "logs").glob("*.log")).read_text(encoding="utf-8")
    assert "event=cli.cancelled" in text
    assert "event=cli.failed" not in text
    assert "Traceback" not in text


@pytest.mark.parametrize("claim", [False, True])
def test_env_enabled_faulthandler_is_preserved_or_handed_back(tmp_path, claim):
    """PYTHONFAULTHANDLER is never lost; only an owning entry point redirects it."""
    environment = dict(os.environ, OPENFOCUS_LOG_DIR=str(tmp_path / "logs"),
                       PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8",
                       PYTHONFAULTHANDLER="1")
    code = f"""
import faulthandler, sys
import utils.diagnostics as d
from utils.logging_setup import setup_logging
assert faulthandler.is_enabled()
setup_logging()
d.install_exception_hooks(claim_inherited_faulthandler={claim})
assert faulthandler.is_enabled()
assert d._owns_faulthandler is {claim}
d.shutdown_exception_hooks()
assert faulthandler.is_enabled(), 'pre-install crash handling was disabled'
print('ok')
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment,
                            capture_output=True, text=True, encoding="utf-8",
                            timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_fallback_capture_is_profile_scoped_and_survives_restart(tmp_path, monkeypatch):
    from utils import diagnostics, logging_setup

    temp = tmp_path / 'temp'
    temp.mkdir()
    profile = tmp_path / 'profile' / 'logs'
    target = profile / 'openfocus-20261110T010101_000001-123.crash.txt'
    monkeypatch.setattr(diagnostics.tempfile, 'gettempdir', lambda: str(temp))
    monkeypatch.setattr(logging_setup, 'logs_dir', lambda: profile)
    monkeypatch.setattr(diagnostics, 'session_log_path', lambda: target.with_name(target.name.replace('.crash.txt', '.log')))
    original_open = Path.open

    def open_file(path, *args, **kwargs):
        if path.parent == profile:
            raise PermissionError('unwritable log directory')
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', open_file)
    try:
        actual = diagnostics.install_exception_hooks()
        assert actual.parent == diagnostics.fallback_crash_dir()
        diagnostics._crash_stream.write('Fatal Python error: Aborted\n')
        diagnostics._crash_stream.flush()
    finally:
        diagnostics.shutdown_exception_hooks()
    assert actual.read_text(encoding='utf-8').startswith('Fatal Python error:')
    assert diagnostics.fallback_crash_dir() == actual.parent
    monkeypatch.setattr(logging_setup, 'logs_dir', lambda: tmp_path / 'other' / 'logs')
    assert diagnostics.fallback_crash_dir() != actual.parent


@pytest.mark.skipif(os.name == 'nt', reason='POSIX ownership and mode checks')
def test_fallback_rejects_unsafe_and_symlink_directories(tmp_path, monkeypatch):
    from utils import diagnostics, logging_setup
    monkeypatch.setattr(diagnostics.tempfile, 'gettempdir', lambda: str(tmp_path))
    monkeypatch.setattr(logging_setup, 'logs_dir', lambda: tmp_path / 'logs')
    root = tmp_path / 'openfocus-crashes'
    other = tmp_path / 'other'
    other.mkdir()
    root.symlink_to(other, target_is_directory=True)
    assert diagnostics.fallback_crash_dir() is None
    root.unlink()
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    assert diagnostics.fallback_crash_dir() is None
    root.chmod(0o700)
    directory = diagnostics.fallback_crash_dir()
    assert directory is not None and directory.stat().st_mode & 0o077 == 0


def test_fallback_retention_keeps_active_and_unrelated_files(tmp_path, monkeypatch):
    import time
    from utils import diagnostics, logging_setup
    stale = tmp_path / 'openfocus-20000101T000000_000000-99999999.crash.txt'
    active = tmp_path / f'openfocus-20000101T000000_000000-{os.getpid()}.crash.txt'
    unrelated = tmp_path / 'notes.txt'
    for path in (stale, active, unrelated):
        path.write_text('x')
        old = time.time() - (logging_setup.RETENTION_DAYS + 1) * 86400
        os.utime(path, (old, old))
    monkeypatch.setattr(logging_setup, '_process_alive', lambda pid: False)
    diagnostics._prune_fallback_crashes(tmp_path)
    assert not stale.exists()
    assert active.exists() and unrelated.exists()


@pytest.mark.parametrize("platform_name,expected_all_threads", [
    ("win32", False),
    ("linux", True),
    ("darwin", True),
])
def test_install_exception_hooks_sets_platform_all_threads(tmp_path, monkeypatch, platform_name, expected_all_threads):
    from utils import diagnostics, logging_setup

    target_log = tmp_path / "openfocus-20261201T000000_000000-123.log"
    enable_calls = []
    disable_calls = []
    enabled = False

    def fake_enable(file=sys.stderr, all_threads=True):
        nonlocal enabled
        enabled = True
        enable_calls.append((file, all_threads))

    def fake_disable():
        nonlocal enabled
        enabled = False
        disable_calls.append(True)

    monkeypatch.setattr(diagnostics.sys, "platform", platform_name)
    monkeypatch.setattr(diagnostics, "session_log_path", lambda: target_log)
    monkeypatch.setattr(logging_setup, "logs_dir", lambda: tmp_path)
    monkeypatch.setattr(diagnostics.faulthandler, "is_enabled", lambda: enabled)
    monkeypatch.setattr(diagnostics.faulthandler, "enable", fake_enable)
    monkeypatch.setattr(diagnostics.faulthandler, "disable", fake_disable)

    assert diagnostics._faulthandler_all_threads() is expected_all_threads
    try:
        crash_path = diagnostics.install_exception_hooks()
        assert crash_path == target_log.with_suffix(".crash.txt")
        assert len(enable_calls) == 1
        assert enable_calls[0][1] is expected_all_threads
    finally:
        diagnostics.shutdown_exception_hooks()
    assert len(disable_calls) == 1


def test_suspend_native_faulthandler_nested_noop_and_shutdown(tmp_path, monkeypatch):
    from utils import diagnostics, logging_setup

    target_log = tmp_path / "openfocus-20261201T000000_000000-456.log"
    events = []
    enabled = False

    def fake_enable(file=sys.stderr, all_threads=True):
        nonlocal enabled
        enabled = True
        events.append(("enable", file, all_threads))

    def fake_disable():
        nonlocal enabled
        enabled = False
        events.append(("disable",))

    monkeypatch.setattr(diagnostics, "session_log_path", lambda: target_log)
    monkeypatch.setattr(logging_setup, "logs_dir", lambda: tmp_path)
    monkeypatch.setattr(diagnostics.faulthandler, "is_enabled", lambda: enabled)
    monkeypatch.setattr(diagnostics.faulthandler, "enable", fake_enable)
    monkeypatch.setattr(diagnostics.faulthandler, "disable", fake_disable)

    # Non-win32 platforms never toggle faulthandler.
    monkeypatch.setattr(diagnostics.sys, "platform", "linux")
    try:
        diagnostics.install_exception_hooks()
        with diagnostics.suspend_native_faulthandler():
            assert [e[0] for e in events] == ["enable"]
    finally:
        diagnostics.shutdown_exception_hooks()
    assert [e[0] for e in events] == ["enable", "disable"]

    # On win32, nested contexts disable once and re-enable once with all_threads=False.
    events.clear()
    monkeypatch.setattr(diagnostics.sys, "platform", "win32")
    try:
        diagnostics.install_exception_hooks()
        with diagnostics.suspend_native_faulthandler():
            assert [e[0] for e in events] == ["enable", "disable"]
            with diagnostics.suspend_native_faulthandler():
                assert [e[0] for e in events] == ["enable", "disable"]
            assert [e[0] for e in events] == ["enable", "disable"]
        assert events[-1][0] == "enable" and events[-1][2] is False
    finally:
        diagnostics.shutdown_exception_hooks()

    # Does nothing when OpenFocus does not own faulthandler.
    events.clear()
    enabled = True
    try:
        diagnostics.install_exception_hooks(claim_inherited_faulthandler=False)
        assert diagnostics._owns_faulthandler is False
        with diagnostics.suspend_native_faulthandler():
            assert events == []
        assert events == []
    finally:
        diagnostics.shutdown_exception_hooks()
        enabled = False

    # Does not re-enable if shutdown_exception_hooks ran while suspended.
    events.clear()
    diagnostics.install_exception_hooks()
    with diagnostics.suspend_native_faulthandler():
        assert [e[0] for e in events] == ["enable", "disable"]
        diagnostics.shutdown_exception_hooks()
    assert [e[0] for e in events] == ["enable", "disable", "disable"]
    assert diagnostics._faulthandler_suspend_depth == 0
