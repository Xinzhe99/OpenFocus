"""Behavioral tests for multi-instance desktop launches, crash recovery isolation, queue isolation, and resource leases."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from PyQt6.QtCore import QLockFile
from PyQt6.QtNetwork import QLocalServer

from controllers.render_queue_store import RenderQueueStore
from core import resource_policy as rp
from core.render_queue import RenderQueueItem
from ui.app import _serve_instance_request
from ui.app_bootstrap import (
    NEW_WINDOW_REPLY,
    acquire_single_instance,
    is_secondary_instance,
    new_window_command,
    set_secondary_instance,
    window_is_occupied_or_busy,
)
from ui.render_queue_manager import RenderQueueManager
from utils import recovery


@pytest.fixture(autouse=True)
def _reset_multi_instance_state():
    yield
    recovery.reset_session_slot()
    set_secondary_instance(False)


# ---------------------------------------------------------------------------
# Multi-slot OS-locked crash recovery tests
# ---------------------------------------------------------------------------

def test_live_other_process_recovery_lock_is_not_mistaken_for_crash(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(data_dir))
    recovery.reset_session_slot()

    ready_file = tmp_path / "child_ready"
    stop_file = tmp_path / "child_stop"
    child_code = f"""
import os, time
from pathlib import Path
os.environ["OPENFOCUS_DATA_DIR"] = {str(data_dir)!r}
from utils import recovery
recovery.use_isolated_session_slot("peer-slot")
recovery.init_lock()
Path(recovery.session_path()).write_text("dummy", encoding="utf-8")
Path({str(ready_file)!r}).write_text("1", encoding="utf-8")
deadline = time.monotonic() + 15
while time.monotonic() < deadline and not Path({str(stop_file)!r}).exists():
    time.sleep(0.05)
os._exit(1)  # simulate sudden crash without mark_clean_exit
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    proc = subprocess.Popen([sys.executable, "-c", child_code], env=env)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_file.exists():
            time.sleep(0.05)
        assert ready_file.exists()

        # While the child process is alive, its locked slot must NOT be reported as a crash!
        assert recovery.crash_snapshot_path() is None

        # Simulate crash -> kernel releases the OS file lock immediately on exit.
        stop_file.write_text("1", encoding="utf-8")
        proc.wait(timeout=10)

        crashed = recovery.crash_snapshot_path()
        assert crashed is not None
        assert Path(crashed).name == "peer-slot.ofproj"

        recovery.clear_stale_crash_sessions()
        assert recovery.crash_snapshot_path() is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_secondary_clean_exit_preserves_primary_recovery_slot(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "data"))
    recovery.reset_session_slot()
    recovery.init_lock()
    primary_snap = Path(recovery.session_path())
    primary_lock = Path(recovery.lock_path())
    primary_snap.write_text("primary-data", encoding="utf-8")

    # Switch to isolated secondary slot, write & exit cleanly -> primary remains intact.
    recovery.use_isolated_session_slot("sec-1")
    recovery.init_lock()
    sec_snap = Path(recovery.session_path())
    sec_lock = Path(recovery.lock_path())
    sec_snap.write_text("secondary-data", encoding="utf-8")
    recovery.mark_clean_exit()

    assert not sec_lock.exists()
    assert not sec_snap.exists()
    assert primary_lock.exists()
    assert primary_snap.read_text(encoding="utf-8") == "primary-data"


# ---------------------------------------------------------------------------
# RenderQueueStore persistence isolation tests
# ---------------------------------------------------------------------------

def test_secondary_render_queue_store_never_reads_or_clobbers_disk_queue(qapp, tmp_path):
    q_path = tmp_path / "render-queue.json"
    sentinel = json.dumps({"version": 1, "items": []})
    q_path.write_text(sentinel, encoding="utf-8")

    queue = RenderQueueManager(runner=lambda _item: None, cancel_runner=lambda: None)
    store = RenderQueueStore(queue, q_path, persist=False)
    try:
        assert not store.restoring
        assert not queue.restoring
        assert not store.flush()
        queue.enqueue(RenderQueueItem(label="sec-job", method="openfocus_a", align_method="none"))
        qapp.processEvents()
        assert not store.flush()
        # Disk file written by Primary must remain completely untouched.
        assert q_path.read_text(encoding="utf-8") == sentinel
    finally:
        store.closed = True


# ---------------------------------------------------------------------------
# Cross-process heavy-job concurrency lease tests
# ---------------------------------------------------------------------------

def test_cross_process_heavy_job_scales_budgets_and_reaps_crashed_peer(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(data_dir))
    snap = rp.ResourceSnapshot(
        available_ram=16 * 1024 ** 3,
        total_ram=32 * 1024 ** 3,
        physical_cores=8,
        logical_cpus=16,
        free_vram=8 * 1024 ** 3,
        total_vram=8 * 1024 ** 3,
        device_kind="CUDA",
        physical_cores_known=True,
    )

    # Single-process baseline inside heavy_job.
    with rp.heavy_job():
        assert rp.active_process_heavy_jobs() == 1
        solo_cpu = rp.cpu_capacity(snap, rp.PREFERENCE_BALANCED)
        solo_ram = rp.ram_budget(snap)
        solo_vram = rp.vram_budget(snap)

    ready_file = tmp_path / "lease_ready"
    stop_file = tmp_path / "lease_stop"
    child_code = f"""
import os, time
from pathlib import Path
os.environ["OPENFOCUS_DATA_DIR"] = {str(data_dir)!r}
from core.resource_policy import heavy_job
with heavy_job():
    Path({str(ready_file)!r}).write_text("1", encoding="utf-8")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not Path({str(stop_file)!r}).exists():
        time.sleep(0.05)
    os._exit(1)  # abrupt crash while holding lease
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    proc = subprocess.Popen([sys.executable, "-c", child_code], env=env)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_file.exists():
            time.sleep(0.05)
        assert ready_file.exists()

        with rp.heavy_job():
            assert rp.active_process_heavy_jobs() == 2
            assert rp.cpu_capacity(snap, rp.PREFERENCE_BALANCED) == max(1, solo_cpu // 2)
            assert rp.ram_budget(snap) == solo_ram // 2
            assert rp.vram_budget(snap) == solo_vram // 2

        stop_file.write_text("1", encoding="utf-8")
        proc.wait(timeout=10)

        # Crashed peer's lease must be reaped automatically.
        with rp.heavy_job():
            assert rp.active_process_heavy_jobs() == 1
            assert rp.cpu_capacity(snap, rp.PREFERENCE_BALANCED) == solo_cpu
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# Multi-instance startup routing & NEW_WINDOW handshake tests
# ---------------------------------------------------------------------------

def _lock_primary(server_name: str):
    lock_name = hashlib.sha256(server_name.encode("utf-8")).hexdigest()[:24]
    lock = QLockFile(os.path.join(tempfile.gettempdir(), f"openfocus-{lock_name}.lock"))
    lock.setStaleLockTime(0)
    assert lock.tryLock(0)
    QLocalServer.removeServer(server_name)
    server = QLocalServer()
    assert server.listen(server_name)
    return server, lock


def test_no_arg_launch_starts_secondary_immediately_when_primary_running(qapp, monkeypatch):
    name = f"OpenFocus-mi-noarg-{uuid4().hex[:10]}"
    monkeypatch.setenv("OPENFOCUS_INSTANCE_NAME", name)
    monkeypatch.delenv("OPENFOCUS_SINGLE_INSTANCE", raising=False)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    server, lock = _lock_primary(name)
    try:
        s, l = acquire_single_instance(
            qapp, shell_paths=None, shell_request=None, ai_runtime_flag=False, new_window_flag=False,
        )
        assert s is None and l is None
        assert is_secondary_instance() is True
    finally:
        server.close()
        lock.unlock()


def test_project_open_routes_to_new_window_when_primary_busy_and_primary_when_idle(qapp, tmp_path, monkeypatch):
    name = f"OpenFocus-mi-proj-{uuid4().hex[:10]}"
    proj = tmp_path / "coral.ofproj"
    proj.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OPENFOCUS_INSTANCE_NAME", name)
    monkeypatch.delenv("OPENFOCUS_SINGLE_INSTANCE", raising=False)
    monkeypatch.setattr(sys, "argv", ["main.py", str(proj)])

    server, lock = _lock_primary(name)
    received: list[dict] = []
    busy_flag = {"busy": True}

    # Run a tiny Qt-free reply helper on a background server thread? No, use QLocalServer via child process
    # or pump events in a helper thread via QLocalSocket directly — even cleaner: test in child process!
    def _on_conn():
        while server.hasPendingConnections():
            conn = server.nextPendingConnection()

            def _handle(raw: str):
                req = json.loads(raw)
                received.append(req)
                return NEW_WINDOW_REPLY if busy_flag["busy"] else True

            _serve_instance_request(conn, _handle)

    server.newConnection.connect(_on_conn)
    try:
        # Spawn child to run acquire_single_instance while this Qt event loop serves the Primary socket!
        probe_script = f"""
import os, sys
os.environ["OPENFOCUS_INSTANCE_NAME"] = {name!r}
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.argv = ["main.py", {str(proj)!r}]
from ui.app import OpenFocusApplication
from ui.app_bootstrap import acquire_single_instance, is_secondary_instance
app = OpenFocusApplication(sys.argv)
try:
    s, l = acquire_single_instance(app, shell_paths=None, shell_request=None, ai_runtime_flag=False)
    print("SECONDARY" if (s is None and is_secondary_instance()) else "PRIMARY")
except SystemExit as exc:
    print(f"EXIT:{{exc.code}}")
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.getcwd()

        def _run_probe() -> str:
            proc = subprocess.Popen(
                [sys.executable, "-c", probe_script],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            deadline = time.monotonic() + 15.0
            while proc.poll() is None and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.02)
            out, err = proc.communicate(timeout=5)
            assert proc.returncode == 0, err
            return out.strip().splitlines()[-1]

        # 1) Primary busy -> child launches as SECONDARY.
        busy_flag["busy"] = True
        assert _run_probe() == "SECONDARY"
        assert received[-1]["paths"] == [os.path.abspath(str(proj))]

        # 2) Primary idle -> Primary accepts -> child exits cleanly with code 0.
        busy_flag["busy"] = False
        assert _run_probe() == "EXIT:0"
    finally:
        server.close()
        lock.unlock()


def test_window_is_occupied_or_busy_and_new_window_command():
    idle = SimpleNamespace(
        raw_images=[], project_path=None,
        batch_manager=SimpleNamespace(_thread=None, _finishing_batch=False),
        _batch_manager_instance=SimpleNamespace(_thread=None, _finishing_batch=False),
        render_manager=SimpleNamespace(worker=None, _compare_mode=False),
        _render_manager_instance=SimpleNamespace(worker=None, _compare_mode=False),
        source_manager=SimpleNamespace(_load_worker=None),
    )
    assert not window_is_occupied_or_busy(idle)
    assert window_is_occupied_or_busy(SimpleNamespace(**{**idle.__dict__, "raw_images": [object()]}))
    assert window_is_occupied_or_busy(SimpleNamespace(**{**idle.__dict__, "project_path": "a.ofproj"}))
    assert window_is_occupied_or_busy(SimpleNamespace(**{**idle.__dict__, "_batch_manager_instance": SimpleNamespace(_thread=object(), _finishing_batch=False)}))
    assert window_is_occupied_or_busy(SimpleNamespace(**{**idle.__dict__, "source_manager": SimpleNamespace(_load_worker=object())}))

    cmd = new_window_command()
    assert "--new-window" in cmd
