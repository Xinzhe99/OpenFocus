"""End-to-end native Qt6 GUI control channel tests (skipped without a build)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
import pytest
import tifffile

from core.control.client import request, require_ok
from core.control.protocol import ControlError, SCHEMA, read_discovery
import core.native_gui as native_gui


def _native_executable() -> Path:
    configured = os.environ.get("OPENFOCUS_NATIVE_GUI", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    try:
        return native_gui.find_native_gui_executable()
    except FileNotFoundError:
        pytest.skip("native Qt6 GUI executable is not built")


def _wait_for_discovery(path: Path, socket_name: str, process: subprocess.Popen, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
            raise AssertionError(f"native GUI exited during startup ({process.returncode}): {stderr}")
        try:
            payload = read_discovery(path)
            if payload.get("socket") == socket_name:
                return payload
        except (ControlError, OSError):
            pass
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for discovery file {path}")


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_handshake_status_and_errors(tmp_path: Path):
    executable = _native_executable()
    stack = tmp_path / "stack"
    stack.mkdir()
    for index in range(2):
        frame = np.full((48, 64, 3), 100 + index * 40, dtype=np.uint16)
        frame[:24, :, 1] = 150
        frame[24:, :, 2] = 180
        tifffile.imwrite(stack / f"f{index:02d}.tif", frame, photometric="rgb")
    discovery = tmp_path / "control.json"
    socket_name = f"OpenFocus-control-test-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = os.environ.copy()
    env["OPENFOCUS_CONTROL_FILE"] = str(discovery)
    env["OPENFOCUS_DATA_DIR"] = str(tmp_path / "data")
    env["OPENFOCUS_NATIVE_GUI_SETTINGS"] = str(tmp_path / "settings")
    platforms = executable.parent / "platforms"
    if (executable.parent / "Qt6Core.dll").is_file() and platforms.is_dir():
        # Use the Qt runtime matching the native build instead of a PyQt6
        # runtime that pytest may have put on PATH.
        env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", "")
        runtime_dir = executable.parent
        if not (runtime_dir / "Qt6Network.dll").is_file():
            core = (runtime_dir / "Qt6Core.dll").read_bytes()
            for candidate in sorted((Path(__file__).resolve().parents[1] / ".tmp" / "qt6").glob("*/*/bin")):
                if ((candidate / "Qt6Network.dll").is_file()
                        and (candidate / "Qt6Core.dll").is_file()
                        and (candidate / "Qt6Core.dll").read_bytes() == core):
                    runtime_dir = candidate
                    break
            env["PATH"] = str(runtime_dir) + os.pathsep + env["PATH"]
        env["QT_PLUGIN_PATH"] = str(executable.parent)
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
        env["QT_QPA_PLATFORM"] = "offscreen" if (platforms / "qoffscreen.dll").is_file() else "windows"
    else:
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        plugin_path = env.get("QT_PLUGIN_PATH", "")
        if plugin_path:
            qt_bin = Path(plugin_path).parent / "bin"
            if qt_bin.is_dir():
                env["PATH"] = str(qt_bin) + os.pathsep + env.get("PATH", "")
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name, str(stack)],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        assert payload["schema"] == SCHEMA
        assert payload["pid"] == process.pid
        assert payload["socket"] == socket_name
        assert len(payload["token"]) == 32
        assert payload["version"]

        ping = require_ok(request("ping", timeout=5, discovery=payload))
        assert ping["pong"] is True
        assert ping["schema"] == SCHEMA
        assert ping["version"] == payload["version"]

        info = require_ok(request("app.info", timeout=5, discovery=payload))
        assert info["pid"] == process.pid
        assert info["control"]["schema"] == SCHEMA
        assert info["control"]["socket"] == socket_name
        assert "ping" in info["control"]["commands"]
        assert "stack.load" not in info["control"]["commands"]

        state = require_ok(request("app.state", timeout=5, discovery=payload))
        assert state["stack"]["count"] == 2
        assert state["stack"]["included"] == [0, 1]
        assert state["stack"]["shape"] == [48, 64, 3]
        assert state["stack"]["dtype"] == "uint16"
        assert state["render"]["state"] == "idle"
        assert state["render"]["method"] == "openfocus_b"
        assert state["batch"] == {"busy": False, "results": None, "error": None}
        assert state["render"]["busy"] is False
        assert state["outputs"] == {"count": 0, "selected": -1}

        frames = require_ok(request("stack.frames", timeout=5, discovery=payload))
        assert frames["count"] == 2
        assert len(frames["names"]) == 2
        assert frames["included"] == [0, 1]
        assert frames["shape"] == [48, 64, 3]
        assert frames["load"]["finished"] is True
        assert require_ok(request("output.list", timeout=5, discovery=payload)) == {"count": 0, "selected": -1, "records": []}

        with pytest.raises(ControlError) as unauthorized:
            require_ok(request("ping", token="0" * 32, timeout=5, discovery=payload))
        assert unauthorized.value.code == "unauthorized"

        with pytest.raises(ControlError) as unsupported:
            require_ok(request("stack.load", {"folder": str(tmp_path)}, timeout=5, discovery=payload))
        assert unsupported.value.code == "unsupported"
        assert "Supported commands" in (unsupported.value.hint or "")

        with pytest.raises(ControlError) as unknown:
            require_ok(request("does.not.exist", timeout=5, discovery=payload))
        assert unknown.value.code == "not_found"

        quit_result = require_ok(request("app.quit", timeout=5, discovery=payload))
        assert quit_result == {"quitting": True, "force": False}
        assert process.wait(timeout=10) == 0
        deadline = time.monotonic() + 5
        while discovery.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not discovery.exists()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if process.stderr:
            process.stderr.close()
