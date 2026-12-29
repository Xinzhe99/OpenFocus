"""End-to-end native Qt6 GUI control channel tests (skipped without a build)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import zlib

import numpy as np
from PIL import Image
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
        assert "stack.load" in info["control"]["commands"]
        assert "render.result" in info["control"]["commands"]
        assert {"output.display", "output.delete", "batch.cancel"} <= set(info["control"]["commands"])
        assert "dialog.open" not in info["control"]["commands"]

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
            require_ok(request("dialog.open", {"name": "settings"}, timeout=5, discovery=payload))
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


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_workflow_roundtrip(tmp_path: Path):
    executable = _native_executable()
    stack = tmp_path / "stack"
    stack.mkdir()
    frame_paths: list[Path] = []
    for index in range(3):
        frame = np.full((768, 768, 3), 100 + index * 40, dtype=np.uint16)
        frame[:384, :, 1] = 150
        frame[384:, :, 2] = 180
        frame[:, 128 + index * 128:256 + index * 128, 0] = 210
        path = stack / f"f{index:02d}.tif"
        tifffile.imwrite(path, frame, photometric="rgb")
        frame_paths.append(path)
    discovery = tmp_path / "control.json"
    socket_name = f"OpenFocus-control-workflow-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = os.environ.copy()
    env["OPENFOCUS_CONTROL_FILE"] = str(discovery)
    env["OPENFOCUS_DATA_DIR"] = str(tmp_path / "data")
    env["OPENFOCUS_NATIVE_GUI_SETTINGS"] = str(tmp_path / "settings")
    platforms = executable.parent / "platforms"
    if (executable.parent / "Qt6Core.dll").is_file() and platforms.is_dir():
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
            env["PATH"] = str(runtime_dir) + os.pathsep + env.get("PATH", "")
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
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=10, discovery=payload))
        started = call("stack.load", files=[str(p) for p in frame_paths])
        assert started["loading"] is True
        assert started["source"] == [str(p) for p in frame_paths]
        frames = call("stack.frames")
        assert frames["count"] == 3 and frames["included"] == [0, 1, 2]
        assert frames["dtype"] == "uint16" and frames["shape"] == [768, 768, 3]
        assert frames["load"]["finished"] is True and frames["load"]["id"] == started["load_id"]

        params = call("method.parameters", id="openfocus_b")
        assert set(params["parameters"]) == {"radius", "smoothing", "feather"}
        assert params["depth"] is True
        method = call("method.set", id="openfocus_a", parameters={"radius": 6, "smoothing": 1.5})
        assert method["id"] == "openfocus_a" and method["parameters"] == {"radius": 6, "smoothing": 1.5}
        with pytest.raises(ControlError) as bad_method:
            call("method.set", id="openfocus_a", parameters={"radius": 0})
        assert bad_method.value.code == "invalid_argument"
        assert call("method.parameters")["parameters"] == {"radius": 6, "smoothing": 1.5}
        assert call("align.set", id="openfocus") == {"id": "openfocus", "parameters": {}}
        with pytest.raises(ControlError) as bad_align:
            call("align.set", id="openfocus", parameters={"unknown": 1})
        assert bad_align.value.code == "invalid_argument"

        for name, value in (("base_correct", True), ("reverse_order", True),
                            ("sharpen_output", True), ("sharpen_strength", 123),
                            ("exposure_match", True), ("thread_count", 1)):
            assert call("option.set", name=name, value=value)["value"] == value
        state = call("app.state")
        assert state["method"]["id"] == "openfocus_a"
        assert state["alignment"]["id"] == "openfocus"
        assert state["options"]["reverse_order"] is True
        assert state["options"]["sharpen_output"] is True
        assert state["options"]["sharpen_strength"] == 123
        assert state["options"]["exposure_match"] is True
        assert state["options"]["thread_count"] == 1
        with pytest.raises(ControlError) as bad_option:
            call("option.set", name="sharpen_strength", value=201)
        assert bad_option.value.code == "invalid_argument"
        with pytest.raises(ControlError) as bad_bool:
            call("option.set", name="reverse_order", value=1)
        assert bad_bool.value.code == "invalid_argument"
        assert call("app.state")["options"]["sharpen_strength"] == 123

        started_render = call("render.start")
        assert started_render["started"] is True and started_render["method"] == "openfocus_a"
        assert started_render["alignment"] == "openfocus" and started_render["preview"] is False
        busy_seen = False
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = call("render.state")
            if state["state"] == "done" and not state["busy"]:
                break
            if state["busy"]:
                try:
                    call("render.start")
                except ControlError as exc:
                    if exc.code == "busy":
                        busy_seen = True
                        break
                    raise
            time.sleep(0.01)
        assert busy_seen, "second render.start while rendering should report busy"
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = call("render.state")
            if state["state"] in ("done", "cancelled", "error") and not state["busy"]:
                break
            time.sleep(0.02)
        assert state["state"] == "done", state
        result = call("render.result")
        assert result["dtype"] == "uint16" and result["shape"] == [768, 768, 3]
        assert result["output"]["index"] == 0 and result["output"]["label"]

        started_cancel = call("render.start")
        assert started_cancel["started"] is True
        cancel = call("render.cancel")
        assert cancel["cancelling"] is True, cancel
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = call("render.state")
            if state["state"] in ("done", "cancelled", "error") and not state["busy"]:
                break
            time.sleep(0.02)
        assert state["state"] in ("cancelled", "done"), state
        assert call("render.cancel") == {"cancelling": False}

        assert call("batch.cancel") == {"cancelling": False}
        outputs = call("output.list")
        assert outputs["count"] >= 1 and outputs["selected"] >= 0
        selected = call("output.select", index=0)
        assert selected["selected"] == 0 and selected["label"] == outputs["records"][0]["label"]
        exported_path = tmp_path / "export.png"
        exported = call("output.export", index=0, path=str(exported_path))
        assert exported["written"] is True and exported["index"] == 0
        assert Path(exported["path"]).is_file()
        with pytest.raises(ControlError) as bad_index:
            call("output.select", index=99)
        assert bad_index.value.code == "not_found"
        with pytest.raises(ControlError) as bad_display:
            call("output.display", index=99)
        assert bad_display.value.code == "not_found"
        with pytest.raises(ControlError) as bad_export:
            call("output.export", index=99, path=str(tmp_path / "nope.png"))
        assert bad_export.value.code == "not_found"

        assert call("render.start")["started"] is True
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = call("render.state")
            if state["state"] in ("done", "cancelled", "error") and not state["busy"]:
                break
            time.sleep(0.02)
        assert state["state"] == "done", state
        outputs = call("output.list")
        assert outputs["count"] >= 2
        assert call("output.display", index=1) == {"displayed": True}
        assert call("app.state")["outputs"]["selected"] == 1
        assert call("output.display", index=0) == {"displayed": True}
        assert call("app.state")["outputs"]["selected"] == 0
        last_index = outputs["count"] - 1
        assert call("output.select", index=last_index)["selected"] == last_index
        deleted = call("output.delete", index=last_index)
        assert deleted == {"deleted": True, "index": last_index}
        after_delete = call("output.list")
        assert after_delete["count"] == outputs["count"] - 1
        assert after_delete["selected"] == last_index - 1
        while call("output.list")["count"] > 1:
            current_count = call("output.list")["count"]
            assert call("output.delete", index=current_count - 1)["deleted"] is True
        with pytest.raises(ControlError) as last_delete:
            call("output.delete", index=0, force=True)
        assert last_delete.value.code == "invalid_argument"
        assert "last stored output" in last_delete.value.message.lower()

        project = tmp_path / "session.ofproj"
        saved = call("project.save", path=str(project))
        assert saved["saved"] is True and Path(saved["path"]).is_file()
        call("option.set", name="reverse_order", value=False)
        with pytest.raises(ControlError) as dirty:
            call("project.open", path=str(project))
        assert dirty.value.code == "confirm_required"
        opened = call("project.open", path=str(project), force=True)
        assert opened["loading"] is True and opened["discarded_unsaved"] is True
        assert call("stack.frames")["count"] == 3
        assert call("app.state")["options"]["reverse_order"] is True
        assert call("project.save")["path"] == str(project)

        included = call("stack.include", indices=[1], include=False)
        assert included["included"] == [0, 2] and included["count"] == 3
        with pytest.raises(ControlError) as bad_include:
            call("stack.include", indices=[1, 99], include=False)
        assert bad_include.value.code == "invalid_argument"
        assert call("stack.frames")["included"] == [0, 2]
        assert call("stack.include", indices=[1], include=True)["included"] == [0, 1, 2]

        multi = tmp_path / "multi.tif"
        with tifffile.TiffWriter(multi) as writer:
            writer.write(np.full((64, 80, 3), 1000, dtype=np.uint16), photometric="rgb")
            writer.write(np.full((64, 80, 3), 5000, dtype=np.uint16), photometric="rgb")
        started_multi = call("stack.load", files=[str(multi)])
        assert started_multi["loading"] is True
        for _ in range(100):
            frames = call("stack.frames")
            if frames["load"]["finished"]:
                break
            time.sleep(0.05)
        assert frames["count"] == 2 and frames["included"] == [0, 1]
        assert frames["shape"] == [64, 80, 3] and frames["dtype"] == "uint16"
        multi_project = tmp_path / "multipage.ofproj"
        assert call("project.save", path=str(multi_project))["saved"] is True
        project_data = json.loads(multi_project.read_text(encoding="utf-8"))
        assert [frame["page"] for frame in project_data["frame_order"]] == [0, 1]
        assert len(project_data["sources"]) == 1
        project_data["frame_order"] = [project_data["frame_order"][1], project_data["frame_order"][0]]
        swapped_project = tmp_path / "multipage-swapped.ofproj"
        swapped_project.write_text(json.dumps(project_data), encoding="utf-8")
        opened_multi = call("project.open", path=str(swapped_project), force=True)
        assert opened_multi["loading"] is True
        for _ in range(100):
            frames = call("stack.frames")
            if frames["load"]["finished"]:
                break
            time.sleep(0.05)
        assert frames["count"] == 2 and frames["included"] == [0, 1]
        assert frames["load"]["finished"] is True and not frames["load"].get("error")
        assert call("stack.clear") == {"cleared": True}
        frames = call("stack.frames")
        assert frames["count"] == 0 and frames["names"] == [] and frames["included"] == []
        with pytest.raises(ControlError) as no_frames:
            call("render.start")
        assert no_frames.value.code == "invalid_argument"
        missing = call("stack.load", folder=str(tmp_path / "missing"))
        assert missing["loading"] is True
        frames = call("stack.frames")
        assert frames["load"]["finished"] is True and frames["load"]["error"]
        assert frames["count"] == 0
        folder_started = call("stack.load", folder=str(stack))
        assert folder_started["loading"] is True
        assert call("stack.frames")["count"] == 3
        with pytest.raises(ControlError) as bad_preview:
            call("render.start", preview=True)
        assert bad_preview.value.code == "invalid_argument"
        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


def _single_instance_env(executable: Path, tmp_path: Path, discovery: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["OPENFOCUS_CONTROL_FILE"] = str(discovery)
    env["OPENFOCUS_DATA_DIR"] = str(tmp_path / "data")
    env["OPENFOCUS_NATIVE_GUI_SETTINGS"] = str(tmp_path / "settings")
    platforms = executable.parent / "platforms"
    if (executable.parent / "Qt6Core.dll").is_file() and platforms.is_dir():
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
    return env


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_ui_actions_and_dialog_windows(tmp_path: Path):
    executable = _native_executable()
    discovery = tmp_path / "control-ui.json"
    socket_name = f"OpenFocus-control-ui-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=10, discovery=payload))

        def wait_for_dialogs(predicate, timeout: float = 10.0) -> list[dict]:
            deadline = time.monotonic() + timeout
            current: list[dict] = []
            while time.monotonic() < deadline:
                current = call("dialog.list")["dialogs"]
                if predicate(current):
                    return current
                time.sleep(0.03)
            raise AssertionError(f"dialog.list did not reach expected state: {current}")

        info = call("app.info")
        commands = set(info["control"]["commands"])
        assert {"ui.actions", "ui.trigger", "dialog.list", "dialog.close",
                "ui.tree", "ui.find", "ui.context", "ui.click", "ui.set"} <= commands
        assert "dialog.open" not in commands
        assert "ui.grab" not in commands
        assert call("dialog.list") == {"dialogs": []}

        initial_actions = call("ui.actions")["actions"]
        assert initial_actions
        assert initial_actions == call("ui.actions")["actions"]
        english = next(action for action in initial_actions if action["text"] == "English")
        assert english["checkable"] is True
        assert "Language" in english["menu"] or "语言" in english["menu"]
        assert call("ui.trigger", key=english["key"]) == {"scheduled": True}
        deadline = time.monotonic() + 5
        actions = initial_actions
        while time.monotonic() < deadline:
            actions = call("ui.actions")["actions"]
            if any("Save Processing Template" in action["text"] for action in actions):
                break
            time.sleep(0.03)
        assert any("Save Processing Template" in action["text"] for action in actions)
        language_menu = next(action for action in actions
                             if action["text"] == "System"
                             and action["menu"].endswith("Language"))
        language_items = [action["text"] for action in actions
                          if action["menu"] == language_menu["menu"]]
        assert language_items == ["System", "English", "简体中文", "日本語", "한국어",
                                  "Français", "Deutsch", "Español", "Русский",
                                  "Português", "Italiano", "Nederlands", "Polski"]
        japanese = next(action for action in actions if action["text"] == "日本語")
        assert call("ui.trigger", key=japanese["key"]) == {"scheduled": True}
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            actions = call("ui.actions")["actions"]
            if any(action["menu"] == "View / 言語" for action in actions):
                break
            time.sleep(0.03)
        assert any(action["text"] == "処理テンプレートを保存…" for action in actions)
        assert any("プロジェクトを保存" in action["text"]
                   and action["menu"].startswith("ファイル") for action in actions)
        assert any(action["text"] == "システム設定に従う" for action in actions)
        assert any(action["text"] == "English" and action["menu"] == "View / 言語"
                   for action in actions)
        assert any(action["text"] == "&Start Render" for action in actions)
        english = next(action for action in actions if action["text"] == "English")
        assert call("ui.trigger", key=english["key"]) == {"scheduled": True}
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            actions = call("ui.actions")["actions"]
            if any("Save Processing Template" in action["text"] for action in actions):
                break
            time.sleep(0.03)
        assert any("Save Processing Template" in action["text"] for action in actions)
        assert [action["key"] for action in actions] == [
            action["key"] for action in initial_actions]
        keys = [action["key"] for action in actions]
        key_set = set(keys)
        assert keys == sorted(keys)
        assert len(keys) == len(key_set)
        assert key_set == {f"menu_action_{index}" for index in range(len(keys))}
        for action in actions:
            assert {"key", "text", "enabled", "checkable", "checked", "shortcut",
                    "source", "menu"} <= set(action)
            assert action["source"] == "menu"
            assert isinstance(action["enabled"], bool)
            assert isinstance(action["checkable"], bool)
            assert isinstance(action["checked"], bool)
            assert isinstance(action["shortcut"], str)
            assert isinstance(action["menu"], str)
        template_action = next(
            action for action in actions if "Save Processing Template" in action["text"])
        assert template_action["menu"] == "File"
        assert template_action["shortcut"] == "Ctrl+Alt+S"
        batch_action = next(action for action in actions if "Watch Queue" in action["text"])
        assert batch_action["menu"] == "Render"
        assert batch_action["enabled"] is True
        disabled_action = next(action for action in actions if "Clear Crop" in action["text"])
        assert disabled_action["enabled"] is False

        with pytest.raises(ControlError) as missing_key:
            call("ui.trigger")
        assert missing_key.value.code == "invalid_argument"
        for bad_key in ("", "   ", 7, None):
            with pytest.raises(ControlError) as bad_trigger:
                call("ui.trigger", key=bad_key)
            assert bad_trigger.value.code == "invalid_argument"
        with pytest.raises(ControlError) as unknown_action:
            call("ui.trigger", key="menu_action_missing")
        assert unknown_action.value.code == "not_found"
        with pytest.raises(ControlError) as non_menu_action:
            call("ui.trigger", key="action_open_folder")
        assert non_menu_action.value.code == "not_found"
        with pytest.raises(ControlError) as disabled_trigger:
            call("ui.trigger", key=disabled_action["key"])
        assert disabled_trigger.value.code == "busy"
        assert call("dialog.list")["dialogs"] == []

        assert call("ui.trigger", key=batch_action["key"]) == {"scheduled": True}
        dialogs = wait_for_dialogs(lambda entries: len(entries) == 1)
        entry = dialogs[0]
        assert {"index", "root", "title", "class", "visible", "modal", "popup",
                "active"} <= set(entry)
        assert entry["index"] == 0
        assert entry["root"] == "dialog[0]"
        assert "Batch / Watch Queue" in entry["title"]
        assert entry["class"] == "BatchQueueDialog"
        assert entry["visible"] is True
        assert entry["modal"] is False
        assert entry["popup"] is False
        assert isinstance(entry["active"], bool)

        for bad_args in ({"index": "0"}, {"index": 1.5}, {"index": -1},
                         {"title": 5}, {"title": ""}, {"root": False}, {"root": " "}):
            with pytest.raises(ControlError) as bad_close:
                call("dialog.close", **bad_args)
            assert bad_close.value.code == "invalid_argument"
        with pytest.raises(ControlError) as missing_index:
            call("dialog.close", index=1)
        assert missing_index.value.code == "not_found"
        with pytest.raises(ControlError) as missing_title:
            call("dialog.close", title="No Such Window")
        assert missing_title.value.code == "not_found"
        with pytest.raises(ControlError) as missing_root:
            call("dialog.close", root="dialog[99]")
        assert missing_root.value.code == "not_found"
        assert len(call("dialog.list")["dialogs"]) == 1
        assert call("dialog.close", title="watch queue") == {"closed": True}
        wait_for_dialogs(lambda entries: entries == [])

        assert call("ui.trigger", key=batch_action["key"]) == {"scheduled": True}
        dialogs = wait_for_dialogs(lambda entries: len(entries) == 1)
        assert call("dialog.close", root=dialogs[0]["root"]) == {"closed": True}
        wait_for_dialogs(lambda entries: entries == [])

        assert call("ui.trigger", key=batch_action["key"]) == {"scheduled": True}
        wait_for_dialogs(lambda entries: len(entries) == 1)
        assert call("dialog.close", index=0) == {"closed": True}
        wait_for_dialogs(lambda entries: entries == [])

        stack = tmp_path / "stack"
        stack.mkdir()
        stack_files = []
        for index in range(2):
            path = stack / f"f{index}.tif"
            tifffile.imwrite(path, np.full((16, 16, 3), 100 + index * 20, dtype=np.uint8),
                             photometric="rgb")
            stack_files.append(str(path))
        assert call("stack.load", files=stack_files)["loading"] is True
        after_stack_actions = call("ui.actions")["actions"]
        after_by_key = {action["key"]: action for action in after_stack_actions}
        assert len(after_by_key) == len(after_stack_actions)
        for before in actions:
            assert before["key"] in after_by_key
            assert after_by_key[before["key"]]["text"] == before["text"]
            assert after_by_key[before["key"]]["menu"] == before["menu"]
        recent_actions = [
            action for action in after_stack_actions if action["key"] not in key_set]
        assert recent_actions
        assert all("Recent Stacks" in action["menu"] for action in recent_actions)
        assert call("stack.clear") == {"cleared": True}

        save_action = next(
            action for action in actions
            if action["menu"] == "File" and "Save Project" in action["text"])
        assert call("ui.trigger", key=save_action["key"]) == {"scheduled": True}
        dialogs = wait_for_dialogs(
            lambda entries: any(item["class"] == "QMessageBox" for item in entries))
        box = next(item for item in dialogs if item["class"] == "QMessageBox")
        assert "Save Project" in box["title"]
        assert box["visible"] is True
        assert box["modal"] is True
        assert box["popup"] is False
        assert box["active"] is True
        assert box["root"] == f"dialog[{box['index']}]"
        assert call("dialog.close", title=box["title"]) == {"closed": True}
        wait_for_dialogs(lambda entries: entries == [])
        assert call("ping")["pong"] is True
        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_ui_tree_find_and_context(tmp_path: Path):
    executable = _native_executable()
    discovery = tmp_path / "control-tree.json"
    socket_name = f"OpenFocus-control-tree-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )

    def flatten(node: dict) -> list[dict]:
        nodes = [node]
        for child in node["children"]:
            nodes.extend(flatten(child))
        return nodes

    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=10, discovery=payload))

        commands = set(call("app.info")["control"]["commands"])
        assert {"ui.tree", "ui.find", "ui.context", "ui.click", "ui.set"} <= commands
        assert "ui.grab" not in commands
        english = next(action for action in call("ui.actions")["actions"]
                       if action["text"] == "English")
        assert call("ui.trigger", key=english["key"]) == {"scheduled": True}
        deadline = time.monotonic() + 5
        actions = []
        while time.monotonic() < deadline:
            actions = call("ui.actions")["actions"]
            if any("Save Processing Template" in action["text"] for action in actions):
                break
            time.sleep(0.03)
        assert any("Save Processing Template" in action["text"] for action in actions)

        tree = call("ui.tree", window="main")
        assert tree["path"] == "main"
        assert tree["class"] == "MainWindow"
        assert tree["children"]
        assert {"path", "class", "objectName", "controlId", "text", "enabled", "visible",
                "checked", "value", "geometry", "global_origin", "children"} <= set(tree)
        assert call("ui.tree", window="main") == tree
        nodes = flatten(tree)
        paths = [node["path"] for node in nodes]
        assert len(paths) == len(set(paths))
        for node in nodes:
            assert {"x", "y", "width", "height"} <= set(node["geometry"])
            assert isinstance(node["enabled"], bool)
            assert isinstance(node["visible"], bool)
            assert isinstance(node["checked"], bool)
            assert isinstance(node["global_origin"], list) and len(node["global_origin"]) == 2
            if node["path"] != "main":
                assert node["path"].startswith("main/")
        primaries = [node for node in nodes if node["objectName"] == "primary"]
        assert len(primaries) >= 2
        assert len({node["path"] for node in primaries}) == len(primaries)
        assert any(node["path"].endswith("/primary[0]") for node in primaries)

        assert call("ui.tree", window="main", depth=0)["children"] == []
        depth_one = call("ui.tree", window="main", depth=1)
        assert depth_one["children"]
        assert all(child["children"] == [] for child in depth_one["children"])
        for bad_depth in (-1, 17, 1.5, "2", True):
            with pytest.raises(ControlError) as bad_tree:
                call("ui.tree", depth=bad_depth)
            assert bad_tree.value.code == "invalid_argument"
        with pytest.raises(ControlError) as unknown_window:
            call("ui.tree", window="dialog[99]")
        assert unknown_window.value.code == "not_found"
        forest = call("ui.tree")
        assert isinstance(forest, list) and forest[0]["path"] == "main"

        found = call("ui.find", object_name="primary", **{"class": "QPushButton"})
        assert len(found["matches"]) >= 2
        assert all(match["objectName"] == "primary" and match["class"] == "QPushButton"
                   and "children" not in match for match in found["matches"])
        assert len({match["path"] for match in found["matches"]}) == len(found["matches"])
        assert all(match["path"] in set(paths) for match in found["matches"])
        render_button = call("ui.find", object_name="primary", text="render",
                             **{"class": "QPushButton"})["matches"]
        assert len(render_button) == 1
        assert render_button[0]["text"] == "Render"
        assert render_button[0]["checked"] is False
        assert render_button[0]["value"] is False
        assert render_button[0]["enabled"] is False
        checkbox = call("ui.find", text="show source", **{"class": "QCheckBox"})["matches"]
        assert len(checkbox) == 1
        assert checkbox[0]["checkable"] is True
        assert checkbox[0]["checked"] is False and checkbox[0]["value"] is False

        for bad_find in ({"object_name": 5}, {"control_id": ""}, {"class": " "},
                         {"text": 7}, {"window": False}):
            with pytest.raises(ControlError) as bad_query:
                call("ui.find", **bad_find)
            assert bad_query.value.code == "invalid_argument"
        with pytest.raises(ControlError) as missing_window:
            call("ui.find", window="dialog[99]")
        assert missing_window.value.code == "not_found"

        context = call("ui.context")
        assert context["level"] == "main"
        assert context["roots"] == ["main"]
        assert context["active"]["root"] == "main"
        assert context["active"]["path"] == "main"
        assert context["active"]["class"] == "MainWindow"
        assert {"path", "class", "object_name", "control_id", "text"} <= set(context["focus"])
        assert context["dialogs"] == []
        assert context["stack"]["count"] == 0
        assert context["render"]["state"] == "idle"
        assert context["view"] == {}

        batch_action = next(action for action in actions if "Watch Queue" in action["text"])
        assert call("ui.trigger", key=batch_action["key"]) == {"scheduled": True}
        deadline = time.monotonic() + 10
        dialogs = []
        while time.monotonic() < deadline:
            dialogs = call("dialog.list")["dialogs"]
            if len(dialogs) == 1:
                break
            time.sleep(0.03)
        assert len(dialogs) == 1
        root = dialogs[0]["root"]
        assert root == "dialog[0]"
        dialog_tree = call("ui.tree", window=root)
        assert dialog_tree["path"] == root
        assert dialog_tree["class"] == "BatchQueueDialog"
        assert dialog_tree["children"]
        template = call("ui.find", window=root, object_name="batchFilenameTemplate")["matches"]
        assert len(template) == 1
        assert template[0]["path"].startswith(root + "/")
        assert template[0]["objectName"] == "batchFilenameTemplate"
        assert template[0]["class"] == "QLineEdit" and template[0]["value"] == ""
        dialog_primary = call("ui.find", window=root, object_name="primary")["matches"]
        assert dialog_primary and all(match["path"].startswith(root + "/")
                                      for match in dialog_primary)
        context = call("ui.context")
        assert context["roots"] == ["main", root]
        assert context["dialogs"] and context["dialogs"][0]["root"] == root
        assert context["level"] in ("dialog", "main")
        assert call("dialog.close", root=root) == {"closed": True}
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            context = call("ui.context")
            if context["dialogs"] == []:
                break
            time.sleep(0.03)
        assert context["roots"] == ["main"]
        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_ui_click(tmp_path: Path):
    executable = _native_executable()
    discovery = tmp_path / "control-click.json"
    socket_name = f"OpenFocus-control-click-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )

    def wait_for(predicate, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        current = None
        while time.monotonic() < deadline:
            current = predicate()
            if current:
                return current
            time.sleep(0.03)
        raise AssertionError(f"condition not reached; last value: {current}")

    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=10, discovery=payload))

        commands = set(call("app.info")["control"]["commands"])
        assert {"ui.actions", "ui.trigger", "ui.tree", "ui.find", "ui.click", "ui.set"} <= commands
        assert {"ui.grab", "ui.focus", "ui.mouse", "ui.key", "ui.type"}.isdisjoint(commands)

        english = next(action for action in call("ui.actions")["actions"]
                       if action["text"] == "English")
        assert call("ui.click", key=english["key"]) == {"scheduled": True}
        wait_for(lambda: any("Save Processing Template" in action["text"]
                             for action in call("ui.actions")["actions"]))

        checkbox = call("ui.find", text="show source", **{"class": "QCheckBox"})["matches"]
        assert len(checkbox) == 1
        checkbox_path = checkbox[0]["path"]
        assert checkbox[0]["enabled"] is True and checkbox[0]["visible"] is True
        assert checkbox[0]["checkable"] is True and checkbox[0]["checked"] is False

        assert call("ui.click", path=checkbox_path) == {"scheduled": True}
        assert wait_for(lambda: call("ui.find", text="show source")["matches"][0]["checked"])
        assert call("ui.click", path=checkbox_path, **{"async": True}) == {"scheduled": True}
        wait_for(lambda: not call("ui.find", text="show source")["matches"][0]["checked"])

        labels = call("ui.find", window="main", **{"class": "QLabel"})["matches"]
        assert labels
        with pytest.raises(ControlError) as bad_class:
            call("ui.click", path=labels[0]["path"])
        assert bad_class.value.code == "invalid_argument"
        render_button = call("ui.find", text="render", **{"class": "QPushButton"})["matches"]
        assert len(render_button) == 1 and render_button[0]["enabled"] is False
        with pytest.raises(ControlError) as disabled_button:
            call("ui.click", path=render_button[0]["path"])
        assert disabled_button.value.code == "busy"
        with pytest.raises(ControlError) as missing_path:
            call("ui.click", path="main/doesNotExist")
        assert missing_path.value.code == "not_found"
        with pytest.raises(ControlError) as missing_action:
            call("ui.click", key="no_such_action_key")
        assert missing_action.value.code == "not_found"

        for bad_args in (
            {},
            {"path": checkbox_path, "key": english["key"]},
            {"path": None},
            {"path": 5},
            {"path": " "},
            {"path": "main//child"},
            {"path": "main/"},
            {"path": "/main"},
            {"path": "main/" + "/".join(["x"] * 64)},
            {"path": "x" * 4097},
            {"path": checkbox_path, "async": False},
            {"path": checkbox_path, "async": "yes"},
            {"key": 7},
            {"key": " "},
        ):
            with pytest.raises(ControlError) as invalid:
                call("ui.click", **bad_args)
            assert invalid.value.code == "invalid_argument", bad_args

        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_ui_set(tmp_path: Path):
    executable = _native_executable()
    discovery = tmp_path / "control-set.json"
    socket_name = f"OpenFocus-control-set-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=10, discovery=payload))

        commands = set(call("app.info")["control"]["commands"])
        assert "ui.set" in commands
        assert {"ui.grab", "ui.focus", "ui.mouse", "ui.key", "ui.type"}.isdisjoint(commands)

        english = next(action for action in call("ui.actions")["actions"]
                       if action["text"] == "English")
        assert call("ui.trigger", key=english["key"]) == {"scheduled": True}
        deadline = time.monotonic() + 5
        actions = []
        while time.monotonic() < deadline:
            actions = call("ui.actions")["actions"]
            if any("Save Processing Template" in action["text"] for action in actions):
                break
            time.sleep(0.03)
        assert any("Save Processing Template" in action["text"] for action in actions)

        # QCheckBox: strict JSON boolean, synchronous effect.
        checkbox = call("ui.find", window="main", text="show source",
                        **{"class": "QCheckBox"})["matches"]
        assert len(checkbox) == 1
        checkbox_path = checkbox[0]["path"]
        assert checkbox[0]["enabled"] and checkbox[0]["visible"]
        assert checkbox[0]["checkable"] and checkbox[0]["checked"] is False
        assert call("ui.set", path=checkbox_path, value=True) == {
            "path": checkbox_path, "value": True}
        assert call("ui.find", window="main", text="show source",
                    **{"class": "QCheckBox"})["matches"][0]["checked"] is True
        assert call("ui.set", path=checkbox_path, value=False) == {
            "path": checkbox_path, "value": False}
        assert call("ui.find", window="main", text="show source",
                    **{"class": "QCheckBox"})["matches"][0]["checked"] is False

        # QComboBox: integer index or exact item text/data.
        combos = call("ui.find", window="main", **{"class": "QComboBox"})["matches"]
        method_combo = next(match for match in combos if match["text"] == "B")
        method_path = method_combo["path"]
        assert call("ui.set", path=method_path, value=2) == {
            "path": method_path, "value": 2, "text": "C"}
        assert call("app.state")["method"]["id"] == "openfocus_c"
        assert call("ui.set", path=method_path, value="A") == {
            "path": method_path, "value": 0, "text": "A"}
        assert call("app.state")["method"]["id"] == "openfocus_a"
        method_now = next(match for match in combos if match["path"] == method_path)
        assert method_now["text"] == "B"
        method_now = next(match for match in call("ui.find", window="main",
                                                  **{"class": "QComboBox"})["matches"]
                          if match["path"] == method_path)
        assert method_now["text"] == "A"
        format_combo = next(match for match in combos if match["text"] == "TIFF")
        assert call("ui.set", path=format_combo["path"], value="PSD") == {
            "path": format_combo["path"], "value": 4, "text": "PSD"}
        assert call("ui.set", path=format_combo["path"], value=0) == {
            "path": format_combo["path"], "value": 0, "text": "TIFF"}

        # Dropdown and checkbox reject malformed/unsupported values.
        for bad_args in (
            {}, {"value": True}, {"path": None, "value": True}, {"path": 5, "value": True},
            {"path": " ", "value": True}, {"path": checkbox_path},
            {"path": checkbox_path, "value": None}, {"path": checkbox_path, "value": 1},
            {"path": checkbox_path, "value": "true"}, {"path": checkbox_path, "value": {}},
            {"path": method_path, "value": -1}, {"path": method_path, "value": 3},
            {"path": method_path, "value": 1.5}, {"path": method_path, "value": True},
            {"path": method_path, "value": ""}, {"path": method_path, "value": "nope"},
            {"path": method_path, "value": None}, {"path": method_path, "value": []},
            {"path": "main//child", "value": True}, {"path": "main/", "value": True},
            {"path": "/main", "value": True},
            {"path": "main/" + "/".join(["x"] * 64), "value": True},
            {"path": "x" * 4097, "value": True},
        ):
            with pytest.raises(ControlError) as invalid:
                call("ui.set", **bad_args)
            assert invalid.value.code == "invalid_argument", bad_args
        assert call("ui.find", window="main", **{"class": "QComboBox"})["matches"]
        assert next(match for match in call("ui.find", window="main", **{"class": "QComboBox"})["matches"]
                    if match["path"] == method_path)["text"] == "A"
        assert call("ui.find", window="main", text="show source",
                    **{"class": "QCheckBox"})["matches"][0]["checked"] is False
        with pytest.raises(ControlError) as missing_path:
            call("ui.set", path="main/doesNotExist", value=True)
        assert missing_path.value.code == "not_found"
        with pytest.raises(ControlError) as missing_root:
            call("ui.set", path="dialog[99]/x", value=True)
        assert missing_root.value.code == "not_found"

        labels = call("ui.find", window="main", **{"class": "QLabel"})["matches"]
        assert labels
        with pytest.raises(ControlError) as bad_class:
            call("ui.set", path=labels[0]["path"], value="x")
        assert bad_class.value.code == "invalid_argument"
        render_button = call("ui.find", window="main", text="render",
                             **{"class": "QPushButton"})["matches"]
        assert len(render_button) == 1 and render_button[0]["enabled"] is False
        with pytest.raises(ControlError) as disabled_button:
            call("ui.set", path=render_button[0]["path"], value=True)
        assert disabled_button.value.code == "busy"

        # Dialog controls: QLineEdit text and disabled checkable -> busy.
        batch_action = next(action for action in actions if "Watch Queue" in action["text"])
        assert call("ui.trigger", key=batch_action["key"]) == {"scheduled": True}
        deadline = time.monotonic() + 10
        root = None
        while time.monotonic() < deadline:
            dialogs = call("dialog.list")["dialogs"]
            if len(dialogs) == 1:
                root = dialogs[0]["root"]
                break
            time.sleep(0.03)
        assert root == "dialog[0]"
        watch_check = call("ui.find", window=root, text="watch for new stacks",
                           **{"class": "QCheckBox"})["matches"]
        assert len(watch_check) == 1
        assert watch_check[0]["enabled"] is False and watch_check[0]["visible"] is True
        with pytest.raises(ControlError) as disabled_check:
            call("ui.set", path=watch_check[0]["path"], value=True)
        assert disabled_check.value.code == "busy"
        assert call("ui.find", window=root, text="watch for new stacks",
                    **{"class": "QCheckBox"})["matches"][0]["checked"] is False

        template = call("ui.find", window=root, object_name="batchFilenameTemplate")["matches"]
        assert len(template) == 1 and template[0]["class"] == "QLineEdit"
        template_path = template[0]["path"]
        assert template[0]["enabled"] and template[0]["visible"] and template[0]["value"] == ""
        assert call("ui.set", path=template_path, value="run_{index}.tif") == {
            "path": template_path, "value": "run_{index}.tif"}
        assert call("ui.find", window=root, object_name="batchFilenameTemplate")["matches"][0][
            "value"] == "run_{index}.tif"
        assert call("ui.set", path=template_path, value="") == {
            "path": template_path, "value": ""}
        for bad_value in (5, True, None, [], {}):
            with pytest.raises(ControlError) as bad_text:
                call("ui.set", path=template_path, value=bad_value)
            assert bad_text.value.code == "invalid_argument"
        with pytest.raises(ControlError) as too_long:
            call("ui.set", path=template_path, value="x" * 40000)
        assert too_long.value.code == "invalid_argument"
        assert call("ui.find", window=root, object_name="batchFilenameTemplate")["matches"][0][
            "value"] == ""

        # Enabled non-checkable buttons must use ui.click.
        noncheck = call("ui.find", window=root, object_name="primary")["matches"]
        assert noncheck and all(match["class"] == "QPushButton" and match["enabled"] is False
                               for match in noncheck)
        plain_button = next(match for match in call("ui.find", window=root, text="same as input",
                                                    **{"class": "QPushButton"})["matches"]
                            if match["enabled"])
        with pytest.raises(ControlError) as not_checkable:
            call("ui.set", path=plain_button["path"], value=True)
        assert not_checkable.value.code == "invalid_argument"

        assert call("dialog.close", root=root) == {"closed": True}
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if call("dialog.list")["dialogs"] == []:
                break
            time.sleep(0.03)
        assert call("dialog.list")["dialogs"] == []
        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_raster_stack_render_export_and_errors(tmp_path: Path):
    executable = _native_executable()
    stack = tmp_path / "raster_stack"
    stack.mkdir()
    frame_paths: list[Path] = []
    yy, xx = np.mgrid[0:64, 0:48]
    for index in range(3):
        rgb = np.stack([
            (80 + xx * 3 + index * 30) % 256,
            (50 + yy * 4 + index * 20) % 256,
            (120 + (xx + yy) * 2 + index * 45) % 256,
        ], axis=-1).astype(np.uint8)
        path = stack / f"r{index:02d}.png"
        image = Image.fromarray(rgb[:, :, 1], mode="L") if index == 1 else Image.fromarray(rgb, mode="RGB")
        image.save(path)
        frame_paths.append(path)
    appendage = stack / "notes.txt"
    appendage.write_text("ignored by stack folder scan", encoding="utf-8")

    bad_png = tmp_path / "bad.png"
    bad_png.write_bytes(b"not a png")
    alpha_png = tmp_path / "alpha.png"
    Image.fromarray(np.full((32, 32, 4), 128, dtype=np.uint8), mode="RGBA").save(alpha_png)
    unsupported = tmp_path / "frame.txt"
    unsupported.write_text("not an image", encoding="utf-8")

    discovery = tmp_path / "control-raster.json"
    socket_name = f"OpenFocus-control-raster-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=12, discovery=payload))

        for bad_path in (bad_png, alpha_png, unsupported):
            call("stack.load", files=[str(bad_path)])
            frames = call("stack.frames")
            assert frames["load"]["finished"] is True
            error = frames["load"]["error"]
            assert error, bad_path
            assert frames["count"] == 0
            if bad_path == bad_png:
                assert "Could not decode" in error or "Could not read" in error
            elif bad_path == alpha_png:
                assert "alpha" in error.lower()
            else:
                assert "Unsupported stack frame format" in error

        def png_chunk(kind: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

        huge_png = tmp_path / "huge_16bit.png"
        huge_png.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 16384, 16384, 16, 2, 0, 0, 0))
            + png_chunk(b"IDAT", zlib.compress(b"\x00"))
            + png_chunk(b"IEND", b""))
        call("stack.load", files=[str(huge_png)])
        frames = call("stack.frames")
        assert frames["count"] == 0
        assert frames["load"]["finished"] is True
        assert "too large" in (frames["load"]["error"] or "")

        width16, height16 = 40, 32
        raw16 = bytearray()
        for y in range(height16):
            raw16.append(0)
            for x in range(width16):
                raw16 += struct.pack(">HHH", (x * 1500) % 65536, (y * 2000) % 65536,
                                     ((x + y) * 700) % 65536)
        rgb16_png = tmp_path / "rgb16.png"
        rgb16_png.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width16, height16, 16, 2, 0, 0, 0))
            + png_chunk(b"IDAT", zlib.compress(bytes(raw16)))
            + png_chunk(b"IEND", b""))
        call("stack.load", files=[str(rgb16_png)])
        frames = call("stack.frames")
        assert frames["count"] == 1
        assert frames["dtype"] == "uint16"
        assert frames["shape"] == [height16, width16, 3]
        assert frames["load"]["finished"] is True and not frames["load"]["error"]

        started = call("stack.load", files=[str(p) for p in frame_paths])
        assert started["loading"] is True
        assert started["source"] == [str(p) for p in frame_paths]
        frames = call("stack.frames")
        assert frames["count"] == 3 and frames["included"] == [0, 1, 2]
        assert frames["dtype"] == "uint8" and frames["shape"] == [64, 48, 3]
        assert frames["load"]["finished"] is True and not frames["load"]["error"]

        assert call("render.start")["started"] is True
        deadline = time.monotonic() + 20
        state = None
        while time.monotonic() < deadline:
            state = call("render.state")
            if state["state"] in ("done", "cancelled", "error") and not state["busy"]:
                break
            time.sleep(0.02)
        assert state is not None and state["state"] == "done", state
        result = call("render.result")
        assert result["dtype"] == "uint8" and result["shape"] == [64, 48, 3]
        exported_path = tmp_path / "raster_export.png"
        exported = call("output.export", index=0, path=str(exported_path))
        assert exported["written"] is True and Path(exported["path"]).is_file()
        with Image.open(exported_path) as exported_image:
            assert exported_image.size == (48, 64)
        baseline_bytes = exported_path.read_bytes()

        def render_to_done() -> dict:
            assert call("render.start")["started"] is True
            deadline = time.monotonic() + 20
            current = None
            while time.monotonic() < deadline:
                current = call("render.state")
                if current["state"] in ("done", "cancelled", "error") and not current["busy"]:
                    break
                time.sleep(0.02)
            assert current is not None and current["state"] == "done", current
            return call("render.result")

        project = tmp_path / "raster_roundtrip.ofproj"
        assert call("project.save", path=str(project))["saved"] is True
        saved_root = json.loads(project.read_text(encoding="utf-8"))
        assert [Path(value).resolve() for value in saved_root["sources"]] == [
            path.resolve() for path in frame_paths]
        assert all(Path(value).is_absolute() for value in saved_root["source_folders"])
        assert "watermark" in saved_root["settings"]
        assert "native_gui_tone" in saved_root["settings"]
        assert "native_gui_brush" in saved_root["settings"]
        assert "stack_reverse_order" in saved_root["settings"]

        # Project reload restores options, stack source paths, and exact output bytes.
        assert call("option.set", name="reverse_order", value=True)["value"] is True
        opened = call("project.open", path=str(project), force=True)
        assert opened["loading"] is True
        frames = call("stack.frames")
        assert frames["count"] == 3 and frames["included"] == [0, 1, 2]
        assert call("app.state")["options"]["reverse_order"] is False
        assert render_to_done()["shape"] == [64, 48, 3]
        reloaded_path = tmp_path / "raster_reloaded.png"
        assert call("output.export", index=0, path=str(reloaded_path))["written"] is True
        assert reloaded_path.read_bytes() == baseline_bytes

        # Excluded-frame roundtrip through project save/load and byte-identical output.
        assert call("stack.include", indices=[1], include=False)["included"] == [0, 2]
        assert render_to_done()["shape"] == [64, 48, 3]
        excluded_path = tmp_path / "raster_excluded.png"
        assert call("output.export", index=0, path=str(excluded_path))["written"] is True
        excluded_bytes = excluded_path.read_bytes()
        assert excluded_bytes != baseline_bytes
        excluded_project = tmp_path / "raster_excluded.ofproj"
        assert call("project.save", path=str(excluded_project))["saved"] is True
        assert json.loads(excluded_project.read_text(encoding="utf-8"))["settings"]["excluded_frames"] == [1]
        assert call("stack.include", indices=[1], include=True)["included"] == [0, 1, 2]
        assert call("project.open", path=str(excluded_project), force=True)["loading"] is True
        assert call("stack.frames")["included"] == [0, 2]
        assert render_to_done()["shape"] == [64, 48, 3]
        excluded_reloaded = tmp_path / "raster_excluded_reloaded.png"
        assert call("output.export", index=0, path=str(excluded_reloaded))["written"] is True
        assert excluded_reloaded.read_bytes() == excluded_bytes

        # Relative raster source paths resolve against source_folders/project dir.
        relative_root = json.loads(json.dumps(saved_root))
        relative_root["sources"] = [f"raster_stack/{path.name}" for path in frame_paths]
        relative_root["source_folders"] = ["raster_stack"] * len(frame_paths)
        relative_project = tmp_path / "raster_relative.ofproj"
        relative_project.write_text(json.dumps(relative_root), encoding="utf-8")
        assert call("project.open", path=str(relative_project), force=True)["loading"] is True
        assert call("stack.frames")["count"] == 3
        assert render_to_done()["shape"] == [64, 48, 3]
        relative_path = tmp_path / "raster_relative.png"
        assert call("output.export", index=0, path=str(relative_path))["written"] is True
        assert relative_path.read_bytes() == baseline_bytes

        # ROI + tone project settings apply after raster reload and crop/export.
        styled_root = json.loads(json.dumps(saved_root))
        styled_root["roi_selection"] = {"active": True, "size": [48, 64], "rect": [4, 5, 20, 18]}
        tone = styled_root["settings"]["native_gui_tone"]
        tone["exposure"] = 0.5
        styled_project = tmp_path / "raster_styled.ofproj"
        styled_project.write_text(json.dumps(styled_root), encoding="utf-8")
        assert call("project.open", path=str(styled_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        styled_path = tmp_path / "raster_styled.png"
        assert call("output.export", index=0, path=str(styled_path))["written"] is True
        assert styled_path.read_bytes() != baseline_bytes
        with Image.open(styled_path) as styled_image:
            assert styled_image.size == (20, 18)

        # Output-label project compatibility with Python LabelSet/project validation:
        # native renders labels, saves the same labels_v2 schema, and disables exactly.
        from utils.label_model import LabelSet
        from utils.project_file import validate_project
        label_data = {
            "version": 2,
            "labels_v2": [{
                "label_id": "compat-label",
                "enabled": True,
                "target": "output",
                "target_stack": 1,
                "format": "Spec {value}",
                "starting_value": 7,
                "interval": 1,
                "x_location": 4,
                "y_location": 28,
                "font_size": 14,
                "font_family": "Arial",
                "text": "",
                "range": "All",
                "frame_ids": None,
                "output_id": "",
                "transparent_bg": False,
                "bg_color": [12, 34, 56],
                "font_color": [230, 220, 40],
                "extract_time_from_filename": True,
            }],
        }
        parsed_labels = LabelSet.from_dict(label_data["labels_v2"])
        assert len(parsed_labels) == 1
        assert parsed_labels.all()[0].label_id == "compat-label"
        assert parsed_labels.all()[0].target == "output"
        assert parsed_labels.for_target("output")
        label_root = json.loads(json.dumps(saved_root))
        label_root["labels"] = label_data
        label_project = tmp_path / "raster_labels.ofproj"
        label_project.write_text(json.dumps(label_root), encoding="utf-8")
        project_ok, project_error, _ = validate_project(str(label_project))
        assert project_ok, project_error
        assert call("project.open", path=str(label_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        labelled_path = tmp_path / "raster_labelled.png"
        assert call("output.export", index=0, path=str(labelled_path))["written"] is True
        labelled_bytes = labelled_path.read_bytes()
        assert labelled_bytes != baseline_bytes
        with Image.open(labelled_path) as labelled_image:
            with Image.open(exported_path) as baseline_image:
                assert labelled_image.size == baseline_image.size
                assert np.any(np.asarray(labelled_image) != np.asarray(baseline_image))
        saved_labels_project = tmp_path / "raster_labels_saved.ofproj"
        assert call("project.save", path=str(saved_labels_project))["saved"] is True
        saved_labels = json.loads(saved_labels_project.read_text(encoding="utf-8"))["labels"]
        assert saved_labels["version"] == 2
        assert saved_labels["labels_v2"][0]["target"] == "output"
        assert saved_labels["labels_v2"][0]["format"] == "Spec {value}"
        assert saved_labels["labels_v2"][0]["starting_value"] == 7
        assert LabelSet.from_dict(saved_labels["labels_v2"]).all()[0].config.x_location == 4
        disabled_root = json.loads(json.dumps(label_root))
        disabled_root["labels"]["labels_v2"][0]["enabled"] = False
        disabled_project = tmp_path / "raster_labels_disabled.ofproj"
        disabled_project.write_text(json.dumps(disabled_root), encoding="utf-8")
        assert call("project.open", path=str(disabled_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        disabled_label_path = tmp_path / "raster_labels_disabled.png"
        assert call("output.export", index=0, path=str(disabled_label_path))["written"] is True
        assert disabled_label_path.read_bytes() == baseline_bytes
        macro_root = json.loads(json.dumps(label_root))
        macro_format = "{filename} F{frames} {method} V{value}"
        macro_root["labels"]["labels_v2"][0]["format"] = macro_format
        macro_project = tmp_path / "raster_labels_macro.ofproj"
        macro_project.write_text(json.dumps(macro_root), encoding="utf-8")
        assert call("project.open", path=str(macro_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        macro_path = tmp_path / "raster_labels_macro.png"
        assert call("output.export", index=0, path=str(macro_path))["written"] is True
        macro_bytes = macro_path.read_bytes()
        assert macro_bytes != baseline_bytes
        macro_saved = tmp_path / "raster_labels_macro_saved.ofproj"
        assert call("project.save", path=str(macro_saved))["saved"] is True
        saved_macro_labels = json.loads(macro_saved.read_text(encoding="utf-8"))["labels"]
        assert saved_macro_labels["labels_v2"][0]["format"] == macro_format
        literal_label_root = json.loads(json.dumps(macro_root))
        literal_label_root["labels"]["labels_v2"][0]["format"] = (
            f"{frame_paths[0].name} F3 OpenFocus B 7")
        literal_label_project = tmp_path / "raster_labels_macro_literal.ofproj"
        literal_label_project.write_text(json.dumps(literal_label_root), encoding="utf-8")
        assert call("project.open", path=str(literal_label_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        literal_label_path = tmp_path / "raster_labels_macro_literal.png"
        assert call("output.export", index=0, path=str(literal_label_path))["written"] is True
        assert literal_label_path.read_bytes() == macro_bytes
        for index, bad_format in enumerate(("{FILENAME}", "{bogus}")):
            bad_label_root = json.loads(json.dumps(label_root))
            bad_label_root["labels"]["labels_v2"][0]["format"] = bad_format
            bad_label_project = tmp_path / f"raster_labels_bad_macro_{index}.ofproj"
            bad_label_project.write_text(json.dumps(bad_label_root), encoding="utf-8")
            with pytest.raises(ControlError) as macro_exc:
                call("project.open", path=str(bad_label_project), force=True)
            assert "macro" in macro_exc.value.message.lower() or "label" in macro_exc.value.message.lower()
        target_root = json.loads(json.dumps(label_root))
        target_root["labels"]["labels_v2"][0]["target"] = "registered"
        target_project = tmp_path / "raster_labels_target.ofproj"
        target_project.write_text(json.dumps(target_root), encoding="utf-8")
        with pytest.raises(ControlError) as target_exc:
            call("project.open", path=str(target_project), force=True)
        assert "label" in target_exc.value.message.lower()

        # Watermark custom position + font family project compatibility with
        # Python utils.watermark and fail-closed project guard.
        from utils.watermark import normalize_config
        watermark_root = json.loads(json.dumps(saved_root))
        watermark = watermark_root["settings"]["watermark"]
        watermark_style_keys = {
            "text", "font_family", "size_percent", "opacity", "color", "angle",
            "density", "copyright_enabled", "copyright_position", "mode",
            "position", "custom_x", "custom_y",
        }
        watermark_style = {
            key: value for key, value in watermark.items() if key in watermark_style_keys
        }
        watermark_style.update({
            "text": "Custom Watermark",
            "font_family": "DejaVu Sans",
            "position": "custom",
            "custom_x": 0.25,
            "custom_y": 0.40,
        })
        watermark.update(watermark_style)
        watermark.update({"enabled": True, "targets": ["output"], "output": watermark_style})
        parsed_watermark = normalize_config(watermark_style)
        assert parsed_watermark.font_family == "DejaVu Sans"
        assert parsed_watermark.position == "custom"
        assert parsed_watermark.custom_x == pytest.approx(0.25)
        assert parsed_watermark.custom_y == pytest.approx(0.40)
        watermark_project = tmp_path / "raster_watermark_custom.ofproj"
        watermark_project.write_text(json.dumps(watermark_root), encoding="utf-8")
        project_ok, project_error, _ = validate_project(str(watermark_project))
        assert project_ok, project_error
        assert call("project.open", path=str(watermark_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        watermark_path = tmp_path / "raster_watermark_custom.png"
        assert call("output.export", index=0, path=str(watermark_path))["written"] is True
        with Image.open(watermark_path) as watermark_image:
            with Image.open(exported_path) as baseline_image:
                assert np.any(np.asarray(watermark_image) != np.asarray(baseline_image))
        saved_watermark_project = tmp_path / "raster_watermark_saved.ofproj"
        assert call("project.save", path=str(saved_watermark_project))["saved"] is True
        saved_style = json.loads(saved_watermark_project.read_text(encoding="utf-8"))[
            "settings"]["watermark"]["output"]
        assert saved_style["font_family"] == "DejaVu Sans"
        assert saved_style["position"] == "custom"
        assert saved_style["custom_x"] == pytest.approx(0.25)
        assert saved_style["custom_y"] == pytest.approx(0.40)
        assert normalize_config(saved_style).font_family == "DejaVu Sans"
        invalid_watermark_root = json.loads(json.dumps(watermark_root))
        invalid_watermark_root["settings"]["watermark"]["output"]["custom_x"] = 1.5
        invalid_watermark_project = tmp_path / "raster_watermark_invalid.ofproj"
        invalid_watermark_project.write_text(json.dumps(invalid_watermark_root), encoding="utf-8")
        with pytest.raises(ControlError) as invalid_watermark_exc:
            call("project.open", path=str(invalid_watermark_project), force=True)
        assert invalid_watermark_exc.value.message
        assert call("stack.frames")["count"] == 3
        unknown_watermark_root = json.loads(json.dumps(watermark_root))
        unknown_watermark_root["settings"]["watermark"]["output"]["unknown_field"] = True
        unknown_watermark_project = tmp_path / "raster_watermark_unknown.ofproj"
        unknown_watermark_project.write_text(json.dumps(unknown_watermark_root), encoding="utf-8")
        with pytest.raises(ControlError) as unknown_watermark_exc:
            call("project.open", path=str(unknown_watermark_project), force=True)
        assert unknown_watermark_exc.value.message
        assert call("stack.frames")["count"] == 3

        # EXIF/file macros expand in single and tiled modes from current stack
        # metadata and render byte-identically to the literal expanded text;
        # wrong-case token spellings fail closed.
        macro_style = dict(watermark_style)
        macro_style.update({
            "text": "{filename} F{frames} {method} {value}",
            "position": "bottom_right",
            "font_family": "",
        })
        macro_root = json.loads(json.dumps(watermark_root))
        macro_root["settings"]["watermark"].update(macro_style)
        macro_root["settings"]["watermark"].update({
            "enabled": True, "targets": ["output"], "output": macro_style,
        })
        macro_project = tmp_path / "raster_watermark_macro.ofproj"
        macro_project.write_text(json.dumps(macro_root), encoding="utf-8")
        assert call("project.open", path=str(macro_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        macro_path = tmp_path / "raster_watermark_macro.png"
        assert call("output.export", index=0, path=str(macro_path))["written"] is True
        macro_bytes = macro_path.read_bytes()
        assert macro_bytes != baseline_bytes
        literal_style = dict(macro_style)
        literal_style["text"] = f"{frame_paths[0].name} F3 OpenFocus B 1"
        literal_root = json.loads(json.dumps(macro_root))
        literal_root["settings"]["watermark"].update(literal_style)
        literal_root["settings"]["watermark"].update({
            "enabled": True, "targets": ["output"], "output": literal_style,
        })
        literal_project = tmp_path / "raster_watermark_literal.ofproj"
        literal_project.write_text(json.dumps(literal_root), encoding="utf-8")
        assert call("project.open", path=str(literal_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        literal_path = tmp_path / "raster_watermark_literal.png"
        assert call("output.export", index=0, path=str(literal_path))["written"] is True
        assert macro_bytes == literal_path.read_bytes()
        tiled_macro_root = json.loads(json.dumps(macro_root))
        for key in (tiled_macro_root["settings"]["watermark"],
                    tiled_macro_root["settings"]["watermark"]["output"]):
            key.update({"mode": "tiled", "angle": -20.0, "density": "dense"})
        tiled_macro_project = tmp_path / "raster_watermark_macro_tiled.ofproj"
        tiled_macro_project.write_text(json.dumps(tiled_macro_root), encoding="utf-8")
        assert call("project.open", path=str(tiled_macro_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        tiled_macro_path = tmp_path / "raster_watermark_macro_tiled.png"
        assert call("output.export", index=0, path=str(tiled_macro_path))["written"] is True
        tiled_macro_bytes = tiled_macro_path.read_bytes()
        assert tiled_macro_bytes != baseline_bytes and tiled_macro_bytes != macro_bytes
        tiled_literal_style = dict(tiled_macro_root["settings"]["watermark"]["output"])
        tiled_literal_style["text"] = f"{frame_paths[0].name} F3 OpenFocus B 1"
        tiled_literal_root = json.loads(json.dumps(tiled_macro_root))
        tiled_literal_root["settings"]["watermark"].update(tiled_literal_style)
        tiled_literal_root["settings"]["watermark"].update({
            "enabled": True, "targets": ["output"], "output": tiled_literal_style,
        })
        tiled_literal_project = tmp_path / "raster_watermark_macro_tiled_literal.ofproj"
        tiled_literal_project.write_text(json.dumps(tiled_literal_root), encoding="utf-8")
        assert call("project.open", path=str(tiled_literal_project), force=True)["loading"] is True
        assert render_to_done()["shape"] == [64, 48, 3]
        tiled_literal_path = tmp_path / "raster_watermark_macro_tiled_literal.png"
        assert call("output.export", index=0, path=str(tiled_literal_path))["written"] is True
        assert tiled_macro_bytes == tiled_literal_path.read_bytes()
        wrong_case_root = json.loads(json.dumps(macro_root))
        wrong_case_root["settings"]["watermark"]["output"]["text"] = "{FILENAME}"
        wrong_case_root["settings"]["watermark"]["text"] = "{FILENAME}"
        wrong_case_project = tmp_path / "raster_watermark_macro_case.ofproj"
        wrong_case_project.write_text(json.dumps(wrong_case_root), encoding="utf-8")
        with pytest.raises(ControlError) as wrong_case_exc:
            call("project.open", path=str(wrong_case_project), force=True)
        assert wrong_case_exc.value.message
        wrong_case_tiled_root = json.loads(json.dumps(tiled_macro_root))
        wrong_case_tiled_root["settings"]["watermark"]["output"]["text"] = "{filename} {FILENAME}"
        wrong_case_tiled_root["settings"]["watermark"]["text"] = "{filename} {FILENAME}"
        wrong_case_tiled_project = tmp_path / "raster_watermark_macro_case_tiled.ofproj"
        wrong_case_tiled_project.write_text(json.dumps(wrong_case_tiled_root), encoding="utf-8")
        with pytest.raises(ControlError) as wrong_case_tiled_exc:
            call("project.open", path=str(wrong_case_tiled_project), force=True)
        assert wrong_case_tiled_exc.value.message
        assert call("stack.frames")["count"] == 3

        # Missing and unsupported/malformed raster projects fail closed clearly.
        missing_root = json.loads(json.dumps(saved_root))
        missing_root["sources"][0] = "raster_stack/missing.png"
        missing_project = tmp_path / "raster_missing.ofproj"
        missing_project.write_text(json.dumps(missing_root), encoding="utf-8")
        with pytest.raises(ControlError) as missing_exc:
            call("project.open", path=str(missing_project), force=True)
        assert "missing" in missing_exc.value.message.lower()
        assert call("stack.frames")["count"] == 3

        corrupt_root = json.loads(json.dumps(saved_root))
        corrupt_root["sources"][0] = str(bad_png)
        corrupt_project = tmp_path / "raster_corrupt.ofproj"
        corrupt_project.write_text(json.dumps(corrupt_root), encoding="utf-8")
        with pytest.raises(ControlError) as corrupt_exc:
            call("project.open", path=str(corrupt_project), force=True)
        assert corrupt_exc.value.message
        assert call("stack.frames")["count"] == 3

        unsupported_root = json.loads(json.dumps(saved_root))
        unsupported_root["sources"][0] = str(unsupported)
        unsupported_project = tmp_path / "raster_unsupported_source.ofproj"
        unsupported_project.write_text(json.dumps(unsupported_root), encoding="utf-8")
        with pytest.raises(ControlError) as unsupported_exc:
            call("project.open", path=str(unsupported_project), force=True)
        assert unsupported_exc.value.message
        assert call("stack.frames")["count"] == 3

        guard_root = json.loads(json.dumps(saved_root))
        guard_root["retouch_session"] = {"unsupported": True}
        guard_project = tmp_path / "raster_guard.ofproj"
        guard_project.write_text(json.dumps(guard_root), encoding="utf-8")
        with pytest.raises(ControlError) as guard_exc:
            call("project.open", path=str(guard_project), force=True)
        assert "resumable" in guard_exc.value.message.lower()
        assert call("stack.frames")["count"] == 3

        folder_started = call("stack.load", folder=str(stack))
        assert folder_started["loading"] is True
        frames = call("stack.frames")
        assert frames["count"] == 3 and frames["dtype"] == "uint8"
        assert frames["load"]["finished"] is True and not frames["load"]["error"]
        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_method_limits_and_failed_project_open(tmp_path: Path):
    executable = _native_executable()
    stack = tmp_path / "stack"
    stack.mkdir()
    frame_paths = []
    for index in range(2):
        path = stack / f"f{index:02d}.png"
        Image.fromarray(np.full((16, 20, 3), 80 + index * 60, dtype=np.uint8), mode="RGB").save(path)
        frame_paths.append(path)
    bad_png = tmp_path / "bad.png"
    bad_png.write_bytes(b"not a png")

    discovery = tmp_path / "control-loadfix.json"
    socket_name = f"OpenFocus-control-loadfix-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=12, discovery=payload))
        started = call("stack.load", files=[str(p) for p in frame_paths])
        assert started["loading"] is True
        frames = call("stack.frames")
        assert frames["count"] == 2 and frames["load"]["finished"] is True and not frames["load"]["error"]

        method = call("method.set", id="openfocus_b",
                      parameters={"radius": 42, "smoothing": 34.0, "feather": 7})
        assert method["parameters"] == {"radius": 42, "smoothing": 34.0, "feather": 7}
        method = call("method.set", id="openfocus_a")
        assert method["id"] == "openfocus_a"
        assert method["parameters"] == {"radius": 42, "smoothing": pytest.approx(10.0)}
        saved_a = tmp_path / "clamped_a.ofproj"
        assert call("project.save", path=str(saved_a))["saved"] is True
        saved_a_params = json.loads(saved_a.read_text(encoding="utf-8"))[
            "settings"]["method_parameters"]["openfocus_a"]
        assert saved_a_params["radius"] == 42
        assert saved_a_params["smoothing"] == pytest.approx(10.0)

        call("method.set", id="openfocus_b", parameters={"smoothing": 34.0})
        method = call("method.set", id="openfocus_c")
        assert method["id"] == "openfocus_c"
        assert method["parameters"] == {"smoothing": pytest.approx(14.0)}
        saved_c = tmp_path / "clamped_c.ofproj"
        assert call("project.save", path=str(saved_c))["saved"] is True
        saved_c_params = json.loads(saved_c.read_text(encoding="utf-8"))[
            "settings"]["method_parameters"]["openfocus_c"]
        assert saved_c_params["smoothing"] == pytest.approx(14.0)

        call("method.set", id="openfocus_a", parameters={"radius": 12, "smoothing": 4.0})
        with pytest.raises(ControlError) as bad_smoothing:
            call("method.set", id="openfocus_a", parameters={"smoothing": 10.5})
        assert bad_smoothing.value.code == "invalid_argument"
        assert call("method.parameters")["parameters"] == {"radius": 12, "smoothing": 4.0}

        call("method.set", id="openfocus_b", parameters={"radius": 8, "smoothing": 4.0, "feather": 3})
        baseline_path = tmp_path / "baseline.ofproj"
        assert call("project.save", path=str(baseline_path))["saved"] is True
        baseline_root = json.loads(baseline_path.read_text(encoding="utf-8"))

        def snapshot_ui(data: dict) -> dict:
            settings = data["settings"]
            return {
                "labels": data["labels"],
                "watermark": settings["watermark"],
                "scalebar": {key: settings.get(key) for key in (
                    "scale_bar_enabled", "scale_um_per_px_manual", "scale_bar_position",
                    "scale_bar_color", "scale_bar_font_size", "scale_bar_font_bold",
                    "scale_bar_calibration_mode", "scale_bar_target",
                )},
                "brush": settings["native_gui_brush"],
                "tone": settings["native_gui_tone"],
                "method_parameters": settings["method_parameters"],
            }

        baseline_ui = snapshot_ui(baseline_root)
        dirty_root = json.loads(json.dumps(baseline_root))
        watermark = dirty_root["settings"]["watermark"]
        style = {key: watermark[key] for key in (
            "text", "font_family", "size_percent", "opacity", "color", "angle",
            "density", "copyright_enabled", "copyright_position", "mode",
            "position", "custom_x", "custom_y",
        )}
        style["text"] = "Dirty watermark"
        watermark.update({
            "text": "Dirty watermark", "enabled": True, "targets": ["output"], "output": style,
        })
        dirty_root["labels"] = {
            "version": 2,
            "labels_v2": [{
                "label_id": "dirty-label",
                "enabled": True,
                "target": "output",
                "format": "Dirty {value}",
            }],
        }
        dirty_root["settings"]["scale_bar_enabled"] = True
        dirty_root["settings"]["scale_um_per_px_manual"] = 0.25
        dirty_root["settings"]["native_gui_brush"]["diameter"] = 0.12
        dirty_root["settings"]["native_gui_tone"]["exposure"] = 0.5

        def write_project(name: str, root: dict) -> Path:
            path = tmp_path / f"{name}.ofproj"
            path.write_text(json.dumps(root), encoding="utf-8")
            return path

        def reject_without_mutation(name: str, path: Path) -> None:
            with pytest.raises(ControlError) as exc:
                call("project.open", path=str(path), force=True)
            assert exc.value.message
            assert call("stack.frames")["count"] == 2
            current_path = tmp_path / f"current_{name}.ofproj"
            assert call("project.save", path=str(current_path))["saved"] is True
            current = snapshot_ui(json.loads(current_path.read_text(encoding="utf-8")))
            assert current == baseline_ui

        bad_method = json.loads(json.dumps(dirty_root))
        bad_method["settings"]["fusion_method"] = "openfocus_z"
        reject_without_mutation("bad_method", write_project("bad_method", bad_method))

        corrupt_source = json.loads(json.dumps(dirty_root))
        corrupt_source["sources"][0] = str(bad_png)
        reject_without_mutation("corrupt_source", write_project("corrupt_source", corrupt_source))

        bad_tone = json.loads(json.dumps(dirty_root))
        bad_tone["settings"]["native_gui_tone"]["exposure"] = "bad"
        reject_without_mutation("bad_tone", write_project("bad_tone", bad_tone))

        bad_roi = json.loads(json.dumps(dirty_root))
        bad_roi["roi_selection"] = {"active": True, "size": [99, 99], "rect": [0, 0, 10, 10]}
        reject_without_mutation("bad_roi", write_project("bad_roi", bad_roi))

        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


def test_native_gui_single_instance_forwards_files_and_env_bypass(tmp_path: Path):
    executable = _native_executable()
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frame_paths = []
    for index in range(3):
        frame = np.full((32, 40, 3), 80 + index * 50, dtype=np.uint8)
        frame[:16, :, 1] = 140
        path = frames_dir / f"f{index:02d}.tif"
        tifffile.imwrite(path, frame, photometric="rgb")
        frame_paths.append(path)
    discovery = tmp_path / "control.json"
    socket_name = f"OpenFocus-control-instance-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    first = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    second = None
    bypass = None
    try:
        payload = _wait_for_discovery(discovery, socket_name, first)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=10, discovery=payload))
        assert call("app.state")["stack"]["count"] == 0
        second = subprocess.run(
            [str(executable), *[str(path) for path in frame_paths]],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=20, check=False,
        )
        assert second.returncode == 0, second.stderr.decode("utf-8", "replace") if second.stderr else ""
        deadline = time.monotonic() + 10
        state = call("app.state")
        while time.monotonic() < deadline:
            state = call("app.state")
            if state["stack"]["count"] == 3 and state["stack"]["names"] == [p.name for p in frame_paths]:
                break
            time.sleep(0.05)
        assert state["stack"]["count"] == 3
        assert state["stack"]["names"] == [p.name for p in frame_paths]
        assert Path(state["stack"]["folder"]).resolve() == frames_dir.resolve()

        bypass_env = env.copy()
        bypass_env["OPENFOCUS_NATIVE_GUI_NO_SINGLE_INSTANCE"] = "1"
        bypass = subprocess.Popen(
            [str(executable), *[str(path) for path in frame_paths]],
            env=bypass_env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and bypass.poll() is None:
            time.sleep(0.05)
        assert bypass.poll() is None, "OPENFOCUS_NATIVE_GUI_NO_SINGLE_INSTANCE should start an independent GUI"
        assert call("app.state")["stack"]["names"] == [p.name for p in frame_paths]
        assert call("app.quit", force=True)["quitting"] is True
        assert first.wait(timeout=10) == 0
    finally:
        for proc in (bypass, first):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc is not None and proc.stderr:
                proc.stderr.close()
        if second is not None and second.stderr:
            second.stderr.close()


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_shell_import_direct_forward_and_rejections(tmp_path: Path):
    executable = _native_executable()
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frame_paths: list[Path] = []
    for index in range(3):
        frame = np.full((32, 40, 3), 70 + index * 55, dtype=np.uint8)
        frame[:16, :, 1] = 150
        path = frames_dir / f"f{index:02d}.png"
        Image.fromarray(frame).save(path)
        frame_paths.append(path)

    def make_request(payload) -> Path:
        text = payload if isinstance(payload, str) else json.dumps(payload)
        stream = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="openfocus-shell-", suffix=".json", delete=False)
        try:
            stream.write(text)
            return Path(stream.name)
        finally:
            stream.close()

    discovery = tmp_path / "control-shell.json"
    socket_name = f"OpenFocus-control-shell-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    first_request = make_request([str(path) for path in frame_paths])
    first = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name,
         "--shell-import", str(first_request)],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    temporary_requests: list[Path] = []
    try:
        payload = _wait_for_discovery(discovery, socket_name, first)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=10, discovery=payload))
        deadline = time.monotonic() + 10
        state = call("app.state")
        while time.monotonic() < deadline:
            state = call("app.state")
            if state["stack"]["count"] == 3:
                break
            time.sleep(0.05)
        assert state["stack"]["count"] == 3
        assert state["stack"]["names"] == [path.name for path in frame_paths]
        assert not first_request.exists()

        forwarded_request = make_request([str(path) for path in reversed(frame_paths)])
        temporary_requests.append(forwarded_request)
        forwarded = subprocess.run(
            [str(executable), "--shell-import", str(forwarded_request)],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=20, check=False,
        )
        assert forwarded.returncode == 0, forwarded.stderr.decode("utf-8", "replace")
        assert not forwarded_request.exists()
        reversed_names = [path.name for path in reversed(frame_paths)]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = call("app.state")
            if state["stack"]["names"] == reversed_names:
                break
            time.sleep(0.05)
        assert state["stack"]["names"] == reversed_names

        invalid_payloads = [
            "{not json",
            "[]",
            "[\"" + ("x" * (1024 * 1024 + 32)) + "\"]",
        ]
        for invalid_payload in invalid_payloads:
            invalid = make_request(invalid_payload)
            temporary_requests.append(invalid)
            rejected = subprocess.run(
                [str(executable), "--shell-import", str(invalid)],
                env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                timeout=20, check=False,
            )
            assert rejected.returncode != 0
            assert b"shell-import" in rejected.stderr
            assert not invalid.exists()
            assert call("app.state")["stack"]["names"] == reversed_names

        outside = tmp_path / "outside-shell.json"
        outside.write_text(json.dumps([str(frame_paths[0])]), encoding="utf-8")
        rejected_outer = subprocess.run(
            [str(executable), "--shell-import", str(outside)],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=20, check=False,
        )
        assert rejected_outer.returncode != 0
        assert outside.exists()
        assert call("app.state")["stack"]["names"] == reversed_names

        assert call("app.quit", force=True)["quitting"] is True
        assert first.wait(timeout=10) == 0
    finally:
        for path in [first_request, *temporary_requests]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if first.poll() is None:
            first.terminate()
            try:
                first.wait(timeout=5)
            except subprocess.TimeoutExpired:
                first.kill()
                first.wait(timeout=5)
        if first.stderr:
            first.stderr.close()


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_shell_server_runs_before_qapplication(tmp_path: Path):
    executable = _native_executable()
    discovery = tmp_path / "shell-server-control.json"
    env = _single_instance_env(executable, tmp_path, discovery)
    env["QT_QPA_PLATFORM"] = "openfocus-missing-platform"
    env["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(tmp_path / "missing-platform-plugins")
    process = subprocess.Popen(
        [str(executable), "--shell-server"],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            time.sleep(0.05)
        if process.poll() is not None:
            stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
            raise AssertionError(
                f"--shell-server exited before timeout (rc={process.returncode}): {stderr}")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
        if process.stderr:
            process.stderr.close()
    assert "shell-server:" not in stderr


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_tiff_calibration_export(tmp_path: Path):
    from utils.scalebar import detect_px_size_um

    executable = _native_executable()
    uncal_stack = tmp_path / "uncal"
    cal_stack = tmp_path / "cal"
    uncal_stack.mkdir()
    cal_stack.mkdir()
    yy, xx = np.mgrid[0:48, 0:64]
    for index in range(2):
        rgb = np.stack([
            (60 + xx * 3 + index * 35) % 256,
            (30 + yy * 5 + index * 25) % 256,
            (100 + (xx + yy) * 2 + index * 40) % 256,
        ], axis=-1).astype(np.uint8)
        tifffile.imwrite(uncal_stack / f"u{index}.tif", rgb, photometric="rgb")
        tifffile.imwrite(cal_stack / f"c{index}.tif", rgb, photometric="rgb",
                         resolution=(5000, 1), resolutionunit=3)

    discovery = tmp_path / "control-cal.json"
    socket_name = f"OpenFocus-control-cal-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=12, discovery=payload))

        def render_to_done() -> None:
            assert call("render.start")["started"] is True
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                state = call("render.state")
                if state["state"] in ("done", "cancelled", "error") and not state["busy"]:
                    assert state["state"] == "done", state
                    return
                time.sleep(0.02)
            raise AssertionError("render timed out")

        def write_project(name: str, root: dict) -> Path:
            path = tmp_path / name
            path.write_text(json.dumps(root), encoding="utf-8")
            return path

        def export_tif(name: str, **extra) -> Path:
            path = tmp_path / name
            assert call("output.export", index=0, path=str(path), **extra)["written"] is True
            return path

        def open_project(path: Path) -> None:
            assert call("project.open", path=str(path), force=True)["loading"] is True

        # First-frame metadata fallback: no scale-bar calibration, calibrated TIFF source.
        assert call("stack.load", folder=str(cal_stack))["loading"] is True
        render_to_done()
        source_path = export_tif("from_source.tif")
        assert detect_px_size_um(str(source_path)) == pytest.approx(2.0, rel=1e-5)
        cal_project = tmp_path / "cal_base.ofproj"
        assert call("project.save", path=str(cal_project))["saved"] is True
        cal_root = json.loads(cal_project.read_text(encoding="utf-8"))
        cal_root["settings"]["scale_bar_enabled"] = False
        cal_root["settings"]["scale_um_per_px_manual"] = 0.25

        # Disabled scale-bar manual calibration still tags fast/region TIFF exports.
        manual_root = json.loads(json.dumps(cal_root))
        manual_root["roi_selection"] = {"active": True, "size": [64, 48], "rect": [4, 5, 20, 18]}
        open_project(write_project("manual_fast.ofproj", manual_root))
        render_to_done()
        fast_path = export_tif("manual_fast.tif")
        assert detect_px_size_um(str(fast_path)) == pytest.approx(0.25, rel=1e-5)
        with Image.open(fast_path) as fast_image:
            assert fast_image.size == (20, 18)
        fast_png = tmp_path / "manual_fast.png"
        assert call("output.export", index=0, path=str(fast_png))["written"] is True
        assert detect_px_size_um(str(fast_png)) is None
        assert not any(tag in fast_png.read_bytes()[:8] for tag in (b"II*", b"MM"))

        # Overlay-annotated path (enabled label) plus ROI crop carries calibration tags.
        overlay_root = json.loads(json.dumps(manual_root))
        overlay_root["labels"] = {"version": 2, "labels_v2": [{
            "label_id": "cal-label", "enabled": True, "target": "output", "target_stack": 1,
            "format": "Cal {value}", "starting_value": 3, "interval": 1,
            "x_location": 3, "y_location": 18, "font_size": 10, "font_family": "Arial",
            "text": "", "range": "All", "frame_ids": None, "output_id": "",
            "transparent_bg": False, "bg_color": [10, 20, 30], "font_color": [240, 220, 30],
            "extract_time_from_filename": True,
        }]}
        open_project(write_project("manual_overlay.ofproj", overlay_root))
        render_to_done()
        overlay_path = export_tif("manual_overlay.tif")
        assert detect_px_size_um(str(overlay_path)) == pytest.approx(0.25, rel=1e-5)
        assert overlay_path.read_bytes() != fast_path.read_bytes()
        with Image.open(overlay_path) as overlay_image:
            assert overlay_image.size == (20, 18)
        assert detect_px_size_um(str(fast_png)) is None

        # Uncalibrated source: disabled calibration preserves exact TIFF bytes/tags.
        assert call("stack.load", folder=str(uncal_stack))["loading"] is True
        render_to_done()
        uncal_project = tmp_path / "uncal_base.ofproj"
        assert call("project.save", path=str(uncal_project))["saved"] is True
        uncal_root = json.loads(uncal_project.read_text(encoding="utf-8"))
        uncal_root["settings"]["scale_bar_enabled"] = False
        uncal_root["settings"]["scale_um_per_px_manual"] = 0.0
        uncal_clean = write_project("uncal_clean.ofproj", uncal_root)
        open_project(uncal_clean)
        render_to_done()
        off_tif = export_tif("uncal_off.tif")
        assert detect_px_size_um(str(off_tif)) is None
        off_bytes = off_tif.read_bytes()
        open_project(uncal_clean)
        render_to_done()
        off2_path = export_tif("uncal_off2.tif")
        assert off2_path.read_bytes() == off_bytes
        assert detect_px_size_um(str(off2_path)) is None
        on_root = json.loads(json.dumps(uncal_root))
        on_root["settings"]["scale_um_per_px_manual"] = 0.5
        open_project(write_project("uncal_on.ofproj", on_root))
        render_to_done()
        on_path = export_tif("uncal_on.tif")
        assert detect_px_size_um(str(on_path)) == pytest.approx(0.5, rel=1e-5)
        assert on_path.read_bytes() != off_bytes
        open_project(uncal_clean)
        render_to_done()
        off3_path = export_tif("uncal_off3.tif")
        assert off3_path.read_bytes() == off_bytes
        assert detect_px_size_um(str(off3_path)) is None

        assert call("app.quit", force=True)["quitting"] is True
        assert process.wait(timeout=10) == 0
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


@pytest.mark.skipif(sys.platform != "win32", reason="native control integration is currently validated on Windows")
def test_native_gui_control_watermark_tiff_macros(tmp_path: Path):
    executable = _native_executable()
    stack = tmp_path / "tiff_stack"
    stack.mkdir()
    for index in range(2):
        frame = np.full((64, 80, 3), 100 + index * 40, dtype=np.uint8)
        frame[:32, :, 1] = 160
        path = stack / (f"tagged{index}.tif" if index else "tagged.tif")
        tifffile.imwrite(path, frame, photometric="rgb", extratags=[
            (271, "s", 0, b"TestCam", False),
            (272, "s", 0, b"Model X", False),
            (306, "s", 0, b"2024:05:06 07:08:09", False),
        ])
    discovery = tmp_path / "control-macro.json"
    socket_name = f"OpenFocus-control-macro-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    env = _single_instance_env(executable, tmp_path, discovery)
    process = subprocess.Popen(
        [str(executable), "--control", "--socket", socket_name, str(stack)],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    payload = None
    try:
        payload = _wait_for_discovery(discovery, socket_name, process)
        call = lambda cmd, **args: require_ok(request(cmd, args or None, timeout=12, discovery=payload))
        assert call("stack.frames")["count"] == 2

        def render_done():
            assert call("render.start")["started"] is True
            deadline = time.monotonic() + 20
            state = None
            while time.monotonic() < deadline:
                state = call("render.state")
                if state["state"] in ("done", "cancelled", "error") and not state["busy"]:
                    break
                time.sleep(0.02)
            assert state is not None and state["state"] == "done", state

        render_done()
        base = tmp_path / "macro_base.ofproj"
        assert call("project.save", path=str(base))["saved"] is True
        root = json.loads(base.read_text(encoding="utf-8"))
        style = {
            key: value for key, value in root["settings"]["watermark"].items()
            if key in {
                "text", "font_family", "size_percent", "opacity", "color", "angle",
                "density", "copyright_enabled", "copyright_position", "mode",
                "position", "custom_x", "custom_y",
            }
        }
        style.update({
            "text": "{filename} {date_compact} {time_short} {camera}",
            "font_family": "", "mode": "single", "position": "bottom_right",
            "copyright_enabled": False, "copyright_position": "prefix",
            "custom_x": 0.95, "custom_y": 0.95,
        })
        macro_root = json.loads(json.dumps(root))
        macro_root["settings"]["watermark"].update(style)
        macro_root["settings"]["watermark"].update({
            "enabled": True, "targets": ["output"], "output": style,
        })
        macro_project = tmp_path / "macro_tagged.ofproj"
        macro_project.write_text(json.dumps(macro_root), encoding="utf-8")
        assert call("project.open", path=str(macro_project), force=True)["loading"] is True
        render_done()
        macro_png = tmp_path / "macro_tagged.png"
        assert call("output.export", index=0, path=str(macro_png))["written"] is True
        literal_style = dict(style)
        literal_style["text"] = "tagged.tif 20240506 07:08 TestCam Model X"
        literal_root = json.loads(json.dumps(macro_root))
        literal_root["settings"]["watermark"].update(literal_style)
        literal_root["settings"]["watermark"].update({
            "enabled": True, "targets": ["output"], "output": literal_style,
        })
        literal_project = tmp_path / "literal_tagged.ofproj"
        literal_project.write_text(json.dumps(literal_root), encoding="utf-8")
        assert call("project.open", path=str(literal_project), force=True)["loading"] is True
        render_done()
        literal_png = tmp_path / "literal_tagged.png"
        assert call("output.export", index=0, path=str(literal_png))["written"] is True
        assert macro_png.read_bytes() == literal_png.read_bytes()
        tiled_style = dict(style)
        tiled_style.update({"mode": "tiled", "angle": -20.0, "density": "dense"})
        tiled_root = json.loads(json.dumps(macro_root))
        tiled_root["settings"]["watermark"].update(tiled_style)
        tiled_root["settings"]["watermark"].update({
            "enabled": True, "targets": ["output"], "output": tiled_style,
        })
        tiled_project = tmp_path / "macro_tagged_tiled.ofproj"
        tiled_project.write_text(json.dumps(tiled_root), encoding="utf-8")
        assert call("project.open", path=str(tiled_project), force=True)["loading"] is True
        render_done()
        tiled_png = tmp_path / "macro_tagged_tiled.png"
        assert call("output.export", index=0, path=str(tiled_png))["written"] is True
        tiled_literal_style = dict(tiled_style)
        tiled_literal_style["text"] = "tagged.tif 20240506 07:08 TestCam Model X"
        tiled_literal_root = json.loads(json.dumps(tiled_root))
        tiled_literal_root["settings"]["watermark"].update(tiled_literal_style)
        tiled_literal_root["settings"]["watermark"].update({
            "enabled": True, "targets": ["output"], "output": tiled_literal_style,
        })
        tiled_literal_project = tmp_path / "literal_tagged_tiled.ofproj"
        tiled_literal_project.write_text(json.dumps(tiled_literal_root), encoding="utf-8")
        assert call("project.open", path=str(tiled_literal_project), force=True)["loading"] is True
        render_done()
        tiled_literal_png = tmp_path / "literal_tagged_tiled.png"
        assert call("output.export", index=0, path=str(tiled_literal_png))["written"] is True
        assert tiled_png.read_bytes() == tiled_literal_png.read_bytes()
        assert tiled_png.read_bytes() != macro_png.read_bytes()
        label_macro_format = "{filename} {date_compact} {time_short} {camera}"
        label_macro_root = json.loads(json.dumps(root))
        label_macro_root["labels"] = {"version": 2, "labels_v2": [{
            "label_id": "tiff-macro-label", "enabled": True, "target": "output",
            "target_stack": 1, "format": label_macro_format, "starting_value": 1,
            "interval": 1, "x_location": 4, "y_location": 40, "font_size": 14,
            "font_family": "Arial", "text": "", "range": "All", "frame_ids": None,
            "output_id": "", "transparent_bg": False, "bg_color": [12, 34, 56],
            "font_color": [230, 220, 40], "extract_time_from_filename": True,
        }]}
        label_macro_project = tmp_path / "labels_macro_tagged.ofproj"
        label_macro_project.write_text(json.dumps(label_macro_root), encoding="utf-8")
        assert call("project.open", path=str(label_macro_project), force=True)["loading"] is True
        render_done()
        label_macro_png = tmp_path / "labels_macro_tagged.png"
        assert call("output.export", index=0, path=str(label_macro_png))["written"] is True
        label_saved = tmp_path / "labels_macro_tagged_saved.ofproj"
        assert call("project.save", path=str(label_saved))["saved"] is True
        assert (json.loads(label_saved.read_text(encoding="utf-8"))["labels"]
                ["labels_v2"][0]["format"]) == label_macro_format
        label_literal_root = json.loads(json.dumps(label_macro_root))
        label_literal_root["labels"]["labels_v2"][0]["format"] = (
            "tagged.tif 20240506 07:08 TestCam Model X")
        label_literal_project = tmp_path / "labels_literal_tagged.ofproj"
        label_literal_project.write_text(json.dumps(label_literal_root), encoding="utf-8")
        assert call("project.open", path=str(label_literal_project), force=True)["loading"] is True
        render_done()
        label_literal_png = tmp_path / "labels_literal_tagged.png"
        assert call("output.export", index=0, path=str(label_literal_png))["written"] is True
        assert label_literal_png.read_bytes() == label_macro_png.read_bytes()

        # Filename timestamp layout from the frame name plus per-label opt-out.
        timestamp_stack = tmp_path / "timestamp_stack"
        timestamp_stack.mkdir()
        timestamp_frame = timestamp_stack / "2026-12-03_133634.tif"
        timestamp_second = timestamp_stack / "second.tif"
        for index, path in enumerate((timestamp_frame, timestamp_second)):
            tifffile.imwrite(path, np.full((64, 80, 3), 100 + index * 20, dtype=np.uint8),
                             photometric="rgb")
        assert call("stack.load", files=[str(timestamp_frame), str(timestamp_second)])[
            "loading"] is True
        render_done()
        timestamp_base = tmp_path / "timestamp_base.ofproj"
        assert call("project.save", path=str(timestamp_base))["saved"] is True
        timestamp_root = json.loads(timestamp_base.read_text(encoding="utf-8"))
        timestamp_root["labels"] = {"version": 2, "labels_v2": []}
        timestamp_base.write_text(json.dumps(timestamp_root), encoding="utf-8")
        assert call("project.open", path=str(timestamp_base), force=True)["loading"] is True
        render_done()
        timestamp_base_png = tmp_path / "timestamp_base.png"
        assert call("output.export", index=0, path=str(timestamp_base_png))["written"] is True
        timestamp_base_bytes = timestamp_base_png.read_bytes()
        timestamp_label = {
            "label_id": "filename-time-label", "enabled": True, "target": "output",
            "target_stack": 1, "format": "{date_compact} {time_short}", "starting_value": 1,
            "interval": 1, "x_location": 4, "y_location": 40, "font_size": 14,
            "font_family": "Arial", "text": "", "range": "All", "frame_ids": None,
            "output_id": "", "transparent_bg": False, "bg_color": [12, 34, 56],
            "font_color": [230, 220, 40], "extract_time_from_filename": True,
        }
        timestamp_macro_root = json.loads(json.dumps(timestamp_root))
        timestamp_macro_root["labels"] = {"version": 2, "labels_v2": [timestamp_label]}
        timestamp_macro_project = tmp_path / "timestamp_macro.ofproj"
        timestamp_macro_project.write_text(json.dumps(timestamp_macro_root), encoding="utf-8")
        assert call("project.open", path=str(timestamp_macro_project), force=True)["loading"] is True
        render_done()
        timestamp_macro_png = tmp_path / "timestamp_macro.png"
        assert call("output.export", index=0, path=str(timestamp_macro_png))["written"] is True
        timestamp_literal_root = json.loads(json.dumps(timestamp_macro_root))
        timestamp_literal_root["labels"]["labels_v2"][0]["format"] = "20261203 13:36"
        timestamp_literal_project = tmp_path / "timestamp_literal.ofproj"
        timestamp_literal_project.write_text(json.dumps(timestamp_literal_root), encoding="utf-8")
        assert call("project.open", path=str(timestamp_literal_project), force=True)["loading"] is True
        render_done()
        timestamp_literal_png = tmp_path / "timestamp_literal.png"
        assert call("output.export", index=0, path=str(timestamp_literal_png))["written"] is True
        assert timestamp_macro_png.read_bytes() == timestamp_literal_png.read_bytes()
        assert timestamp_macro_png.read_bytes() != timestamp_base_bytes
        timestamp_optout_root = json.loads(json.dumps(timestamp_macro_root))
        timestamp_optout_root["labels"]["labels_v2"][0]["extract_time_from_filename"] = False
        timestamp_optout_project = tmp_path / "timestamp_optout.ofproj"
        timestamp_optout_project.write_text(json.dumps(timestamp_optout_root), encoding="utf-8")
        assert call("project.open", path=str(timestamp_optout_project), force=True)["loading"] is True
        render_done()
        timestamp_optout_png = tmp_path / "timestamp_optout.png"
        assert call("output.export", index=0, path=str(timestamp_optout_png))["written"] is True
        assert timestamp_optout_png.read_bytes() == timestamp_base_bytes
    finally:
        if process.poll() is None:
            if payload is not None:
                try:
                    request("app.quit", {"force": True}, timeout=5, discovery=payload)
                except Exception:
                    pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        if process.stderr:
            process.stderr.close()


def test_native_gui_template_smoke_json_is_python_compatible(tmp_path: Path):
    from utils.project_file import load_template

    executable = _native_executable()
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frame_paths = []
    for index in range(3):
        frame = np.full((64, 80, 3), 90 + index * 30, dtype=np.uint8)
        frame[:32, :, 1] = 150
        path = frames_dir / f"f{index:02d}.tif"
        tifffile.imwrite(path, frame, photometric="rgb")
        frame_paths.append(path)
    template_path = tmp_path / "smoke-saved.oftemplate"
    env = _single_instance_env(executable, tmp_path, tmp_path / "control.json")
    env["OPENFOCUS_NATIVE_GUI_SMOKE_TEMPLATE"] = str(template_path)
    result = subprocess.run(
        [str(executable), "--smoke", *[str(path) for path in frame_paths]],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert b"template=ok" in result.stdout
    assert b"batch_name=ok" in result.stdout
    assert b"annotation=ok annotation_tile=ok" in result.stdout
    assert b"annotation_macro=ok" in result.stdout
    assert b"annotation_tile_macro=ok" in result.stdout
    assert b"labels=ok labels_input=ok labels_macro=ok" in result.stdout
    assert template_path.is_file()
    settings = load_template(str(template_path))
    assert settings["fusion_method"] == "openfocus_b"
    assert settings["alignment_method"] == "openfocus"
    assert settings["thread_count"] == 3
    assert settings["exposure_match"] is True and settings["exposure_match_rgb"] is True
    assert settings["stack_reverse_order"] is True and settings["base_frame_correct"] is True
    assert settings["sharpen_output"] is True and settings["sharpen_strength"] == 145
    assert settings["method_parameters"]["openfocus_b"]["radius"] == 12
    assert settings["method_parameters"]["openfocus_b"]["feather"] == 4
    assert settings["method_parameters"]["openfocus_b"]["smoothing"] == pytest.approx(7.5)
