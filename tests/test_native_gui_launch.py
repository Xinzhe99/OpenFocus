"""Native Qt6 GUI launcher path resolution tests."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import core.native_gui as native_gui


def test_frozen_candidate_prefers_installed_native_gui_subdir(monkeypatch, tmp_path: Path):
    launcher = tmp_path / "OpenFocus.exe"
    launcher.write_bytes(b"launcher")
    native_dir = tmp_path / "native-gui"
    native_dir.mkdir()
    native_exe = native_dir / "openfocus-gui.exe"
    native_exe.write_bytes(b"gui")

    monkeypatch.delenv("OPENFOCUS_NATIVE_GUI", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(launcher))

    candidates = native_gui.native_gui_candidates()
    assert candidates[0] == native_exe
    assert candidates[1] == tmp_path / "openfocus-gui.exe"
    assert native_gui.find_native_gui_executable() == native_exe


def test_frozen_candidate_uses_platform_executable_name(monkeypatch, tmp_path: Path):
    launcher = tmp_path / "OpenFocus"
    launcher.write_bytes(b"launcher")
    native_dir = tmp_path / "native-gui"
    native_dir.mkdir()
    native_exe = native_dir / "openfocus-gui"
    native_exe.write_bytes(b"gui")

    monkeypatch.delenv("OPENFOCUS_NATIVE_GUI", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(launcher))

    candidates = native_gui.native_gui_candidates()
    assert candidates[0] == native_exe
    assert candidates[1] == tmp_path / "openfocus-gui"
    assert native_gui.find_native_gui_executable() == native_exe


def test_openfocus_gui_native_flag_spawns_native_executable(monkeypatch, tmp_path: Path):
    import core._cli.ctl as ctl

    native_exe = tmp_path / "openfocus-gui.exe"
    native_exe.write_bytes(b"gui")
    image = tmp_path / "stack.tif"
    image.write_bytes(b"tif")
    seen = {}

    def fake_spawn(command, cwd):
        seen["command"] = command
        seen["cwd"] = cwd
        return SimpleNamespace(pid=4321)

    class FakeFacade:
        def _say(self, message, file=None):
            seen["out"] = message

        def _spawn_detached(self, command, cwd):
            return fake_spawn(command, cwd)

    monkeypatch.setattr(ctl, "facade", lambda: FakeFacade())
    monkeypatch.setattr(native_gui, "find_native_gui_executable", lambda: native_exe)
    monkeypatch.chdir(tmp_path)

    assert ctl._run_gui(["--native-gui", image.name]) == ctl.EXIT_OK
    assert seen["command"] == [str(native_exe), str(image)]
    assert Path(seen["cwd"]).resolve() == native_exe.parent.resolve()
    payload = json.loads(seen["out"])
    assert payload == {"launched": True, "pid": 4321, "backend": "native"}


def test_openfocus_gui_native_control_forwards_args_and_waits(monkeypatch, tmp_path: Path):
    import core._cli.ctl as ctl

    native_exe = tmp_path / "openfocus-gui.exe"
    native_exe.write_bytes(b"gui")
    image = tmp_path / "stack.tif"
    image.write_bytes(b"tif")
    discovery = tmp_path / "control.json"
    seen = {}

    def fake_spawn(command, cwd):
        seen["command"] = command
        seen["cwd"] = cwd
        return SimpleNamespace(pid=4321, poll=lambda: None, kill=lambda: None)

    def fake_wait(process, socket_name=None, timeout=45.0, before_mtime_ns=None):
        seen["wait"] = (process.pid, socket_name, timeout, before_mtime_ns)
        return {"socket": "custom-socket", "pid": 4321, "version": "2.2.3"}

    class FakeFacade:
        def _say(self, message, file=None):
            seen["out"] = message

        def _spawn_detached(self, command, cwd):
            return fake_spawn(command, cwd)

    monkeypatch.setenv("OPENFOCUS_CONTROL_FILE", str(discovery))
    monkeypatch.setattr(ctl, "facade", lambda: FakeFacade())
    monkeypatch.setattr(native_gui, "find_native_gui_executable", lambda: native_exe)
    monkeypatch.setattr(native_gui, "wait_native_control", fake_wait)
    monkeypatch.chdir(tmp_path)

    assert ctl._run_gui(["--native-gui", "--control", "--socket", "custom-socket", image.name]) == ctl.EXIT_OK
    assert seen["command"] == [str(native_exe), "--control", "--socket", "custom-socket", str(image)]
    assert seen["wait"][1] == "custom-socket"
    payload = json.loads(seen["out"])
    assert payload == {
        "ready": True, "backend": "native", "socket": "custom-socket", "pid": 4321,
        "version": "2.2.3", "discovery": str(discovery),
    }


def test_openfocus_gui_native_control_socket_only_activates_channel(monkeypatch, tmp_path: Path):
    import core._cli.ctl as ctl

    native_exe = tmp_path / "openfocus-gui.exe"
    native_exe.write_bytes(b"gui")
    image = tmp_path / "stack.tif"
    image.write_bytes(b"tif")
    seen = {}

    class FakeFacade:
        def _say(self, message, file=None):
            seen["out"] = message

        def _spawn_detached(self, command, cwd):
            seen["command"] = command
            return SimpleNamespace(pid=4321, poll=lambda: None, kill=lambda: None)

    monkeypatch.setenv("OPENFOCUS_CONTROL_FILE", str(tmp_path / "control.json"))
    monkeypatch.setattr(ctl, "facade", lambda: FakeFacade())
    monkeypatch.setattr(native_gui, "find_native_gui_executable", lambda: native_exe)
    monkeypatch.setattr(native_gui, "wait_native_control",
                        lambda *args, **kwargs: {"socket": "only-socket", "pid": 4321, "version": "2.2.3"})
    monkeypatch.chdir(tmp_path)

    assert ctl._run_gui(["--native-gui", "--socket", "only-socket", image.name]) == ctl.EXIT_OK
    assert seen["command"] == [str(native_exe), "--socket", "only-socket", str(image)]
    assert json.loads(seen["out"])["ready"] is True
