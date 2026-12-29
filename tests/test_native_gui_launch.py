"""Native Qt6 GUI launcher path resolution tests."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import sys

import pytest

import core.native_gui as native_gui


def test_frozen_candidate_prefers_shared_runtime_bin(monkeypatch, tmp_path: Path):
    executable_name = native_gui.native_gui_executable_name()
    launcher = tmp_path / f"OpenFocus{Path(executable_name).suffix}"
    launcher.write_bytes(b"launcher")
    runtime = tmp_path / "_openfocus_runtime_v2.1.8"
    shared_exe = runtime / "PyQt6" / "Qt6" / "bin" / executable_name
    shared_exe.parent.mkdir(parents=True)
    shared_exe.write_bytes(b"gui")
    legacy_dir = tmp_path / "native-gui"
    legacy_dir.mkdir()
    legacy_exe = legacy_dir / executable_name
    legacy_exe.write_bytes(b"legacy")

    monkeypatch.delenv("OPENFOCUS_NATIVE_GUI", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(launcher))
    monkeypatch.setattr(sys, "_MEIPASS", str(runtime), raising=False)

    candidates = native_gui.native_gui_candidates()
    assert candidates[0] == shared_exe
    assert candidates[1] == legacy_exe
    assert native_gui.find_native_gui_executable() == shared_exe


def test_frozen_candidate_prefers_installed_native_gui_subdir(monkeypatch, tmp_path: Path):
    executable_name = native_gui.native_gui_executable_name()
    launcher = tmp_path / f"OpenFocus{Path(executable_name).suffix}"
    launcher.write_bytes(b"launcher")
    native_dir = tmp_path / "native-gui"
    native_dir.mkdir()
    native_exe = native_dir / executable_name
    native_exe.write_bytes(b"gui")

    monkeypatch.delenv("OPENFOCUS_NATIVE_GUI", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(launcher))

    candidates = native_gui.native_gui_candidates()
    assert candidates[0] == native_exe
    assert candidates[1] == tmp_path / executable_name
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


def test_native_gui_environment_sets_portable_data_dir(monkeypatch, tmp_path: Path):
    launcher = tmp_path / "OpenFocus.exe"
    launcher.write_bytes(b"launcher")
    marker = tmp_path / "OpenFocus.portable"
    marker.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(launcher))
    monkeypatch.delenv("OPENFOCUS_DATA_DIR", raising=False)

    env = native_gui.native_gui_environment()
    assert env is not None
    assert env["OPENFOCUS_DATA_DIR"] == str(tmp_path / "OpenFocusData")

    marker.unlink()
    assert native_gui.native_gui_environment() is None


def test_launch_native_gui_forwards_environment(monkeypatch, tmp_path: Path):
    native_exe = tmp_path / "openfocus-gui.exe"
    native_exe.write_bytes(b"gui")
    seen = {}

    def fake_run(command, check=False, env=None):
        seen["command"] = command
        seen["env"] = env
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(native_gui, "find_native_gui_executable", lambda: native_exe)
    monkeypatch.setattr(native_gui, "native_gui_environment", lambda: {"X": "1"})
    monkeypatch.setattr(native_gui.subprocess, "run", fake_run)

    assert native_gui.launch_native_gui(["--smoke", "a.tif"]) == 7
    assert seen["command"] == [str(native_exe), "--smoke", "a.tif"]
    assert seen["env"] == {"X": "1"}


def test_openfocus_gui_native_flag_forwards_portable_environment(monkeypatch, tmp_path: Path):
    import core._cli.ctl as ctl

    native_exe = tmp_path / "openfocus-gui.exe"
    native_exe.write_bytes(b"gui")
    image = tmp_path / "stack.tif"
    image.write_bytes(b"tif")
    seen = {}
    env = {"OPENFOCUS_DATA_DIR": str(tmp_path / "OpenFocusData")}

    class FakeFacade:
        def _say(self, message, file=None):
            seen["out"] = message

        def _spawn_detached(self, command, cwd, env=None):
            seen["command"] = command
            seen["cwd"] = cwd
            seen["env"] = env
            return SimpleNamespace(pid=4321)

    monkeypatch.setattr(ctl, "facade", lambda: FakeFacade())
    monkeypatch.setattr(native_gui, "find_native_gui_executable", lambda: native_exe)
    monkeypatch.setattr(native_gui, "native_gui_environment", lambda: env)
    monkeypatch.chdir(tmp_path)

    assert ctl._run_gui(["--native-gui", image.name]) == ctl.EXIT_OK
    assert seen["env"] == env
    assert seen["command"] == [str(native_exe), str(image)]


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


@pytest.mark.skipif(sys.platform != "win32", reason="Windows root launcher routing")
def test_frozen_root_launcher_routes_native_flags_before_python_shell():
    root = Path(__file__).resolve().parents[1]
    script = r'''
import json, multiprocessing, runpy, sys
import core.native_gui as native_gui
import core.windows_shell as windows_shell
mode = sys.argv[1]
args = json.loads(sys.argv[2])
main_path = json.loads(sys.argv[3])
if mode != "source":
    sys.frozen = True
    multiprocessing.freeze_support = lambda: None
calls = []
def missing(args):
    calls.append(["native", list(args)])
    raise FileNotFoundError("native gui missing")
native_gui.launch_native_gui = missing if mode == "missing" else (
    lambda args: calls.append(["native", list(args)]) or 7)
windows_shell.run_drop_target = lambda: calls.append(["python"])
sys.argv = ["OpenFocus.exe", *args]
try:
    runpy.run_path(main_path, run_name="__main__")
except SystemExit as exc:
    code = exc.code
else:
    code = None
print(json.dumps({"calls": calls, "code": code}))
'''
    cases = [
        ("exit", ["--shell-server"], [["native", ["--shell-server"]]], 7),
        ("missing", ["--shell-server"], [["native", ["--shell-server"]], ["python"]], 0),
        ("source", ["--shell-server"], [["python"]], 0),
        ("exit", ["--native-gui", "stack.tif"], [["native", ["stack.tif"]]], 7),
    ]
    for mode, argv, expected_calls, expected_code in cases:
        result = subprocess.run(
            [sys.executable, "-c", script, mode, json.dumps(argv), json.dumps(str(root / "main.py"))],
            cwd=root, capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {"calls": expected_calls, "code": expected_code}, (mode, argv)
