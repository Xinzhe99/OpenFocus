"""Native Qt6 GUI launcher path resolution tests."""
from __future__ import annotations

from pathlib import Path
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
