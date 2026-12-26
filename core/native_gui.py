"""Launch the native Qt6 C++ desktop frontend from OpenFocus."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def native_gui_executable_name() -> str:
    """Return the installed native GUI executable filename for this platform."""
    return "openfocus-gui.exe" if sys.platform == "win32" else "openfocus-gui"


def native_gui_candidates() -> list[Path]:
    """Return candidate native GUI executable paths, highest priority first."""
    candidates: list[Path] = []
    env = os.environ.get("OPENFOCUS_NATIVE_GUI", "").strip()
    if env:
        candidates.append(Path(env))
    executable_name = native_gui_executable_name()
    if getattr(sys, "frozen", False):
        frozen_root = Path(sys.executable).resolve().parent
        candidates.append(frozen_root / "native-gui" / executable_name)
        candidates.append(frozen_root / executable_name)
    root = Path(__file__).resolve().parent.parent
    candidates.extend([
        root / "build" / "native" / executable_name,
        root / "build" / "native-gui" / executable_name,
        root / ".tmp" / "build-gui-gcc13" / executable_name,
        root / ".tmp" / "build-gui" / executable_name,
    ])
    return candidates


def find_native_gui_executable() -> Path:
    """Resolve the first existing native GUI executable, or raise with candidates."""
    candidates = native_gui_candidates()
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Native GUI executable not found. Checked: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def launch_native_gui(args: list[str]) -> int:
    """Run the native GUI executable with forwarded args and return its exit code."""
    executable = find_native_gui_executable()
    return subprocess.run([str(executable), *args], check=False).returncode
