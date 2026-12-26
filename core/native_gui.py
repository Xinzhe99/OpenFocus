"""Launch the native Qt6 C++ desktop frontend from OpenFocus."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def native_gui_candidates() -> list[Path]:
    """Return candidate native GUI executable paths, highest priority first."""
    candidates: list[Path] = []
    env = os.environ.get("OPENFOCUS_NATIVE_GUI", "").strip()
    if env:
        candidates.append(Path(env))
    if getattr(sys, "frozen", False):
        frozen_root = Path(sys.executable).resolve().parent
        candidates.append(frozen_root / "native-gui" / "openfocus-gui.exe")
        candidates.append(frozen_root / "openfocus-gui.exe")
    root = Path(__file__).resolve().parent.parent
    candidates.extend([
        root / "build" / "native" / "openfocus-gui.exe",
        root / ".tmp" / "build-gui-gcc13" / "openfocus-gui.exe",
        root / ".tmp" / "build-gui" / "openfocus-gui.exe",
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
