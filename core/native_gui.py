"""Launch the native Qt6 C++ desktop frontend from OpenFocus."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


def native_gui_executable_name() -> str:
    """Return the installed native GUI executable filename for this platform."""
    return "openfocus-gui.exe" if sys.platform == "win32" else "openfocus-gui"


def _frozen_runtime_roots(frozen_root: Path) -> list[Path]:
    """Return frozen PyInstaller runtime roots that may hold the shared Qt runtime."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        runtime_root = Path(meipass)
        if runtime_root.is_dir():
            return [runtime_root]
    try:
        matches = sorted(
            (entry for entry in frozen_root.glob("_openfocus_runtime_*") if entry.is_dir()),
            key=lambda entry: entry.name,
        )
    except OSError:
        return []
    return matches


def native_gui_candidates() -> list[Path]:
    """Return candidate native GUI executable paths, highest priority first."""
    candidates: list[Path] = []
    env = os.environ.get("OPENFOCUS_NATIVE_GUI", "").strip()
    if env:
        candidates.append(Path(env))
    executable_name = native_gui_executable_name()
    if getattr(sys, "frozen", False):
        frozen_root = Path(sys.executable).resolve().parent
        # Frozen releases share the PyInstaller PyQt6/Qt6 runtime (bin DLLs and
        # plugins) instead of shipping a second windeployqt copy.
        for runtime_root in _frozen_runtime_roots(frozen_root):
            candidates.append(runtime_root / "PyQt6" / "Qt6" / "bin" / executable_name)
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


def native_gui_environment() -> dict[str, str] | None:
    """Environment overrides needed when the frozen GUI lives inside the runtime.

    The native executable looks for ``OpenFocus.portable`` beside its own
    directory or its parent. In the shared layout it sits several levels below
    the portable root, so pass the Python launcher's resolved portable data
    directory explicitly. Installed builds (no marker) need no overrides.
    """
    if not getattr(sys, "frozen", False):
        return None
    if os.environ.get("OPENFOCUS_DATA_DIR"):
        return None
    from utils.app_paths import is_portable_mode, portable_data_dir
    if not is_portable_mode():
        return None
    env = os.environ.copy()
    env["OPENFOCUS_DATA_DIR"] = portable_data_dir()
    return env


def launch_native_gui(args: list[str]) -> int:
    """Run the native GUI executable with forwarded args and return its exit code."""
    executable = find_native_gui_executable()
    return subprocess.run(
        [str(executable), *args], check=False, env=native_gui_environment()
    ).returncode


def wait_native_control(process, socket_name: str | None = None, timeout: float = 45.0,
                        before_mtime_ns: int | None = None) -> dict:
    """Wait for a native GUI control discovery file and verify it answers ping."""
    from core.control.client import request, require_ok
    from core.control.protocol import ControlError, discovery_path, read_discovery

    path = discovery_path()
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if process.poll() is not None and process.returncode != 0:
            raise ControlError(
                "internal", f"OpenFocus native GUI exited during startup ({process.returncode})",
                "Start it manually with `openfocus gui --native-gui` to see the error.")
        try:
            payload = read_discovery(path)
            matching = socket_name is None or payload["socket"] == socket_name
            fresh = before_mtime_ns is None or path.stat().st_mtime_ns != before_mtime_ns
            if matching and fresh:
                if require_ok(request("ping", discovery=payload, timeout=2)).get("pong"):
                    return payload
            elif matching and process.poll() == 0:
                try:
                    if require_ok(request("ping", discovery=payload, timeout=2)).get("pong"):
                        return payload
                except ControlError:
                    pass
        except (ControlError, OSError) as error:
            last_error = error
        time.sleep(0.1)
    hint = "Check that the native GUI started and its control socket is available."
    if last_error is not None and getattr(last_error, "message", None):
        hint = f"{last_error.message} {hint}"
    raise ControlError("internal", "Timed out waiting for native GUI control", hint)
