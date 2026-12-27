"""Shared application-data locations without GUI or third-party imports."""
import logging
import os
import sys
from pathlib import Path
from typing import Iterator

_PORTABLE_MARKER = "OpenFocus.portable"
_WINDOWS_PREVIEW_DIR = "OpenFocus Preview"


def _portable_base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_portable_mode() -> bool:
    """True when a writable portable install has a marker beside the executable."""
    try:
        base = _portable_base_dir()
        if os.path.isfile(os.path.join(base, _PORTABLE_MARKER)):
            data_dir = os.path.join(base, "OpenFocusData")
            os.makedirs(data_dir, exist_ok=True)
            probe = os.path.join(data_dir, ".write_test")
            try:
                with open(probe, "w") as f:
                    f.write("ok")
                os.remove(probe)
            except OSError:
                return False
            return True
    except Exception:
        logging.getLogger(f"openfocus.{__name__}").debug("portable mode probe failed", exc_info=True)
    return False


def portable_data_dir() -> str:
    """Directory holding portable user data (created on demand)."""
    d = os.path.join(_portable_base_dir(), "OpenFocusData")
    os.makedirs(d, exist_ok=True)
    return d


def _windows_roaming_data_dir() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "OpenFocus"


def shared_account_device_dir() -> Path | None:
    """Return the per-user Windows device root, independent of the session profile."""
    if sys.platform != "win32":
        return None
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "OpenFocus"


def legacy_windows_account_dirs(profile: Path, shared_dir: Path) -> Iterator[Path]:
    """Find the active, normal and preview profiles that may hold former IDs."""
    yield profile
    roaming = _windows_roaming_data_dir()
    if roaming != profile:
        yield roaming
    try:
        previews = sorted((shared_dir.parent / _WINDOWS_PREVIEW_DIR).iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return
    for preview in previews:
        candidate = preview / "profile"
        if candidate != profile:
            try:
                if candidate.is_dir():
                    yield candidate
            except OSError:
                continue


def user_data_dir() -> Path:
    """Application data root, with an explicit override for isolated processes."""
    if override := os.environ.get("OPENFOCUS_DATA_DIR"):
        return Path(override).expanduser().absolute()
    if is_portable_mode():
        return Path(portable_data_dir())
    if sys.platform == "win32":
        return _windows_roaming_data_dir()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "OpenFocus"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "OpenFocus"


def user_cache_dir() -> Path:
    """Per-user cache root for OpenFocus (data that may be deleted at any time)."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "OpenFocus"
    env_var, fallback = (
        ("LOCALAPPDATA", Path("AppData") / "Local")
        if sys.platform == "win32"
        else ("XDG_CACHE_HOME", Path(".cache"))
    )
    base = Path(os.environ.get(env_var) or "")
    if not base.is_absolute():
        base = Path.home() / fallback
    return base / "OpenFocus"


def _is_project_root(base_path: str) -> bool:
    if os.path.exists(os.path.join(base_path, "OpenFocus.spec")):
        return True
    if os.path.exists(os.path.join(base_path, "main.py")) and any(
        os.path.isdir(os.path.join(base_path, d)) for d in ("utils", "core", "ui", "dialogs")
    ):
        return True
    if os.path.exists(os.path.join(base_path, ".git")) and any(
        os.path.exists(os.path.join(base_path, f)) for f in ("main.py", "README.md", "AGENTS.md")
    ):
        return True
    return os.path.exists(os.path.join(base_path, "README.md"))


_RESOURCE_BASE_CACHE: tuple[tuple[bool, str | None, str], str] | None = None


def _resource_base() -> str:
    """Resolve the resource root once per process/configuration."""
    global _RESOURCE_BASE_CACHE
    frozen = bool(getattr(sys, "frozen", False))
    meipass = getattr(sys, "_MEIPASS", None)
    if frozen and meipass is not None:
        return str(meipass)
    key = (frozen, meipass if isinstance(meipass, str) else None, __file__)
    if _RESOURCE_BASE_CACHE is not None and _RESOURCE_BASE_CACHE[0] == key:
        return _RESOURCE_BASE_CACHE[1]
    original_base = base_path = os.path.dirname(os.path.abspath(__file__))
    while not _is_project_root(base_path):
        parent = os.path.dirname(base_path)
        if parent == base_path:
            base_path = original_base
            break
        base_path = parent
    _RESOURCE_BASE_CACHE = (key, base_path)
    return base_path


def resource_path(*relative_parts: str) -> str:
    """Get the absolute path for resources, compatible with PyInstaller."""
    return os.path.normpath(os.path.join(_resource_base(), *relative_parts))
