"""Cross-platform writable Gallery directories, 100 MB disk LRU cache, and static blur cache."""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple
from utils.logging_setup import get_logger

if TYPE_CHECKING:
    import numpy as np

_logger = get_logger(__name__)

GALLERY_CACHE_DIR_KEY = "gallery/cache_dir"
GALLERY_DOWNLOAD_DIR_KEY = "gallery/download_dir"
DEFAULT_CACHE_MAX_BYTES = 100 * 1024 * 1024
DEFAULT_BLUR_MAX_ENTRIES = 32
DEFAULT_BLUR_MAX_BYTES = 64 * 1024 * 1024

_APP_NAME = "OpenFocus"
_CACHE_SUBDIR = "gallery_cache"
_DOWNLOAD_SUBDIR = "OpenFocus Gallery"
_ENTRY_PREFIX = "openfocus-gallery-"
_ENTRY_SUFFIX = ".bin"
_TMP_PREFIX = ".openfocus-cache-"
_ENTRY_NAME = re.compile(rf"{re.escape(_ENTRY_PREFIX)}[0-9a-f]{{64}}{re.escape(_ENTRY_SUFFIX)}")

_standard_location_resolver: Optional[Callable[[str], Optional[Path]]] = None


def register_standard_location_resolver(resolver: Optional[Callable[[str], Optional[Path]]]) -> None:
    """Register a desktop standard-location resolver (e.g. Qt QStandardPaths)."""
    global _standard_location_resolver
    _standard_location_resolver = resolver


def _qt_standard_location(name: str) -> Optional[Path]:
    """Query the registered desktop standard-location resolver when present."""
    resolver = _standard_location_resolver
    if resolver is None:
        from core import _runtime_hooks
        resolver = _runtime_hooks.get_standard_location_resolver()
    if resolver is None:
        return None
    try:
        return resolver(name)
    except (AttributeError, RuntimeError, OSError, TypeError, ValueError):
        return None

def _install_root_paths() -> tuple[Path, ...]:
    roots = []
    try:
        roots.append(Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
                     else Path(__file__).resolve().parent.parent)
    except OSError:
        pass
    for env_key in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        if (val := os.environ.get(env_key)):
            try:
                roots.append(Path(val).resolve())
            except OSError:
                pass
    return tuple(roots)

def _is_within_install_dir(candidate: Path) -> bool:
    return any(candidate.is_relative_to(root) for root in _install_root_paths())

def _validated_gallery_dir(candidate: Path) -> Path:
    try:
        resolved = candidate.expanduser().resolve()
    except RuntimeError as exc:
        raise OSError(f"Cannot resolve Gallery directory: {candidate}") from exc
    if _is_within_install_dir(resolved):
        raise PermissionError(f"Gallery directory is inside the installation: {candidate}")
    return resolved

def _first_qt_dir(locations: tuple[str, ...], build_path: Callable[[Path], Path]) -> Optional[Path]:
    for loc_name in locations:
        if (base := _qt_standard_location(loc_name)) is not None:
            try:
                return _validated_gallery_dir(build_path(base))
            except OSError:
                continue
    return None

def default_gallery_cache_dir() -> Path:
    """Return the cross-platform user-writable default Gallery cache directory."""
    qt_dir = _first_qt_dir(
        ("CacheLocation", "AppDataLocation", "GenericCacheLocation"),
        lambda base: (base / _CACHE_SUBDIR if _APP_NAME.lower() in [p.lower() for p in base.parts[-2:]]
                      else base / _APP_NAME / _CACHE_SUBDIR))
    if qt_dir is not None:
        return qt_dir
    if sys.platform == "win32":
        home_cache, configured = Path("AppData") / "Local", os.environ.get("LOCALAPPDATA")
        subdir = Path(_APP_NAME) / "cache" / _CACHE_SUBDIR
    else:
        home_cache = Path("Library") / "Caches" if sys.platform == "darwin" else Path(".cache")
        configured = None if sys.platform == "darwin" else os.environ.get("XDG_CACHE_HOME")
        subdir = Path(_APP_NAME) / _CACHE_SUBDIR
    if configured:
        try:
            return _validated_gallery_dir(Path(configured) / subdir)
        except OSError:
            pass
    return _validated_gallery_dir(Path.home() / home_cache / subdir)

def default_gallery_download_dir() -> Path:
    """Return the cross-platform user-writable default Gallery download directory."""
    qt_dir = _first_qt_dir(("PicturesLocation", "DownloadLocation"), lambda base: base / _DOWNLOAD_SUBDIR)
    return qt_dir if qt_dir is not None else _validated_gallery_dir(Path.home() / "Pictures" / _DOWNLOAD_SUBDIR)

def _unlink_quiet(path: Path | str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass

def _read_setting_str(settings: Any, key: str) -> str:
    if settings is None:
        try:
            from utils.settings_store import get_settings
            settings = get_settings()
        except Exception:
            _logger.debug('Gallery settings store unavailable', exc_info=True)
            return ""
    try:
        raw = settings.get(key, "") if isinstance(settings, dict) else settings.value(key, "")
    except Exception:
        _logger.debug('Gallery setting lookup failed', exc_info=True)
        return ""
    return str(raw).strip() if raw is not None else ""

def _write_setting_str(settings: Any, key: str, value: str) -> None:
    if settings is None:
        from utils.settings_store import get_settings
        settings = get_settings()
    if isinstance(settings, dict):
        settings[key] = value
    else:
        settings.setValue(key, value)
        try:
            settings.sync()
        except (AttributeError, RuntimeError, OSError):
            pass

def _resolve_gallery_dir(settings: Any, key: str, default: Callable[[], Path], create: bool) -> Path:
    if (override := _read_setting_str(settings, key)):
        try:
            target = _validated_gallery_dir(Path(override))
            if create:
                target.mkdir(parents=True, exist_ok=True)
            return target
        except OSError:
            pass
    target = default()
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target

def resolve_gallery_cache_dir(settings: Any = None, *, create: bool = True) -> Path:
    """Resolve the active Gallery disk cache directory, honoring settings overrides."""
    return _resolve_gallery_dir(settings, GALLERY_CACHE_DIR_KEY, default_gallery_cache_dir, create)

def resolve_gallery_download_dir(settings: Any = None, *, create: bool = True) -> Path:
    """Resolve the active Gallery download directory, honoring settings overrides."""
    return _resolve_gallery_dir(settings, GALLERY_DOWNLOAD_DIR_KEY, default_gallery_download_dir, create)

def set_gallery_cache_dir(path: Optional[str | os.PathLike], settings: Any = None) -> None:
    """Persist or clear the user override for ``gallery/cache_dir``."""
    _write_setting_str(settings, GALLERY_CACHE_DIR_KEY, str(_validated_gallery_dir(Path(path))) if path else "")

def set_gallery_download_dir(path: Optional[str | os.PathLike], settings: Any = None) -> None:
    """Persist or clear the user override for ``gallery/download_dir``."""
    _write_setting_str(settings, GALLERY_DOWNLOAD_DIR_KEY, str(_validated_gallery_dir(Path(path))) if path else "")

class GalleryDiskCache:
    """Bounded on-disk LRU cache for Gallery thumbnails, media, and payloads."""

    def __init__(self, cache_dir: Optional[str | os.PathLike] = None, *,
                 max_bytes: int = DEFAULT_CACHE_MAX_BYTES, settings: Any = None):
        self.cache_dir = (resolve_gallery_cache_dir(settings=settings, create=False)
                          if cache_dir is None else _validated_gallery_dir(Path(cache_dir)))
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.RLock()
        self._last_touch_ns = 0
        self._dir_ensured = False
        self._index: Optional[dict[str, Tuple[int, int]]] = None
        self._total_bytes = 0

    def _entry_path(self, key: str) -> Path:
        import hashlib
        return self.cache_dir / f"{_ENTRY_PREFIX}{hashlib.sha256(str(key).encode('utf-8')).hexdigest()}{_ENTRY_SUFFIX}"

    def _ensure_index_locked(self) -> dict[str, Tuple[int, int]]:
        if self._index is None:
            index = {name: (mtime_ns, size) for mtime_ns, name, size, _ in self._iter_entries()}
            self._index = index
            self._total_bytes = sum(size for _, size in index.values())
        return self._index

    def warm_index(self) -> None:
        """Populate the in-memory size/mtime index off the GUI thread."""
        with self._lock:
            self._ensure_index_locked()

    def _touch(self, path: Path) -> int:
        now_ns = max(time.time_ns(), self._last_touch_ns + 1_000_000)
        self._last_touch_ns = now_ns
        try:
            os.utime(path, ns=(now_ns, now_ns))
        except OSError:
            pass
        if self._index is not None and path.name in self._index:
            self._index[path.name] = (now_ns, self._index[path.name][1])
        return now_ns

    def _iter_entries(self) -> list[Tuple[int, str, int, Path]]:
        entries = []
        try:
            with os.scandir(self.cache_dir) as it:
                for entry in it:
                    if _ENTRY_NAME.fullmatch(entry.name) is None:
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if entry.is_file(follow_symlinks=False):
                        entries.append((st.st_mtime_ns, entry.name, int(st.st_size), Path(entry.path)))
        except OSError:
            return []
        return entries

    def _drop_from_index_locked(self, name: str) -> None:
        if self._index is not None and (old := self._index.pop(name, None)) is not None:
            self._total_bytes = max(0, self._total_bytes - old[1])

    def _existing_entry_locked(self, key: str) -> Optional[Path]:
        path = self._entry_path(key)
        if self._index is not None and path.name not in self._index:
            return None
        if path.is_symlink() or not path.is_file():
            self._drop_from_index_locked(path.name)
            return None
        return path

    def peek_path(self, key: str) -> Optional[Path]:
        """Return the cached file path if present without touching mtime."""
        with self._lock:
            return self._existing_entry_locked(key)

    def contains(self, key: str) -> bool:
        return self.peek_path(key) is not None

    def get(self, key: str) -> Optional[bytes]:
        with self._lock:
            if (path := self._existing_entry_locked(key)) is None:
                return None
            try:
                data = path.read_bytes()
            except OSError:
                if not path.is_file():
                    self._drop_from_index_locked(path.name)
                return None
            self._touch(path)
            return data

    def get_path(self, key: str) -> Optional[Path]:
        """Return the cached file path if present, updating LRU recency."""
        with self._lock:
            if (path := self._existing_entry_locked(key)) is not None:
                self._touch(path)
            return path

    def put(self, key: str, data: bytes | bytearray | memoryview) -> Optional[Path]:
        import tempfile
        payload = bytes(data)
        with self._lock:
            index, target = self._ensure_index_locked(), self._entry_path(key)
            if self.max_bytes <= 0 or len(payload) > self.max_bytes:
                if target.is_file():
                    _unlink_quiet(target)
                self._drop_from_index_locked(target.name)
                return None
            if not self._dir_ensured or not self.cache_dir.is_dir():
                _validated_gallery_dir(self.cache_dir).mkdir(parents=True, exist_ok=True)
                self._dir_ensured = True
            tmp_path: Optional[str] = None
            try:
                fd, tmp_path = tempfile.mkstemp(prefix=_TMP_PREFIX, suffix=".tmp", dir=str(self.cache_dir))
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                os.replace(tmp_path, target)
                tmp_path = None
                mtime_ns = self._touch(target)
                self._drop_from_index_locked(target.name)
                index[target.name] = (mtime_ns, len(payload))
                self._total_bytes += len(payload)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    _unlink_quiet(tmp_path)
            self._evict_locked(protected_name=target.name)
            return target

    def delete(self, key: str) -> bool:
        with self._lock:
            path = self._entry_path(key)
            try:
                path.unlink()
                self._drop_from_index_locked(path.name)
                return True
            except FileNotFoundError:
                self._drop_from_index_locked(path.name)
                return False
            except OSError:
                return False

    def usage_bytes(self) -> int:
        with self._lock:
            self._ensure_index_locked()
            return self._total_bytes

    def _evict_locked(self, *, protected_name: Optional[str] = None) -> tuple[int, int]:
        index = self._ensure_index_locked()
        if self._total_bytes <= self.max_bytes:
            return 0, 0
        ordered = sorted(((mt, name, sz) for name, (mt, sz) in index.items()), key=lambda item: (item[0], item[1]))
        removed = freed = 0
        for _mtime, name, size in ordered:
            if self._total_bytes <= self.max_bytes:
                break
            if protected_name is not None and name == protected_name:
                continue
            try:
                (self.cache_dir / name).unlink()
            except FileNotFoundError:
                pass
            except OSError:
                continue
            index.pop(name, None)
            self._total_bytes = max(0, self._total_bytes - size)
            removed += 1
            freed += size
        return removed, freed

    def evict(self) -> tuple[int, int]:
        """Evict least-recently-used entries until disk usage fits ``max_bytes``."""
        with self._lock:
            return self._evict_locked()

    def clear(self) -> tuple[int, int]:
        """Remove all cached entries and return ``(files_removed, bytes_freed)``."""
        with self._lock:
            removed = freed = 0
            for _mtime, _name, size, path in self._iter_entries():
                try:
                    path.unlink()
                except OSError:
                    continue
                removed += 1
                freed += size
            self._index, self._total_bytes = {}, 0
            return removed, freed

def compute_static_blur_backdrop(
    image: np.ndarray, width: int, height: int, *, blur_sigma: float = 24.0, darken: float = 0.55,
) -> np.ndarray:
    """Compute a static aspect-fill blurred backdrop for portrait/mismatched frames."""
    import cv2
    import numpy as np
    target_w, target_h = max(1, int(width)), max(1, int(height))
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        from utils.image_utils import to_display_uint8
        arr = to_display_uint8(arr)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    src_h, src_w = arr.shape[:2]
    target_ratio = target_w / float(target_h)
    if src_w / float(src_h) > target_ratio:
        crop_w = max(1, int(round(src_h * target_ratio)))
        cropped = arr[:, (x0 := max(0, (src_w - crop_w) // 2)):x0 + crop_w]
    else:
        crop_h = max(1, int(round(src_w / target_ratio)))
        cropped = arr[(y0 := max(0, (src_h - crop_h) // 2)):y0 + crop_h, :]
    scale = min(1.0, 192 / float(max(target_w, target_h)))
    pw, ph = max(1, int(round(target_w * scale))), max(1, int(round(target_h * scale)))
    scaled_sigma = max(1.0, float(blur_sigma) * scale)
    blurred = cv2.GaussianBlur(cv2.resize(cropped, (pw, ph), interpolation=cv2.INTER_AREA),
                               (0, 0), sigmaX=scaled_sigma, sigmaY=scaled_sigma)
    if darken < 1.0:
        blurred = np.clip(np.rint(blurred.astype(np.float32) * max(0.0, min(1.0, float(darken)))),
                          0, 255).astype(np.uint8)
    if (pw, ph) == (target_w, target_h):
        return np.ascontiguousarray(blurred)
    return np.ascontiguousarray(cv2.resize(blurred, (target_w, target_h), interpolation=cv2.INTER_LINEAR))

class StaticBlurCache:
    """Bounded in-memory LRU cache of precomputed blurred background frames."""

    def __init__(self, *, max_entries: int = DEFAULT_BLUR_MAX_ENTRIES,
                 max_bytes: Optional[int] = DEFAULT_BLUR_MAX_BYTES):
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self._items: OrderedDict[Tuple[str, int, int], np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()
        self.hits = self.misses = 0

    @staticmethod
    def _make_key(work_id: str, width: int, height: int) -> Tuple[str, int, int]:
        return (str(work_id), int(width), int(height))

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def usage_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def contains(self, work_id: str, width: int, height: int) -> bool:
        with self._lock:
            return self._make_key(work_id, width, height) in self._items

    def get(self, work_id: str, width: int, height: int) -> Optional[np.ndarray]:
        key = self._make_key(work_id, width, height)
        with self._lock:
            if (frame := self._items.get(key)) is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return frame

    def put(self, work_id: str, width: int, height: int, frame: np.ndarray) -> np.ndarray:
        import numpy as np
        key, arr = self._make_key(work_id, width, height), np.ascontiguousarray(frame)
        with self._lock:
            if (old := self._items.pop(key, None)) is not None:
                self._bytes -= old.nbytes
            if self.max_bytes is not None and arr.nbytes > self.max_bytes:
                return arr
            self._items[key] = arr
            self._bytes += arr.nbytes
            while len(self._items) > self.max_entries or (
                self.max_bytes is not None and self._bytes > self.max_bytes and len(self._items) > 1
            ):
                self._bytes -= self._items.popitem(last=False)[1].nbytes
            return arr

    def get_or_compute(
        self, work_id: str, source_image: np.ndarray, width: int, height: int, *,
        blur_sigma: float = 24.0, darken: float = 0.55,
        compute_fn: Optional[Callable[[np.ndarray, int, int], np.ndarray]] = None,
    ) -> np.ndarray:
        if (cached := self.get(work_id, width, height)) is not None:
            return cached
        blurred = (compute_fn(source_image, int(width), int(height)) if compute_fn is not None
                   else compute_static_blur_backdrop(source_image, width, height,
                                                     blur_sigma=blur_sigma, darken=darken))
        return self.put(work_id, width, height, blurred)

    def invalidate(self, work_id: str) -> int:
        target = str(work_id)
        with self._lock:
            to_remove = [k for k in self._items if k[0] == target]
            for key in to_remove:
                self._bytes -= self._items.pop(key).nbytes
            return len(to_remove)

    def clear(self) -> int:
        with self._lock:
            count = len(self._items)
            self._items.clear()
            self._bytes = 0
            return count
