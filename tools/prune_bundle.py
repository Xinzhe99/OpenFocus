"""Deterministic post-PyInstaller bundle pruner for OpenFocus release builds.

Usage::

    python tools/prune_bundle.py <bundle_dir> --platform {windows,macos,linux} [--dry-run]

``<bundle_dir>`` is the frozen payload root holding the collected third-party
packages (the ``sys._MEIPASS`` equivalent): ``dist/OpenFocus/_openfocus_runtime_*``
on Windows, ``dist/OpenFocus/_internal`` on Linux, or the ``OpenFocus.app``
bundle on macOS -- the walk is recursive, so the exact location of a package
inside the bundle does not matter.

Every rule below was verified empirically against the OpenFocus runtime
surface (native C++17 kernels, NumPy, OpenCV, imageio, onnxruntime,
pyopencl, tifffile, rawpy, pillow-heif, and the PyQt6 widget code paths)
before being added, so pruning never breaks
``tools/verify_frozen_resources.py`` or ``tools/frozen_cli_smoke.py``:

* OpenFocus is a pure QWidget/QPainter application. No QML, Quick, Sql,
  OpenGL, Pdf, PrintSupport, Multimedia, Sensors, Positioning, Bluetooth,
  WebSockets, Xml, Help, RemoteObjects, StateMachine, Nfc or SerialPort
  module is ever imported, so their Qt libraries, PyQt6 bindings and plugin
  categories are dead weight. ``PyQt6.QtTest`` IS used by
  ``ui/control_surface.py`` and ``PyQt6.QtDBus`` by the Linux
  xdg-desktop-portal folder picker (``utils/file_dialogs.py``), so QtTest
  is always kept, QtDBus is kept on Linux (xdg-desktop-portal) and macOS
  (linked at load time by ``QtGui.framework`` via ``@rpath/QtDBus``), and
  pruned on Windows.
* Qt translation catalogs are kept only for the core/widget catalog prefixes
  ``qt_*.qm`` and ``qtbase_*.qm`` in the languages OpenFocus ships (its 12
  locales plus the regional Qt variants ``zh_CN``/``zh_TW``/``pt_BR`` and any
  other ``pt``/``zh`` variant); catalogs for unused Qt modules
  (``qt_help_*``, ``qtwebsockets_*``, ``qtdeclarative_*``, ``qtmultimedia_*``,
  and similar) are always pruned.
* ``scipy``, ``dtcwt``, ``six``, ``numba``, and ``llvmlite`` are excluded
  from every PyInstaller build: the runtime surface is pure C++17/NumPy.
  Any stray package tree or ``.dist-info`` metadata directory that an
  analysis hook drags back in is pruned as ``scipy-subpackages`` or
  ``numba-runtime``. With ``scipy`` and ``dtcwt`` removed, ``pdb``,
  ``pydoc``, ``unittest``, ``numpy.f2py``, ``numpy.testing``, ``yaml``,
  and ``pyreadline3`` are also excluded at build time.
* pyopencl's ``.cl`` kernels ``#include`` their ``.h`` headers when the
  OpenCL driver compiles them, stray-source pruning never enters a pyopencl
  directory, and ``packaging/runtime_resources.json`` includes plus
  LICENSE/NOTICE/COPYING files always survive.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "packaging" / "runtime_resources.json"

PLATFORMS = ("windows", "macos", "linux")

# Summary categories in stable print order.
CATEGORIES = (
    "windows-only",
    "qt-translations",
    "qt-unused-modules",
    "scipy-subpackages",
    "numba-runtime",
    "imagecodecs-unused",
    "stray-dev-files",
)

# Exact lowercased basenames removed on Windows only.
WINDOWS_ONLY_REMOVALS = frozenset({
    "opengl32sw.dll",        # software OpenGL rasterizer; no OpenGL widgets ship
    "d3dcompiler_47.dll",    # Direct3D shader compiler; pure QWidget/QPainter app
    "qt6dbus.dll",           # QtDBus serves the Linux portal picker only
    "qtdbus.pyd",            # PyQt6.QtDBus binding, same reason
    "qicns.dll",             # Apple icon image format plugin
    "qtuiotouchplugin.dll",  # the qwindows platform plugin handles pointer input
    "onnxruntime.dll",       # unused standalone DLL; pybind11_state embeds/loads DirectML directly
})

# Lowercased locale codes of the languages OpenFocus ships. A translation
# catalog is kept when its trailing locale token (or language_region token)
# is listed; regional variants of a shipped language survive with it.
SUPPORTED_QM_LOCALES = frozenset({
    "en", "zh", "zh_cn", "zh_tw", "de", "fr", "es", "ja", "ko",
    "ru", "pt", "pt_br", "it", "nl", "pl",
})

# Lowercased catalog prefixes whose Qt translations OpenFocus loads. The app
# is pure QWidget/QPainter, so only the qt/qtbase core and widget catalogs are
# used; catalogs such as qt_help_* or qtwebsockets_* are dead weight.
SUPPORTED_QM_PREFIXES = frozenset({"qt", "qtbase"})

# Lowercased basename prefixes of Qt libraries and PyQt6 bindings for modules
# OpenFocus never imports. A leading "lib" and any version/extension suffix
# are ignored when matching: Qt6Qml.dll, libQt6Qml.so.6.8, Qt6Qml.dylib and
# QtQml.cpython-312-x86_64-linux-gnu.so all resolve to a pruned stem.
QT_UNUSED_MODULE_PREFIXES = (
    "qt6qml", "qt6quick", "qt6sql", "qt6opengl", "qt6pdf",
    "qt6printsupport", "qt6multimedia", "qt6sensors", "qt6positioning",
    "qtqml", "qtquick", "qtsql", "qtopengl", "qtpdf",
    "qtprintsupport", "qtmultimedia", "qtsensors", "qtpositioning",
    "qt6shadertools", "qtshadertools", "qt6designer", "qtdesigner",
    "qt6quick3d", "qtquick3d", "qt6virtualkeyboard", "qtvirtualkeyboard",
    "qt6spatialaudio", "qtspatialaudio", "qt6texttospeech", "qttexttospeech",
    "qt6labs", "qtlabs",
    "qt6bluetooth", "qtbluetooth", "qt6websockets", "qtwebsockets",
    "qt6xml", "qtxml", "qt6help", "qthelp",
    "qt6remoteobjects", "qtremoteobjects", "qt6statemachine", "qtstatemachine",
    "qt6nfc", "qtnfc", "qt6serialport", "qtserialport",
    "qt6dbus", "qtdbus",
)

# Lowercased basename prefixes of the FFmpeg shared libraries that ride along
# inside the Qt6/PyQt6 package trees; OpenFocus imports none of them.
QT_UNUSED_FFMPEG_PREFIXES = ("avcodec", "avformat", "avutil", "swresample", "swscale")

# Plugin category directories (direct children of a "plugins" directory) that
# belong to the unused modules above; their whole tree is dead weight.
QT_UNUSED_PLUGIN_CATEGORIES = frozenset({
    "multimedia", "position", "sensors", "sqldrivers",
    "qmllint", "qmlls", "qmltooling",
    "sceneparsers", "assetimporters", "renderers", "texttospeech",
    "geometryloaders", "webview", "scxmldatamodel", "help",
    "canbus", "designer",
})

# Unused Qt imageformat plugin stems removed everywhere (plus qicns off macOS).
# GIF/PDF export does not go through Qt imageformats, and OpenFocus never loads
# TGA/WBMP or foreign icon formats through QImage.
QT_UNUSED_IMAGEFORMAT_PREFIXES = ("qpdf", "qtga", "qwbmp", "qgif")

# Lowercased basename prefixes that are never pruned: the platform plugins
# CI smoke tests need (offscreen/xcb/wayland/cocoa/windows), the image
# formats, icon engine, TLS backends and widget styles the widget stack uses,
# and the Qt core libraries the app imports.
PROTECTED_NAME_PREFIXES = (
    "qoffscreen", "qwindows", "qcocoa", "qxcb", "qwayland",
    "qsvgicon", "qjpeg", "qtiff", "qwebp", "qico",
    "qschannelbackend", "qopensslbackend", "qcertonlybackend",
    "qt6core", "qtcore", "qt6gui", "qtgui", "qt6widgets", "qtwidgets",
    "qt6network", "qt6svg", "qtsvg", "qt6test", "qttest",
)

# Unused third-party scientific packages replaced by native C++17 / NumPy
# modules. Excluded at PyInstaller build time; also pruned here if any hook
# or environment package pulls them into a frozen tree.
SCIPY_RUNTIME_DIRS = frozenset({"scipy", "scipy.libs", "dtcwt"})
SCIPY_RUNTIME_DIST_INFO_PREFIXES = ("scipy-", "dtcwt-")
SCIPY_PRUNE_PACKAGES = frozenset({
    "stats", "interpolate", "integrate", "signal", "cluster",
    "odr", "datasets", "io", "misc", "fftpack", "differentiate",
})

# numba/llvmlite package directories and the dist-info metadata directories
# that may accompany them. Both are build-time PyInstaller exclusions; the
# pruner removes them at any depth in case an analysis hook pulls them in.
NUMBA_RUNTIME_DIRS = frozenset({"numba", "llvmlite"})
NUMBA_RUNTIME_DIST_INFO_PREFIXES = ("numba-", "llvmlite-")

# Underscore-prefixed codec extension modules inside the imagecodecs package
# whose formats OpenFocus never decodes or encodes; the package's plain
# modules stay so the runtime-surface codecs keep working.
IMAGECODECS_PRUNE_STEMS = frozenset({
    "_avif", "_jpegxl", "_openzl", "_sz3", "_blosc", "_blosc2", "_exr",
    "_ultrahdr", "_pcodec", "_brotli", "_zfp", "_snappy", "_meshopt",
    "_jetraw", "_lzfse", "_brunsli", "_qoi", "_sperr", "_bcn", "_apng",
    "_gif", "_heif", "_jxr", "_jpegxr", "_lerc", "_lz4", "_lz4h5", "_lzo",
    "_rcomp", "_rgbe", "_zopfli", "_aec", "_dicoms", "_mozjpeg", "_nvjpeg",
    "_nvjpeg2k", "_pixarlog", "_quantize", "_czi",
    "_tiff", "_htj2k", "_jpegli", "_isal", "_jpegls", "_wavpack", "_lzham",
    "_zlibng", "_cfitsio", "_bz2", "_szip", "_wic", "_ljpeg", "_pglz",
    "_bmp", "_tga", "_jpegxs", "_pcx", "_jpegsof3", "_bitshuffle", "_lzf",
    "_h5checksum",
})

# Optional Pillow codec extensions guarded by try/except ImportError upstream
# (PIL.AvifImagePlugin sets SUPPORTED = False when _avif is absent).
PIL_PRUNE_STEMS = frozenset({"_avif"})

# Source/debug leftovers no runtime code path can load.
STRAY_DEV_SUFFIXES = (".pdb", ".a", ".lib", ".h", ".hpp", ".pxd", ".pyx", ".c", ".cpp", ".pyi")

# Path components whose trees hold runtime resources, never stray sources.
PROTECTED_PATH_COMPONENTS = frozenset({"pyopencl"})

# Lowercased basename prefixes of license texts that must always survive.
PROTECTED_BASENAME_PREFIXES = ("license", "notice", "copying")

_GLOB_CACHE: dict[str, re.Pattern[str]] = {}


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Compile one manifest include glob (fnmatch style, ``**`` spans dirs)."""
    cached = _GLOB_CACHE.get(pattern)
    if cached is not None:
        return cached
    out = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**", index):
            index += 2
            if pattern.startswith("/", index):
                index += 1
                out.append("(?:.*/)?")
            else:
                out.append(".*")
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    compiled = re.compile("".join(out))
    _GLOB_CACHE[pattern] = compiled
    return compiled


def include_glob_matches(posix_path: str, patterns) -> bool:
    """True when ``posix_path`` matches any manifest include glob."""
    return any(_glob_regex(pattern).fullmatch(posix_path) for pattern in patterns)


def _manifest_include_patterns() -> tuple[str, ...]:
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    return tuple(manifest.get("include", ()))


def _library_stem(name: str) -> str:
    """Lowercased module stem of a library/binding filename.

    ``libQt6Qml.so.6.8`` -> ``qt6qml``, ``QtQml.pyd`` -> ``qtml``,
    ``Qt6Core.dll`` -> ``qt6core``.
    """
    head = name.split(".", 1)[0]
    if head[:3].lower() == "lib":
        head = head[3:]
    return head.lower()


def _stem_protected(stem: str, platform: str) -> bool:
    prefixes = PROTECTED_NAME_PREFIXES
    if platform in ("linux", "macos"):
        # Linux needs QtDBus for xdg-desktop-portal; macOS QtGui.framework links @rpath/QtDBus.
        prefixes += ("qt6dbus", "qtdbus")
    return stem.startswith(prefixes)


def _is_scipy_runtime_dir(name: str) -> bool:
    """True for a scipy/dtcwt package, shared-libs, or dist-info directory."""
    lower = name.lower()
    if lower in SCIPY_RUNTIME_DIRS:
        return True
    return (lower.endswith(".dist-info")
            and lower.startswith(SCIPY_RUNTIME_DIST_INFO_PREFIXES))


def _is_numba_runtime_dir(name: str) -> bool:
    """True for a numba/llvmlite package or dist-info directory basename."""
    lower = name.lower()
    if lower in NUMBA_RUNTIME_DIRS:
        return True
    return (lower.endswith(".dist-info")
            and lower.startswith(NUMBA_RUNTIME_DIST_INFO_PREFIXES))


def _qm_locale_supported(name: str) -> bool:
    """True when a ``*.qm`` catalog is a shipped qt/qtbase translation."""
    segments = name[:-3].split("_")
    if len(segments) < 2:
        # No locale token at all: cannot classify, keep conservatively.
        return True
    for locale_len in (2, 1):
        if len(segments) <= locale_len:
            continue
        prefix = "_".join(segments[:-locale_len]).lower()
        if prefix not in SUPPORTED_QM_PREFIXES:
            continue
        locale_segments = segments[-locale_len:]
        locale = "_".join(locale_segments).lower()
        if locale in SUPPORTED_QM_LOCALES:
            return True
        if locale_len == 2 and locale_segments[0].lower() in SUPPORTED_QM_LOCALES:
            return True
    return False


def _is_stray_dev_file(name: str, relative: Path, patterns) -> bool:
    lower = name.lower()
    if not lower.endswith(STRAY_DEV_SUFFIXES):
        return False
    if any(part in PROTECTED_PATH_COMPONENTS for part in relative.parts[:-1]):
        return False
    if lower.split(".", 1)[0].startswith(PROTECTED_BASENAME_PREFIXES):
        return False
    return not include_glob_matches(relative.as_posix(), patterns)


def _size(path: Path) -> int:
    try:
        return path.lstat().st_size
    except OSError:
        return 0


def collect_removals(root: Path, platform: str):
    """Classify every prunable file under ``root``.

    Returns ``(removals, subtree_dirs)``: ``removals`` is a list of
    ``(path, category, size_bytes)`` triples and ``subtree_dirs`` lists
    ``(directory, category)`` pairs whose whole tree is dead weight.
    """
    patterns = _manifest_include_patterns()
    removals: list[tuple[Path, str, int]] = []
    subtree_dirs: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        current = Path(dirpath)
        kept = []
        for name in dirnames:
            child = current / name
            if _is_scipy_runtime_dir(name):
                subtree_dirs.append((child, "scipy-subpackages"))
            elif name in QT_UNUSED_PLUGIN_CATEGORIES and current.name == "plugins":
                subtree_dirs.append((child, "qt-unused-modules"))
            elif _is_numba_runtime_dir(name):
                subtree_dirs.append((child, "numba-runtime"))
            else:
                kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            path = current / name
            relative = path.relative_to(root)
            lower = name.lower()
            if platform == "windows" and lower in WINDOWS_ONLY_REMOVALS:
                category = "windows-only"
            elif lower.endswith(".qm") and "translations" in relative.parts[:-1]:
                if _qm_locale_supported(name):
                    continue
                category = "qt-translations"
            else:
                stem = _library_stem(name)
                if (current.name == "imagecodecs"
                        and name.split(".", 1)[0].lower() in IMAGECODECS_PRUNE_STEMS) or (current.name == "PIL"
                        and name.split(".", 1)[0].lower() in PIL_PRUNE_STEMS):
                    category = "imagecodecs-unused"
                elif (stem.startswith(QT_UNUSED_MODULE_PREFIXES) and not _stem_protected(stem, platform)
                        or (stem.startswith(QT_UNUSED_FFMPEG_PREFIXES)
                            and any(p in ("PyQt6", "Qt6") for p in relative.parts[:-1]))
                        or (current.name == "imageformats"
                            and (stem.startswith(QT_UNUSED_IMAGEFORMAT_PREFIXES)
                                 or (platform != "macos" and stem.startswith("qicns"))))):
                    category = "qt-unused-modules"
                elif _is_stray_dev_file(name, relative, patterns):
                    category = "stray-dev-files"
                else:
                    continue
            removals.append((path, category, _size(path)))
    for child, category in subtree_dirs:
        if child.is_symlink():
            removals.append((child, category, 0))
            continue
        for sub_dirpath, _sub_dirs, sub_files in os.walk(child):
            for name in sorted(sub_files):
                sub_path = Path(sub_dirpath) / name
                removals.append((sub_path, category, _size(sub_path)))
    order = {category: index for index, category in enumerate(CATEGORIES)}
    removals.sort(key=lambda item: (order[item[1]], item[0].relative_to(root).as_posix()))
    return removals, subtree_dirs


def _remove_empty_parents(root: Path, removals, subtree_dirs) -> None:
    parents = {path.parent for path, _, _ in removals}
    parents.update(child.parent for child, _ in subtree_dirs)
    for parent in sorted(parents, key=lambda item: len(item.parts), reverse=True):
        while parent != root and parent.is_dir() and not parent.is_symlink() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent


def _megabytes(size: int) -> float:
    return size / (1024 * 1024)


def prune(root: Path, platform: str, dry_run: bool = False) -> dict[str, tuple[int, int]]:
    """Prune one bundle; returns ``{category: (file_count, bytes)}``."""
    removals, subtree_dirs = collect_removals(root, platform)
    summary: dict[str, tuple[int, int]] = {}
    for _path, category, size in removals:
        count, total = summary.get(category, (0, 0))
        summary[category] = (count + 1, total + size)
    label = "would remove" if dry_run else "removed"
    if dry_run:
        for path, category, _bytes in removals:
            print(f"{label} [{category}] {path.relative_to(root).as_posix()}")
        for child, category in subtree_dirs:
            print(f"{label} [{category}] {child.relative_to(root).as_posix()}/")
    else:
        for path, _category, _size in removals:
            path.unlink(missing_ok=True)
        for child, _category in subtree_dirs:
            if child.is_symlink():
                child.unlink(missing_ok=True)
            elif child.exists():
                shutil.rmtree(child)
        _remove_empty_parents(root, removals, subtree_dirs)
    print(f"prune_bundle [{platform}]: {root}")
    for category in CATEGORIES:
        if category in summary:
            count, size = summary[category]
            print(f"  {category}: {count} files, {_megabytes(size):.2f} MB {label}")
    total_files = sum(count for count, _ in summary.values())
    total_bytes = sum(size for _, size in summary.values())
    verb = "would reclaim" if dry_run else "reclaimed"
    print(f"  TOTAL: {total_files} files, {_megabytes(total_bytes):.2f} MB {verb}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic post-PyInstaller bundle pruner for OpenFocus.")
    parser.add_argument("bundle_dir", type=Path,
                        help="frozen payload root (the sys._MEIPASS equivalent)")
    parser.add_argument("--platform", required=True, choices=PLATFORMS)
    parser.add_argument("--dry-run", action="store_true",
                        help="report removals without deleting anything")
    args = parser.parse_args(argv)
    if not args.bundle_dir.is_dir():
        print(f"prune_bundle: not a directory: {args.bundle_dir}", file=sys.stderr)
        return 2
    prune(args.bundle_dir, args.platform, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())