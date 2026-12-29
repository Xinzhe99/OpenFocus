"""Bundle-pruning contract: synthetic release trees + the empirical scipy audit.

The synthetic bundles mirror the PyInstaller payload layouts of the release
workflow (Windows contents directory, Linux ``_internal``, macOS ``.app``)
with real Qt/scipy/pyopencl naming patterns, plus the runtime resources
``tools/verify_frozen_resources.py`` must still find afterwards. The workflow
tests pin the release.yml side of the same contract: which modules may be
excluded at build time, where the pruner runs, and the installer formats.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools.prune_bundle import (
    CATEGORIES,
    SCIPY_PRUNE_PACKAGES,
    collect_removals,
    include_glob_matches,
    main,
    prune,
)

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
TOOL = ROOT / "tools" / "prune_bundle.py"

PLATFORMS = ("windows", "macos", "linux")

UNUSED_QT_MODULES = ("Qml", "Quick", "Sql", "OpenGL", "Pdf", "PrintSupport",
                     "Multimedia", "Sensors", "Positioning")
KEPT_QT_MODULES = ("Core", "Gui", "Widgets", "Network", "Svg", "Test")
UNUSED_BINDINGS = ("QtQml", "QtQuick", "QtQuickWidgets", "QtSql", "QtOpenGL",
                   "QtOpenGLWidgets", "QtPdf", "QtPrintSupport", "QtMultimedia",
                   "QtMultimediaWidgets", "QtSensors", "QtPositioning")
KEPT_BINDINGS = ("QtCore", "QtGui", "QtWidgets", "QtNetwork", "QtSvg", "QtTest")
QT_TRANSLATIONS = (
    "qtbase_en.qm", "qtbase_de.qm", "qtbase_fr.qm", "qtbase_es.qm",
    "qtbase_it.qm", "qtbase_ja.qm", "qtbase_ko.qm", "qtbase_nl.qm",
    "qtbase_pl.qm", "qtbase_ru.qm", "qtbase_zh_CN.qm", "qtbase_zh_TW.qm",
    "qtbase_pt_BR.qm", "qt_de.qm", "qt_zh.qm", "qt_pt_PT.qm",
    "qtbase_sv.qm", "qtbase_tr.qm", "qtbase_ar.qm", "qtbase_ca.qm",
    "qtbase_fi.qm", "qt_help_sv.qm", "qtwebsockets_sv.qm",
    "qt_help_zh_TW.qm", "qtwebsockets_zh_CN.qm",
    "qtdeclarative_en.qm", "qtmultimedia_zh_CN.qm",
)
STRAY_FILES = ("libfoo.a", "foo.pdb", "bar.lib", "api.hpp", "mod.pyx",
               "mod.pxd", "mod.pyi", "src/impl.c", "src/impl.cpp")
SHIPPED_RESOURCES = ("LICENSE", "NOTICE", "COPYING", "weights/stackmff_final.onnx",
                     "weights/stackmff_final.pth", "certifi/cacert.pem",
                     "docs/USER_MANUAL_EN.md", "locales/catalog/base/en.json",
                     "packaging/runtime_resources.json", "assets/OpenFocus.svg",
                     "core/models/stackmff_v3/network.py")


def _write(path: Path, content: str = "payload") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _macho_with_dylibs(*dependencies: str) -> bytes:
    """Minimal little-endian Mach-O 64-bit image loading ``dependencies``."""
    commands = bytearray()
    for dependency in dependencies:
        payload = dependency.encode("utf-8") + b"\x00"
        name_offset = 24
        cmdsize = (name_offset + len(payload) + 7) & ~7
        commands += struct.pack(
            "<IIIIII", 0x0C, cmdsize, name_offset, 2, 0x10000, 0x10000)
        commands += payload.ljust(cmdsize - name_offset, b"\x00")
    header = struct.pack(
        "<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, len(dependencies),
        len(commands), 0, 0)
    return header + bytes(commands)


def _write_macho(path: Path, *dependencies: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_macho_with_dylibs(*dependencies))
    return path


def _qt_lib(platform: str, module: str, versioned: bool = False) -> str:
    if platform == "windows":
        return f"Qt6{module}.dll"
    if platform == "linux":
        return f"libQt6{module}.so{'6.8.0' if versioned else ''}"
    return f"Qt6{module}.dylib"


def _binding(platform: str, module: str) -> str:
    if platform == "windows":
        return f"{module}.pyd"
    if platform == "linux":
        return f"{module}.cpython-312-x86_64-linux-gnu.so"
    return f"{module}.so"


def _build_bundle(tmp_path: Path, platform: str):
    """Create a synthetic frozen payload; returns ``(bundle_root, payload)``."""
    if platform == "macos":
        root = tmp_path / "OpenFocus.app"
        payload = root / "Contents" / "Resources"
    elif platform == "windows":
        root = tmp_path / "OpenFocus"
        payload = root / "_openfocus_runtime_v2.1.8"
    else:
        root = tmp_path / "OpenFocus"
        payload = root / "_internal"
    qt = payload / "PyQt6" / "Qt6"
    lib_dir = qt / ("bin" if platform == "windows" else "lib")
    plugins = qt / "plugins"

    for module in KEPT_QT_MODULES:
        _write(lib_dir / _qt_lib(platform, module))
    for module in UNUSED_QT_MODULES:
        _write(lib_dir / _qt_lib(platform, module, versioned=platform == "linux"))
    if platform == "linux":
        _write(lib_dir / "libQt6DBus.so.6")  # the portal folder picker needs it
    elif platform == "macos":
        _write(lib_dir / "QtDBus.framework" / "Versions" / "A" / "QtDBus")  # linked by QtGui.framework
        _write(lib_dir / "libQt6Sensors.1.dylib")  # lib+version naming variant
    else:
        _write(lib_dir / "Qt6DBus.dll")
        _write(lib_dir / "opengl32sw.dll")
        _write(lib_dir / "Qt6Concurrent.dll")  # not one of the pruned families
        _write(lib_dir / "Qt6WebSockets.dll")
        _write(lib_dir / "Qt6Bluetooth.dll")
        _write(lib_dir / "Qt6Xml.dll")

    platforms_dir = plugins / "platforms"
    if platform == "windows":
        for name in ("qwindows.dll", "qoffscreen.dll", "qminimal.dll"):
            _write(platforms_dir / name)
    elif platform == "linux":
        for name in ("libqxcb.so", "libqwayland.so", "libqwayland-egl.so",
                     "libqoffscreen.so"):
            _write(platforms_dir / name)
    else:
        for name in ("qcocoa.dylib", "qoffscreen.dylib"):
            _write(platforms_dir / name)

    image = plugins / "imageformats"
    for name in ("qjpeg", "qtiff", "qwebp", "qico"):
        if platform == "windows":
            _write(image / f"{name}.dll")
        elif platform == "linux":
            _write(image / f"lib{name}.so")
        else:
            _write(image / f"{name}.dylib")
    if platform == "windows":
        _write(image / "qicns.dll")  # removed on Windows only
        for unused in ("qpdf.dll", "qtga.dll", "qwbmp.dll", "qgif.dll",
                       "qxbm.dll", "qxpm.dll", "qppm.dll"):
            _write(image / unused)
    elif platform == "linux":
        _write(image / "libqicns.so")  # removed on non-macOS
        for unused in ("libqpdf.so", "libqtga.so", "libqwbmp.so", "libqgif.so",
                       "libqxbm.so", "libqxpm.so", "libqppm.so"):
            _write(image / unused)
    else:
        _write(image / "qicns.dylib")  # kept on macOS
        for unused in ("qpdf.dylib", "qtga.dylib", "qwbmp.dylib", "qgif.dylib",
                       "qxbm.dylib", "qxpm.dylib", "qppm.dylib"):
            _write(image / unused)

    icon = "qsvgicon.dll" if platform == "windows" else (
        "libqsvgicon.so" if platform == "linux" else "qsvgicon.dylib")
    _write(plugins / "iconengines" / icon)
    for name in ("qschannelbackend", "qopensslbackend", "qcertonlybackend"):
        if platform == "windows":
            _write(plugins / "tls" / f"{name}.dll")
        elif platform == "linux":
            _write(plugins / "tls" / f"lib{name}.so")
        else:
            _write(plugins / "tls" / f"{name}.dylib")
    style = "qfusion.dll" if platform == "windows" else (
        "libqfusion.so" if platform == "linux" else "qfusion.dylib")
    _write(plugins / "styles" / style)
    if platform == "windows":
        _write(plugins / "generic" / "qtuiotouchplugin.dll")
    for category in ("multimedia", "position", "sensors", "sqldrivers", "qmllint",
                     "sceneparsers", "assetimporters", "renderers", "texttospeech",
                     "geometryloaders", "webview", "scxmldatamodel", "help",
                     "canbus", "designer"):
        _write(plugins / category / "someplugin.dat")

    bindings = payload / "PyQt6"
    for module in KEPT_BINDINGS:
        _write(bindings / _binding(platform, module))
    for module in UNUSED_BINDINGS:
        _write(bindings / _binding(platform, module))
    if platform == "windows":
        _write(bindings / "QtDBus.pyd")
    else:
        _write(bindings / _binding(platform, "QtDBus"))

    translations = qt / "translations"
    for name in QT_TRANSLATIONS:
        _write(translations / name)
    if platform == "macos":
        legacy = payload / "Qt" / "translations"
        _write(legacy / "qtbase_de.qm")
        _write(legacy / "qtbase_sv.qm")

    scipy_dir = payload / "scipy"
    _write(scipy_dir / "__init__.py")
    for kept in ("optimize", "ndimage", "sparse", "spatial", "special",
                 "fft", "linalg", "constants", "_lib"):
        _write(scipy_dir / kept / "__init__.py")
    # The linprog -> HiGHS chain scipy.optimize imports, and least_squares'
    # own machinery, must survive pruning.
    _write(scipy_dir / "optimize" / "_linprog_highs.py")
    _write(scipy_dir / "optimize" / "_lsq" / "__init__.py")
    _write(scipy_dir / "optimize" / "_highspy" / "__init__.py")
    _write(scipy_dir / "optimize" / "_highspy" / "_highs_wrapper.pyd")
    for dead in sorted(SCIPY_PRUNE_PACKAGES):
        _write(scipy_dir / dead / "__init__.py")
        _write(scipy_dir / dead / "module.py")

    # numba/llvmlite are build-time exclusions; stray package trees and
    # dist-info metadata dirs a PyInstaller hook might still drag in must go.
    _write(payload / "numba" / "__init__.py")
    _write(payload / "numba" / "core" / "__init__.py")
    _write(payload / "numba" / "core" / "typeconv.c", "leftover")
    _write(payload / "llvmlite" / "__init__.py")
    _write(payload / "llvmlite" / "binding" / "__init__.py")
    for name in ("numba-0.61.2.dist-info", "llvmlite-0.44.0.dist-info"):
        _write(payload / name / "METADATA")
        _write(payload / name / "RECORD")

    _write(payload / "numpy" / "__init__.py")
    _write(payload / "numpy" / "linalg" / "__init__.py")
    _write(payload / "numpy" / "_core" / "_multiarray_tests.pyd")
    _write(payload / "numpy" / "_core" / "_multiarray_umath.pyd")
    _write(payload / "numpy" / "_core" / "tests" / "test_umath.py")
    _write(payload / "tifffile" / "tests" / "test_tiff.py")
    _write(payload / "rawpy" / "tests" / "test_raw.py")
    cv2_data = payload / "cv2" / "data"
    _write(cv2_data / "haarcascade_frontalface_default.xml", "<opencv_storage/>")
    _write(cv2_data / "lbpcascade_frontalface.xml", "<opencv_storage/>")
    _write(cv2_data / "hogcascade_pedestrians.xml", "<opencv_storage/>")
    _write(payload / "imagecodecs" / "_avif.pyd")
    _write(payload / "imagecodecs" / "_jpeg8.pyd")
    extension = "_cl.pyd" if platform == "windows" else "_cl.so"
    _write(payload / "pyopencl" / extension)
    _write(payload / "pyopencl" / "_cl.pyi", "type stub")
    _write(payload / "pyopencl" / "cl" / "pyopencl-complex.h", "// kernel header")
    _write(payload / "pyopencl" / "cl" / "pyopencl-random123" / "array.h", "// header")
    _write(payload / "pyopencl" / "cl" / "pyopencl-airy.cl", "kernel __kernel void f() {}")
    for name in SHIPPED_RESOURCES:
        _write(payload / name, "{}" if name.endswith(".json") else "resource")
    stray = payload / "somepkg"
    for name in STRAY_FILES:
        _write(stray / name, "leftover")
    return root, payload


def test_windows_only_removals(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    # Host-runner OpenSSL x64 copies are pruned; Python's own SSL pair stays.
    for host_copy in ("libssl-3-x64.dll", "libcrypto-3-x64.dll"):
        _write(payload / host_copy)
    for python_copy in ("libssl-3.dll", "libcrypto-3.dll"):
        _write(payload / python_copy)
    prune(root, "windows")
    qt_bin = payload / "PyQt6" / "Qt6" / "bin"
    for name in ("opengl32sw.dll", "Qt6DBus.dll"):
        assert not (qt_bin / name).exists(), name
    assert not (payload / "PyQt6" / "QtDBus.pyd").exists()
    assert not (payload / "PyQt6" / "Qt6" / "plugins" / "imageformats" / "qicns.dll").exists()
    assert not (payload / "PyQt6" / "Qt6" / "plugins" / "generic" / "qtuiotouchplugin.dll").exists()
    # The core stack, the offscreen CI platform and qminimal (not on the
    # removal list) all survive.
    for name in ("Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll", "Qt6Network.dll",
                 "Qt6Svg.dll", "Qt6Test.dll", "Qt6Concurrent.dll"):
        assert (qt_bin / name).exists(), name
    for name in ("Qt6WebSockets.dll", "Qt6Bluetooth.dll", "Qt6Xml.dll"):
        assert not (qt_bin / name).exists(), name
    for host_copy in ("libssl-3-x64.dll", "libcrypto-3-x64.dll"):
        assert not (payload / host_copy).exists(), host_copy
    for python_copy in ("libssl-3.dll", "libcrypto-3.dll"):
        assert (payload / python_copy).exists(), python_copy
    platforms = payload / "PyQt6" / "Qt6" / "plugins" / "platforms"
    assert (platforms / "qoffscreen.dll").exists()
    assert (platforms / "qwindows.dll").exists()
    assert (platforms / "qminimal.dll").exists()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_qt_translation_catalogs_are_pruned_everywhere(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    prune(root, platform)
    translations = payload / "PyQt6" / "Qt6" / "translations"
    for name in QT_TRANSLATIONS:
        assert not (translations / name).exists(), name
    assert not translations.exists()
    if platform == "macos":
        assert not (payload / "Qt" / "translations").exists()


def test_shared_native_gui_runtime_files_are_never_pruned(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    qt_bin = payload / "PyQt6" / "Qt6" / "bin"
    shared = (
        _write(qt_bin / "openfocus-gui.exe", "native gui"),
        _write(qt_bin / "qt.conf", "[Paths]\nPrefix=..\n"),
        _write(qt_bin / "native-gui-stage-manifest.json", "{}"),
        _write(qt_bin / "Qt6.dll", "Qt6 runtime"),
    )
    tls = payload / "PyQt6" / "Qt6" / "plugins" / "tls"
    networkinformation = (
        payload / "PyQt6" / "Qt6" / "plugins" / "networkinformation"
        / "qnetworklistmanager.dll"
    )
    _write(networkinformation)
    style = payload / "PyQt6" / "Qt6" / "plugins" / "styles" / "qmodernwindowsstyle.dll"
    _write(style)

    prune(root, "windows")

    for path in shared:
        assert path.is_file(), path.name
    for name in ("Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll",
                 "Qt6Network.dll", "Qt6Svg.dll", "Qt6Test.dll"):
        assert (qt_bin / name).is_file(), name
    for name in ("qschannelbackend.dll", "qopensslbackend.dll", "qcertonlybackend.dll"):
        assert (tls / name).is_file(), name
    assert networkinformation.is_file()
    assert style.is_file()
    assert (payload / "PyQt6" / "Qt6" / "plugins" / "platforms" / "qwindows.dll").is_file()
    assert (payload / "PyQt6" / "Qt6" / "plugins" / "imageformats" / "qjpeg.dll").is_file()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_qt_unused_modules_pruned_everywhere(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    prune(root, platform)
    qt = payload / "PyQt6" / "Qt6"
    lib_dir = qt / ("bin" if platform == "windows" else "lib")
    for module in UNUSED_QT_MODULES:
        assert not list(lib_dir.glob(f"*Qt6{module}*")), module
    bindings = payload / "PyQt6"
    for module in UNUSED_BINDINGS:
        assert not list(bindings.glob(f"{module}.*")), module
    for category in ("multimedia", "position", "sensors", "sqldrivers", "qmllint",
                     "sceneparsers", "assetimporters", "renderers", "texttospeech",
                     "geometryloaders", "webview", "scxmldatamodel", "help",
                     "canbus", "designer"):
        assert not (qt / "plugins" / category).exists(), category
    # Kept libraries, bindings and every protected plugin.
    for module in KEPT_QT_MODULES:
        assert list(lib_dir.glob(f"*Qt6{module}*")), module
    for module in KEPT_BINDINGS:
        assert list(bindings.glob(f"{module}.*")), module
    plugins = qt / "plugins"
    image = plugins / "imageformats"
    for name in ("qjpeg", "qtiff", "qwebp", "qico"):
        assert list(image.glob(f"*{name}.*")), name
    for name in ("qpdf", "qtga", "qwbmp", "qgif", "qxbm", "qxpm", "qppm"):
        assert not list(image.glob(f"*{name}.*")), name
    if platform == "macos":
        assert (image / "qicns.dylib").exists()
    else:
        assert not list(image.glob("*qicns.*"))
    icon = {"windows": "qsvgicon.dll", "linux": "libqsvgicon.so",
            "macos": "qsvgicon.dylib"}[platform]
    assert (plugins / "iconengines" / icon).exists()
    for name in ("qschannelbackend", "qopensslbackend", "qcertonlybackend"):
        assert list((plugins / "tls").glob(f"*{name}.*")), name
    assert list((plugins / "styles").glob("*fusion*"))
    expected_platform = {"windows": "qwindows.dll", "linux": "libqxcb.so",
                         "macos": "qcocoa.dylib"}[platform]
    assert (plugins / "platforms" / expected_platform).exists()
    offscreen = {"windows": "qoffscreen.dll", "linux": "libqoffscreen.so",
                 "macos": "qoffscreen.dylib"}[platform]
    assert (plugins / "platforms" / offscreen).exists()


def test_qtdbus_removal_keeps_linux_and_macos_framework(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    prune(root, "windows")
    assert not (payload / "PyQt6" / "Qt6" / "bin" / "Qt6DBus.dll").exists()
    assert not (payload / "PyQt6" / "QtDBus.pyd").exists()
    root, payload = _build_bundle(tmp_path / "linux", "linux")
    prune(root, "linux")
    assert (payload / "PyQt6" / "Qt6" / "lib" / "libQt6DBus.so.6").exists()
    assert (payload / "PyQt6" / "QtDBus.cpython-312-x86_64-linux-gnu.so").exists()
    root, payload = _build_bundle(tmp_path / "macos", "macos")
    prune(root, "macos")
    lib_dir = payload / "PyQt6" / "Qt6" / "lib"
    assert (lib_dir / "QtDBus.framework" / "Versions" / "A" / "QtDBus").exists()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_scipy_dead_subpackages_pruned_and_highs_chain_kept(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    summary = prune(root, platform)
    assert not (payload / "scipy").exists()
    assert summary["scipy-subpackages"][0] > 0


@pytest.mark.parametrize("platform", PLATFORMS)
def test_numba_runtime_dirs_pruned_everywhere(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    summary = prune(root, platform)
    for name in ("numba", "llvmlite",
                 "numba-0.61.2.dist-info", "llvmlite-0.44.0.dist-info"):
        assert not (payload / name).exists(), name
    assert summary["numba-runtime"][0] == 9
    # The exclusion is build-side only: the runtime surface must survive.
    assert (payload / "numpy" / "linalg" / "__init__.py").exists()
    assert (payload / "pyopencl" / "cl" / "pyopencl-airy.cl").exists()
    for name in SHIPPED_RESOURCES:
        assert (payload / name).exists(), name


@pytest.mark.parametrize("platform", PLATFORMS)
def test_stray_dev_files_pruned_but_runtime_headers_kept(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    prune(root, platform)
    stray = payload / "somepkg"
    for name in STRAY_FILES:
        assert not (stray / name).exists(), name
    # Every file of the synthetic package was stray, so the emptied tree goes.
    assert not stray.exists()
    # pyopencl's OpenCL kernels #include their .h headers at runtime; its
    # type stub is still a stray source and goes.
    assert (payload / "pyopencl" / "cl" / "pyopencl-complex.h").exists()
    assert (payload / "pyopencl" / "cl" / "pyopencl-random123" / "array.h").exists()
    assert (payload / "pyopencl" / "cl" / "pyopencl-airy.cl").exists()
    assert not (payload / "pyopencl" / "_cl.pyi").exists()
    for name in SHIPPED_RESOURCES:
        assert (payload / name).exists(), name
    assert (payload / "numpy" / "linalg" / "__init__.py").exists()


@pytest.mark.parametrize("platform", ("windows", "linux"))
def test_qt_ffmpeg_and_shadertools_pruned_only_inside_qt(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    qt = payload / "PyQt6" / "Qt6"
    lib_dir = qt / ("bin" if platform == "windows" else "lib")
    if platform == "windows":
        pruned = ("avcodec-63.dll", "avformat-61.dll",
                  "Qt6ShaderTools.dll", "Qt6Designer.dll")
        # The same libraries outside PyQt6/Qt6 belong to the app, not Qt.
        keeper = payload / "avcodec.dll"
    else:
        pruned = ("libavcodec.so", "libQt6ShaderTools.so")
        keeper = payload / "lib" / "libavcodec.so"
    for name in pruned:
        _write(lib_dir / name)
    _write(keeper)
    prune(root, platform)
    for name in pruned:
        assert not (lib_dir / name).exists(), name
    assert keeper.exists()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_numpy_test_only_extension_pruned_while_math_extensions_survive(
        tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    summary = prune(root, platform)
    core = payload / "numpy" / "_core"
    assert not (core / "_multiarray_tests.pyd").exists()
    assert (core / "_multiarray_umath.pyd").exists()
    assert summary["unused-python-modules"][0] == 1


@pytest.mark.parametrize("platform", PLATFORMS)
def test_opencv_cascade_xmls_pruned_but_cv2_package_files_survive(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    cv2_data = payload / "cv2" / "data"
    keep = (
        _write(payload / "cv2" / "__init__.py"),
        _write(cv2_data / "__init__.py"),
    )
    summary = prune(root, platform)
    for name in ("haarcascade_frontalface_default.xml",
                 "lbpcascade_frontalface.xml", "hogcascade_pedestrians.xml"):
        assert not (cv2_data / name).exists(), name
    for path in keep:
        assert path.exists(), path.name
    assert summary["unused-package-data"][0] == 3


@pytest.mark.parametrize("platform", PLATFORMS)
def test_pil_test_dirs_and_unused_codec_extras_pruned(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    pil = payload / "PIL"
    pruned = (
        _write(pil / "_imagingtk.cp313-win_amd64.pyd"),
        _write(pil / "_imagingmath.cp313-win_amd64.pyd"),
        _write(pil / "_imagingmorph.cp313-win_amd64.pyd"),
        _write(pil / "_avif.cp313-win_amd64.pyd"),
        _write(pil / "tests" / "test_image.py"),
        _write(pil / "test" / "test_tk.py"),
    )
    kept = (
        _write(pil / "_imaging.cp313-win_amd64.pyd"),
        _write(pil / "_imagingcms.cp313-win_amd64.pyd"),
        _write(pil / "_imagingft.cp313-win_amd64.pyd"),
        _write(pil / "_webp.cp313-win_amd64.pyd"),
        _write(pil / "Image.py"),
    )
    prune(root, platform)
    for path in pruned:
        assert not path.exists(), path.name
    for path in kept:
        assert path.exists(), path.name


@pytest.mark.parametrize("platform", PLATFORMS)
def test_stray_package_test_directories_pruned(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    extra_tests = (
        _write(payload / "numpy" / "linalg" / "tests" / "test_linalg.py"),
        _write(payload / "tifffile" / "test" / "test_tiff_extra.py"),
        _write(payload / "rawpy" / "test" / "test_raw_extra.py"),
    )
    kept = (
        _write(payload / "numpy" / "linalg" / "_linalg.py"),
        _write(payload / "tifffile" / "tifffile.py"),
        _write(payload / "rawpy" / "__init__.py"),
    )
    summary = prune(root, platform)
    for path in extra_tests:
        assert not path.exists(), path.name
    for rel in ("numpy/_core/tests", "tifffile/tests", "rawpy/tests",
                "numpy/linalg/tests", "tifffile/test", "rawpy/test"):
        assert not (payload / rel).exists(), rel
    for path in kept:
        assert path.exists(), path.name
    assert summary["package-tests"][0] >= 6


def test_qt_non_desktop_platforms_and_generic_input_plugins_pruned(tmp_path):
    root, payload = _build_bundle(tmp_path, "linux")
    qt = payload / "PyQt6" / "Qt6"
    lib_dir = qt / "lib"
    plugins = qt / "plugins"
    pruned = (
        _write(lib_dir / "libQt6EglFSDeviceIntegration.so.6"),
        _write(plugins / "platforms" / "libqeglfs.so"),
        _write(plugins / "platforms" / "libqlinuxfb.so"),
        _write(plugins / "platforms" / "libqminimalegl.so"),
        _write(plugins / "platforms" / "libqvkkhrdisplay.so"),
        _write(plugins / "platforms" / "libqvnc.so"),
        _write(plugins / "egldeviceintegrations" / "libqeglfs-emu-integration.so"),
        _write(plugins / "generic" / "libqevdevkeyboardplugin.so"),
        _write(plugins / "generic" / "libqtuiotouchplugin.so"),
    )
    kept = (
        _write(plugins / "platforms" / "libqxcb.so"),
        _write(plugins / "platforms" / "libqwayland.so"),
        _write(plugins / "platforms" / "libqoffscreen.so"),
        _write(plugins / "platforms" / "libqminimal.so"),
    )
    summary = prune(root, "linux")
    for path in pruned:
        assert not path.exists(), path.name
    for path in kept:
        assert path.exists(), path.name
    assert summary["qt-unused-modules"][0] >= len(pruned)


def test_imagecodecs_unused_codecs_pruned_while_required_codecs_survive(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    codecs = payload / "imagecodecs"
    pruned = ("_avif.pyd", "_jpegxl.pyd", "_blosc2.pyd", "_exr.pyd",
              "_bcn.pyd", "_tiff.pyd")
    kept = ("_jpeg8.pyd", "_spng.pyd", "_png.pyd", "_lzw.pyd",
            "_deflate.pyd", "_cms.pyd", "_packbits.pyd", "_zstd.pyd", "_imcd.pyd")
    for name in pruned + kept:
        _write(codecs / name)
    summary = prune(root, "windows")
    for name in pruned:
        assert not (codecs / name).exists(), name
    for name in kept:
        assert (codecs / name).exists(), name
    assert summary["imagecodecs-unused"][0] == len(pruned)


def test_pil_unused_libavif_pruned_but_opencv_libavif_survives(tmp_path):
    root, payload = _build_bundle(tmp_path, "linux")
    unused = _write(payload / "pillow.libs" / "libavif-c6062d5f.so.16.4.2")
    opencv = _write(
        payload / "opencv_python_headless.libs" / "libavif-24bb8032.so.16.4.2")
    summary = prune(root, "linux")
    assert not unused.exists()
    assert opencv.exists()
    assert summary["unused-package-libs"][0] >= 1

    root, payload = _build_bundle(tmp_path / "macos", "macos")
    pil_libs = root / "Contents" / "Frameworks" / "PIL" / "__dot__dylibs"
    unused = _write(pil_libs / "libavif.16.4.2.dylib")
    kept = _write(pil_libs / "libpng16.16.59.0.dylib")
    imagecodecs_avif = _write(
        payload / "imagecodecs" / "__dot__dylibs" / "libavif.16.4.2.dylib")
    prune(root, "macos")
    assert not unused.exists()
    assert kept.exists()
    assert not imagecodecs_avif.exists()


def test_macos_imagecodecs_orphan_dylibs_pruned_while_lcms_and_modules_survive(
        tmp_path):
    root, payload = _build_bundle(tmp_path, "macos")
    libs = payload / "imagecodecs" / "__dot__dylibs"
    pruned = (
        _write(libs / "libaom.3.15.3.dylib"),
        _write(libs / "libjxl.0.13.0.dylib"),
        _write(libs / "libtiff.6.3.0.dylib"),
        _write(libs / "libpng16.16.59.0.dylib"),
        _write_macho(
            payload / "imagecodecs" / "_avif.abi3.so",
            "@loader_path/.dylibs/libaom.3.15.3.dylib"),
    )
    kept = (
        _write(libs / "liblcms2.2.dylib"),
        _write_macho(libs / "libjpeg.8.3.2.dylib"),
        _write_macho(libs / "libspng.0.7.2.dylib",
                     "@loader_path/libz.1.4.dylib"),
        _write_macho(libs / "libz.1.4.dylib"),
        _write(libs / "LICENSE"),
        _write(payload / "imagecodecs" / "_cms.abi3.so"),
        _write(payload / "imagecodecs" / "_imcd.abi3.so"),
        _write_macho(payload / "imagecodecs" / "_jpeg8.abi3.so",
                     "@loader_path/.dylibs/libjpeg.8.3.2.dylib"),
        _write_macho(payload / "imagecodecs" / "_spng.abi3.so",
                     "@loader_path/.dylibs/libspng.0.7.2.dylib"),
        _write(payload / "imagecodecs.libs" / "liblcms2-03c3bb3d.so.2.0.20"),
    )
    summary = prune(root, "macos")
    for path in pruned:
        assert not path.exists(), path.name
    for path in kept:
        assert path.exists(), path.name
    assert summary["imagecodecs-unused"][0] >= len(pruned)


@pytest.mark.parametrize("platform,names,kept_name", [
    ("linux",
     ("libraw_r.so", "libraw_r.so.25", "libraw_r.so.25.0.0"),
     "libraw_r.so.25"),
    ("macos",
     ("libraw_r.dylib", "libraw_r.25.dylib", "libraw_r.25.0.0.dylib"),
     "libraw_r.25.dylib"),
])
def test_rawpy_duplicate_libraw_aliases_pruned(tmp_path, platform, names, kept_name):
    root, payload = _build_bundle(tmp_path, platform)
    rawpy = payload / "rawpy"
    paths = {name: _write(rawpy / name, "same libraw payload") for name in names}
    summary = prune(root, platform)
    for name, path in paths.items():
        assert path.exists() == (name == kept_name), name
    assert summary["duplicate-libs"][0] == 2


@pytest.mark.parametrize("platform,only_name", [
    ("linux", "libraw_r.so.25.0.0"),
    ("macos", "libraw_r.23.0.0.dylib"),
])
def test_rawpy_full_version_copy_kept_when_short_soname_is_absent(
        tmp_path, platform, only_name):
    root, payload = _build_bundle(tmp_path, platform)
    only = _write(payload / "rawpy" / only_name)
    prune(root, platform)
    assert only.exists()


def test_windows_ucrtbase_extensionless_duplicate_pruned(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    alias = _write(payload / "ucrtbase", "ucrt significance")
    dll = _write(payload / "ucrtbase.dll", "ucrt significance")
    summary = prune(root, "windows")
    assert not alias.exists()
    assert dll.exists()
    assert summary["duplicate-libs"][0] >= 1


def test_symlink_aliases_to_pruned_libraries_removed(tmp_path):
    root, payload = _build_bundle(tmp_path, "macos")
    target = _write(payload / "imagecodecs" / "__dot__dylibs" / "libaom.3.15.3.dylib")
    link = payload / "imagecodecs" / "libaom-alias.dylib"
    try:
        os.symlink("__dot__dylibs/libaom.3.15.3.dylib", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    prune(root, "macos")
    assert not target.exists()
    assert not link.is_symlink()


def test_macos_symlink_to_emptied_translations_dir_removed(tmp_path):
    """PyInstaller mirrors Contents/Frameworks dirs into Contents/Resources via symlinks."""
    root = tmp_path / "OpenFocus.app"
    fw_trans = root / "Contents" / "Frameworks" / "PyQt6" / "Qt6" / "translations"
    res_qt = root / "Contents" / "Resources" / "PyQt6" / "Qt6"
    _write(fw_trans / "qtbase_en.qm")
    _write(fw_trans / "qtbase_zh_CN.qm")
    _write(root / "Contents" / "MacOS" / "OpenFocus", "bin")
    res_qt.mkdir(parents=True, exist_ok=True)
    res_trans = res_qt / "translations"
    try:
        os.symlink("../../../Frameworks/PyQt6/Qt6/translations", res_trans, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    dry = prune(root, "macos", dry_run=True)
    assert dry["qt-translations"][0] == 3  # 2 .qm files + 1 directory symlink
    assert res_trans.is_symlink()

    prune(root, "macos")
    assert not fw_trans.exists()
    assert not res_trans.is_symlink()
    assert not res_trans.exists()
    # Zero dangling symlinks anywhere in the pruned app bundle.
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in (*dirnames, *filenames):
            entry = Path(dirpath) / name
            if entry.is_symlink():
                assert entry.resolve(strict=True).is_relative_to(root.resolve())


@pytest.mark.parametrize("platform", PLATFORMS)
def test_dry_run_deletes_nothing(tmp_path, platform):
    root, _payload = _build_bundle(tmp_path, platform)
    before = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    summary = prune(root, platform, dry_run=True)
    after = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    assert before == after
    assert sum(count for count, _ in summary.values()) > 0


def test_cli_exit_codes_idempotency_and_script_entry(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    assert main([str(root), "--platform", "windows", "--dry-run"]) == 0
    assert (payload / "PyQt6" / "Qt6" / "bin" / "opengl32sw.dll").exists()
    assert main([str(root), "--platform", "windows"]) == 0
    assert not (payload / "PyQt6" / "Qt6" / "bin" / "opengl32sw.dll").exists()
    # A second pass finds nothing left to remove.
    assert sum(count for count, _ in prune(root, "windows").values()) == 0
    assert main([str(tmp_path / "missing"), "--platform", "windows"]) == 2
    proc = subprocess.run([sys.executable, str(TOOL), str(root), "--platform", "linux"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "TOTAL" in proc.stdout
    with pytest.raises(SystemExit) as invalid_platform:
        main([str(root), "--platform", "solaris"])
    assert invalid_platform.value.code == 2


def test_collect_removals_is_deterministic(tmp_path):
    root, _payload = _build_bundle(tmp_path, "windows")
    assert collect_removals(root, "windows") == collect_removals(root, "windows")


def test_summary_covers_every_category_with_counts(tmp_path, capsys):
    root, payload = _build_bundle(tmp_path, "windows")
    _write(payload / "PIL" / "__dot__dylibs" / "libavif.16.4.2.dylib")
    _write(payload / "imagecodecs" / "__dot__dylibs" / "libaom.3.15.3.dylib")
    _write(payload / "ucrtbase")
    _write(payload / "ucrtbase.dll")
    summary = prune(root, "windows")
    assert set(summary) == set(CATEGORIES)
    assert all(count > 0 for count, _ in summary.values())
    out = capsys.readouterr().out
    assert "TOTAL" in out
    for category in summary:
        assert category in out


def test_manifest_include_glob_matching():
    patterns = ("assets/*.svg", "core/models/**/*.py", "docs/*SPEC*.md", "LICENSE")
    assert include_glob_matches("assets/a.svg", patterns)
    assert include_glob_matches("assets/icons/logo.svg",
                                ("assets/**", "assets/*.svg"))
    assert not include_glob_matches("assets/sub/a.svg", patterns)
    assert include_glob_matches("core/models/stackmff_v3/network.py", patterns)
    assert include_glob_matches("core/models/a/b/network.py", patterns)
    assert not include_glob_matches("core/models/a/b/network.pyc", patterns)
    assert include_glob_matches("docs/UX-SPEC.md", patterns)
    assert not include_glob_matches("docs/sub/UX-SPEC.md", patterns)
    assert include_glob_matches("LICENSE", patterns)
    assert not include_glob_matches("LICENSE.txt", patterns)


# --- Release-workflow contract ---------------------------------------------

def _pyinstaller_commands():
    text = WORKFLOW.read_text(encoding="utf-8")
    commands = re.findall(r"^\s*pyinstaller\s.*?\bmain\.py\b", text, re.M | re.S)
    assert len(commands) == 3, "expected Windows, macOS and Linux PyInstaller builds"
    return commands


def _excluded_modules():
    text = WORKFLOW.read_text(encoding="utf-8")
    return set(re.findall(r"--exclude-module\s+([\w.]+)", text))


def test_prune_step_runs_immediately_after_every_pyinstaller_build():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for job, platform in (("build-windows", "windows"), ("build-macos", "macos"),
                          ("build-linux", "linux")):
        steps = workflow["jobs"][job]["steps"]
        build = next(i for i, s in enumerate(steps)
                     if s.get("name") == "Build with PyInstaller")
        pruned = next(i for i, s in enumerate(steps)
                      if "prune_bundle.py" in s.get("run", ""))
        assert pruned == build + 1, job
        assert f"--platform {platform}" in steps[pruned]["run"], job
        verify = [i for i, s in enumerate(steps)
                  if "verify_frozen_resources" in s.get("run", "")
                  or "frozen_cli_smoke" in s.get("run", "")]
        assert verify and pruned < min(verify), job


@pytest.mark.parametrize("job,platform,prune_target", [
    ("build-windows", "windows",
     "dist/OpenFocus/_openfocus_runtime_${{ needs.prepare.outputs.label }}"),
    ("build-macos", "macos", "dist/OpenFocus.app"),
    ("build-linux", "linux", "dist/OpenFocus/_internal"),
])
def test_prune_runs_before_packaging_report_and_budget_gate(job, platform, prune_target):
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"][job]["steps"]
    build_index = next(i for i, step in enumerate(steps)
                       if step.get("name") == "Build with PyInstaller")
    prune_index = next(i for i, step in enumerate(steps)
                       if "prune_bundle.py" in str(step.get("run", "")))
    report_index = next(i for i, step in enumerate(steps)
                        if "packaging_report.py" in str(step.get("run", "")))
    budget_index = next(i for i, step in enumerate(steps)
                        if "packaging_budget.py" in str(step.get("run", "")))
    assert build_index == prune_index - 1, job
    assert prune_index < report_index < budget_index, job

    build_run = steps[build_index]["run"]
    prune_run = steps[prune_index]["run"]
    assert prune_target in prune_run, job
    assert f"--platform {platform}" in prune_run, job
    if platform == "windows":
        contents = re.search(r'--contents-directory\s+"([^"]+)"', build_run).group(1)
        assert prune_target == f"dist/OpenFocus/{contents}", job
    elif platform == "macos":
        assert "--windowed" in build_run, job
        assert prune_target == "dist/OpenFocus.app", job
    else:
        assert "--onedir" in build_run, job
        assert prune_target == "dist/OpenFocus/_internal", job

    report_run = steps[report_index]["run"]
    if platform == "macos":
        assert "--package dist/OpenFocus.app" in report_run, job
    else:
        assert "--package dist/OpenFocus" in report_run, job
    package_step = "Package zip (portable)" if platform != "linux" else (
        "Package and verify extracted desktop and CLI")
    package_index = next(i for i, step in enumerate(steps)
                         if step.get("name") == package_step)
    assert prune_index < package_index < report_index < budget_index, job


def test_release_workflow_prunes_before_staging_and_smokes_shared_native_gui():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["build-windows"]["steps"]
    by_name = {step.get("name"): index for index, step in enumerate(steps)}
    prune_index = by_name["Prune unused runtime files"]
    stage_index = by_name["Build and stage native Qt6 GUI"]
    smoke_index = by_name["Smoke native Qt6 GUI"]
    assert prune_index < stage_index < smoke_index
    stage_run = steps[stage_index]["run"]
    assert "--shared-runtime" in stage_run
    assert "dist/OpenFocus/_openfocus_runtime_${{ needs.prepare.outputs.label }}" in stage_run
    smoke = steps[smoke_index]
    assert smoke.get("env", {}).get("QT_QPA_PLATFORM") == "windows"
    assert (
        'dist/OpenFocus/_openfocus_runtime_${{ needs.prepare.outputs.label }}'
        '/PyQt6/Qt6/bin/openfocus-gui.exe" --smoke' in smoke["run"]
    )


def test_macos_dmg_uses_the_lzma_ulmo_format():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "-format ULMO" in text
    assert "-format UDZO" not in text


def test_pyinstaller_does_not_strip_third_party_wheels():
    # GNU strip misaligns patchelf-patched manylinux ELF load segments (such as
    # libscipy_openblas*.so), so PyInstaller must not run --strip globally.
    stripped = [command for command in _pyinstaller_commands() if "--strip" in command]
    assert not stripped


def test_numba_and_llvmlite_are_excluded_from_every_platform_build():
    # Every Numba kernel is ported to core._openfocus_native, so the release
    # builds drop numba/llvmlite entirely; each of the 3 PyInstaller
    # invocations (Windows, macOS, Linux) must carry both exclusions.
    commands = _pyinstaller_commands()
    for command in commands:
        assert "--exclude-module numba" in command
        assert "--exclude-module llvmlite" in command


def test_dead_scipy_subpackages_are_excluded_and_the_highs_chain_is_not():
    commands = _pyinstaller_commands()
    for command in commands:
        assert "--exclude-module scipy" in command
        assert "--exclude-module dtcwt" in command
        assert "--exclude-module six" in command
        assert "--collect-data dtcwt" not in command


def test_runtime_imported_modules_are_never_excluded():
    excluded = _excluded_modules()
    # The widget stack plus QTest (ui/control_surface.py) must stay bundled.
    assert not {"PyQt6.QtCore", "PyQt6.QtGui", "PyQt6.QtWidgets", "PyQt6.QtNetwork",
                "PyQt6.QtSvg", "PyQt6.QtTest"} & excluded
    # pytools.persistent_dict (used by pyopencl) references attrs; never exclude it.
    assert not {"attr", "attrs"} & excluded


def test_newly_unlocked_dev_and_unused_modules_are_excluded_everywhere():
    newly_excluded = {
        "unittest", "pydoc", "pydoc_data", "pdb",
        "numpy.f2py", "numpy.testing", "numpy.polynomial", "numpy.matlib",
        "pyreadline3", "readline", "yaml", "PIL.ImageTk",
        "onnxruntime",
        "code", "codeop", "fileinput", "difflib", "ftplib", "smtplib", "netrc",
    }
    for command in _pyinstaller_commands():
        for mod in newly_excluded:
            assert f"--exclude-module {mod}" in command, (mod, command[:120])


def test_qtdbus_is_excluded_on_windows_and_macos_only():
    commands = _pyinstaller_commands()
    assert sum("PyQt6.QtDBus" in command for command in commands) == 2


def test_unused_qt_bindings_and_dev_stdlib_are_excluded():
    excluded = _excluded_modules()
    qt_dead = {"PyQt6.QtQml", "PyQt6.QtQuickWidgets", "PyQt6.QtSql",
               "PyQt6.QtPrintSupport", "PyQt6.QtXml", "PyQt6.QtOpenGL",
               "PyQt6.QtOpenGLWidgets", "PyQt6.QtPdf", "PyQt6.QtSensors",
               "PyQt6.QtPositioning", "PyQt6.QtWebSockets",
               "PyQt6.QtMultimediaWidgets"}
    stdlib_dead = {"doctest", "test", "idlelib", "turtledemo", "ensurepip",
                   "pip", "setuptools", "xmlrpc", "curses", "venv"}
    assert qt_dead <= excluded
    assert stdlib_dead <= excluded


def test_prunes_d3dcompiler_qt_labs_czi_and_pil_avif(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    d3d = _write(payload / "PyQt6" / "Qt6" / "bin" / "d3dcompiler_47.dll")
    labs = _write(payload / "PyQt6" / "Qt6" / "bin" / "Qt6LabsStyleKit.dll")
    czi = _write(payload / "imagecodecs" / "_czi.cp313-win_amd64.pyd")
    pil_avif = _write(payload / "PIL" / "_avif.cp313-win_amd64.pyd")
    pil_core = _write(payload / "PIL" / "_imaging.cp313-win_amd64.pyd")
    scipy_fftpack = _write(payload / "scipy" / "fftpack" / "_basic.py")
    scipy_diff = _write(payload / "scipy" / "differentiate" / "_differentiate.py")

    prune(root, "windows")

    assert not d3d.exists()
    assert not labs.exists()
    assert not czi.exists()
    assert not pil_avif.exists()
    assert not scipy_fftpack.exists()
    assert not scipy_diff.exists()
    assert pil_core.exists()


def test_excluded_scipy_subpackages_are_not_needed_by_the_runtime_surface():
    """OpenFocus's native ndimage, sparse solvers, and DTCWT load zero scipy/dtcwt/six."""
    script = "\n".join([
        "import json, sys",
        "import numpy as np",
        "from utils.ndimage import median_filter_nearest, maximum_filter_3x3_reflect, convolve_2d",
        "from utils.sparse_solvers import LinearOperator, lsmr, lsqr, least_squares_bounded",
        "from fusion_methods import _dtcwt_transform as dtcwt_mod",
        "median_filter_nearest(np.ones((5, 5), dtype=np.float32), 3)",
        "maximum_filter_3x3_reflect(np.ones((5, 5), dtype=np.float32))",
        "convolve_2d(np.ones((5, 5), dtype=np.float32), np.ones((3, 3), dtype=np.float32))",
        "linear_op = LinearOperator((3, 3), matvec=lambda vector: vector, rmatvec=lambda vector: vector)",
        "lsmr(linear_op, np.ones(3))",
        "lsqr(linear_op, np.ones(3))",
        "least_squares_bounded(lambda parameters: parameters, np.zeros(2))",
        "dtcwt_mod.Transform2d().forward(np.random.default_rng(0).random((16, 16)), nlevels=2)",
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('scipy', 'dtcwt', 'six'))",
        "print(json.dumps(loaded))",
    ])
    proc = subprocess.run([sys.executable, "-c", script],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded == [], f"Unexpected third-party modules loaded: {loaded}"