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
import re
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
KEPT_QM = ("qtbase_en.qm", "qtbase_de.qm", "qtbase_fr.qm", "qtbase_es.qm",
           "qtbase_it.qm", "qtbase_ja.qm", "qtbase_ko.qm", "qtbase_nl.qm",
           "qtbase_pl.qm", "qtbase_ru.qm", "qtbase_zh_CN.qm", "qtbase_zh_TW.qm",
           "qtbase_pt_BR.qm", "qt_de.qm", "qt_zh.qm", "qt_pt_PT.qm",
           "qt_help_zh_TW.qm", "qtwebsockets_zh_CN.qm")
PRUNED_QM = ("qtbase_sv.qm", "qtbase_tr.qm", "qtbase_ar.qm", "qtbase_ca.qm",
             "qtbase_fi.qm", "qt_help_sv.qm", "qtwebsockets_sv.qm")
STRAY_FILES = ("libfoo.a", "foo.pdb", "bar.lib", "api.hpp", "mod.pyx",
               "mod.pxd", "src/impl.c", "src/impl.cpp")
SHIPPED_RESOURCES = ("LICENSE", "NOTICE", "COPYING", "weights/stackmff_final.onnx",
                     "weights/stackmff_final.pth", "certifi/cacert.pem",
                     "docs/USER_MANUAL_EN.md", "locales/catalog/base/en.json",
                     "packaging/runtime_resources.json", "assets/OpenFocus.svg",
                     "core/models/stackmff_v3/network.py")


def _write(path: Path, content: str = "payload") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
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
        _write(lib_dir / "Qt6DBus.dylib")  # removal is a Windows-only rule
        _write(lib_dir / "libQt6Sensors.1.dylib")  # lib+version naming variant
    else:
        _write(lib_dir / "Qt6DBus.dll")
        _write(lib_dir / "opengl32sw.dll")
        _write(lib_dir / "Qt6WebSockets.dll")  # not one of the nine pruned families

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
    elif platform == "linux":
        _write(image / "libqicns.so")  # stays: the removal list is Windows-only
    else:
        _write(image / "qicns.dylib")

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
    for category in ("multimedia", "position", "sensors", "sqldrivers", "qmllint"):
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
    for name in KEPT_QM + PRUNED_QM:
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
    _write(payload / "imagecodecs" / "_avif.pyd")
    _write(payload / "imagecodecs" / "_jpeg8.pyd")
    extension = "_cl.pyd" if platform == "windows" else "_cl.so"
    _write(payload / "pyopencl" / extension)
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
                 "Qt6Svg.dll", "Qt6Test.dll", "Qt6WebSockets.dll"):
        assert (qt_bin / name).exists(), name
    platforms = payload / "PyQt6" / "Qt6" / "plugins" / "platforms"
    assert (platforms / "qoffscreen.dll").exists()
    assert (platforms / "qwindows.dll").exists()
    assert (platforms / "qminimal.dll").exists()


@pytest.mark.parametrize("platform", PLATFORMS)
def test_translation_catalogs_keep_only_shipped_languages(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    prune(root, platform)
    translations = payload / "PyQt6" / "Qt6" / "translations"
    for name in KEPT_QM:
        assert (translations / name).exists(), name
    for name in PRUNED_QM:
        assert not (translations / name).exists(), name
    if platform == "macos":
        legacy = payload / "Qt" / "translations"
        assert (legacy / "qtbase_de.qm").exists()
        assert not (legacy / "qtbase_sv.qm").exists()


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
    for category in ("multimedia", "position", "sensors", "sqldrivers", "qmllint"):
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


def test_qtdbus_removal_is_windows_only(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    prune(root, "windows")
    assert not (payload / "PyQt6" / "Qt6" / "bin" / "Qt6DBus.dll").exists()
    assert not (payload / "PyQt6" / "QtDBus.pyd").exists()
    for platform, library, binding in (
            ("linux", "libQt6DBus.so.6", "QtDBus.cpython-312-x86_64-linux-gnu.so"),
            ("macos", "Qt6DBus.dylib", "QtDBus.so")):
        root, payload = _build_bundle(tmp_path / platform, platform)
        prune(root, platform)
        lib_dir = payload / "PyQt6" / "Qt6" / "lib"
        assert (lib_dir / library).exists(), platform
        assert (payload / "PyQt6" / binding).exists(), platform


@pytest.mark.parametrize("platform", PLATFORMS)
def test_scipy_dead_subpackages_pruned_and_highs_chain_kept(tmp_path, platform):
    root, payload = _build_bundle(tmp_path, platform)
    summary = prune(root, platform)
    scipy_dir = payload / "scipy"
    for dead in SCIPY_PRUNE_PACKAGES:
        assert not (scipy_dir / dead).exists(), dead
    assert summary["scipy-subpackages"][0] == 2 * len(SCIPY_PRUNE_PACKAGES)
    # scipy/optimize/__init__.py imports _highspy unconditionally for linprog
    # and OpenFocus calls scipy.optimize.least_squares: both stay bundled.
    assert (scipy_dir / "optimize" / "_highspy" / "_highs_wrapper.pyd").exists()
    assert (scipy_dir / "optimize" / "_linprog_highs.py").exists()
    assert (scipy_dir / "optimize" / "_lsq" / "__init__.py").exists()
    for kept in ("ndimage", "sparse", "spatial", "special", "fft", "linalg",
                 "constants", "_lib"):
        assert (scipy_dir / kept / "__init__.py").exists(), kept
    assert "_highspy" not in SCIPY_PRUNE_PACKAGES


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
    assert (payload / "scipy" / "optimize" / "_highspy" / "_highs_wrapper.pyd").exists()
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
    # pyopencl's OpenCL kernels #include their .h headers at runtime.
    assert (payload / "pyopencl" / "cl" / "pyopencl-complex.h").exists()
    assert (payload / "pyopencl" / "cl" / "pyopencl-random123" / "array.h").exists()
    assert (payload / "pyopencl" / "cl" / "pyopencl-airy.cl").exists()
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


def test_imagecodecs_unused_codecs_pruned_while_tiff_jpeg_png_cms_survive(tmp_path):
    root, payload = _build_bundle(tmp_path, "windows")
    codecs = payload / "imagecodecs"
    pruned = ("_avif.pyd", "_jpegxl.pyd", "_blosc2.pyd", "_exr.pyd")
    kept = ("_jpeg8.pyd", "_spng.pyd", "_png.pyd", "_tiff.pyd", "_lzw.pyd",
            "_deflate.pyd", "_cms.pyd", "_packbits.pyd", "_zstd.pyd", "_imcd.pyd")
    for name in pruned + kept:
        _write(codecs / name)
    summary = prune(root, "windows")
    for name in pruned:
        assert not (codecs / name).exists(), name
    for name in kept:
        assert (codecs / name).exists(), name
    assert summary["imagecodecs-unused"][0] == len(pruned)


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
    root, _payload = _build_bundle(tmp_path, "windows")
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
    excluded = _excluded_modules()
    assert {"scipy." + name for name in SCIPY_PRUNE_PACKAGES} <= excluded
    # scipy.optimize imports scipy.optimize._highspy unconditionally (linprog)
    # and OpenFocus calls scipy.optimize.least_squares; nothing under
    # scipy.optimize may be excluded.
    assert not any(name.startswith("scipy.optimize") for name in excluded)


def test_runtime_imported_modules_are_never_excluded():
    excluded = _excluded_modules()
    # dtcwt.numpy.transform3d imports pdb; scipy._lib._docscrape imports
    # pydoc; scipy.ndimage's array-API path pulls numpy.testing -> unittest.
    assert not {"pdb", "pydoc", "unittest"} & excluded
    # The widget stack plus QTest (ui/control_surface.py) must stay bundled.
    assert not {"PyQt6.QtCore", "PyQt6.QtGui", "PyQt6.QtWidgets", "PyQt6.QtNetwork",
                "PyQt6.QtSvg", "PyQt6.QtTest"} & excluded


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


_SCIPY_SURFACE = (importlib.util.find_spec("scipy") is not None
                  and importlib.util.find_spec("dtcwt") is not None)


@pytest.mark.skipif(not _SCIPY_SURFACE, reason="scipy/dtcwt are runtime dependencies")
def test_excluded_scipy_subpackages_are_not_needed_by_the_runtime_surface():
    """Every scipy exclusion in release.yml stays off the runtime import path.

    Imports AND exercises the entry points OpenFocus ships (median_filter,
    lsmr/lsqr, cKDTree.query, least_squares, a dtcwt forward transform) in a
    clean interpreter, then fails if any excluded module was loaded.
    """
    scipy_excluded = sorted(name for name in _excluded_modules()
                            if name.startswith("scipy."))
    assert scipy_excluded
    script = "\n".join([
        "import json, sys",
        "import numpy as np",
        # fusion_methods/dtcwt.py installs both shims before importing dtcwt;
        # upstream dtcwt 0.14 still calls np.asfarray/np.issubsctype, which
        # NumPy 2 removed. Mirror them so the probe matches the frozen app.
        "if not hasattr(np, 'asfarray'):",
        "    def _asfarray_compat(arr, dtype=None):",
        "        target = dtype or np.float64",
        "        return np.asarray(arr, dtype=(target if np.dtype(target).kind in ('f', 'c') else np.float64))",
        "    np.asfarray = _asfarray_compat",
        "if not hasattr(np, 'issubsctype'):",
        "    def _issubsctype_compat(arg1, arg2):",
        "        try:",
        "            d1 = arg1 if isinstance(arg1, np.dtype) else np.dtype(arg1)",
        "        except TypeError:",
        "            d1 = np.asarray(arg1).dtype",
        "        return np.issubdtype(d1, arg2 if isinstance(arg2, np.dtype) else np.dtype(arg2))",
        "    np.issubsctype = _issubsctype_compat",
        "import scipy.ndimage",
        "from scipy.sparse.linalg import LinearOperator, lsmr, lsqr",
        "from scipy.spatial import cKDTree",
        "from scipy.optimize import least_squares",
        "import dtcwt, dtcwt.coeffs",
        "scipy.ndimage.median_filter(np.ones((5, 5)), size=3)",
        "linear_op = LinearOperator((3, 3), matvec=lambda vector: vector,"
        " rmatvec=lambda vector: vector)",
        "lsmr(linear_op, np.ones(3))",
        "lsqr(linear_op, np.ones(3))",
        "cKDTree(np.zeros((2, 2))).query(np.zeros((1, 2)))",
        "least_squares(lambda parameters: parameters, np.zeros(2))",
        "dtcwt.Transform2d().forward(np.random.default_rng(0).random((16, 16)), nlevels=2)",
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'scipy')",
        "print(json.dumps(loaded))",
    ])
    proc = subprocess.run([sys.executable, "-c", script],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    loaded = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    for name in scipy_excluded:
        assert not any(module == name or module.startswith(name + ".")
                       for module in loaded), (
            f"{name} is excluded from the release builds but the runtime "
            "surface imports it")