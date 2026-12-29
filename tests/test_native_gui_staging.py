"""Native Qt6 GUI staging: clean stage output, prune unused Qt runtime files."""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import pytest

from tools import build_native_gui
from tools.build_native_gui import (
    STAGE_MANIFEST_NAME,
    clean_build_dir,
    clean_stage_dir,
    prune_stage,
    stage_shared_runtime,
    verify_stage_manifest,
    write_stage_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
_WINDOWS_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="shared native GUI runtime staging is Windows-only")


def _write(path: Path, content: bytes | str = "payload") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_bytes(content)
    return path


def _windows_stage(tmp_path: Path, *, executable: bytes = b"MZ openfocus-gui"):
    stage = tmp_path / "stage"
    exe = _write(stage / "openfocus-gui.exe", executable)
    for name in ("Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll",
                 "Qt6Network.dll", "Qt6Svg.dll", "dxcompiler.dll"):
        _write(stage / name)
    for relative in (
        "generic/qtuiotouchplugin.dll",
        "iconengines/qsvgicon.dll",
        "imageformats/qgif.dll",
        "imageformats/qjpeg.dll",
        "imageformats/qbmp.dll",
        "imageformats/qwebp.dll",
        "imageformats/qpng.dll",
        "imageformats/qico.dll",
        "imageformats/qsvg.dll",
        "networkinformation/qnetworklistmanager.dll",
        "platforms/qwindows.dll",
        "styles/qmodernwindowsstyle.dll",
        "tls/qcertonlybackend.dll",
        "tls/qschannelbackend.dll",
    ):
        _write(stage / relative)
    return stage, exe


def test_prune_removes_unused_qt_modules_and_keeps_required_runtime(tmp_path):
    stage, exe = _windows_stage(tmp_path)
    manifest = prune_stage(stage, exe)

    for gone in (
        "dxcompiler.dll",
        "Qt6Network.dll",
        "Qt6Svg.dll",
        "generic/qtuiotouchplugin.dll",
        "iconengines/qsvgicon.dll",
        "imageformats/qgif.dll",
        "imageformats/qsvg.dll",
        "networkinformation/qnetworklistmanager.dll",
        "tls/qcertonlybackend.dll",
        "tls/qschannelbackend.dll",
    ):
        assert not (stage / gone).exists(), gone
    for directory in ("generic", "iconengines", "networkinformation", "tls"):
        assert not (stage / directory).exists(), directory

    for kept in (
        "openfocus-gui.exe",
        "Qt6Core.dll",
        "Qt6Gui.dll",
        "Qt6Widgets.dll",
        "imageformats/qjpeg.dll",
        "imageformats/qbmp.dll",
        "imageformats/qwebp.dll",
        "imageformats/qpng.dll",
        "imageformats/qico.dll",
        "platforms/qwindows.dll",
        "styles/qmodernwindowsstyle.dll",
    ):
        assert (stage / kept).is_file(), kept

    assert manifest["unused_qt_modules"] == ["Qt6Network", "Qt6Svg"]
    assert "dxcompiler.dll" in manifest["pruned"]
    assert "Qt6Network.dll" in manifest["pruned"]
    assert "Qt6Core.dll" in manifest["required"]
    assert "imageformats/qjpeg.dll" in manifest["required"]


@pytest.mark.parametrize(
    ("executable", "unused", "kept_module", "removed_module", "kept_plugins", "removed_plugins"),
    [
        (
            b"MZ imports Qt6Network.dll",
            ["Qt6Svg"],
            "Qt6Network.dll",
            "Qt6Svg.dll",
            ("tls/qschannelbackend.dll", "networkinformation/qnetworklistmanager.dll"),
            ("iconengines/qsvgicon.dll", "imageformats/qsvg.dll"),
        ),
        (
            b"MZ imports Qt6Svg.dll",
            ["Qt6Network"],
            "Qt6Svg.dll",
            "Qt6Network.dll",
            ("iconengines/qsvgicon.dll", "imageformats/qsvg.dll"),
            ("tls/qschannelbackend.dll", "networkinformation/qnetworklistmanager.dll"),
        ),
    ],
)
def test_conditional_qt_module_pruning_follows_built_binary_references(
    tmp_path, executable, unused, kept_module, removed_module, kept_plugins, removed_plugins
):
    stage, exe = _windows_stage(tmp_path, executable=executable)
    manifest = prune_stage(stage, exe)

    assert manifest["unused_qt_modules"] == unused
    assert (stage / kept_module).is_file()
    assert not (stage / removed_module).exists()
    for relative in kept_plugins:
        assert (stage / relative).is_file(), relative
    for relative in removed_plugins:
        assert not (stage / relative).exists(), relative
    assert not (stage / "dxcompiler.dll").exists()
    assert not (stage / "imageformats/qgif.dll").exists()


def test_referenced_qt_modules_keep_module_and_plugin_trees(tmp_path):
    stage, exe = _windows_stage(tmp_path, executable=b"MZ Qt6Network.dll Qt6Svg.dll")
    manifest = prune_stage(stage, exe)

    assert manifest["unused_qt_modules"] == []
    for kept in (
        "Qt6Network.dll",
        "Qt6Svg.dll",
        "tls/qschannelbackend.dll",
        "networkinformation/qnetworklistmanager.dll",
        "iconengines/qsvgicon.dll",
        "imageformats/qsvg.dll",
    ):
        assert (stage / kept).is_file(), kept
    assert not (stage / "dxcompiler.dll").exists()
    assert not (stage / "imageformats/qgif.dll").exists()
    assert not (stage / "generic/qtuiotouchplugin.dll").exists()


def test_kept_runtime_library_references_also_keep_optional_module(tmp_path):
    stage, exe = _windows_stage(tmp_path)
    _write(stage / "Qt6Gui.dll", b"plugin bridge Qt6Network.dll")
    manifest = prune_stage(stage, exe)

    assert manifest["unused_qt_modules"] == ["Qt6Svg"]
    assert (stage / "Qt6Network.dll").is_file()
    assert (stage / "tls/qschannelbackend.dll").is_file()
    assert (stage / "networkinformation/qnetworklistmanager.dll").is_file()
    assert not (stage / "Qt6Svg.dll").exists()


def test_prune_handles_non_windows_library_names(tmp_path):
    stage = tmp_path / "stage"
    exe = _write(stage / "openfocus-gui", b"ELF openfocus-gui")
    for name in (
        "libQt6Core.so.6",
        "libQt6Gui.so.6",
        "libQt6Widgets.so.6",
        "libQt6Network.so.6",
        "libQt6Svg.so.6",
    ):
        _write(stage / name)
    for relative in (
        "platforms/libqxcb.so",
        "styles/libqfusion.so",
        "imageformats/libqgif.so",
        "imageformats/libqjpeg.so",
        "imageformats/libqbmp.so",
        "imageformats/libqwebp.so",
        "imageformats/libqpng.so",
        "imageformats/libqsvg.so",
        "iconengines/libqsvgicon.so",
        "networkinformation/libqnetworklistmanager.so",
        "tls/libqschannelbackend.so",
    ):
        _write(stage / relative)

    manifest = prune_stage(stage, exe)

    assert manifest["unused_qt_modules"] == ["Qt6Network", "Qt6Svg"]
    for kept in (
        "libQt6Core.so.6",
        "libQt6Gui.so.6",
        "libQt6Widgets.so.6",
        "platforms/libqxcb.so",
        "styles/libqfusion.so",
        "imageformats/libqjpeg.so",
        "imageformats/libqbmp.so",
        "imageformats/libqwebp.so",
        "imageformats/libqpng.so",
    ):
        assert (stage / kept).is_file(), kept
    for gone in (
        "libQt6Network.so.6",
        "libQt6Svg.so.6",
        "imageformats/libqgif.so",
        "imageformats/libqsvg.so",
        "iconengines/libqsvgicon.so",
        "networkinformation/libqnetworklistmanager.so",
        "tls/libqschannelbackend.so",
    ):
        assert not (stage / gone).exists(), gone


def test_clean_stage_dir_removes_stale_output(tmp_path):
    stage = tmp_path / "native-gui"
    _write(stage / "openfocus-gui.exe", b"old")
    _write(stage / "stale" / "leftover.dll", b"old")
    _write(stage / "old-plugin.tmp", b"old")

    clean_stage_dir(stage)

    assert stage.is_dir()
    assert list(stage.iterdir()) == []

    fresh = tmp_path / "fresh-stage"
    clean_stage_dir(fresh)
    assert fresh.is_dir()
    assert list(fresh.iterdir()) == []


def test_clean_stage_dir_refuses_to_remove_source_tree(monkeypatch, tmp_path):
    keep = _write(tmp_path / "keep.txt")
    monkeypatch.setattr(build_native_gui, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        clean_stage_dir(tmp_path)
    assert keep.is_file()


def test_clean_stage_dir_refuses_unrelated_nonempty_directory(tmp_path):
    victim = tmp_path / "unrelated"
    keep = _write(victim / "important.txt", "do not delete")
    with pytest.raises(ValueError):
        clean_stage_dir(victim)
    assert keep.read_text(encoding="utf-8") == "do not delete"


def test_clean_build_dir_removes_stale_cmake_build(tmp_path):
    build = tmp_path / "build"
    _write(build / "CMakeCache.txt", "cache")
    _write(build / "CMakeFiles" / "stale" / "leftover.txt", "old")

    clean_build_dir(build)

    assert build.is_dir()
    assert list(build.iterdir()) == []

    fresh = tmp_path / "fresh-build"
    clean_build_dir(fresh)
    assert fresh.is_dir()
    assert list(fresh.iterdir()) == []


def test_clean_build_dir_refuses_source_tree_and_non_cmake_directory(monkeypatch, tmp_path):
    keep = _write(tmp_path / "keep.txt")
    monkeypatch.setattr(build_native_gui, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="source tree"):
        clean_build_dir(tmp_path)
    assert keep.is_file()

    victim = tmp_path / "unrelated"
    important = _write(victim / "important.txt", "do not delete")
    with pytest.raises(ValueError, match="non-CMake build"):
        clean_build_dir(victim)
    assert important.read_text(encoding="utf-8") == "do not delete"


def test_build_native_gui_clean_refuses_non_cmake_build_dir(tmp_path, monkeypatch):
    qt = tmp_path / "Qt"
    _write(qt / "lib" / "cmake" / "Qt6" / "Qt6Config.cmake", "# marker")
    victim = tmp_path / "victim-build"
    keep = _write(victim / "important.txt", "do not delete")
    monkeypatch.setattr(build_native_gui, "_resolve_qt_prefix", lambda explicit: qt.resolve())

    with pytest.raises(ValueError, match="non-CMake build"):
        build_native_gui.build_native_gui(qt_prefix=qt, build_dir=victim, clean=True)
    assert keep.read_text(encoding="utf-8") == "do not delete"


def test_stage_manifest_round_trip_and_detects_drift(tmp_path):
    stage, exe = _windows_stage(tmp_path)
    manifest = prune_stage(stage, exe)
    manifest_path = write_stage_manifest(stage, manifest)

    assert manifest_path == stage.resolve() / STAGE_MANIFEST_NAME
    assert verify_stage_manifest(stage) == []

    (stage / "Qt6Core.dll").unlink()
    _write(stage / "dxcompiler.dll", b"reintroduced")
    errors = verify_stage_manifest(stage)

    assert "missing staged file Qt6Core.dll" in errors
    assert "pruned file present: dxcompiler.dll" in errors


def test_build_native_gui_cleans_and_prunes_stage(tmp_path, monkeypatch):
    qt = tmp_path / "Qt"
    _write(qt / "lib" / "cmake" / "Qt6" / "Qt6Config.cmake", "# marker")
    built_name = "openfocus-gui.exe" if sys.platform == "win32" else "openfocus-gui"
    build = tmp_path / "build"
    built_exe = _write(build / built_name, b"MZ freshly built")
    stage = tmp_path / "native-gui"
    _write(stage / "openfocus-gui.exe", b"stale executable")
    _write(stage / "stale" / "leftover.dll", b"stale")
    deploy = _write(
        qt / "bin" / ("windeployqt6.exe" if sys.platform == "win32" else "windeployqt"),
        b"deploy",
    )
    calls: list[tuple[list[str], Path]] = []

    monkeypatch.setattr(build_native_gui, "_resolve_qt_prefix", lambda explicit: qt.resolve())
    monkeypatch.setattr(build_native_gui, "_find_cmake", lambda: "cmake")
    monkeypatch.setattr(build_native_gui, "_find_built_executable", lambda build_root: built_exe)
    monkeypatch.setattr(build_native_gui, "_find_windeployqt", lambda qt_dir: deploy)

    def fake_run(command, **kwargs):
        calls.append((list(command), Path(kwargs["cwd"])))
        if not Path(command[0]).name.lower().startswith("windeployqt"):
            return None
        target = Path(kwargs["cwd"])
        assert (target / built_name).read_bytes() == b"MZ freshly built"
        for name in ("Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll",
                     "Qt6Network.dll", "Qt6Svg.dll", "dxcompiler.dll"):
            _write(target / name)
        _write(target / "imageformats" / "qjpeg.dll")
        _write(target / "imageformats" / "qgif.dll")
        _write(target / "platforms" / "qwindows.dll")
        _write(target / "tls" / "qschannelbackend.dll")

    monkeypatch.setattr(build_native_gui.subprocess, "run", fake_run)

    staged = build_native_gui.build_native_gui(
        qt_prefix=qt, build_dir=build, stage_dir=stage)

    assert staged == stage.resolve() / built_name
    assert not (stage / "stale").exists()
    assert not (stage / "dxcompiler.dll").exists()
    assert not (stage / "Qt6Network.dll").exists()
    assert not (stage / "Qt6Svg.dll").exists()
    assert not (stage / "tls").exists()
    assert (stage / "Qt6Core.dll").is_file()
    assert (stage / "imageformats" / "qjpeg.dll").is_file()
    assert (stage / "platforms" / "qwindows.dll").is_file()
    assert (stage / STAGE_MANIFEST_NAME).is_file()
    assert verify_stage_manifest(stage) == []

    deploy_calls = [command for command, _ in calls if command[0] == str(deploy)]
    assert len(deploy_calls) == 1
    if sys.platform == "win32":
        assert "--no-opengl-sw" in deploy_calls[0]
        assert "--no-system-d3d-compiler" in deploy_calls[0]
    else:
        assert "--no-opengl-sw" not in deploy_calls[0]


def _fake_pe(machine: int = 0x8664, version: tuple[int, int, int, int] | None = None) -> bytes:
    header = bytearray(0x100)
    header[:2] = b"MZ"
    pe_offset = 0x80
    struct.pack_into("<I", header, 0x3C, pe_offset)
    header[pe_offset:pe_offset + 4] = b"PE\0\0"
    struct.pack_into("<H", header, pe_offset + 4, machine)
    payload = bytes(header)
    if version is not None:
        major, minor, patch, build = version
        payload += struct.pack(
            "<IIII", 0xFEEF04BD, 0x10000, (major << 16) | minor, (patch << 16) | build)
    return payload


def _shared_runtime(tmp_path: Path, *, machine: int = 0x8664):
    runtime = tmp_path / "OpenFocus" / "_openfocus_runtime_v9.9.9"
    qt_root = runtime / "PyQt6" / "Qt6"
    bin_dir = qt_root / "bin"
    plugins = qt_root / "plugins"
    _write(bin_dir / "Qt6Core.dll", _fake_pe(machine, (6, 12, 0, 0)))
    for name in ("Qt6Gui.dll", "Qt6Widgets.dll", "Qt6Network.dll"):
        _write(bin_dir / name, _fake_pe(machine))
    for relative in (
        "platforms/qwindows.dll",
        "styles/qmodernwindowsstyle.dll",
        "imageformats/qjpeg.dll",
    ):
        _write(plugins / relative, _fake_pe(machine))
    qt = tmp_path / "Qt"
    _write(qt / "lib" / "cmake" / "Qt6" / "Qt6Config.cmake", "# marker")
    _write(qt / "bin" / "Qt6Core.dll", _fake_pe(machine, (6, 8, 3, 0)))
    built = _write(
        tmp_path / "build" / "openfocus-gui.exe",
        _fake_pe(machine) + b" imports Qt6Core.dll Qt6Gui.dll Qt6Widgets.dll Qt6Network.dll",
    )
    return runtime, qt_root, bin_dir, plugins, qt, built


@_WINDOWS_ONLY
def test_shared_runtime_stages_exe_and_config_without_copying_qt(tmp_path, monkeypatch):
    runtime, qt_root, bin_dir, _plugins, qt, built = _shared_runtime(tmp_path)
    qt_before = {
        path.relative_to(qt_root): path.read_bytes()
        for path in qt_root.rglob("*") if path.is_file()
    }
    calls = []

    def fake_run(command, **kwargs):
        calls.append((list(command), Path(kwargs["cwd"])))

    monkeypatch.setattr(build_native_gui, "_resolve_qt_prefix", lambda explicit: qt.resolve())
    monkeypatch.setattr(build_native_gui, "_find_cmake", lambda: "cmake")
    monkeypatch.setattr(build_native_gui, "_find_built_executable", lambda build_root: built)
    monkeypatch.setattr(build_native_gui.subprocess, "run", fake_run)

    staged = build_native_gui.build_native_gui(
        qt_prefix=qt, build_dir=tmp_path / "build", shared_runtime=runtime)

    assert staged == bin_dir.resolve() / "openfocus-gui.exe"
    assert all(Path(command[0]).name.lower().startswith("cmake") for command, _ in calls)
    assert not (runtime.parent / "native-gui").exists()
    assert (bin_dir / "openfocus-gui.exe").read_bytes() == built.read_bytes()
    assert (bin_dir / "qt.conf").read_text(encoding="utf-8") == "[Paths]\nPrefix=..\n"
    for path, content in qt_before.items():
        assert (qt_root / path).read_bytes() == content
    manifest_text = (bin_dir / STAGE_MANIFEST_NAME).read_text(encoding="utf-8")
    assert '"layout": "shared-runtime"' in manifest_text
    assert "bin/Qt6Network.dll" in manifest_text
    assert "plugins/platforms/qwindows.dll" in manifest_text
    assert verify_stage_manifest(bin_dir) == []


@_WINDOWS_ONLY
def test_shared_runtime_rejects_missing_referenced_qt_library(tmp_path):
    runtime, _qt_root, bin_dir, _plugins, qt, built = _shared_runtime(tmp_path)
    (bin_dir / "Qt6Network.dll").unlink()

    with pytest.raises(FileNotFoundError, match="qt6network.dll"):
        stage_shared_runtime(built, runtime, qt_dir=qt)
    assert not (bin_dir / "openfocus-gui.exe").exists()


@_WINDOWS_ONLY
def test_shared_runtime_rejects_missing_required_plugin(tmp_path):
    runtime, _qt_root, _bin_dir, plugins, qt, built = _shared_runtime(tmp_path)
    (plugins / "platforms" / "qwindows.dll").unlink()

    with pytest.raises(FileNotFoundError, match="platforms/qwindows.dll"):
        stage_shared_runtime(built, runtime, qt_dir=qt)


@_WINDOWS_ONLY
def test_shared_runtime_rejects_architecture_mismatch(tmp_path):
    runtime, _qt_root, bin_dir, _plugins, qt, built = _shared_runtime(tmp_path)
    _write(bin_dir / "Qt6Gui.dll", _fake_pe(0xAA64))

    with pytest.raises(RuntimeError, match="architecture mismatch"):
        stage_shared_runtime(built, runtime, qt_dir=qt)


@_WINDOWS_ONLY
def test_shared_runtime_rejects_older_bundled_qt(tmp_path):
    runtime, _qt_root, bin_dir, _plugins, qt, built = _shared_runtime(tmp_path)
    _write(bin_dir / "Qt6Core.dll", _fake_pe(0x8664, (6, 7, 3, 0)))

    with pytest.raises(RuntimeError, match="older than the Qt used to build"):
        stage_shared_runtime(built, runtime, qt_dir=qt)


@_WINDOWS_ONLY
def test_shared_runtime_manifest_detects_missing_shared_file(tmp_path):
    runtime, _qt_root, bin_dir, _plugins, qt, built = _shared_runtime(tmp_path)
    stage_shared_runtime(built, runtime, qt_dir=qt)

    (runtime / "PyQt6" / "Qt6" / "plugins" / "platforms" / "qwindows.dll").unlink()
    errors = verify_stage_manifest(bin_dir)

    assert "missing shared runtime file plugins/platforms/qwindows.dll" in errors


def test_installer_cleans_native_gui_on_upgrade_and_uninstall():
    iss = (ROOT / "OpenFocus.iss").read_text(encoding="utf-8")
    install_block = iss.split("[InstallDelete]", 1)[1].split("[UninstallDelete]", 1)[0]
    uninstall_block = iss.split("[UninstallDelete]", 1)[1].split("[Files]", 1)[0]
    icons_block = iss.split("[Icons]", 1)[1].split("[Registry]", 1)[0]
    assert r'Name: "{app}\native-gui"' in install_block
    assert r'Name: "{app}\native-gui"' in uninstall_block
    assert r'Name: "{app}\_openfocus_runtime_*"' in uninstall_block
    native_shortcut = [line for line in icons_block.splitlines() if "Native C++ UI" in line]
    assert len(native_shortcut) == 1
    assert r'Filename: "{app}\{#MyAppExeName}"' in native_shortcut[0]
    assert 'Parameters: "--native-gui"' in native_shortcut[0]
    assert r"Check: FileExists(ExpandConstant('{app}\OpenFocus.exe'))" in native_shortcut[0]
    assert "_openfocus_runtime_" not in native_shortcut[0]


def test_installer_explorer_drop_target_registers_native_shell_server():
    iss = (ROOT / "OpenFocus.iss").read_text(encoding="utf-8")
    clsid = "08A1D5C2-DB59-4A62-AC2B-ED9E960A986E"
    local_server_marker = "CLSID\\{{" + clsid + "}\\LocalServer32"
    local_server = [
        line for line in iss.splitlines()
        if local_server_marker in line
    ]
    assert len(local_server) == 1
    assert r'ValueData: """{app}\{#MyAppExeName}"" --shell-server"' in local_server[0]
    assert r"Check: FileExists(ExpandConstant('{app}\OpenFocus.exe'))" in local_server[0]
    assert "_openfocus_runtime_" not in local_server[0]
    assert "Tasks: explorercontext" in local_server[0]
    drop_targets = [
        line for line in iss.splitlines()
        if r"OpenFocus.Import\DropTarget" in line and 'ValueName: "Clsid"' in line
    ]
    assert len(drop_targets) == 2
    drop_clsid = 'ValueData: "{{' + clsid + '}"'
    assert all(drop_clsid in line for line in drop_targets)


def test_native_gui_target_links_qt_widgets_with_network_only():
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    link = re.search(r"target_link_libraries\s*\(\s*openfocus-gui\b(.*?)\)", cmake, re.S)
    assert link, "openfocus-gui target_link_libraries not found"
    assert set(re.findall(r"Qt6::\w+", link.group(1))) == {
        "Qt6::Core", "Qt6::Gui", "Qt6::Widgets", "Qt6::Network"}
    package = re.search(r"find_package\s*\(\s*Qt6\s+COMPONENTS\s+([^)]*)\)", cmake)
    assert package, "Qt6 find_package components not found"
    assert set(package.group(1).split()) - {"REQUIRED"} == {
        "Core", "Gui", "Widgets", "Network"}

    source = (ROOT / "cpp" / "native_gui_main.cpp").read_text(encoding="utf-8")
    for header in ("QNetwork", "QtNetwork", "QSvg", "QtSvg"):
        assert header not in source, header
