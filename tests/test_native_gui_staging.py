"""Native Qt6 GUI staging: clean stage output, prune unused Qt runtime files."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from tools import build_native_gui
from tools.build_native_gui import (
    STAGE_MANIFEST_NAME,
    clean_stage_dir,
    prune_stage,
    verify_stage_manifest,
    write_stage_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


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


def test_installer_cleans_native_gui_on_upgrade_and_uninstall():
    iss = (ROOT / "OpenFocus.iss").read_text(encoding="utf-8")
    install_block = iss.split("[InstallDelete]", 1)[1].split("[UninstallDelete]", 1)[0]
    uninstall_block = iss.split("[UninstallDelete]", 1)[1].split("[Files]", 1)[0]
    assert r'Name: "{app}\native-gui"' in install_block
    assert r'Name: "{app}\native-gui"' in uninstall_block


def test_prune_targets_are_not_linked_by_native_gui_target():
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    link = re.search(r"target_link_libraries\s*\(\s*openfocus-gui\b(.*?)\)", cmake, re.S)
    assert link, "openfocus-gui target_link_libraries not found"
    assert set(re.findall(r"Qt6::\w+", link.group(1))) == {
        "Qt6::Core", "Qt6::Gui", "Qt6::Widgets"}
    package = re.search(r"find_package\s*\(\s*Qt6\s+COMPONENTS\s+([^)]*)\)", cmake)
    assert package, "Qt6 find_package components not found"
    assert set(package.group(1).split()) - {"REQUIRED"} == {"Core", "Gui", "Widgets"}

    source = (ROOT / "cpp" / "native_gui_main.cpp").read_text(encoding="utf-8")
    for header in ("QNetwork", "QtNetwork", "QSvg", "QtSvg"):
        assert header not in source, header
