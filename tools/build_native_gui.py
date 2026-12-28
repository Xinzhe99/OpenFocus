"""Build and stage the native Qt6 C++ desktop frontend (openfocus-gui)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

STAGE_MANIFEST_NAME = "native-gui-stage-manifest.json"
STAGE_MANIFEST_SCHEMA = 1

# Frozen Windows builds already ship PyQt6/Qt6/{bin,plugins} from the
# PyInstaller runtime. The native GUI executable can live beside those DLLs
# and reuse the existing plugins instead of carrying a second windeployqt
# runtime in dist/OpenFocus/native-gui.
SHARED_RUNTIME_LAYOUT = "shared-runtime"
SHARED_QT_ROOT_RELATIVE = Path("PyQt6") / "Qt6"
SHARED_QT_BIN_RELATIVE = SHARED_QT_ROOT_RELATIVE / "bin"
SHARED_QT_PLUGINS_RELATIVE = SHARED_QT_ROOT_RELATIVE / "plugins"
SHARED_QT_CONF_NAME = "qt.conf"
SHARED_QT_CONF_CONTENT = "[Paths]\nPrefix=..\n"
SHARED_REQUIRED_PLUGINS = (
    "platforms/qwindows.dll",
    "styles/qmodernwindowsstyle.dll",
    "imageformats/qjpeg.dll",
)
_SHARED_FORBIDDEN_STAGE_DIRS = frozenset({
    "plugins", "platforms", "styles", "imageformats", "iconengines",
    "tls", "networkinformation", "generic",
})
_IMPORT_QT_DLL_RE = re.compile(rb"qt6[a-z0-9_]+\.dll")
_IMPORT_COMPILER_DLL_RE = re.compile(
    rb"(?:vcruntime|msvcp|concrt|vccorlib)[a-z0-9_]*\.dll|"
    rb"lib(?:gcc_s_seh-1|stdc\+\+-6|winpthread-1)\.dll"
)
_PE_MACHINE_NAMES = {0x8664: "x64", 0x86: "x86", 0xAA64: "arm64"}
_VS_FIXED_FILE_INFO_SIGNATURE = struct.pack("<I", 0xFEEF04BD)

# openfocus-gui links Qt6::Core, Qt6::Gui, Qt6::Widgets and Qt6::Network (see
# CMakeLists.txt). windeployqt still copies optional Qt modules and the plugins
# that belong to them; each module below is removed only after scanning the
# built executable and the kept Qt runtime libraries and finding no reference
# to it.
_CONDITIONAL_QT_MODULES = {
    "Qt6Network": {
        "marker": b"qt6network",
        "plugin_categories": ("tls", "networkinformation"),
        "plugin_files": {},
    },
    "Qt6Svg": {
        "marker": b"qt6svg",
        "plugin_categories": (),
        "plugin_files": {"iconengines": ("qsvgicon",), "imageformats": ("qsvg",)},
    },
}

# windeployqt artifacts the native GUI never loads on any platform.
_ALWAYS_PRUNED_BASENAMES = frozenset({"dxcompiler.dll"})
_ALWAYS_PRUNED_PLUGIN_FILES = {
    "generic": frozenset({"qtuiotouchplugin"}),
    "imageformats": frozenset({"qgif"}),
}

# Runtime pieces the stage must keep when windeployqt deployed them.
_REQUIRED_QT_MODULE_STEMS = frozenset({"qt6core", "qt6gui", "qt6widgets"})
_REQUIRED_IMAGE_FORMAT_PREFIXES = ("qjpeg", "qbmp", "qwebp", "qpng", "qtiff", "qico")


def _library_stem(name: str) -> str:
    """Lowercased module stem for a library or plugin filename."""
    head = name.split(".", 1)[0]
    if head[:3].lower() == "lib":
        head = head[3:]
    return head.lower()


def _plugin_category(relative: Path) -> str | None:
    """Plugin directory holding ``relative`` (flat or under ``plugins/``)."""
    parts = tuple(part.lower() for part in relative.parts)
    if len(parts) >= 3 and parts[0] == "plugins":
        return parts[1]
    if len(parts) >= 2:
        return parts[0]
    return None


def _is_protected_runtime_file(relative: Path) -> bool:
    """True for Qt core libraries and plugins the native GUI always needs."""
    category = _plugin_category(relative)
    stem = _library_stem(relative.name)
    if _library_stem(relative.parts[0]) in _REQUIRED_QT_MODULE_STEMS:
        return True
    if category in ("platforms", "styles"):
        return True
    return category == "imageformats" and stem.startswith(_REQUIRED_IMAGE_FORMAT_PREFIXES)


def _stage_files(stage_root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(stage_root):
        dirnames.sort()
        current = Path(dirpath)
        files.extend(current / name for name in sorted(filenames))
    return files


def _runtime_scan_files(stage_root: Path, staged_executable: Path) -> list[Path]:
    """Binaries whose references decide whether optional Qt modules are used."""
    conditional_stems = {_library_stem(name) for name in _CONDITIONAL_QT_MODULES}
    paths = [staged_executable]
    for entry in sorted(stage_root.iterdir(), key=lambda item: item.name.lower()):
        stem = _library_stem(entry.name)
        if entry.is_file():
            if stem.startswith("qt6") and stem not in conditional_stems:
                paths.append(entry)
        elif entry.is_dir() and entry.name.lower().endswith(".framework"):
            if stem in conditional_stems:
                continue
            for dirpath, _dirnames, filenames in os.walk(entry):
                paths.extend(Path(dirpath) / name for name in sorted(filenames))
    return paths


def _scan_binary_markers(paths: list[Path], markers: tuple[bytes, ...]) -> set[bytes]:
    """Return markers found in any binary; unreadable binaries keep every module."""
    pending = set(markers)
    found: set[bytes] = set()
    if not pending:
        return found
    overlap = max(len(marker) for marker in pending) - 1
    for path in paths:
        if not pending:
            break
        try:
            with path.open("rb") as handle:
                tail = b""
                while pending:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        break
                    data = (tail + chunk).lower()
                    for marker in tuple(pending):
                        if marker in data:
                            pending.remove(marker)
                            found.add(marker)
                    tail = data[-overlap:] if overlap else b""
        except OSError:
            # Keep optional modules when verification cannot read a binary.
            return set(markers)
    return found


def _referenced_qt_modules(stage_root: Path, staged_executable: Path) -> set[str]:
    by_marker = {
        config["marker"]: module for module, config in _CONDITIONAL_QT_MODULES.items()
    }
    paths = _runtime_scan_files(stage_root, staged_executable)
    found = _scan_binary_markers(paths, tuple(by_marker))
    return {by_marker[marker] for marker in found}


_STAGE_MARKER_NAMES = frozenset({
    STAGE_MANIFEST_NAME.lower(), "openfocus-gui.exe", "openfocus-gui",
})
_BUILD_MARKER_NAMES = frozenset({"cmakecache.txt", "cmakefiles"})


def _clean_directory(directory: Path, *, kind: str, marker_names: frozenset[str]) -> None:
    """Recreate a dedicated ``kind`` directory after safety checks."""
    path = Path(os.path.abspath(directory))
    resolved = path.resolve()
    if resolved == ROOT or resolved in ROOT.parents:
        raise ValueError(f"refusing to clean {kind} directory that contains the source tree: {resolved}")
    if resolved == Path(resolved.anchor) or resolved == Path.home().resolve():
        raise ValueError(f"refusing to clean filesystem root or home directory: {resolved}")
    if path.is_symlink():
        raise ValueError(f"refusing to clean symlinked {kind} directory: {path}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{kind} path exists and is not a directory: {path}")
        entries = list(path.iterdir())
        if entries:
            names = {entry.name.lower() for entry in entries}
            if not (names & marker_names):
                raise ValueError(
                    f"refusing to clean non-{kind} directory with existing files: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def clean_stage_dir(stage_root: Path) -> None:
    """Recreate a dedicated stage directory so stale deploy output cannot linger."""
    _clean_directory(stage_root, kind="stage", marker_names=_STAGE_MARKER_NAMES)


def clean_build_dir(build_root: Path) -> None:
    """Recreate a CMake build directory so stale build output cannot linger."""
    _clean_directory(build_root, kind="CMake build", marker_names=_BUILD_MARKER_NAMES)


def prune_stage(stage_root: Path, staged_executable: Path) -> dict:
    """Remove unused windeployqt files and return the stage manifest payload."""
    stage_root = stage_root.resolve()
    if not stage_root.is_dir():
        raise FileNotFoundError(f"stage directory not found: {stage_root}")
    staged = staged_executable.resolve()
    if not staged.is_file() or staged.parent != stage_root:
        raise FileNotFoundError(f"staged executable not found in {stage_root}: {staged_executable}")

    used_modules = _referenced_qt_modules(stage_root, staged)
    unused_modules = sorted(name for name in _CONDITIONAL_QT_MODULES if name not in used_modules)
    unused_stems = {_library_stem(name) for name in unused_modules}
    unused_categories: set[str] = set()
    unused_plugin_files: dict[str, set[str]] = {}
    for module in unused_modules:
        config = _CONDITIONAL_QT_MODULES[module]
        unused_categories.update(config["plugin_categories"])
        for category, stems in config["plugin_files"].items():
            unused_plugin_files.setdefault(category, set()).update(stems)

    removals: list[Path] = []
    for path in _stage_files(stage_root):
        relative = path.relative_to(stage_root)
        if relative.as_posix() == STAGE_MANIFEST_NAME:
            continue
        stem = _library_stem(path.name)
        category = _plugin_category(relative)
        should_remove = (
            path.name.lower() in _ALWAYS_PRUNED_BASENAMES
            or _library_stem(relative.parts[0]) in unused_stems
            or (category in _ALWAYS_PRUNED_PLUGIN_FILES
                and stem in _ALWAYS_PRUNED_PLUGIN_FILES[category])
            or category in unused_categories
            or (category in unused_plugin_files
                and stem in unused_plugin_files[category])
        )
        if should_remove and not _is_protected_runtime_file(relative):
            removals.append(path)

    pruned: list[str] = []
    for path in removals:
        path.unlink(missing_ok=True)
        pruned.append(path.relative_to(stage_root).as_posix())
    for path in sorted(removals, key=lambda item: len(item.parts), reverse=True):
        parent = path.parent
        while parent != stage_root and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent

    remaining = sorted(
        path.relative_to(stage_root).as_posix() for path in _stage_files(stage_root)
    )
    staged_relative = staged.relative_to(stage_root).as_posix()
    if staged_relative not in remaining:
        raise RuntimeError(f"staged executable was removed during pruning: {staged_relative}")
    return {
        "schema": STAGE_MANIFEST_SCHEMA,
        "platform": "windows" if sys.platform == "win32" else sys.platform,
        "executable": staged_relative,
        "unused_qt_modules": unused_modules,
        "pruned": sorted(pruned),
        "required": remaining,
    }


def write_stage_manifest(stage_root: Path, manifest: dict) -> Path:
    """Write the deterministic stage manifest next to the deployed runtime."""
    path = stage_root.resolve() / STAGE_MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def verify_stage_manifest(stage_root: Path) -> list[str]:
    """Check the staged runtime still matches its manifest; return errors."""
    root = stage_root.resolve()
    try:
        manifest = json.loads((root / STAGE_MANIFEST_NAME).read_text(encoding="utf-8"))
    except OSError:
        return [f"missing {STAGE_MANIFEST_NAME}"]
    except ValueError:
        return [f"invalid {STAGE_MANIFEST_NAME}"]
    errors: list[str] = []
    if manifest.get("schema") != STAGE_MANIFEST_SCHEMA:
        errors.append(f"unsupported stage manifest schema: {manifest.get('schema')!r}")
    required = manifest.get("required")
    pruned = manifest.get("pruned")
    if not isinstance(required, list) or not isinstance(pruned, list):
        return errors + ["stage manifest required/pruned must be lists"]
    for relative in required:
        if not (root / relative).is_file():
            errors.append(f"missing staged file {relative}")
    for relative in pruned:
        if (root / relative).exists():
            errors.append(f"pruned file present: {relative}")
    layout = manifest.get("layout", "standalone")
    if layout == SHARED_RUNTIME_LAYOUT:
        errors.extend(_verify_shared_manifest(root, manifest))
    elif layout != "standalone":
        errors.append(f"unsupported native GUI stage layout: {layout!r}")
    return errors


def _verify_shared_manifest(root: Path, manifest: dict) -> list[str]:
    """Check a shared-runtime stage still resolves to the bundled Qt runtime."""
    errors: list[str] = []
    qt_root_relative = manifest.get("qt_root")
    shared_required = manifest.get("shared_required")
    if not isinstance(qt_root_relative, str) or not isinstance(shared_required, list):
        return ["shared stage manifest needs qt_root and shared_required"]
    qt_root = (root / qt_root_relative).resolve()
    for relative in shared_required:
        if not (qt_root / relative).is_file():
            errors.append(f"missing shared runtime file {relative}")
    for name in sorted(_SHARED_FORBIDDEN_STAGE_DIRS):
        if (root / name).exists():
            errors.append(f"duplicated Qt plugin directory in native stage: {name}")
    try:
        qt_conf = (root / SHARED_QT_CONF_NAME).read_text(encoding="utf-8")
    except OSError:
        return errors + [f"missing {SHARED_QT_CONF_NAME}"]
    lines = {line.replace(" ", "").strip().lower() for line in qt_conf.splitlines()}
    if "[paths]" not in lines or "prefix=.." not in lines:
        errors.append(f"unexpected {SHARED_QT_CONF_NAME} contents")
    return errors


def _pe_machine(path: Path) -> int:
    """Return the COFF machine type from a PE file header."""
    with path.open("rb") as handle:
        header = handle.read(0x1000)
    if header[:2] != b"MZ" or len(header) < 0x40:
        raise ValueError(f"not a PE executable: {path}")
    pe_offset = struct.unpack_from("<I", header, 0x3C)[0]
    if pe_offset + 6 > len(header) or header[pe_offset:pe_offset + 4] != b"PE\0\0":
        raise ValueError(f"invalid PE header: {path}")
    return struct.unpack_from("<H", header, pe_offset + 4)[0]


def _pe_file_version(path: Path) -> tuple[int, int, int, int] | None:
    """Read the VS_FIXEDFILEINFO version tuple without loading the whole DLL."""
    overlap = len(_VS_FIXED_FILE_INFO_SIGNATURE) - 1
    tail = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                return None
            data = tail + chunk
            index = data.find(_VS_FIXED_FILE_INFO_SIGNATURE)
            if index >= 0:
                if index + 16 <= len(data):
                    _struct_version, version_ms, version_ls = struct.unpack_from("<III", data, index + 4)
                    return (
                        version_ms >> 16,
                        version_ms & 0xFFFF,
                        version_ls >> 16,
                        version_ls & 0xFFFF,
                    )
                tail = data[index:]
            else:
                tail = data[-overlap:] if overlap else b""


def _binary_import_names(executable: Path) -> tuple[set[str], set[str]]:
    """Return lowercased Qt DLL and compiler runtime names imported by the exe."""
    data = executable.read_bytes().lower()
    qt_names = {match.group(0).decode("ascii") for match in _IMPORT_QT_DLL_RE.finditer(data)}
    compiler_names = {
        match.group(0).decode("ascii") for match in _IMPORT_COMPILER_DLL_RE.finditer(data)
    }
    return qt_names, compiler_names


def _find_file_ci(directory: Path, lower_name: str) -> Path | None:
    try:
        entries = sorted(directory.iterdir(), key=lambda entry: entry.name.lower())
    except OSError:
        return None
    for entry in entries:
        if entry.is_file() and entry.name.lower() == lower_name:
            return entry
    return None


def stage_shared_runtime(
    built_executable: Path,
    runtime_root: Path,
    *,
    qt_dir: Path,
) -> Path:
    """Stage the native GUI into an existing frozen PyQt6/Qt6 runtime.

    The executable, its plugin configuration and the stage manifest land in
    ``<runtime_root>/PyQt6/Qt6/bin`` beside the already bundled Qt DLLs. No Qt
    library or plugin is copied, so the frozen package keeps one Qt runtime.
    """
    if sys.platform != "win32":
        raise ValueError("shared native GUI runtime staging is Windows-only")
    executable = built_executable.resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"built native GUI executable not found: {built_executable}")
    runtime_root = runtime_root.resolve()
    qt_root = runtime_root / SHARED_QT_ROOT_RELATIVE
    bin_dir = runtime_root / SHARED_QT_BIN_RELATIVE
    plugins_dir = runtime_root / SHARED_QT_PLUGINS_RELATIVE
    if not bin_dir.is_dir() or not plugins_dir.is_dir():
        raise FileNotFoundError(
            f"frozen PyQt6/Qt6 runtime layout not found under {runtime_root} "
            "(expected PyQt6/Qt6/bin and PyQt6/Qt6/plugins)"
        )

    qt_imports, compiler_imports = _binary_import_names(executable)
    required_qt = {"qt6core.dll", "qt6gui.dll", "qt6widgets.dll"} | qt_imports
    resolved_qt: dict[str, Path] = {}
    missing_qt: list[str] = []
    for name in sorted(required_qt):
        found = _find_file_ci(bin_dir, name)
        if found is None:
            missing_qt.append(name)
        else:
            resolved_qt[name] = found
    if missing_qt:
        raise FileNotFoundError(
            "bundled Qt runtime is missing libraries required by openfocus-gui: "
            + ", ".join(missing_qt)
        )

    missing_plugins = [
        relative for relative in SHARED_REQUIRED_PLUGINS
        if not (plugins_dir / relative).is_file()
    ]
    if missing_plugins:
        raise FileNotFoundError(
            "bundled Qt runtime is missing plugins required by openfocus-gui: "
            + ", ".join(missing_plugins)
        )

    executable_machine = _pe_machine(executable)
    for _name, path in sorted(resolved_qt.items()):
        runtime_machine = _pe_machine(path)
        if runtime_machine != executable_machine:
            raise RuntimeError(
                f"architecture mismatch: openfocus-gui is "
                f"{_PE_MACHINE_NAMES.get(executable_machine, hex(executable_machine))}, "
                f"bundled {path.name} is "
                f"{_PE_MACHINE_NAMES.get(runtime_machine, hex(runtime_machine))}"
            )

    build_core = qt_dir / "bin" / "Qt6Core.dll"
    if build_core.is_file():
        build_version = _pe_file_version(build_core)
        runtime_version = _pe_file_version(resolved_qt["qt6core.dll"])
        if build_version and runtime_version and runtime_version < build_version:
            raise RuntimeError(
                "bundled Qt runtime is older than the Qt used to build openfocus-gui: "
                + ".".join(str(part) for part in runtime_version)
                + " < " + ".".join(str(part) for part in build_version)
            )

    compiler_copies: list[tuple[Path, str]] = []
    search_dirs = [executable.parent, qt_dir / "bin"]
    for name in sorted(compiler_imports):
        if _find_file_ci(bin_dir, name) is not None:
            continue
        source = None
        for directory in search_dirs:
            source = _find_file_ci(directory, name)
            if source is not None:
                break
        if source is None:
            raise FileNotFoundError(
                f"compiler runtime {name} required by openfocus-gui is missing "
                "from both the shared runtime and the build Qt prefix"
            )
        compiler_copies.append((source, source.name))

    staged = bin_dir / executable.name
    shutil.copy2(executable, staged)
    (bin_dir / SHARED_QT_CONF_NAME).write_text(SHARED_QT_CONF_CONTENT, encoding="utf-8")
    for source, target_name in compiler_copies:
        shutil.copy2(source, bin_dir / target_name)

    shared_required = sorted(
        [path.relative_to(qt_root).as_posix() for path in resolved_qt.values()]
        + [f"plugins/{relative}" for relative in SHARED_REQUIRED_PLUGINS]
    )
    manifest = {
        "schema": STAGE_MANIFEST_SCHEMA,
        "layout": SHARED_RUNTIME_LAYOUT,
        "platform": "windows",
        "executable": staged.name,
        "qt_root": os.path.relpath(qt_root, bin_dir).replace(os.sep, "/"),
        "required": sorted([staged.name, SHARED_QT_CONF_NAME]),
        "shared_required": shared_required,
        "unused_qt_modules": [],
        "pruned": [],
    }
    write_stage_manifest(bin_dir, manifest)
    errors = verify_stage_manifest(bin_dir)
    if errors:
        raise RuntimeError("shared native GUI stage verification failed: " + "; ".join(errors))
    return staged


def _find_cmake() -> str:
    cmake = shutil.which("cmake")
    if cmake:
        return cmake
    candidate = Path(sys.executable).with_name("cmake.exe" if sys.platform == "win32" else "cmake")
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("cmake not found in PATH or active Python environment")


def _resolve_qt_prefix(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    for value in (os.environ.get("OPENFOCUS_QT_PREFIX", ""), os.environ.get("CMAKE_PREFIX_PATH", "")):
        for entry in value.split(os.pathsep):
            candidate = Path(entry)
            if (candidate / "lib" / "cmake" / "Qt6").is_dir():
                return candidate.resolve()
    raise FileNotFoundError(
        "Qt6 prefix not found. Pass --qt-prefix or set OPENFOCUS_QT_PREFIX/CMAKE_PREFIX_PATH."
    )


def _find_built_executable(build_dir: Path) -> Path:
    names = ["openfocus-gui.exe"] if sys.platform == "win32" else ["openfocus-gui"]
    candidates = [build_dir / name for name in names]
    if sys.platform == "win32":
        candidates.extend(build_dir / "Release" / name for name in names)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"openfocus-gui executable not found; checked: {checked}")


def _find_windeployqt(qt_prefix: Path) -> Path:
    names = ["windeployqt6.exe", "windeployqt.exe"] if sys.platform == "win32" else ["windeployqt"]
    for name in names:
        candidate = qt_prefix / "bin" / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"windeployqt not found under {qt_prefix / 'bin'}")


def build_native_gui(
    *,
    qt_prefix: Path | None = None,
    build_dir: Path | None = None,
    stage_dir: Path | None = None,
    shared_runtime: Path | None = None,
    generator: str | None = None,
    clean: bool = False,
) -> Path:
    """Configure, build, and optionally stage openfocus-gui.

    ``stage_dir`` produces a standalone windeployqt deployment for local use.
    ``shared_runtime`` stages only the executable and metadata into an existing
    frozen PyQt6/Qt6 runtime so the release keeps one Qt runtime.
    """
    if stage_dir is not None and shared_runtime is not None:
        raise ValueError("stage_dir and shared_runtime are mutually exclusive")
    qt_dir = _resolve_qt_prefix(qt_prefix)
    if not (qt_dir / "lib" / "cmake" / "Qt6").is_dir():
        raise FileNotFoundError(f"Qt6 CMake package not found under {qt_dir}")
    build_root = Path(os.path.abspath(build_dir or (ROOT / "build" / "native-gui")))
    if clean:
        clean_build_dir(build_root)
    build_root = build_root.resolve()
    build_root.mkdir(parents=True, exist_ok=True)

    cmake = _find_cmake()
    configure = [
        cmake,
        "-S", str(ROOT),
        "-B", str(build_root),
        "-DOPENFOCUS_BUILD_NATIVE_GUI=ON",
        "-DOPENFOCUS_BUILD_PYTHON=OFF",
        "-DOPENFOCUS_BUILD_NATIVE_CLI=OFF",
        "-DOPENFOCUS_BUILD_C_API_SHARED=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_PREFIX_PATH={qt_dir}",
    ]
    if generator:
        configure.extend(["-G", generator])
    subprocess.run(configure, check=True, cwd=str(ROOT))
    subprocess.run(
        [cmake, "--build", str(build_root), "--config", "Release", "--target", "openfocus-gui", "--parallel"],
        check=True,
        cwd=str(ROOT),
    )
    executable = _find_built_executable(build_root)

    if shared_runtime is not None:
        return stage_shared_runtime(executable, shared_runtime, qt_dir=qt_dir)
    if stage_dir is None:
        return executable
    stage_root = stage_dir.resolve()
    clean_stage_dir(stage_root)
    staged = stage_root / executable.name
    shutil.copy2(executable, staged)
    deploy = _find_windeployqt(qt_dir)
    deploy_args = [str(deploy), "--release", "--no-translations"]
    if sys.platform == "win32":
        deploy_args.extend(["--no-opengl-sw", "--no-system-d3d-compiler"])
    deploy_args.append(str(staged))
    subprocess.run(deploy_args, check=True, cwd=str(stage_root))
    manifest = prune_stage(stage_root, staged)
    write_stage_manifest(stage_root, manifest)
    errors = verify_stage_manifest(stage_root)
    if errors:
        raise RuntimeError("native GUI stage verification failed: " + "; ".join(errors))
    return staged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qt-prefix", type=Path, help="Qt6 prefix containing lib/cmake/Qt6")
    parser.add_argument("--build-dir", type=Path, help="CMake build directory")
    staging = parser.add_mutually_exclusive_group()
    staging.add_argument("--stage-dir", type=Path,
                         help="Copy executable and deploy a standalone Qt runtime here")
    staging.add_argument("--shared-runtime", type=Path,
                         help="Stage only the executable into a frozen PyQt6/Qt6 runtime root")
    parser.add_argument("--generator", help="Explicit CMake generator (e.g. Ninja)")
    parser.add_argument("--clean", action="store_true", help="Remove existing build directory first")
    args = parser.parse_args(argv)
    executable = build_native_gui(
        qt_prefix=args.qt_prefix,
        build_dir=args.build_dir,
        stage_dir=args.stage_dir,
        shared_runtime=args.shared_runtime,
        generator=args.generator,
        clean=args.clean,
    )
    print(f"Built {executable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
