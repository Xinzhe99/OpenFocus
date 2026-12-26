"""Build and stage the native Qt6 C++ desktop frontend (openfocus-gui)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

STAGE_MANIFEST_NAME = "native-gui-stage-manifest.json"
STAGE_MANIFEST_SCHEMA = 1

# openfocus-gui links only Qt6::Core, Qt6::Gui and Qt6::Widgets (see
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


def clean_stage_dir(stage_root: Path) -> None:
    """Recreate a dedicated stage directory so stale deploy output cannot linger."""
    path = Path(os.path.abspath(stage_root))
    resolved = path.resolve()
    if resolved == ROOT or resolved in ROOT.parents:
        raise ValueError(f"refusing to clean stage directory that contains the source tree: {resolved}")
    if resolved == Path(resolved.anchor) or resolved == Path.home().resolve():
        raise ValueError(f"refusing to clean filesystem root or home directory: {resolved}")
    if path.is_symlink():
        raise ValueError(f"refusing to clean symlinked stage directory: {path}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"stage path exists and is not a directory: {path}")
        entries = list(path.iterdir())
        if entries:
            names = {entry.name.lower() for entry in entries}
            looks_like_stage = (
                STAGE_MANIFEST_NAME.lower() in names
                or "openfocus-gui.exe" in names
                or "openfocus-gui" in names
            )
            if not looks_like_stage:
                raise ValueError(
                    f"refusing to clean non-stage directory with existing files: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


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
    return errors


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
    generator: str | None = None,
    clean: bool = False,
) -> Path:
    """Configure, build, and optionally deploy openfocus-gui next to its Qt runtime."""
    qt_dir = _resolve_qt_prefix(qt_prefix)
    if not (qt_dir / "lib" / "cmake" / "Qt6").is_dir():
        raise FileNotFoundError(f"Qt6 CMake package not found under {qt_dir}")
    build_root = (build_dir or (ROOT / "build" / "native-gui")).resolve()
    if clean:
        shutil.rmtree(build_root, ignore_errors=True)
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
    parser.add_argument("--stage-dir", type=Path, help="Copy executable and deploy Qt runtime here")
    parser.add_argument("--generator", help="Explicit CMake generator (e.g. Ninja)")
    parser.add_argument("--clean", action="store_true", help="Remove existing build directory first")
    args = parser.parse_args(argv)
    executable = build_native_gui(
        qt_prefix=args.qt_prefix,
        build_dir=args.build_dir,
        stage_dir=args.stage_dir,
        generator=args.generator,
        clean=args.clean,
    )
    print(f"Built {executable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
