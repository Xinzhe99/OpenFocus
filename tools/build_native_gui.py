"""Build and stage the native Qt6 C++ desktop frontend (openfocus-gui)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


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
    stage_root.mkdir(parents=True, exist_ok=True)
    staged = stage_root / executable.name
    shutil.copy2(executable, staged)
    deploy = _find_windeployqt(qt_dir)
    deploy_args = [str(deploy), "--release", "--no-translations"]
    if sys.platform == "win32":
        deploy_args.extend(["--no-opengl-sw", "--no-system-d3d-compiler"])
    deploy_args.append(str(staged))
    subprocess.run(deploy_args, check=True, cwd=str(stage_root))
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
