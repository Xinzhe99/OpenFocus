"""End-to-end tests for the pure-C11 OpenFocus C ABI (`cpp/openfocus_c_api.h`)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest
import tifffile

from constants import APP_VERSION
from fusion_methods.openfocus_a import openfocus_a_impl
from fusion_methods.openfocus_bc import openfocus_b_impl, openfocus_c_impl
from utils.image_utils import quantize_fuse_output


ROOT = Path(__file__).resolve().parents[1]
CMAKE_TEXT = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

C_API_SOURCES = (
    "cpp/openfocus_c_api.h",
    "cpp/openfocus_c_api.cpp",
)

EXPECTED_EXPORTED_SYMBOLS = frozenset({
    "of_c_api_version",
    "of_engine_version",
    "of_simd_isa_name",
    "of_last_error_message",
    "of_cancel_token_create",
    "of_cancel_token_cancel",
    "of_cancel_token_is_cancelled",
    "of_cancel_token_destroy",
    "of_inspect_tiff",
    "of_image_buffer_destroy",
    "of_image_buffer_write_tiff",
    "of_fuse_options_init_defaults",
    "of_fuse_tiff_stack",
})

OF_STATUS_OK = 0
OF_STATUS_INVALID_ARG = 1
OF_STATUS_IO_ERROR = 2
OF_STATUS_CANCELLED = 3
OF_STATUS_OUT_OF_MEMORY = 4
OF_STATUS_UNSUPPORTED = 5
OF_STATUS_INTERNAL = 6

OF_METHOD_A = 0
OF_METHOD_B = 1
OF_METHOD_C = 2


class OfTiffInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("rows_per_strip", ctypes.c_uint32),
        ("strip_count", ctypes.c_uint32),
        ("bits_per_sample", ctypes.c_uint16),
        ("channels", ctypes.c_uint16),
        ("photometric", ctypes.c_uint16),
        ("compression", ctypes.c_uint16),
        ("planar_config", ctypes.c_uint16),
        ("predictor", ctypes.c_uint16),
        ("sample_format", ctypes.c_uint16),
        ("orientation", ctypes.c_uint16),
        ("big_endian", ctypes.c_uint8),
        ("is_bigtiff", ctypes.c_uint8),
        ("is_tiled", ctypes.c_uint8),
        ("multi_page", ctypes.c_uint8),
        ("file_size", ctypes.c_uint64),
        ("total_strip_bytes", ctypes.c_uint64),
        ("is_streamable", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
    ]


class OfImageBuffer(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("channels", ctypes.c_uint32),
        ("bits_per_sample", ctypes.c_uint32),
        ("row_stride_bytes", ctypes.c_size_t),
        ("data", ctypes.POINTER(ctypes.c_uint8)),
    ]


class OfFuseOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("method", ctypes.c_int32),
        ("radius", ctypes.c_int32),
        ("feather", ctypes.c_int32),
        ("smoothing", ctypes.c_double),
        ("num_threads", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


OF_PROGRESS_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_void_p,
)


def _find_shared_lib(build_dir: Path) -> Path:
    if sys.platform == "win32":
        names = ("openfocus_c.dll", "libopenfocus_c.dll")
    elif sys.platform == "darwin":
        names = ("libopenfocus_c.dylib",)
    else:
        names = ("libopenfocus_c.so",)
    candidates = [
        *(build_dir / name for name in names),
        *(build_dir / "Release" / name for name in names),
        *(build_dir / "RelWithDebInfo" / name for name in names),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"openfocus_c shared library not found under {build_dir}")


def _bind_c_api(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))

    lib.of_c_api_version.argtypes = []
    lib.of_c_api_version.restype = ctypes.c_char_p

    lib.of_engine_version.argtypes = []
    lib.of_engine_version.restype = ctypes.c_char_p

    lib.of_simd_isa_name.argtypes = []
    lib.of_simd_isa_name.restype = ctypes.c_char_p

    lib.of_last_error_message.argtypes = []
    lib.of_last_error_message.restype = ctypes.c_char_p

    lib.of_cancel_token_create.argtypes = []
    lib.of_cancel_token_create.restype = ctypes.c_void_p

    lib.of_cancel_token_cancel.argtypes = [ctypes.c_void_p]
    lib.of_cancel_token_cancel.restype = None

    lib.of_cancel_token_is_cancelled.argtypes = [ctypes.c_void_p]
    lib.of_cancel_token_is_cancelled.restype = ctypes.c_int

    lib.of_cancel_token_destroy.argtypes = [ctypes.c_void_p]
    lib.of_cancel_token_destroy.restype = None

    lib.of_inspect_tiff.argtypes = [ctypes.c_char_p, ctypes.POINTER(OfTiffInfo)]
    lib.of_inspect_tiff.restype = ctypes.c_int

    lib.of_image_buffer_destroy.argtypes = [ctypes.POINTER(OfImageBuffer)]
    lib.of_image_buffer_destroy.restype = None

    lib.of_image_buffer_write_tiff.argtypes = [ctypes.POINTER(OfImageBuffer), ctypes.c_char_p]
    lib.of_image_buffer_write_tiff.restype = ctypes.c_int

    lib.of_fuse_options_init_defaults.argtypes = [ctypes.POINTER(OfFuseOptions)]
    lib.of_fuse_options_init_defaults.restype = ctypes.c_int

    lib.of_fuse_tiff_stack.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.POINTER(OfFuseOptions),
        ctypes.c_void_p,
        OF_PROGRESS_CB,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(OfImageBuffer)),
    ]
    lib.of_fuse_tiff_stack.restype = ctypes.c_int
    return lib


def _make_synthetic_focus_stack(
    *,
    num_frames: int = 5,
    height: int = 128,
    width: int = 160,
    dtype: np.dtype = np.dtype(np.uint8),
) -> list[np.ndarray]:
    """Generate a deterministic RGB stack where each slice is sharpest in its own band."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    scale = 255.0 if dtype == np.uint8 else 65535.0

    r_tex = 0.5 + 0.35 * np.sin(xx * 0.45) * np.cos(yy * 0.35) + 0.12 * np.cos((xx + yy) * 0.7)
    g_tex = 0.5 + 0.35 * np.cos(xx * 0.31 + 0.4) * np.sin(yy * 0.52) + 0.12 * np.sin((xx - yy) * 0.6)
    b_tex = 0.5 + 0.35 * np.sin(xx * 0.62 + 1.1) * np.sin(yy * 0.41 + 0.2) + 0.10 * np.cos(xx * 0.9)
    sharp = np.clip(np.stack([r_tex, g_tex, b_tex], axis=-1), 0.05, 0.95)

    base_r = 0.45 + 0.15 * (xx / max(1, width - 1))
    base_g = 0.50 + 0.12 * (yy / max(1, height - 1))
    base_b = 0.48 - 0.10 * (xx / max(1, width - 1))
    blurred = np.stack([base_r, base_g, base_b], axis=-1)

    frames: list[np.ndarray] = []
    centers = np.linspace(0.12 * width, 0.88 * width, num_frames, dtype=np.float32)
    sigma = max(10.0, width / (num_frames * 1.3))
    for cx in centers:
        focus_mask = np.exp(-0.5 * ((xx - cx) / sigma) ** 2)[:, :, None]
        blended = focus_mask * sharp + (1.0 - focus_mask) * blurred
        quantized = np.clip(np.rint(blended * scale), 0.0, scale).astype(dtype)
        frames.append(np.ascontiguousarray(quantized))
    return frames


def _run_python_reference(
    method: int,
    rgb_frames: list[np.ndarray],
    *,
    radius: int = 8,
    smoothing: float = 4.0,
    feather: int = 3,
) -> np.ndarray:
    bgr_frames = [np.ascontiguousarray(frame[:, :, ::-1]) for frame in rgb_frames]
    is_16bit = rgb_frames[0].dtype == np.uint16
    if method == OF_METHOD_A:
        raw = openfocus_a_impl(
            bgr_frames,
            kernel_size=2 * radius + 1,
            blend_smoothing=smoothing,
            thread_count=2,
            use_gpu=False,
        )
    elif method == OF_METHOD_B:
        raw = openfocus_b_impl(
            bgr_frames,
            kernel_size=2 * radius + 1,
            depth_smoothing=smoothing * 0.24,
            feather=feather,
            thread_count=2,
            use_gpu=False,
        )
    elif method == OF_METHOD_C:
        raw = openfocus_c_impl(
            bgr_frames,
            blend_smoothing=smoothing * 0.6,
            thread_count=2,
            use_gpu=False,
        )
    else:
        raise ValueError(f"unexpected method {method!r}")

    quantized = quantize_fuse_output(raw, is_16bit)
    return np.ascontiguousarray(quantized[:, :, ::-1])


def _image_buffer_to_numpy(buf_ptr: ctypes.POINTER(OfImageBuffer)) -> np.ndarray:
    buf = buf_ptr.contents
    assert buf.channels == 3
    assert buf.bits_per_sample in (8, 16)
    itemsize = buf.bits_per_sample // 8
    expected_stride = buf.width * buf.channels * itemsize
    assert buf.row_stride_bytes == expected_stride
    nbytes = buf.height * buf.row_stride_bytes
    raw = ctypes.string_at(buf.data, nbytes)
    dtype = np.uint8 if buf.bits_per_sample == 8 else np.uint16
    return np.frombuffer(raw, dtype=dtype).reshape(buf.height, buf.width, buf.channels).copy()


def _make_c_paths(paths: list[Path]):
    encoded = [os.fsencode(str(p)) for p in paths]
    arr = (ctypes.c_char_p * len(encoded))(*encoded)
    return arr, encoded


@pytest.fixture(scope="session")
def openfocus_c_shared_lib():
    """Build libopenfocus_c with OPENFOCUS_BUILD_PYTHON=OFF under .tmp/."""
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not available")

    tmp_root = ROOT / ".tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    build_dir = tmp_root / f"pytest-c-api-build-{os.getpid()}"
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    try:
        configure_cmd = [
            cmake,
            "-S", str(ROOT),
            "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DOPENFOCUS_BUILD_PYTHON=OFF",
            "-DOPENFOCUS_BUILD_C_API_SHARED=ON",
        ]
        if shutil.which("ninja") is not None:
            configure_cmd.extend(["-G", "Ninja"])
        subprocess.run(configure_cmd, check=True, capture_output=True, text=True)

        build_cmd = [
            cmake,
            "--build", str(build_dir),
            "--target", "openfocus_c",
            "--config", "Release",
            "--parallel", str(max(1, os.cpu_count() or 2)),
        ]
        subprocess.run(build_cmd, check=True, capture_output=True, text=True)
        yield _find_shared_lib(build_dir)
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


@pytest.fixture(scope="session")
def c_api(openfocus_c_shared_lib: Path) -> ctypes.CDLL:
    return _bind_c_api(openfocus_c_shared_lib)


@pytest.mark.parametrize("source", C_API_SOURCES)
def test_c_api_sources_are_pure_native(source: str):
    text = (ROOT / source).read_text(encoding="utf-8", errors="replace")
    assert not re.search(r'#\s*include\s*[<"](?:nanobind|Python\.h|Qt|Q[A-Z]|opencv2|tiffio\.h)', text), (
        f"{source} must not include Python, nanobind, Qt, OpenCV, or libtiff headers"
    )


def test_cmake_c_api_option_defaults_off_for_packaging_isolation():
    assert re.search(
        r'option\s*\(\s*OPENFOCUS_BUILD_C_API_SHARED\s+"[^"]*"\s+OFF\s*\)',
        CMAKE_TEXT,
    ), "OPENFOCUS_BUILD_C_API_SHARED must default to OFF so Python wheel packaging is unaffected"


def test_shared_library_dependencies_and_exported_symbols(openfocus_c_shared_lib: Path):
    if sys.platform.startswith("linux") and shutil.which("ldd"):
        ldd = subprocess.run(["ldd", str(openfocus_c_shared_lib)], capture_output=True, text=True, check=True)
        lowered = ldd.stdout.lower()
        for forbidden in ("libpython", "libqt", "libopencv", "libtiff"):
            assert forbidden not in lowered, f"libopenfocus_c must not link {forbidden}:\n{ldd.stdout}"

    if sys.platform.startswith("linux") and shutil.which("nm"):
        nm = subprocess.run(
            ["nm", "-D", "--defined-only", str(openfocus_c_shared_lib)],
            capture_output=True,
            text=True,
            check=True,
        )
        exported_funcs: set[str] = set()
        for line in nm.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                sym_type, sym_name = parts[-2], parts[-1]
                # Strip symbol version suffixes if any.
                sym_name = sym_name.split("@", 1)[0]
                if sym_type in ("T", "W"):
                    exported_funcs.add(sym_name)
                assert not sym_name.startswith("_Z"), f"leaked C++ symbol in libopenfocus_c: {line}"
        assert exported_funcs == EXPECTED_EXPORTED_SYMBOLS


def _find_windows_import_lib(lib_dir: Path) -> Path | None:
    for name in ("openfocus_c.lib", "libopenfocus_c.dll.a", "libopenfocus_c.a"):
        cand = lib_dir / name
        if cand.is_file():
            return cand
    return None


def _build_pure_c11_consumer_windows(
    c_source: Path,
    lib_dir: Path,
    proj_dir: Path,
) -> Path:
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not available")
    import_lib = _find_windows_import_lib(lib_dir)
    if import_lib is None:
        pytest.skip(f"openfocus_c import library not found alongside DLL in {lib_dir}")

    proj_dir.mkdir(parents=True, exist_ok=True)
    build_dir = proj_dir / "build"
    (proj_dir / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.18)
project(c11_consumer LANGUAGES C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
add_executable(c11_consumer "{c_source.as_posix()}")
target_include_directories(c11_consumer PRIVATE "{(ROOT / 'cpp').as_posix()}")
target_compile_definitions(c11_consumer PRIVATE OPENFOCUS_C_API_USING_SHARED=1)
target_link_libraries(c11_consumer PRIVATE "{import_lib.as_posix()}")
if(MSVC)
  target_compile_options(c11_consumer PRIVATE /W4 /WX)
else()
  target_compile_options(c11_consumer PRIVATE -Wall -Wextra -Werror -Wpedantic -Wstrict-prototypes)
endif()
""",
        encoding="utf-8",
    )
    configure_cmd = [cmake, "-S", str(proj_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    if shutil.which("ninja") is not None:
        configure_cmd.extend(["-G", "Ninja"])
    cfg = subprocess.run(configure_cmd, capture_output=True, text=True, check=False)
    assert cfg.returncode == 0, f"Pure C11 CMake configure failed:\nSTDOUT:\n{cfg.stdout}\nSTDERR:\n{cfg.stderr}"

    bld = subprocess.run(
        [cmake, "--build", str(build_dir), "--config", "Release"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bld.returncode == 0, f"Pure C11 CMake build failed:\nSTDOUT:\n{bld.stdout}\nSTDERR:\n{bld.stderr}"

    for cand in (
        build_dir / "c11_consumer.exe",
        build_dir / "Release" / "c11_consumer.exe",
        build_dir / "RelWithDebInfo" / "c11_consumer.exe",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"c11_consumer.exe not found under {build_dir}")


def test_pure_c11_consumer_compiles_and_runs_cleanly(openfocus_c_shared_lib: Path, tmp_path: Path):
    frames = _make_synthetic_focus_stack(num_frames=3, height=64, width=80, dtype=np.dtype(np.uint8))
    frame_paths = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"c11_frame_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)
    out_path = tmp_path / "c11_fused.tif"

    c_source = tmp_path / "c11_consumer.c"
    c_source.write_text(
        r"""
#include "openfocus_c_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct progress_ctx {
    int count;
    int last_frame;
} progress_ctx;

static void on_progress(int current_frame, int total_frames, const char* stage, void* user_data) {
    progress_ctx* ctx = (progress_ctx*)user_data;
    if (ctx != NULL && current_frame >= 1 && current_frame <= total_frames && stage != NULL && stage[0] != '\0') {
        ctx->count += 1;
        ctx->last_frame = current_frame;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: c11_consumer <out.tif> <f1.tif> <f2.tif> ...\n");
        return 2;
    }
    const char* api_ver = of_c_api_version();
    const char* eng_ver = of_engine_version();
    const char* simd = of_simd_isa_name();
    if (api_ver == NULL || eng_ver == NULL || simd == NULL) {
        return 3;
    }
    if (strcmp(api_ver, "1.0.0") != 0) {
        fprintf(stderr, "unexpected api version: %s\n", api_ver);
        return 4;
    }

    of_tiff_info_t info;
    if (of_inspect_tiff(argv[2], &info) != OF_STATUS_OK) {
        fprintf(stderr, "inspect failed: %s\n", of_last_error_message());
        return 5;
    }
    if ((size_t)info.struct_size != sizeof(of_tiff_info_t) || info.width != 80u || info.height != 64u || !info.is_streamable) {
        fprintf(stderr, "unexpected tiff info\n");
        return 6;
    }

    of_fuse_options_t opts;
    if (of_fuse_options_init_defaults(&opts) != OF_STATUS_OK) {
        return 7;
    }
    opts.method = OF_METHOD_C;
    opts.num_threads = 2;

    of_cancel_token_t* cancel = of_cancel_token_create();
    if (cancel == NULL || of_cancel_token_is_cancelled(cancel) != 0) {
        return 8;
    }

    progress_ctx ctx = {0, 0};
    of_image_buffer_t* image = NULL;
    of_status_t st = of_fuse_tiff_stack(
        (const char* const*)(argv + 2),
        argc - 2,
        &opts,
        cancel,
        on_progress,
        &ctx,
        &image
    );
    of_cancel_token_destroy(cancel);

    if (st != OF_STATUS_OK || image == NULL) {
        fprintf(stderr, "fuse failed (%d): %s\n", (int)st, of_last_error_message());
        return 9;
    }
    if (ctx.count < (argc - 2) || image->width != 80u || image->height != 64u || image->channels != 3u || image->bits_per_sample != 8u) {
        of_image_buffer_destroy(image);
        return 10;
    }
    st = of_image_buffer_write_tiff(image, argv[1]);
    of_image_buffer_destroy(image);
    if (st != OF_STATUS_OK) {
        fprintf(stderr, "write failed (%d): %s\n", (int)st, of_last_error_message());
        return 11;
    }
    printf("ok %s %s %s callbacks=%d\n", api_ver, eng_ver, simd, ctx.count);
    return 0;
}
""",
        encoding="utf-8",
    )

    lib_dir = openfocus_c_shared_lib.parent
    run_env = os.environ.copy()
    if sys.platform == "win32":
        c_binary = _build_pure_c11_consumer_windows(c_source, lib_dir, tmp_path / "c11_proj")
        run_env["PATH"] = f"{lib_dir}{os.pathsep}{run_env.get('PATH', '')}"
    else:
        compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if compiler is None:
            pytest.skip("C compiler (gcc/clang/cc) not available")
        c_binary = tmp_path / "c11_consumer"
        compile_cmd = [
            compiler,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-Wstrict-prototypes",
            f"-I{ROOT / 'cpp'}",
            str(c_source),
            f"-L{lib_dir}",
            f"-Wl,-rpath,{lib_dir}",
            "-lopenfocus_c",
            "-o",
            str(c_binary),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"Pure C11 compilation failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"

    run = subprocess.run(
        [str(c_binary), str(out_path), *(str(p) for p in frame_paths)],
        capture_output=True,
        text=True,
        env=run_env,
        check=False,
    )
    assert run.returncode == 0, f"Pure C11 binary failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    assert out_path.is_file()
    out_arr = tifffile.imread(out_path)
    assert out_arr.shape == (64, 80, 3)
    assert out_arr.dtype == np.uint8


def test_version_capabilities_and_cancel_token(c_api: ctypes.CDLL):
    assert c_api.of_c_api_version().decode("utf-8") == "1.0.0"
    assert c_api.of_engine_version().decode("utf-8") == APP_VERSION
    assert c_api.of_simd_isa_name().decode("utf-8") in {"AVX-512", "AVX2", "NEON", "Scalar"}

    # Null-safety on cancel token operations.
    assert c_api.of_cancel_token_is_cancelled(None) == 0
    c_api.of_cancel_token_cancel(None)
    c_api.of_cancel_token_destroy(None)
    c_api.of_image_buffer_destroy(None)

    token = c_api.of_cancel_token_create()
    assert token is not None
    try:
        assert c_api.of_cancel_token_is_cancelled(token) == 0
        c_api.of_cancel_token_cancel(token)
        assert c_api.of_cancel_token_is_cancelled(token) == 1
    finally:
        c_api.of_cancel_token_destroy(token)


def test_inspect_tiff_variants_and_errors(c_api: ctypes.CDLL, tmp_path: Path):
    rgb8 = np.zeros((32, 48, 3), dtype=np.uint8)
    rgb16 = np.zeros((40, 24, 3), dtype=np.uint16)
    gray8 = np.zeros((20, 20), dtype=np.uint8)

    p_u8 = tmp_path / "u8.tif"
    p_u16_be = tmp_path / "u16_be.tif"
    p_pb = tmp_path / "pb.tif"
    p_gray = tmp_path / "gray.tif"
    p_corrupt = tmp_path / "corrupt.tif"

    tifffile.imwrite(p_u8, rgb8, photometric="rgb", compression=None)
    tifffile.imwrite(p_u16_be, rgb16, photometric="rgb", compression=None, rowsperstrip=8, byteorder=">")
    tifffile.imwrite(p_pb, rgb8, photometric="rgb", compression="packbits", rowsperstrip=8)
    tifffile.imwrite(p_gray, gray8, photometric="minisblack", compression=None)
    p_corrupt.write_bytes(b"definitely not a tiff")

    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(p_u8)), ctypes.byref(info)) == OF_STATUS_OK
    assert c_api.of_last_error_message() == b""
    assert info.struct_size == ctypes.sizeof(OfTiffInfo)
    assert (info.width, info.height, info.bits_per_sample, info.channels) == (48, 32, 8, 3)
    assert info.compression == 1 and info.is_streamable == 1 and info.big_endian == 0

    assert c_api.of_inspect_tiff(os.fsencode(str(p_u16_be)), ctypes.byref(info)) == OF_STATUS_OK
    assert (info.width, info.height, info.bits_per_sample, info.channels) == (24, 40, 16, 3)
    assert info.big_endian == 1 and info.strip_count == 5 and info.is_streamable == 1

    assert c_api.of_inspect_tiff(os.fsencode(str(p_pb)), ctypes.byref(info)) == OF_STATUS_OK
    assert info.compression == 32773 and info.strip_count == 4 and info.is_streamable == 1

    assert c_api.of_inspect_tiff(os.fsencode(str(p_gray)), ctypes.byref(info)) == OF_STATUS_OK
    assert info.channels == 1 and info.is_streamable == 0

    # Errors
    assert c_api.of_inspect_tiff(None, ctypes.byref(info)) == OF_STATUS_INVALID_ARG
    assert len(c_api.of_last_error_message()) > 0
    assert c_api.of_inspect_tiff(os.fsencode(str(p_u8)), None) == OF_STATUS_INVALID_ARG
    assert c_api.of_inspect_tiff(os.fsencode(str(tmp_path / "missing.tif")), ctypes.byref(info)) == OF_STATUS_IO_ERROR
    assert len(c_api.of_last_error_message()) > 0
    assert c_api.of_inspect_tiff(os.fsencode(str(p_corrupt)), ctypes.byref(info)) == OF_STATUS_IO_ERROR
    assert len(c_api.of_last_error_message()) > 0


@pytest.mark.parametrize("method", [OF_METHOD_A, OF_METHOD_B, OF_METHOD_C])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_fuse_tiff_stack_parity_progress_and_write_tiff(
    c_api: ctypes.CDLL,
    tmp_path: Path,
    method: int,
    dtype,
):
    frames = _make_synthetic_focus_stack(num_frames=5, height=96, width=128, dtype=np.dtype(dtype))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"m{method}_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)

    c_paths, _keep = _make_c_paths(frame_paths)
    opts = OfFuseOptions()
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = method
    opts.radius = 8
    opts.smoothing = 4.0
    opts.feather = 3
    opts.num_threads = 2

    events: list[tuple[int, int, str, int]] = []
    sentinel = 0x123456

    @OF_PROGRESS_CB
    def on_progress(current_frame: int, total_frames: int, stage: bytes, user_data: int) -> None:
        events.append((current_frame, total_frames, stage.decode("utf-8"), user_data or 0))

    out_ptr = ctypes.POINTER(OfImageBuffer)()
    status = c_api.of_fuse_tiff_stack(
        c_paths,
        len(frame_paths),
        ctypes.byref(opts),
        None,
        on_progress,
        ctypes.c_void_p(sentinel),
        ctypes.byref(out_ptr),
    )
    assert status == OF_STATUS_OK, f"fuse failed: {c_api.of_last_error_message().decode()}"
    assert bool(out_ptr)
    assert c_api.of_last_error_message() == b""

    try:
        actual = _image_buffer_to_numpy(out_ptr)
        expected = _run_python_reference(method, frames, radius=8, smoothing=4.0, feather=3)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        max_diff = int(np.max(np.abs(actual.astype(np.int32) - expected.astype(np.int32))))
        tol = 1 if (method == OF_METHOD_A and dtype == np.uint16) else 0
        assert max_diff <= tol, f"method={method} dtype={dtype.__name__} max_diff={max_diff} > {tol}"

        # Progress callback verification.
        assert len(events) >= len(frame_paths)
        assert all(ud == sentinel for _, _, _, ud in events)
        assert any(stage == "inspect" for _, _, stage, _ in events)
        if method == OF_METHOD_B:
            assert any(stage == "depth" for _, _, stage, _ in events)
            assert any(stage == "merge" for _, _, stage, _ in events)
        else:
            assert any(stage == "fuse" for _, _, stage, _ in events)

        # Round-trip atomic TIFF export via of_image_buffer_write_tiff.
        out_tif = tmp_path / f"out_m{method}_{dtype.__name__}.tif"
        w_status = c_api.of_image_buffer_write_tiff(out_ptr, os.fsencode(str(out_tif)))
        assert w_status == OF_STATUS_OK, f"write failed: {c_api.of_last_error_message().decode()}"
        written = tifffile.imread(out_tif)
        assert np.array_equal(written, actual)
        with tifffile.TiffFile(out_tif) as tf:
            sw = tf.pages[0].tags["Software"].value
            assert f"OpenFocus {APP_VERSION}" in sw
    finally:
        c_api.of_image_buffer_destroy(out_ptr)


@pytest.mark.parametrize("method", [OF_METHOD_A, OF_METHOD_B, OF_METHOD_C])
def test_mid_stack_and_precancelled_cancellation(c_api: ctypes.CDLL, tmp_path: Path, method: int):
    frames = _make_synthetic_focus_stack(num_frames=6, height=96, width=128, dtype=np.dtype(np.uint8))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"cancel_m{method}_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)

    c_paths, _keep = _make_c_paths(frame_paths)
    opts = OfFuseOptions()
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = method
    opts.num_threads = 2

    # 1. Pre-cancelled token returns immediately.
    pre_token = c_api.of_cancel_token_create()
    assert pre_token is not None
    try:
        c_api.of_cancel_token_cancel(pre_token)
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        status = c_api.of_fuse_tiff_stack(
            c_paths, len(frame_paths), ctypes.byref(opts), pre_token,
            OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr),
        )
        assert status == OF_STATUS_CANCELLED
        assert not bool(out_ptr)
        assert len(c_api.of_last_error_message()) > 0
    finally:
        c_api.of_cancel_token_destroy(pre_token)

    # 2. Mid-stack cancellation triggered inside the progress callback on frame 2 of fusion.
    mid_token = c_api.of_cancel_token_create()
    assert mid_token is not None
    fusion_frames_seen: list[int] = []

    @OF_PROGRESS_CB
    def cancel_on_frame_2(current_frame: int, _total: int, stage: bytes, _ud: int) -> None:
        stage_str = stage.decode("utf-8")
        if stage_str in ("fuse", "depth"):
            fusion_frames_seen.append(current_frame)
            if current_frame == 2:
                c_api.of_cancel_token_cancel(mid_token)

    try:
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        status = c_api.of_fuse_tiff_stack(
            c_paths, len(frame_paths), ctypes.byref(opts), mid_token,
            cancel_on_frame_2, None, ctypes.byref(out_ptr),
        )
        assert status == OF_STATUS_CANCELLED
        assert not bool(out_ptr)
        assert c_api.of_cancel_token_is_cancelled(mid_token) == 1
        assert 2 in fusion_frames_seen
        assert len(fusion_frames_seen) < len(frame_paths)
    finally:
        c_api.of_cancel_token_destroy(mid_token)


def test_fuse_and_write_error_codes_and_thread_local_errors(c_api: ctypes.CDLL, tmp_path: Path):
    f1 = tmp_path / "f1.tif"
    f2 = tmp_path / "f2.tif"
    f_mismatch = tmp_path / "mismatch.tif"
    f_gray = tmp_path / "gray.tif"
    f_corrupt = tmp_path / "corrupt.tif"

    tifffile.imwrite(f1, np.zeros((32, 32, 3), dtype=np.uint8), photometric="rgb")
    tifffile.imwrite(f2, np.zeros((32, 32, 3), dtype=np.uint8), photometric="rgb")
    tifffile.imwrite(f_mismatch, np.zeros((32, 40, 3), dtype=np.uint8), photometric="rgb")
    tifffile.imwrite(f_gray, np.zeros((32, 32), dtype=np.uint8), photometric="minisblack")
    f_corrupt.write_bytes(b"corrupt")

    out_ptr = ctypes.POINTER(OfImageBuffer)()
    c_paths, _keep = _make_c_paths([f1, f2])

    # Invalid arguments
    assert c_api.of_fuse_options_init_defaults(None) == OF_STATUS_INVALID_ARG
    assert c_api.of_fuse_tiff_stack(c_paths, 2, None, None, OF_PROGRESS_CB(0), None, None) == OF_STATUS_INVALID_ARG
    assert c_api.of_fuse_tiff_stack(None, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)) == OF_STATUS_INVALID_ARG
    assert c_api.of_fuse_tiff_stack(c_paths, 1, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)) == OF_STATUS_INVALID_ARG

    bad_opts = OfFuseOptions()
    bad_opts.struct_size = 0  # uninitialized / wrong ABI size
    assert c_api.of_fuse_tiff_stack(
        c_paths, 2, ctypes.byref(bad_opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_INVALID_ARG

    opts = OfFuseOptions()
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = 99
    assert c_api.of_fuse_tiff_stack(
        c_paths, 2, ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_INVALID_ARG

    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.flags = 1
    assert c_api.of_fuse_tiff_stack(
        c_paths, 2, ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_UNSUPPORTED

    # Non-streamable grayscale TIFF -> OF_STATUS_UNSUPPORTED
    c_gray, _k1 = _make_c_paths([f_gray, f_gray])
    assert c_api.of_fuse_tiff_stack(
        c_gray, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_UNSUPPORTED

    # Missing / corrupt TIFF -> OF_STATUS_IO_ERROR
    c_missing, _k2 = _make_c_paths([tmp_path / "does_not_exist.tif", f2])
    assert c_api.of_fuse_tiff_stack(
        c_missing, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_IO_ERROR

    c_corrupt, _k3 = _make_c_paths([f_corrupt, f2])
    assert c_api.of_fuse_tiff_stack(
        c_corrupt, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_IO_ERROR

    # Mismatched dimensions -> OF_STATUS_INVALID_ARG
    c_mismatch, _k4 = _make_c_paths([f1, f_mismatch])
    assert c_api.of_fuse_tiff_stack(
        c_mismatch, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_INVALID_ARG

    # Write errors
    assert c_api.of_image_buffer_write_tiff(None, b"out.tif") == OF_STATUS_INVALID_ARG

    # Thread-local error isolation: trigger error on worker thread without overwriting main thread.
    assert c_api.of_inspect_tiff(None, None) == OF_STATUS_INVALID_ARG
    main_msg_before = c_api.of_last_error_message().decode("utf-8")
    assert "of_inspect_tiff" in main_msg_before

    worker_msgs: list[str] = []

    def worker() -> None:
        assert c_api.of_fuse_options_init_defaults(None) == OF_STATUS_INVALID_ARG
        worker_msgs.append(c_api.of_last_error_message().decode("utf-8"))

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert len(worker_msgs) == 1
    assert "of_fuse_options_init_defaults" in worker_msgs[0]
    assert c_api.of_last_error_message().decode("utf-8") == main_msg_before
