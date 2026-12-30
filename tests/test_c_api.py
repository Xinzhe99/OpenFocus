"""End-to-end tests for the pure-C11 OpenFocus C ABI (`cpp/openfocus_c_api.h`)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import tifffile

from constants import APP_VERSION
from core.canvas_engine import (
    DisplayPyramid as PyDisplayPyramid,
    composite_brush_dab as py_composite_brush_dab,
    render_viewport_bgra as py_render_viewport_bgra,
    render_wipe_viewport_bgra as py_render_wipe_viewport_bgra,
)
from fusion_methods.openfocus_a import openfocus_a_impl
from fusion_methods.openfocus_bc import openfocus_b_impl, openfocus_c_impl
from core.image_loader import _apply_orientation_value
from core.multi_focus_fusion import MultiFocusFusion
from utils.image_utils import quantize_fuse_output


ROOT = Path(__file__).resolve().parents[1]
CMAKE_TEXT = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

C_API_SOURCES = (
    "cpp/openfocus_c_api.h",
    "cpp/openfocus_c_api_internal.hpp",
    "cpp/openfocus_c_api.cpp",
    "cpp/openfocus_c_api_canvas.cpp",
    "cpp/openfocus_c_api_session.cpp",
    "cpp/native_ecc_align.hpp",
    "cpp/native_ecc_align.cpp",
    "cpp/native_exposure.hpp",
    "cpp/native_exposure.cpp",
    "cpp/native_openfocus_align.hpp",
    "cpp/native_openfocus_align.cpp",
    "cpp/native_session.hpp",
    "cpp/native_session.cpp",
    "cpp/native_session_depth.cpp",
    "cpp/native_session_tones.cpp",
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
    "of_tiff_source_pages",
    "of_detect_tiff_calibration_um",
    "of_image_buffer_destroy",
    "of_image_buffer_write_tiff",
    "of_fuse_options_init_defaults",
    "of_fuse_tiff_stack",
    "of_canvas_pyramid_create_u8",
    "of_canvas_pyramid_create_u16",
    "of_canvas_pyramid_destroy",
    "of_canvas_pyramid_memory_bytes",
    "of_canvas_pyramid_dimensions",
    "of_canvas_render_viewport_bgra",
    "of_canvas_render_wipe_viewport_bgra",
    "of_canvas_update_dirty_rect_u8",
    "of_canvas_update_dirty_rect_u16",
    "of_canvas_composite_brush_dab_u8",
    "of_canvas_composite_brush_dab_u16",
    "of_session_create",
    "of_session_destroy",
    "of_session_set_stack_paths",
    "of_session_set_stack_tiff_pages",
    "of_session_set_stack_rgb",
    "of_session_frame_count",
    "of_session_frame_info",
    "of_session_start_render",
    "of_session_get_render_state",
    "of_session_cancel_render",
    "of_session_wait_render",
    "of_session_render_output_viewport_bgra",
    "of_session_render_source_viewport_bgra",
    "of_session_render_wipe_viewport_bgra",
    "of_session_export_output_tiff",
    "of_session_export_output_png",
    "of_session_export_output_region_tiff",
    "of_session_export_output_region_png",
    "of_session_set_output_calibration_um",
    "of_session_get_output_calibration_um",
    "of_session_save_project",
    "of_session_load_project",
    "of_session_get_options",
    "of_session_set_depth_capture",
    "of_session_get_depth_capture",
    "of_session_get_depth_info",
    "of_session_copy_depth_normalized",
    "of_session_render_depth_bgra",
    "of_session_export_depth_png",
    "of_tone_settings_init_defaults",
    "of_session_set_tone_settings",
    "of_session_get_tone_settings",
    "of_gpu_opencl_available",
    "of_gpu_device_count",
    "of_gpu_get_device_info",
})

OF_STATUS_OK = 0
OF_STATUS_INVALID_ARG = 1
OF_STATUS_IO_ERROR = 2
OF_STATUS_CANCELLED = 3
OF_STATUS_OUT_OF_MEMORY = 4
OF_STATUS_UNSUPPORTED = 5
OF_STATUS_INTERNAL = 6
OF_STATUS_NOT_FOUND = 7

OF_METHOD_A = 0
OF_METHOD_B = 1
OF_METHOD_C = 2

OF_ALIGN_NONE = 0
OF_ALIGN_ECC = 1
OF_ALIGN_OPENFOCUS = 2

OF_FUSE_FLAG_NONE = 0
OF_FUSE_FLAG_MATCH_EXPOSURE = 1 << 0
OF_FUSE_FLAG_MATCH_EXPOSURE_RGB = 1 << 1

OF_PIXEL_FORMAT_RGB = 0
OF_PIXEL_FORMAT_BGR = 1
OF_PIXEL_FORMAT_RGBA = 2
OF_PIXEL_FORMAT_BGRA = 3
OF_PIXEL_FORMAT_GRAY = 4

OF_INTERP_AUTO = 0
OF_INTERP_NEAREST = 1
OF_INTERP_BILINEAR = 2

OF_WIPE_VERTICAL = 0
OF_WIPE_HORIZONTAL = 1

OF_WIPE_PEEK_NONE = 0
OF_WIPE_PEEK_SHOW_A = 1
OF_WIPE_PEEK_SHOW_B = 2

OF_MASK_NONE = 0
OF_MASK_FLOAT32 = 1
OF_MASK_UINT8 = 2
OF_MASK_BOOL8 = 3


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


class OfFuseOptionsV10(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("method", ctypes.c_int32),
        ("radius", ctypes.c_int32),
        ("feather", ctypes.c_int32),
        ("smoothing", ctypes.c_double),
        ("num_threads", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class OfFuseOptionsV15(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("method", ctypes.c_int32),
        ("radius", ctypes.c_int32),
        ("feather", ctypes.c_int32),
        ("smoothing", ctypes.c_double),
        ("num_threads", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("align_mode", ctypes.c_int32),
        ("reserved_v11", ctypes.c_uint32),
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
        ("align_mode", ctypes.c_int32),
        ("reserved_v11", ctypes.c_uint32),
        ("reverse_order", ctypes.c_int32),
        ("base_frame_correct", ctypes.c_int32),
        ("sharpen_output", ctypes.c_int32),
        ("sharpen_strength", ctypes.c_int32),
    ]


class OfDirtyRect(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_int32),
        ("y0", ctypes.c_int32),
        ("x1", ctypes.c_int32),
        ("y1", ctypes.c_int32),
    ]


class OfBgraColor(ctypes.Structure):
    _fields_ = [
        ("b", ctypes.c_uint8),
        ("g", ctypes.c_uint8),
        ("r", ctypes.c_uint8),
        ("a", ctypes.c_uint8),
    ]


class OfViewportSpec(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("interp", ctypes.c_int32),
        ("src_x", ctypes.c_double),
        ("src_y", ctypes.c_double),
        ("zoom", ctypes.c_double),
        ("bg_color", OfBgraColor),
        ("reserved", ctypes.c_uint32),
    ]


class OfWipeSpec(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("orientation", ctypes.c_int32),
        ("peek", ctypes.c_int32),
        ("divider_thickness", ctypes.c_int32),
        ("split_pos", ctypes.c_double),
        ("divider_color", OfBgraColor),
        ("reserved", ctypes.c_uint32),
    ]


class OfBrushDabSpec(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("mask_kind", ctypes.c_int32),
        ("cx", ctypes.c_double),
        ("cy", ctypes.c_double),
        ("radius", ctypes.c_double),
        ("hardness", ctypes.c_double),
        ("opacity", ctypes.c_double),
        ("mask_data", ctypes.c_void_p),
        ("mask_row_stride_elems", ctypes.c_int64),
        ("offset_x", ctypes.c_int32),
        ("offset_y", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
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

    lib.of_detect_tiff_calibration_um.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)]
    lib.of_detect_tiff_calibration_um.restype = ctypes.c_int

    lib.of_image_buffer_destroy.argtypes = [ctypes.POINTER(OfImageBuffer)]
    lib.of_image_buffer_destroy.restype = None

    lib.of_image_buffer_write_tiff.argtypes = [ctypes.POINTER(OfImageBuffer), ctypes.c_char_p]
    lib.of_image_buffer_write_tiff.restype = ctypes.c_int

    lib.of_fuse_options_init_defaults.argtypes = [ctypes.POINTER(OfFuseOptions)]
    lib.of_fuse_options_init_defaults.restype = ctypes.c_int

    lib.of_fuse_tiff_stack.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        OF_PROGRESS_CB,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(OfImageBuffer)),
    ]
    lib.of_fuse_tiff_stack.restype = ctypes.c_int

    lib.of_canvas_pyramid_create_u8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.of_canvas_pyramid_create_u8.restype = ctypes.c_int

    lib.of_canvas_pyramid_create_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.of_canvas_pyramid_create_u16.restype = ctypes.c_int

    lib.of_canvas_pyramid_destroy.argtypes = [ctypes.c_void_p]
    lib.of_canvas_pyramid_destroy.restype = None

    lib.of_canvas_pyramid_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.of_canvas_pyramid_memory_bytes.restype = ctypes.c_size_t

    lib.of_canvas_pyramid_dimensions.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.of_canvas_pyramid_dimensions.restype = ctypes.c_int

    lib.of_canvas_render_viewport_bgra.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(OfViewportSpec),
        ctypes.c_int32,
    ]
    lib.of_canvas_render_viewport_bgra.restype = ctypes.c_int

    lib.of_canvas_render_wipe_viewport_bgra.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(OfViewportSpec),
        ctypes.POINTER(OfWipeSpec),
        ctypes.c_int32,
    ]
    lib.of_canvas_render_wipe_viewport_bgra.restype = ctypes.c_int

    lib.of_canvas_update_dirty_rect_u8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        OfDirtyRect,
        ctypes.c_int32,
        ctypes.POINTER(OfDirtyRect),
    ]
    lib.of_canvas_update_dirty_rect_u8.restype = ctypes.c_int

    lib.of_canvas_update_dirty_rect_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        OfDirtyRect,
        ctypes.c_int32,
        ctypes.POINTER(OfDirtyRect),
    ]
    lib.of_canvas_update_dirty_rect_u16.restype = ctypes.c_int

    lib.of_canvas_composite_brush_dab_u8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(OfBrushDabSpec),
        ctypes.POINTER(OfDirtyRect),
    ]
    lib.of_canvas_composite_brush_dab_u8.restype = ctypes.c_int

    lib.of_canvas_composite_brush_dab_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(OfBrushDabSpec),
        ctypes.POINTER(OfDirtyRect),
    ]
    lib.of_canvas_composite_brush_dab_u16.restype = ctypes.c_int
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


def _run_python_render_reference(
    rgb_frames: list[np.ndarray],
    *,
    reverse: bool,
    base_frame_correct: bool,
    sharpen_output: bool,
    sharpen_strength: int,
) -> np.ndarray:
    fusion = MultiFocusFusion(
        "openfocus_b",
        use_gpu=False,
        tile_enabled=False,
        exposure_match=False,
        base_frame="first" if base_frame_correct else "none",
        sort_mode="desc" if reverse else "asc",
    )
    raw = fusion.fuse(
        rgb_frames,
        thread_count=2,
        sharpen_output=sharpen_output,
        sharpen_strength=sharpen_strength,
    )
    return np.ascontiguousarray(quantize_fuse_output(raw, rgb_frames[0].dtype == np.uint16))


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

    if sys.platform == "win32" and shutil.which("objdump"):
        objdump = subprocess.run(
            ["objdump", "-p", str(openfocus_c_shared_lib)],
            capture_output=True,
            text=True,
            check=True,
        )
        imported_dlls = [
            line.split(":", 1)[1].strip().lower()
            for line in objdump.stdout.splitlines()
            if "dll name:" in line.lower()
        ]
        for forbidden in ("libwinpthread", "libstdc++", "libgcc", "python", "qt", "opencv", "tiff"):
            assert not any(forbidden in dll for dll in imported_dlls), (
                f"openfocus_c DLL must not depend on {forbidden}: {imported_dlls}"
            )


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
    int saw_align;
    int saw_exposure;
} progress_ctx;

static void on_progress(int current_frame, int total_frames, const char* stage, void* user_data) {
    progress_ctx* ctx = (progress_ctx*)user_data;
    if (ctx != NULL && current_frame >= 1 && current_frame <= total_frames && stage != NULL && stage[0] != '\0') {
        ctx->count += 1;
        ctx->last_frame = current_frame;
        if (strcmp(stage, "align") == 0) {
            ctx->saw_align = 1;
        } else if (strcmp(stage, "exposure") == 0) {
            ctx->saw_exposure = 1;
        }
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
    if (strcmp(api_ver, "1.10.0") != 0) {
        fprintf(stderr, "unexpected api version: %s\n", api_ver);
        return 4;
    }
    if (sizeof(of_fuse_options_t) != 56u) {
        fprintf(stderr, "unexpected of_fuse_options_t size: %zu\n", sizeof(of_fuse_options_t));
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
    opts.align_mode = OF_ALIGN_OPENFOCUS;
    opts.flags = OF_FUSE_FLAG_MATCH_EXPOSURE;
    opts.num_threads = 2;

    of_cancel_token_t* cancel = of_cancel_token_create();
    if (cancel == NULL || of_cancel_token_is_cancelled(cancel) != 0) {
        return 8;
    }

    progress_ctx ctx = {0, 0, 0, 0};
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
    if (!ctx.saw_align || !ctx.saw_exposure || ctx.count < (argc - 2) || image->width != 80u || image->height != 64u || image->channels != 3u || image->bits_per_sample != 8u) {
        of_image_buffer_destroy(image);
        return 10;
    }
    st = of_image_buffer_write_tiff(image, argv[1]);
    if (st != OF_STATUS_OK) {
        of_image_buffer_destroy(image);
        fprintf(stderr, "write failed (%d): %s\n", (int)st, of_last_error_message());
        return 11;
    }

    /* Exercise full Canvas C11 API (u8 & u16 pyramids, viewport, wipe, dirty rect, brush dabs). */
    of_display_pyramid_t* pyr_a = NULL;
    of_display_pyramid_t* pyr_b = NULL;
    st = of_canvas_pyramid_create_u8(
        image->data, (int32_t)image->width, (int32_t)image->height,
        (int64_t)image->row_stride_bytes, OF_PIXEL_FORMAT_RGB, 32, 2, &pyr_a);
    if (st != OF_STATUS_OK || pyr_a == NULL) {
        of_image_buffer_destroy(image);
        fprintf(stderr, "pyramid_create_u8 failed: %s\n", of_last_error_message());
        return 12;
    }

    int32_t pw = 0, ph = 0, plvls = 0;
    if (of_canvas_pyramid_dimensions(pyr_a, &pw, &ph, &plvls) != OF_STATUS_OK
            || pw != 80 || ph != 64 || plvls < 2
            || of_canvas_pyramid_memory_bytes(pyr_a) < (size_t)(80 * 64 * 4)) {
        of_canvas_pyramid_destroy(pyr_a);
        of_image_buffer_destroy(image);
        return 13;
    }

    uint8_t* canvas_u8 = (uint8_t*)malloc(80u * 64u * 3u);
    uint8_t* source_u8 = (uint8_t*)malloc(80u * 64u * 3u);
    uint16_t* canvas_u16 = (uint16_t*)malloc(80u * 64u * 3u * sizeof(uint16_t));
    uint16_t* source_u16 = (uint16_t*)malloc(80u * 64u * 3u * sizeof(uint16_t));
    uint8_t* vp_out = (uint8_t*)malloc(40u * 32u * 4u);
    if (canvas_u8 == NULL || source_u8 == NULL || canvas_u16 == NULL || source_u16 == NULL || vp_out == NULL) {
        free(canvas_u8); free(source_u8); free(canvas_u16); free(source_u16); free(vp_out);
        of_canvas_pyramid_destroy(pyr_a);
        of_image_buffer_destroy(image);
        return 14;
    }
    memcpy(canvas_u8, image->data, 80u * 64u * 3u);
    memset(source_u8, 200, 80u * 64u * 3u);
    for (size_t i = 0; i < 80u * 64u * 3u; ++i) {
        canvas_u16[i] = (uint16_t)(canvas_u8[i] * 257u);
        source_u16[i] = 50000u;
    }

    of_brush_dab_spec_t dab;
    memset(&dab, 0, sizeof(dab));
    dab.struct_size = (uint32_t)sizeof(dab);
    dab.mask_kind = OF_MASK_NONE;
    dab.cx = 40.0;
    dab.cy = 32.0;
    dab.radius = 12.0;
    dab.hardness = 0.5;
    dab.opacity = 0.8;
    dab.num_threads = 2;

    of_dirty_rect_t dirty_u8 = {0, 0, 0, 0};
    st = of_canvas_composite_brush_dab_u8(canvas_u8, source_u8, 80, 64, 3, 0, 0, &dab, &dirty_u8);
    if (st != OF_STATUS_OK || dirty_u8.x1 <= dirty_u8.x0 || dirty_u8.y1 <= dirty_u8.y0) {
        fprintf(stderr, "brush_dab_u8 failed: %s\n", of_last_error_message());
        return 15;
    }

    of_dirty_rect_t updated_u8 = {0, 0, 0, 0};
    st = of_canvas_update_dirty_rect_u8(
        pyr_a, canvas_u8, 80, 64, 0, OF_PIXEL_FORMAT_RGB, dirty_u8, 2, &updated_u8);
    if (st != OF_STATUS_OK || updated_u8.x1 <= updated_u8.x0) {
        fprintf(stderr, "update_dirty_rect_u8 failed: %s\n", of_last_error_message());
        return 16;
    }

    st = of_canvas_pyramid_create_u16(canvas_u16, 80, 64, 0, OF_PIXEL_FORMAT_RGB, 32, 2, &pyr_b);
    if (st != OF_STATUS_OK || pyr_b == NULL) {
        fprintf(stderr, "pyramid_create_u16 failed: %s\n", of_last_error_message());
        return 17;
    }

    of_dirty_rect_t dirty_u16 = {0, 0, 0, 0};
    st = of_canvas_composite_brush_dab_u16(canvas_u16, source_u16, 80, 64, 3, 0, 0, &dab, &dirty_u16);
    if (st != OF_STATUS_OK || dirty_u16.x1 <= dirty_u16.x0) {
        fprintf(stderr, "brush_dab_u16 failed: %s\n", of_last_error_message());
        return 18;
    }

    of_dirty_rect_t updated_u16 = {0, 0, 0, 0};
    st = of_canvas_update_dirty_rect_u16(
        pyr_b, canvas_u16, 80, 64, 0, OF_PIXEL_FORMAT_RGB, dirty_u16, 2, &updated_u16);
    if (st != OF_STATUS_OK || updated_u16.x1 <= updated_u16.x0) {
        fprintf(stderr, "update_dirty_rect_u16 failed: %s\n", of_last_error_message());
        return 19;
    }

    of_viewport_spec_t vp;
    memset(&vp, 0, sizeof(vp));
    vp.struct_size = (uint32_t)sizeof(vp);
    vp.interp = OF_INTERP_AUTO;
    vp.src_x = 0.0;
    vp.src_y = 0.0;
    vp.zoom = 0.5;
    vp.bg_color.b = 30u; vp.bg_color.g = 30u; vp.bg_color.r = 30u; vp.bg_color.a = 255u;

    st = of_canvas_render_viewport_bgra(pyr_a, vp_out, 40, 32, 0, &vp, 2);
    if (st != OF_STATUS_OK) {
        fprintf(stderr, "render_viewport_bgra failed: %s\n", of_last_error_message());
        return 20;
    }

    of_wipe_spec_t wipe;
    memset(&wipe, 0, sizeof(wipe));
    wipe.struct_size = (uint32_t)sizeof(wipe);
    wipe.orientation = OF_WIPE_VERTICAL;
    wipe.peek = OF_WIPE_PEEK_NONE;
    wipe.divider_thickness = 2;
    wipe.split_pos = 0.5;
    wipe.divider_color.b = 255u; wipe.divider_color.g = 255u; wipe.divider_color.r = 255u; wipe.divider_color.a = 255u;

    st = of_canvas_render_wipe_viewport_bgra(pyr_a, pyr_b, vp_out, 40, 32, 0, &vp, &wipe, 2);
    if (st != OF_STATUS_OK) {
        fprintf(stderr, "render_wipe_viewport_bgra failed: %s\n", of_last_error_message());
        return 21;
    }

    free(canvas_u8); free(source_u8); free(canvas_u16); free(source_u16); free(vp_out);
    of_canvas_pyramid_destroy(pyr_b);
    of_canvas_pyramid_destroy(pyr_a);
    of_image_buffer_destroy(image);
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
    assert c_api.of_c_api_version().decode("utf-8") == "1.10.0"
    assert c_api.of_engine_version().decode("utf-8") == APP_VERSION
    assert c_api.of_simd_isa_name().decode("utf-8") in {"AVX-512", "AVX2", "NEON", "Scalar"}

    # Null-safety on cancel token, image buffer, and canvas pyramid operations.
    assert c_api.of_cancel_token_is_cancelled(None) == 0
    c_api.of_cancel_token_cancel(None)
    c_api.of_cancel_token_destroy(None)
    c_api.of_image_buffer_destroy(None)
    c_api.of_canvas_pyramid_destroy(None)
    assert c_api.of_canvas_pyramid_memory_bytes(None) == 0

    token = c_api.of_cancel_token_create()
    assert token is not None
    try:
        assert c_api.of_cancel_token_is_cancelled(token) == 0
        c_api.of_cancel_token_cancel(token)
        assert c_api.of_cancel_token_is_cancelled(token) == 1
    finally:
        c_api.of_cancel_token_destroy(token)


def _write_calibration_fixture(path: Path, description: str, resolution: tuple[int, int], resolutionunit: int) -> None:
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    tifffile.imwrite(
        path,
        pixels,
        photometric="rgb",
        metadata=None,
        resolution=resolution,
        resolutionunit=resolutionunit,
        extratags=[(270, "s", 0, description, False)],
    )


@pytest.mark.parametrize(
    ("description", "resolution", "resolutionunit", "expected"),
    [
        ('<OME><Pixels PhysicalSizeX="0.25" PhysicalSizeXUnit="mm"/></OME>', (1, 1), 2, 250.0),
        ('<OME><Pixels PhysicalSizeX="250" PhysicalSizeXUnit="nm"/></OME>', (1, 1), 2, 0.25),
        ('<OME><Pixels PhysicalSizeX="0.5"/></OME>', (1, 1), 2, 0.5),
        ('<OME><Pixels PhysicalSizeX="0.0005" PhysicalSizeXUnit="m"/></OME>', (1, 1), 2, 500.0),
        ("ImageJ=1.54\nunit=um\n", (2, 1), 2, 0.5),
        ("ImageJ=1.54\nunit=mm\n", (2, 1), 2, 500.0),
        ("plain", (25, 1), 3, 400.0),
        ("plain", (2, 1), 2, None),
    ],
)
def test_detect_tiff_calibration_matches_python(
    c_api: ctypes.CDLL,
    tmp_path: Path,
    description: str,
    resolution: tuple[int, int],
    resolutionunit: int,
    expected: float | None,
) -> None:
    from utils.scalebar import detect_px_size_um

    path = tmp_path / "calibrated.tif"
    _write_calibration_fixture(path, description, resolution, resolutionunit)
    out = ctypes.c_double(-1.0)
    status = c_api.of_detect_tiff_calibration_um(os.fsencode(str(path)), ctypes.byref(out))
    python_value = detect_px_size_um(str(path))
    if expected is None:
        assert status == OF_STATUS_NOT_FOUND
        assert out.value == 0.0
        assert python_value is None
    else:
        assert status == OF_STATUS_OK
        assert out.value == pytest.approx(expected, rel=1e-12)
        assert python_value == pytest.approx(out.value, rel=1e-12)


def test_detect_tiff_calibration_malformed_tags_are_graceful(c_api: ctypes.CDLL, tmp_path: Path) -> None:
    path = tmp_path / "malformed.tif"
    _write_calibration_fixture(path, "ImageJ=1.54\nunit=um\n", (2, 1), 2)
    data = bytearray(path.read_bytes())
    assert data[:2] == b"II"
    ifd = struct.unpack_from("<I", data, 4)[0]
    count = struct.unpack_from("<H", data, ifd)[0]
    entries = {}
    for index in range(count):
        offset = ifd + 2 + index * 12
        tag = struct.unpack_from("<H", data, offset)[0]
        entries[tag] = offset
    assert 282 in entries
    rational_entry = entries[282]
    rational_offset = struct.unpack_from("<I", data, rational_entry + 8)[0]
    data[rational_offset:rational_offset + 8] = b"\x00" * 8  # zero denominator
    malformed = tmp_path / "zero_denominator.tif"
    malformed.write_bytes(data)
    out = ctypes.c_double(123.0)
    assert c_api.of_detect_tiff_calibration_um(os.fsencode(str(malformed)), ctypes.byref(out)) == OF_STATUS_NOT_FOUND
    assert out.value == 0.0
    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(malformed)), ctypes.byref(info)) == OF_STATUS_OK

    # Malformed tag type/offset: detector not found, TIFF inspection unaffected.
    bad_type = bytearray(path.read_bytes())
    struct.pack_into("<H", bad_type, rational_entry + 2, 99)
    bad_path = tmp_path / "bad_tag_type.tif"
    bad_path.write_bytes(bad_type)
    assert c_api.of_detect_tiff_calibration_um(os.fsencode(str(bad_path)), ctypes.byref(out)) == OF_STATUS_NOT_FOUND
    assert c_api.of_inspect_tiff(os.fsencode(str(bad_path)), ctypes.byref(info)) == OF_STATUS_OK

    invalid = tmp_path / "invalid_argument.tif"
    invalid.write_bytes(b"not a tiff")
    assert c_api.of_detect_tiff_calibration_um(None, ctypes.byref(out)) == OF_STATUS_INVALID_ARG
    assert c_api.of_detect_tiff_calibration_um(os.fsencode(str(invalid)), None) == OF_STATUS_INVALID_ARG


def test_detect_tiff_calibration_rejects_offset_stored_resolution_unit(
    c_api: ctypes.CDLL, tmp_path: Path
) -> None:
    from utils.scalebar import detect_px_size_um

    path = tmp_path / "multi_resunit.tif"
    _write_calibration_fixture(path, "plain", (25, 1), 3)
    data = bytearray(path.read_bytes())
    assert data[:2] == b"II"
    ifd = struct.unpack_from("<I", data, 4)[0]
    count = struct.unpack_from("<H", data, ifd)[0]
    unit_entry = None
    for index in range(count):
        offset = ifd + 2 + index * 12
        if struct.unpack_from("<H", data, offset)[0] == 296:
            unit_entry = offset
            break
    assert unit_entry is not None
    # Offset storage for count=3: low 16 bits equal 3, but the stored values are 0.
    values_offset = ((len(data) + 0xFFFF) // 0x10000) * 0x10000 + 3
    data.extend(b"\x00" * (values_offset - len(data)))
    data.extend(struct.pack("<HHH", 0, 0, 0))
    struct.pack_into("<I", data, unit_entry + 4, 3)
    struct.pack_into("<I", data, unit_entry + 8, values_offset)
    malformed = tmp_path / "offset_resunit.tif"
    malformed.write_bytes(bytes(data))
    out = ctypes.c_double(123.0)
    assert c_api.of_detect_tiff_calibration_um(os.fsencode(str(malformed)), ctypes.byref(out)) == OF_STATUS_NOT_FOUND
    assert out.value == 0.0
    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(malformed)), ctypes.byref(info)) == OF_STATUS_OK
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert detect_px_size_um(str(malformed)) is None


def test_image_buffer_write_tiff_rejects_overflowing_layout(
    c_api: ctypes.CDLL, tmp_path: Path
) -> None:
    pixels = ctypes.create_string_buffer(64 * 1024)
    data = ctypes.cast(ctypes.addressof(pixels) + 1024, ctypes.POINTER(ctypes.c_uint8))
    max_stride = (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1
    layouts = [
        # (3 * width) * height wraps modulo 2**64 to 4394 bytes.
        (1432163965, 4293443238, 3 * 1432163965),
        # Row offset (height - 1) * stride wraps past SIZE_MAX.
        (1, 3, max_stride),
    ]
    for index, (width, height, stride) in enumerate(layouts):
        image = OfImageBuffer()
        image.width = width
        image.height = height
        image.channels = 3
        image.bits_per_sample = 8
        image.row_stride_bytes = stride
        image.data = data
        out = tmp_path / f"overflow_{index}.tif"
        assert c_api.of_image_buffer_write_tiff(ctypes.byref(image), os.fsencode(str(out))) == OF_STATUS_IO_ERROR
        assert not out.exists()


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
    assert info.channels == 1 and info.photometric == 1 and info.is_streamable == 1

    # Errors
    assert c_api.of_inspect_tiff(None, ctypes.byref(info)) == OF_STATUS_INVALID_ARG
    assert len(c_api.of_last_error_message()) > 0
    assert c_api.of_inspect_tiff(os.fsencode(str(p_u8)), None) == OF_STATUS_INVALID_ARG
    assert c_api.of_inspect_tiff(os.fsencode(str(tmp_path / "missing.tif")), ctypes.byref(info)) == OF_STATUS_IO_ERROR
    assert len(c_api.of_last_error_message()) > 0
    assert c_api.of_inspect_tiff(os.fsencode(str(p_corrupt)), ctypes.byref(info)) == OF_STATUS_IO_ERROR
    assert len(c_api.of_last_error_message()) > 0


@pytest.mark.parametrize("orientation", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_oriented_streamable_tiff_matches_python_orientation(c_api: ctypes.CDLL, tmp_path: Path, orientation: int, dtype):
    rows, cols = 19, 13
    peak = 255 if dtype == np.uint8 else 65535
    yy, xx = np.mgrid[0:rows, 0:cols]
    raw = np.stack([
        (yy * 7 + xx * 3) % (peak + 1),
        (yy * 5 + xx * 11 + 17) % (peak + 1),
        (yy * 13 + xx * 2 + 29) % (peak + 1),
    ], axis=-1).astype(dtype)
    options = (
        {"compression": None, "rowsperstrip": 4, "byteorder": ">"}
        if orientation % 2 == 0
        else {"compression": "packbits", "rowsperstrip": 4}
    )
    tagged = tmp_path / f"oriented_{orientation}_{dtype.__name__}.tif"
    tifffile.imwrite(
        tagged, raw, photometric="rgb",
        extratags=[(274, "H", 1, orientation, False)],
        resolution=(100, 100), resolutionunit="CENTIMETER", **options,
    )

    expected = _apply_orientation_value(raw, orientation)
    reference = tmp_path / f"reference_{orientation}_{dtype.__name__}.tif"
    tifffile.imwrite(reference, expected, photometric="rgb", compression=None)

    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(tagged)), ctypes.byref(info)) == OF_STATUS_OK
    assert (info.width, info.height) == (cols, rows)
    assert info.orientation == orientation
    assert info.is_streamable == 1
    um = ctypes.c_double()
    assert c_api.of_detect_tiff_calibration_um(os.fsencode(str(tagged)), ctypes.byref(um)) == OF_STATUS_OK
    assert um.value == pytest.approx(100.0)

    outputs = []
    for path in (tagged, reference):
        c_paths, _keep = _make_c_paths([path, path])
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_C
        opts.smoothing = 4.0
        opts.num_threads = 2
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        status = c_api.of_fuse_tiff_stack(
            c_paths, 2, ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
        )
        assert status == OF_STATUS_OK, c_api.of_last_error_message().decode()
        try:
            outputs.append(_image_buffer_to_numpy(out_ptr))
        finally:
            c_api.of_image_buffer_destroy(out_ptr)
    assert outputs[0].shape == expected.shape
    assert outputs[0].dtype == expected.dtype
    np.testing.assert_array_equal(outputs[0], outputs[1])


@pytest.mark.parametrize("dtype,compression,byteorder", [
    (np.uint8, None, "<"),
    (np.uint16, None, ">"),
    (np.uint8, "packbits", "<"),
    (np.uint16, "packbits", ">"),
], ids=["u8_raw_le", "u16_raw_be", "u8_pb_le", "u16_pb_be"])
@pytest.mark.parametrize("orientation", [1, 6])
@pytest.mark.parametrize("photometric", ["miniswhite", "minisblack"])
def test_grayscale_streamable_tiff_parity_with_python(
    c_api: ctypes.CDLL, tmp_path: Path, dtype, compression, byteorder: str, orientation: int, photometric: str,
):
    from core.image_loader import decode_image

    rows, cols = 23, 17
    peak = 255 if dtype == np.uint8 else 65535
    yy, xx = np.mgrid[0:rows, 0:cols]
    scale = 1 if dtype == np.uint8 else 46  # reach the high bits of 16-bit samples
    frames = [
        ((yy * 7 + xx * 11 + 13 * idx + (yy * xx + idx) * 3) * scale % (peak + 1)).astype(dtype)
        for idx in range(3)
    ]
    for frame in frames:
        frame[4:8] = 0xAB * (peak // 255)  # equal bytes, so that PackBits stores repeat runs
    frame_paths = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"gray_{dtype.__name__}_{orientation}_{idx}.tif"
        tifffile.imwrite(
            path, frame, photometric=photometric, compression=compression,
            rowsperstrip=4, byteorder=byteorder,
            resolution=(250, 250), resolutionunit="CENTIMETER",
            extratags=[(274, "H", 1, orientation, False)],
        )
        frame_paths.append(path)

    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(frame_paths[0])), ctypes.byref(info)) == OF_STATUS_OK
    assert (info.width, info.height, info.bits_per_sample, info.channels) == (
        cols, rows, np.dtype(dtype).itemsize * 8, 1)
    assert info.photometric == (photometric == "minisblack") and info.is_streamable == 1
    assert (info.compression, info.big_endian, info.orientation) == (
        32773 if compression else 1, byteorder == ">", orientation)
    um = ctypes.c_double()
    assert c_api.of_detect_tiff_calibration_um(
        os.fsencode(str(frame_paths[0])), ctypes.byref(um)) == OF_STATUS_OK
    assert um.value == pytest.approx(40.0)

    c_paths, _keep = _make_c_paths(frame_paths)
    opts = OfFuseOptions()
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = OF_METHOD_C
    opts.smoothing = 4.0
    opts.num_threads = 2
    out_ptr = ctypes.POINTER(OfImageBuffer)()
    status = c_api.of_fuse_tiff_stack(
        c_paths, len(frame_paths), ctypes.byref(opts), None,
        OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr))
    assert status == OF_STATUS_OK, c_api.of_last_error_message().decode()
    try:
        actual = _image_buffer_to_numpy(out_ptr)
    finally:
        c_api.of_image_buffer_destroy(out_ptr)

    rgb_frames = [
        np.repeat(np.ascontiguousarray(decode_image(str(p), preserve_grayscale=True))[..., None], 3, axis=2)
        for p in frame_paths
    ]
    for frame, rgb in zip(frames, rgb_frames, strict=True):
        shown = peak - frame if photometric == "miniswhite" else frame
        np.testing.assert_array_equal(rgb[..., 0], _apply_orientation_value(shown, orientation))
    expected = _run_python_reference(OF_METHOD_C, rgb_frames, radius=8, smoothing=4.0)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_grayscale_unsupported_layout_diagnostics(c_api: ctypes.CDLL, tmp_path: Path):
    cases = (
        ("tiled", 1, np.zeros((32, 32), dtype=np.uint8),
         {"photometric": "minisblack", "tile": (16, 16)}, b"tiled TIFFs"),
        ("palette", 3, np.zeros((32, 32), dtype=np.uint8),
         {"photometric": "palette", "colormap": np.zeros((3, 256), dtype=np.uint16), "compression": None},
         b"photometric=0/1"),
        ("int16", 1, np.zeros((32, 32), dtype=np.int16),
         {"photometric": "minisblack", "compression": None}, b"unsigned integer"),
    )
    info = OfTiffInfo()
    for name, photometric, array, kwargs, needle in cases:
        path = tmp_path / f"gray_{name}.tif"
        tifffile.imwrite(path, array, **kwargs)
        assert c_api.of_inspect_tiff(os.fsencode(str(path)), ctypes.byref(info)) == OF_STATUS_OK
        assert (info.photometric, info.channels, info.is_streamable) == (photometric, 1, 0)
        c_paths, _keep = _make_c_paths([path, path])
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        assert c_api.of_fuse_tiff_stack(
            c_paths, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
        ) == OF_STATUS_UNSUPPORTED
        assert not bool(out_ptr)
        assert needle in c_api.of_last_error_message()


def _patch_tiff_tag(path: Path, code: int, *, new_code: int | None = None, shorts: tuple[int, ...] = ()) -> None:
    """Rename a tag of a little-endian TIFF, or replace its value with one or two SHORTs."""
    with tifffile.TiffFile(path) as tif:
        entry = tif.pages[0].tags[code].offset
    with open(path, "r+b") as handle:
        if new_code is not None:
            handle.seek(entry)
            handle.write(struct.pack("<H", new_code))
        if shorts:
            handle.seek(entry + 2)
            handle.write(struct.pack("<HI", 3, len(shorts)) + struct.pack(f"<{len(shorts)}H", *shorts).ljust(4, b"\0"))


@pytest.mark.parametrize("photometric", ["miniswhite", "minisblack", "rgb"])
def test_reversed_bit_order_is_refused(c_api: ctypes.CDLL, tmp_path: Path, photometric: str):
    path = tmp_path / "fill_order.tif"
    shape = (32, 32, 3) if photometric == "rgb" else (32, 32)
    tifffile.imwrite(path, np.full(shape, 0x80, dtype=np.uint8), photometric=photometric, compression=None,
                     byteorder="<", extratags=[(65000, "H", 1, 1, False)])
    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(path)), ctypes.byref(info)) == OF_STATUS_OK
    assert info.is_streamable == 1

    _patch_tiff_tag(path, 65000, new_code=266, shorts=(2,))
    assert c_api.of_inspect_tiff(os.fsencode(str(path)), ctypes.byref(info)) == OF_STATUS_OK
    assert info.is_streamable == 0
    c_paths, _keep = _make_c_paths([path, path])
    out_ptr = ctypes.POINTER(OfImageBuffer)()
    assert c_api.of_fuse_tiff_stack(
        c_paths, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_UNSUPPORTED
    assert b"FillOrder=2" in c_api.of_last_error_message()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="limits the address space of a process")
def test_running_out_of_memory_while_inspecting_is_reported(openfocus_c_shared_lib: Path, tmp_path: Path):
    path = tmp_path / "large_rgbx.tif"
    # A sparse file: 256 MB of zeros that take no disk space.
    tifffile.memmap(path, shape=(8000, 8000, 4), dtype=np.uint8, photometric="rgb", byteorder="<")
    _patch_tiff_tag(path, 338, new_code=337)
    code = """if True:
        import ctypes, os, resource, sys
        lib = ctypes.CDLL(sys.argv[1])
        used = int(open("/proc/self/statm").read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        limit = used + 64 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        print(lib.of_inspect_tiff(os.fsencode(sys.argv[2]), ctypes.create_string_buffer(1024)))
    """
    result = subprocess.run([sys.executable, "-c", code, str(openfocus_c_shared_lib), str(path)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == OF_STATUS_OUT_OF_MEMORY


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("extra_samples,rgb,fourth,accepted", [
    ((0,), 90, "mixed", True),
    ((1,), 90, "mixed", False),
    ((2,), 90, "mixed", False),
    ((2, 0), 90, "mixed", False),
    ((0, 2), 90, "mixed", False),
    ((), 90, "maximum", True),
    ((), 90, "zero", True),
    ((), 90, "mixed", False),
    ((), 0, "maximum", True),
    ((), 0, "zero", False),
])
def test_four_channel_rgb_is_accepted_only_without_alpha(
    c_api: ctypes.CDLL, tmp_path: Path, dtype, extra_samples: tuple[int, ...], rgb: int, fourth: str, accepted: bool,
):
    path = tmp_path / "rgbx.tif"
    pixels = np.full((16, 24, 4), rgb, dtype=dtype)
    pixels[..., 3] = {"maximum": np.iinfo(dtype).max, "zero": 0, "mixed": np.arange(24)}[fourth]
    tifffile.imwrite(path, pixels, photometric="rgb", extrasamples=[2], compression=None, byteorder="<")
    # Without a value to test, turn the tag into one that no reader knows.
    _patch_tiff_tag(path, 338, new_code=None if extra_samples else 337, shorts=extra_samples)

    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(path)), ctypes.byref(info)) == OF_STATUS_OK
    assert (info.photometric, info.channels, info.is_streamable) == (2, 4, accepted)
    c_paths, _keep = _make_c_paths([path, path])
    out_ptr = ctypes.POINTER(OfImageBuffer)()
    status = c_api.of_fuse_tiff_stack(c_paths, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr))
    assert status == (OF_STATUS_OK if accepted else OF_STATUS_UNSUPPORTED)
    if accepted:
        try:
            np.testing.assert_array_equal(_image_buffer_to_numpy(out_ptr), pixels[..., :3])
        finally:
            c_api.of_image_buffer_destroy(out_ptr)


@pytest.mark.parametrize("orientation,dtype", [(6, np.uint8), (5, np.uint16)])
def test_oriented_tiff_alignment_matches_python_orientation(c_api: ctypes.CDLL, tmp_path: Path, orientation: int, dtype):
    rng = np.random.default_rng(20261227)
    peak = 255 if dtype == np.uint8 else 65535
    base = rng.integers(0, peak + 1, size=(48, 64, 3)).astype(dtype)
    frames = [base, np.roll(base, 2, axis=1), np.roll(base, -2, axis=1)]
    tagged_paths = []
    reference_paths = []
    for idx, frame in enumerate(frames):
        tagged = tmp_path / f"align_tagged_{idx}.tif"
        tifffile.imwrite(tagged, frame, photometric="rgb", compression=None,
                         rowsperstrip=8, extratags=[(274, "H", 1, orientation, False)])
        tagged_paths.append(tagged)
        reference = tmp_path / f"align_reference_{idx}.tif"
        tifffile.imwrite(reference, _apply_orientation_value(frame, orientation),
                         photometric="rgb", compression=None)
        reference_paths.append(reference)

    outputs = []
    for paths in (tagged_paths, reference_paths):
        c_paths, _keep = _make_c_paths(paths)
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_B
        opts.align_mode = OF_ALIGN_ECC
        opts.radius = 6
        opts.smoothing = 4.0
        opts.num_threads = 2
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        status = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
        )
        assert status == OF_STATUS_OK, c_api.of_last_error_message().decode()
        try:
            outputs.append(_image_buffer_to_numpy(out_ptr))
        finally:
            c_api.of_image_buffer_destroy(out_ptr)
    assert outputs[0].shape == outputs[1].shape == (64, 48, 3)
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_oriented_tiff_tiled_and_invalid_diagnostics(c_api: ctypes.CDLL, tmp_path: Path):
    raw = np.zeros((32, 48, 3), dtype=np.uint8)
    tiled = tmp_path / "tiled_oriented.tif"
    tifffile.imwrite(tiled, raw, photometric="rgb", tile=(16, 16), compression=None,
                     extratags=[(274, "H", 1, 6, False)])
    info = OfTiffInfo()
    assert c_api.of_inspect_tiff(os.fsencode(str(tiled)), ctypes.byref(info)) == OF_STATUS_OK
    assert info.is_tiled == 1 and info.orientation == 6 and info.is_streamable == 0

    invalid = tmp_path / "invalid_oriented.tif"
    tifffile.imwrite(invalid, raw, photometric="rgb", compression=None,
                     extratags=[(274, "H", 1, 9, False)])
    assert c_api.of_inspect_tiff(os.fsencode(str(invalid)), ctypes.byref(info)) == OF_STATUS_OK
    assert info.orientation == 9 and info.is_streamable == 0

    for path, needle in ((tiled, b"tiled TIFFs"), (invalid, b"orientation (9)")):
        c_paths, _keep = _make_c_paths([path, path])
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        assert c_api.of_fuse_tiff_stack(
            c_paths, 2, None, None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
        ) == OF_STATUS_UNSUPPORTED
        assert not bool(out_ptr)
        assert needle in c_api.of_last_error_message()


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
    opts.flags = 1 << 2  # unknown flag bit beyond ABI 1.2.0
    assert c_api.of_fuse_tiff_stack(
        c_paths, 2, ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
    ) == OF_STATUS_UNSUPPORTED

    # Non-streamable tiled grayscale TIFF -> OF_STATUS_UNSUPPORTED
    f_gray_tiled = tmp_path / "gray_tiled.tif"
    tifffile.imwrite(f_gray_tiled, np.zeros((32, 32), dtype=np.uint8),
                     photometric="minisblack", tile=(16, 16))
    c_gray, _k1 = _make_c_paths([f_gray_tiled, f_gray_tiled])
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


def _make_shifted_focus_stack(
    *,
    shifts: list[tuple[int, int]],
    height: int = 160,
    width: int = 200,
    dtype: np.dtype = np.dtype(np.uint8),
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    pad = max(max(abs(dx), abs(dy)) for dx, dy in shifts) + 4
    big_h, big_w = height + 2 * pad, width + 2 * pad
    yy, xx = np.mgrid[0:big_h, 0:big_w].astype(np.float32)
    scale = 255.0 if dtype == np.uint8 else 65535.0

    rng = np.random.default_rng(20260401)
    r_tex = 0.35 + 0.15 * (xx / big_w) + 0.12 * np.sin(xx * 0.23 + 0.002 * yy * yy) * np.cos(yy * 0.19)
    g_tex = 0.38 + 0.14 * (yy / big_h) + 0.12 * np.cos(xx * 0.17 - 0.0015 * xx * yy) * np.sin(yy * 0.27)
    b_tex = 0.42 - 0.12 * (xx / big_w) + 0.12 * np.sin((xx + 0.6 * yy) * 0.21)
    for _ in range(32):
        cx = float(rng.uniform(pad * 0.5, big_w - pad * 0.5))
        cy = float(rng.uniform(pad * 0.5, big_h - pad * 0.5))
        rad = float(rng.uniform(5.0, 18.0))
        amp = rng.uniform(-0.35, 0.35, size=3).astype(np.float32)
        blob = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (rad * rad)))
        r_tex += amp[0] * blob
        g_tex += amp[1] * blob
        b_tex += amp[2] * blob
    sharp = np.clip(np.stack([r_tex, g_tex, b_tex], axis=-1), 0.04, 0.96)

    kx = np.arange(-7, 8, dtype=np.float32)
    kern = np.exp(-0.5 * (kx / 3.5) ** 2)
    kern /= kern.sum()
    padded_x = np.pad(sharp, ((0, 0), (7, 7), (0, 0)), mode="reflect")
    blur_x = sum(kern[k] * padded_x[:, k : k + big_w, :] for k in range(len(kern)))
    padded_y = np.pad(blur_x, ((7, 7), (0, 0), (0, 0)), mode="reflect")
    blurred = sum(kern[k] * padded_y[k : k + big_h, :, :] for k in range(len(kern)))

    num_frames = len(shifts)
    centers = np.linspace(pad + 0.15 * width, pad + 0.85 * width, num_frames, dtype=np.float32)
    sigma = max(18.0, width / (num_frames * 0.95))

    unshifted: list[np.ndarray] = []
    shifted: list[np.ndarray] = []
    for cx, (dx, dy) in zip(centers, shifts):
        focus_mask = (0.25 + 0.75 * np.exp(-0.5 * ((xx - cx) / sigma) ** 2))[:, :, None]
        blended = focus_mask * sharp + (1.0 - focus_mask) * blurred
        full = np.clip(np.rint(blended * scale), 0.0, scale).astype(dtype)
        unshifted.append(np.ascontiguousarray(full[pad : pad + height, pad : pad + width]))
        shifted.append(np.ascontiguousarray(full[pad - dy : pad - dy + height, pad - dx : pad - dx + width]))
    return unshifted, shifted


def _interior_psnr_mse(actual: np.ndarray, reference: np.ndarray, margin: int = 12) -> tuple[float, float]:
    max_val = 255.0 if reference.dtype == np.uint8 else 65535.0
    a = actual[margin:-margin, margin:-margin].astype(np.float64)
    r = reference[margin:-margin, margin:-margin].astype(np.float64)
    mse = float(np.mean((a - r) ** 2))
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((max_val * max_val) / mse))
    return psnr, mse


def test_v10_fuse_options_abi_backwards_compatibility(c_api: ctypes.CDLL, tmp_path: Path):
    """A binary compiled against C ABI 1.0.0 passes a 32-byte of_fuse_options_t and must keep working."""
    assert ctypes.sizeof(OfFuseOptionsV10) == 32
    assert ctypes.sizeof(OfFuseOptionsV15) == 40
    assert ctypes.sizeof(OfFuseOptions) == 56

    frames = _make_synthetic_focus_stack(num_frames=3, height=64, width=80, dtype=np.dtype(np.uint8))
    paths = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"v10_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        paths.append(p)
    c_paths, _keep = _make_c_paths(paths)

    v10 = OfFuseOptionsV10(
        struct_size=ctypes.sizeof(OfFuseOptionsV10),
        method=OF_METHOD_C,
        radius=8,
        feather=3,
        smoothing=4.0,
        num_threads=2,
        flags=0,
    )
    out_v10 = ctypes.POINTER(OfImageBuffer)()
    st10 = c_api.of_fuse_tiff_stack(
        c_paths, len(paths), ctypes.byref(v10), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_v10)
    )
    assert st10 == OF_STATUS_OK, f"v1.0 struct failed: {c_api.of_last_error_message().decode()}"

    v15 = OfFuseOptionsV15(
        struct_size=ctypes.sizeof(OfFuseOptionsV15),
        method=OF_METHOD_C,
        radius=8,
        feather=3,
        smoothing=4.0,
        num_threads=2,
        flags=0,
        align_mode=OF_ALIGN_NONE,
        reserved_v11=0,
    )
    out_v15 = ctypes.POINTER(OfImageBuffer)()
    st15 = c_api.of_fuse_tiff_stack(
        c_paths, len(paths), ctypes.byref(v15), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_v15)
    )
    assert st15 == OF_STATUS_OK, f"v1.5 struct failed: {c_api.of_last_error_message().decode()}"
    try:
        np.testing.assert_array_equal(_image_buffer_to_numpy(out_v10), _image_buffer_to_numpy(out_v15))
    finally:
        c_api.of_image_buffer_destroy(out_v15)

    v11 = OfFuseOptions()
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(v11)) == OF_STATUS_OK
    v11.method = OF_METHOD_C
    v11.num_threads = 2
    assert v11.align_mode == OF_ALIGN_NONE
    assert v11.reverse_order == 0 and v11.base_frame_correct == 0
    assert v11.sharpen_output == 0 and v11.sharpen_strength == 100
    out_v11 = ctypes.POINTER(OfImageBuffer)()
    st11 = c_api.of_fuse_tiff_stack(
        c_paths, len(paths), ctypes.byref(v11), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_v11)
    )
    assert st11 == OF_STATUS_OK
    try:
        np.testing.assert_array_equal(_image_buffer_to_numpy(out_v10), _image_buffer_to_numpy(out_v11))
    finally:
        c_api.of_image_buffer_destroy(out_v10)
        c_api.of_image_buffer_destroy(out_v11)

    # v1.0 callers with non-zero reserved flags remain rejected cleanly.
    v10_bad_flags = OfFuseOptionsV10(
        struct_size=ctypes.sizeof(OfFuseOptionsV10),
        method=OF_METHOD_C,
        radius=8,
        feather=3,
        smoothing=4.0,
        num_threads=2,
        flags=OF_FUSE_FLAG_MATCH_EXPOSURE,
    )
    bad_out = ctypes.POINTER(OfImageBuffer)()
    assert c_api.of_fuse_tiff_stack(
        c_paths, len(paths), ctypes.byref(v10_bad_flags), None, OF_PROGRESS_CB(0), None, ctypes.byref(bad_out)
    ) == OF_STATUS_UNSUPPORTED

    # Invalid align_mode & non-zero reserved_v11 are rejected cleanly.
    v11.align_mode = 99
    assert c_api.of_fuse_tiff_stack(
        c_paths, len(paths), ctypes.byref(v11), None, OF_PROGRESS_CB(0), None, ctypes.byref(bad_out)
    ) == OF_STATUS_INVALID_ARG
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(v11)) == OF_STATUS_OK
    v11.reserved_v11 = 1
    assert c_api.of_fuse_tiff_stack(
        c_paths, len(paths), ctypes.byref(v11), None, OF_PROGRESS_CB(0), None, ctypes.byref(bad_out)
    ) == OF_STATUS_UNSUPPORTED


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["u8", "u16"])
def test_fuse_tiff_stack_render_options_parity(c_api: ctypes.CDLL, tmp_path: Path, dtype):
    """Reverse, base-frame correction and output sharpening match Python within 2 LSBs.

    Base-frame correction blurs the quantized public frame, so its parity tolerance is
    documented as max 2 LSBs instead of bit-exact equality.
    """
    frames = _make_synthetic_focus_stack(num_frames=4, height=80, width=96, dtype=np.dtype(dtype))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"opts_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)
    c_paths, _keep = _make_c_paths(frame_paths)
    combos = (
        (True, False, False, 100),
        (False, True, False, 100),
        (False, False, True, 123),
        (True, True, True, 60),
    )
    outputs = []
    for reverse, base, sharpen, strength in combos:
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_B
        opts.radius = 8
        opts.feather = 3
        opts.smoothing = 4.0
        opts.num_threads = 2
        opts.reverse_order = int(reverse)
        opts.base_frame_correct = int(base)
        opts.sharpen_output = int(sharpen)
        opts.sharpen_strength = strength
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        status = c_api.of_fuse_tiff_stack(
            c_paths, len(frame_paths), ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
        )
        assert status == OF_STATUS_OK, c_api.of_last_error_message().decode()
        try:
            actual = _image_buffer_to_numpy(out_ptr)
        finally:
            c_api.of_image_buffer_destroy(out_ptr)
        expected = _run_python_render_reference(
            frames,
            reverse=reverse,
            base_frame_correct=base,
            sharpen_output=sharpen,
            sharpen_strength=strength,
        )
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        max_diff = int(np.max(np.abs(actual.astype(np.int32) - expected.astype(np.int32))))
        assert max_diff <= 2, f"{dtype.__name__} {reverse=} {base=} {sharpen=} max_diff={max_diff}"
        outputs.append(actual)
    assert not np.array_equal(outputs[0], outputs[1])


def test_fuse_options_render_validation(c_api: ctypes.CDLL, tmp_path: Path):
    frames = _make_synthetic_focus_stack(num_frames=2, height=32, width=32, dtype=np.dtype(np.uint8))
    paths = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"val_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        paths.append(p)
    c_paths, _keep = _make_c_paths(paths)
    for field, value in (
        ("sharpen_strength", 201),
        ("sharpen_strength", -1),
        ("reverse_order", 2),
        ("base_frame_correct", -1),
        ("sharpen_output", 2),
    ):
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        setattr(opts, field, value)
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        assert c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
        ) == OF_STATUS_INVALID_ARG, f"{field}={value} should be rejected"


@pytest.mark.parametrize("method", [OF_METHOD_A, OF_METHOD_B, OF_METHOD_C])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["u8", "u16"])
def test_fuse_align_ecc_recovers_shifted_stack(c_api: ctypes.CDLL, tmp_path: Path, method: int, dtype):
    shifts = [(-6, -4), (-3, 2), (0, 0), (4, -3), (6, 5)]
    unshifted, shifted = _make_shifted_focus_stack(shifts=shifts, height=160, width=200, dtype=np.dtype(dtype))

    gt_paths, sh_paths = [], []
    for idx, (u_img, s_img) in enumerate(zip(unshifted, shifted)):
        pu = tmp_path / f"gt_{method}_{dtype.__name__}_{idx}.tif"
        ps = tmp_path / f"sh_{method}_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(pu, u_img, photometric="rgb", compression=None)
        tifffile.imwrite(ps, s_img, photometric="rgb", compression=None)
        gt_paths.append(pu)
        sh_paths.append(ps)

    def _run_c(paths: list[Path], align_mode: int) -> tuple[np.ndarray, list[str]]:
        c_paths, _keep = _make_c_paths(paths)
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = method
        opts.align_mode = align_mode
        opts.num_threads = 2

        stages: list[str] = []

        @OF_PROGRESS_CB
        def on_prog(_cur: int, _tot: int, stage: bytes, _ud: int) -> None:
            stages.append(stage.decode("utf-8"))

        out_ptr = ctypes.POINTER(OfImageBuffer)()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), None, on_prog, None, ctypes.byref(out_ptr)
        )
        assert st == OF_STATUS_OK, f"fuse failed: {c_api.of_last_error_message().decode()}"
        try:
            return _image_buffer_to_numpy(out_ptr), stages
        finally:
            c_api.of_image_buffer_destroy(out_ptr)

    gt_img, _ = _run_c(gt_paths, OF_ALIGN_NONE)
    none_img, none_stages = _run_c(sh_paths, OF_ALIGN_NONE)
    ecc_img, ecc_stages = _run_c(sh_paths, OF_ALIGN_ECC)

    assert "align" not in none_stages
    assert ecc_stages.count("align") == len(shifts) - 1

    psnr_none, mse_none = _interior_psnr_mse(none_img, gt_img, margin=24)
    psnr_ecc, mse_ecc = _interior_psnr_mse(ecc_img, gt_img, margin=24)
    print(
        f"[c-api-ecc] method={method} dtype={dtype.__name__}: "
        f"none PSNR={psnr_none:.2f} dB (MSE={mse_none:.2f}) -> "
        f"ecc PSNR={psnr_ecc:.2f} dB (MSE={mse_ecc:.2f})"
    )
    assert psnr_ecc >= 40.0, f"Expected sharp ECC recovery >= 40 dB, got {psnr_ecc:.2f} dB"
    assert psnr_ecc > psnr_none + 15.0
    assert mse_ecc < mse_none * 0.03


def test_align_stage_cancellation(c_api: ctypes.CDLL, tmp_path: Path):
    shifts = [(-4, -2), (0, 0), (3, 2), (6, 4), (-2, 5)]
    _, shifted = _make_shifted_focus_stack(shifts=shifts, height=128, width=160, dtype=np.dtype(np.uint8))
    paths = []
    for idx, img in enumerate(shifted):
        p = tmp_path / f"ac_{idx}.tif"
        tifffile.imwrite(p, img, photometric="rgb", compression=None)
        paths.append(p)
    c_paths, _keep = _make_c_paths(paths)

    opts = OfFuseOptions()
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = OF_METHOD_B
    opts.align_mode = OF_ALIGN_ECC
    opts.num_threads = 2

    token = c_api.of_cancel_token_create()
    assert token is not None
    align_events: list[int] = []

    @OF_PROGRESS_CB
    def cancel_during_align(cur: int, _tot: int, stage: bytes, _ud: int) -> None:
        if stage.decode("utf-8") == "align":
            align_events.append(cur)
            if cur == 1:
                c_api.of_cancel_token_cancel(token)

    try:
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), token, cancel_during_align, None, ctypes.byref(out_ptr)
        )
        assert st == OF_STATUS_CANCELLED
        assert not bool(out_ptr)
        assert align_events == [1]
    finally:
        c_api.of_cancel_token_destroy(token)


@pytest.mark.parametrize("fmt_name,fmt_code,channels", [
    ("rgb", OF_PIXEL_FORMAT_RGB, 3),
    ("bgr", OF_PIXEL_FORMAT_BGR, 3),
    ("rgba", OF_PIXEL_FORMAT_RGBA, 4),
    ("bgra", OF_PIXEL_FORMAT_BGRA, 4),
    ("gray", OF_PIXEL_FORMAT_GRAY, 1),
])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["u8", "u16"])
def test_canvas_c_api_pyramid_and_viewport_parity(
    c_api: ctypes.CDLL,
    fmt_name: str,
    fmt_code: int,
    channels: int,
    dtype,
):
    rng = np.random.default_rng(100 + fmt_code + (1 if dtype == np.uint16 else 0))
    h, w = 137, 193
    high = 256 if dtype == np.uint8 else 65536
    shape = (h, w) if channels == 1 else (h, w, channels)
    img = np.ascontiguousarray(rng.integers(0, high, size=shape, dtype=dtype))

    py_pyr = PyDisplayPyramid(img, pixel_format=fmt_name, min_dim=32, use_native=False)  # type: ignore[arg-type]

    pyr_handle = ctypes.c_void_p()
    if dtype == np.uint8:
        st = c_api.of_canvas_pyramid_create_u8(
            img.ctypes.data, w, h, 0, fmt_code, 32, 2, ctypes.byref(pyr_handle)
        )
    else:
        st = c_api.of_canvas_pyramid_create_u16(
            img.ctypes.data, w, h, 0, fmt_code, 32, 2, ctypes.byref(pyr_handle)
        )
    assert st == OF_STATUS_OK, c_api.of_last_error_message().decode()
    assert bool(pyr_handle)

    try:
        out_w, out_h, out_lvls = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
        assert c_api.of_canvas_pyramid_dimensions(
            pyr_handle, ctypes.byref(out_w), ctypes.byref(out_h), ctypes.byref(out_lvls)
        ) == OF_STATUS_OK
        assert (out_w.value, out_h.value, out_lvls.value) == (py_pyr.width, py_pyr.height, py_pyr.num_levels)
        assert c_api.of_canvas_pyramid_memory_bytes(pyr_handle) == py_pyr.memory_bytes

        bg = (17, 34, 51, 255)
        for zoom, interp_code, interp_name in (
            (0.25, OF_INTERP_AUTO, "auto"),
            (1.25, OF_INTERP_BILINEAR, "bilinear"),
            (4.0, OF_INTERP_NEAREST, "nearest"),
        ):
            out_c = np.empty((96, 128, 4), dtype=np.uint8)
            out_py = np.empty((96, 128, 4), dtype=np.uint8)
            vp = OfViewportSpec(
                struct_size=ctypes.sizeof(OfViewportSpec),
                interp=interp_code,
                src_x=-12.5,
                src_y=-7.25,
                zoom=zoom,
                bg_color=OfBgraColor(*bg),
                reserved=0,
            )
            assert c_api.of_canvas_render_viewport_bgra(
                pyr_handle, out_c.ctypes.data, 128, 96, 0, ctypes.byref(vp), 2
            ) == OF_STATUS_OK
            py_render_viewport_bgra(
                py_pyr, out_py, src_x=-12.5, src_y=-7.25, zoom=zoom,
                interp=interp_name, bg_bgra=bg,  # type: ignore[arg-type]
            )
            diff = np.abs(out_c.astype(np.int16) - out_py.astype(np.int16))
            assert int(diff.max()) <= (0 if interp_name == "nearest" else 1)

        # Also check exact 0-diff parity against native DisplayPyramid even at non-power-of-2 zoom=3.0.
        py_pyr_native = PyDisplayPyramid(img, pixel_format=fmt_name, min_dim=32, use_native=True)  # type: ignore[arg-type]
        if py_pyr_native.is_native:
            out_c3 = np.empty((96, 128, 4), dtype=np.uint8)
            out_nat3 = np.empty((96, 128, 4), dtype=np.uint8)
            vp3 = OfViewportSpec(
                struct_size=ctypes.sizeof(OfViewportSpec),
                interp=OF_INTERP_NEAREST,
                src_x=-12.5,
                src_y=-7.25,
                zoom=3.0,
                bg_color=OfBgraColor(*bg),
                reserved=0,
            )
            assert c_api.of_canvas_render_viewport_bgra(
                pyr_handle, out_c3.ctypes.data, 128, 96, 0, ctypes.byref(vp3), 2
            ) == OF_STATUS_OK
            py_render_viewport_bgra(
                py_pyr_native, out_nat3, src_x=-12.5, src_y=-7.25, zoom=3.0,
                interp="nearest", bg_bgra=bg,
            )
            np.testing.assert_array_equal(out_c3, out_nat3)
    finally:
        c_api.of_canvas_pyramid_destroy(pyr_handle)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["u8", "u16"])
def test_canvas_c_api_wipe_dirty_rect_and_brush_dab_parity(c_api: ctypes.CDLL, dtype):
    rng = np.random.default_rng(77 if dtype == np.uint8 else 88)
    h, w = 140, 180
    high = 256 if dtype == np.uint8 else 65536
    img_a = np.ascontiguousarray(rng.integers(0, high, size=(h, w, 3), dtype=dtype))
    img_b = np.ascontiguousarray(rng.integers(0, high, size=(h, w, 3), dtype=dtype))

    pyr_a = ctypes.c_void_p()
    pyr_b = ctypes.c_void_p()
    create_fn = c_api.of_canvas_pyramid_create_u8 if dtype == np.uint8 else c_api.of_canvas_pyramid_create_u16
    update_fn = c_api.of_canvas_update_dirty_rect_u8 if dtype == np.uint8 else c_api.of_canvas_update_dirty_rect_u16
    dab_fn = c_api.of_canvas_composite_brush_dab_u8 if dtype == np.uint8 else c_api.of_canvas_composite_brush_dab_u16

    assert create_fn(img_a.ctypes.data, w, h, 0, OF_PIXEL_FORMAT_RGB, 32, 2, ctypes.byref(pyr_a)) == OF_STATUS_OK
    assert create_fn(img_b.ctypes.data, w, h, 0, OF_PIXEL_FORMAT_RGB, 32, 2, ctypes.byref(pyr_b)) == OF_STATUS_OK
    try:
        py_pyr_a = PyDisplayPyramid(img_a, pixel_format="rgb", min_dim=32, use_native=False)
        py_pyr_b = PyDisplayPyramid(img_b, pixel_format="rgb", min_dim=32, use_native=False)

        # 1. Wipe viewport parity (vertical + horizontal + divider + peek).
        vp = OfViewportSpec(
            struct_size=ctypes.sizeof(OfViewportSpec),
            interp=OF_INTERP_AUTO,
            src_x=-8.0,
            src_y=-4.0,
            zoom=0.75,
            bg_color=OfBgraColor(20, 20, 20, 255),
            reserved=0,
        )
        for orient_code, orient_name in ((OF_WIPE_VERTICAL, "vertical"), (OF_WIPE_HORIZONTAL, "horizontal")):
            for peek_code, peek_name in ((OF_WIPE_PEEK_NONE, "none"), (OF_WIPE_PEEK_SHOW_A, "a"), (OF_WIPE_PEEK_SHOW_B, "b")):
                wipe = OfWipeSpec(
                    struct_size=ctypes.sizeof(OfWipeSpec),
                    orientation=orient_code,
                    peek=peek_code,
                    divider_thickness=2,
                    split_pos=0.45,
                    divider_color=OfBgraColor(255, 200, 10, 255),
                    reserved=0,
                )
                out_c = np.empty((100, 130, 4), dtype=np.uint8)
                out_py = np.empty((100, 130, 4), dtype=np.uint8)
                assert c_api.of_canvas_render_wipe_viewport_bgra(
                    pyr_a, pyr_b, out_c.ctypes.data, 130, 100, 0, ctypes.byref(vp), ctypes.byref(wipe), 2
                ) == OF_STATUS_OK
                py_render_wipe_viewport_bgra(
                    py_pyr_a, py_pyr_b, out_py, src_x=-8.0, src_y=-4.0, zoom=0.75,
                    split_pos=0.45, orientation=orient_name, peek=peek_name,  # type: ignore[arg-type]
                    divider_thickness=2, divider_bgra=(255, 200, 10, 255), bg_bgra=(20, 20, 20, 255),
                )
                diff = np.abs(out_c.astype(np.int16) - out_py.astype(np.int16))
                assert int(diff.max()) <= 1

        # 2. Brush dab compositing (unmasked & float32-masked) + dirty-rect pyramid update.
        canvas_c = img_a.copy()
        canvas_py = img_a.copy()
        mask = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32))

        for use_mask, cx, cy in ((False, 70.5, 60.25), (True, 110.0, 85.0)):
            dab = OfBrushDabSpec(
                struct_size=ctypes.sizeof(OfBrushDabSpec),
                mask_kind=OF_MASK_FLOAT32 if use_mask else OF_MASK_NONE,
                cx=cx,
                cy=cy,
                radius=22.0,
                hardness=0.4,
                opacity=0.75,
                mask_data=mask.ctypes.data if use_mask else None,
                mask_row_stride_elems=0,
                offset_x=2,
                offset_y=-1,
                num_threads=2,
                reserved=0,
            )
            dirty_c = OfDirtyRect()
            assert dab_fn(
                canvas_c.ctypes.data, img_b.ctypes.data, w, h, 3, 0, 0,
                ctypes.byref(dab), ctypes.byref(dirty_c),
            ) == OF_STATUS_OK
            dirty_py = py_composite_brush_dab(
                canvas_py, img_b, cx=cx, cy=cy, radius=22.0, hardness=0.4, opacity=0.75,
                mask=mask if use_mask else None, offset=(2, -1), use_native=False,
            )
            assert (dirty_c.x0, dirty_c.y0, dirty_c.x1, dirty_c.y1) == dirty_py
            max_dab_diff = int(np.max(np.abs(canvas_c.astype(np.int32) - canvas_py.astype(np.int32))))
            assert max_dab_diff <= (1 if dtype == np.uint8 else 2)

            updated_c = OfDirtyRect()
            assert update_fn(
                pyr_a, canvas_c.ctypes.data, w, h, 0, OF_PIXEL_FORMAT_RGB,
                dirty_c, 2, ctypes.byref(updated_c),
            ) == OF_STATUS_OK
            assert (updated_c.x0, updated_c.y0, updated_c.x1, updated_c.y1) == dirty_py

        # Compare incrementally updated pyramid against a freshly rebuilt pyramid.
        pyr_rebuilt = ctypes.c_void_p()
        assert create_fn(canvas_c.ctypes.data, w, h, 0, OF_PIXEL_FORMAT_RGB, 32, 2, ctypes.byref(pyr_rebuilt)) == OF_STATUS_OK
        try:
            for zoom in (0.25, 0.5, 1.0, 2.5):
                vp_cmp = OfViewportSpec(
                    struct_size=ctypes.sizeof(OfViewportSpec),
                    interp=OF_INTERP_AUTO,
                    src_x=0.0, src_y=0.0, zoom=zoom,
                    bg_color=OfBgraColor(0, 0, 0, 255),
                    reserved=0,
                )
                out_inc = np.empty((100, 120, 4), dtype=np.uint8)
                out_reb = np.empty((100, 120, 4), dtype=np.uint8)
                assert c_api.of_canvas_render_viewport_bgra(
                    pyr_a, out_inc.ctypes.data, 120, 100, 0, ctypes.byref(vp_cmp), 2
                ) == OF_STATUS_OK
                assert c_api.of_canvas_render_viewport_bgra(
                    pyr_rebuilt, out_reb.ctypes.data, 120, 100, 0, ctypes.byref(vp_cmp), 2
                ) == OF_STATUS_OK
                np.testing.assert_array_equal(out_inc, out_reb)
        finally:
            c_api.of_canvas_pyramid_destroy(pyr_rebuilt)
    finally:
        c_api.of_canvas_pyramid_destroy(pyr_a)
        c_api.of_canvas_pyramid_destroy(pyr_b)


def test_canvas_c_api_error_handling_and_shared_thread_local_errors(c_api: ctypes.CDLL):
    out_pyr = ctypes.c_void_p()
    assert c_api.of_canvas_pyramid_create_u8(None, 16, 16, 0, OF_PIXEL_FORMAT_RGB, 16, 1, ctypes.byref(out_pyr)) == OF_STATUS_INVALID_ARG
    assert len(c_api.of_last_error_message()) > 0
    assert not bool(out_pyr)

    buf = np.zeros((16, 16, 3), dtype=np.uint8)
    assert c_api.of_canvas_pyramid_create_u8(buf.ctypes.data, 16, 16, 0, 99, 16, 1, ctypes.byref(out_pyr)) == OF_STATUS_INVALID_ARG
    assert b"pixel_format" in c_api.of_last_error_message()

    assert c_api.of_canvas_pyramid_dimensions(None, None, None, None) == OF_STATUS_INVALID_ARG
    assert b"of_canvas_pyramid_dimensions" in c_api.of_last_error_message()

    assert c_api.of_canvas_pyramid_create_u8(buf.ctypes.data, 16, 16, 0, OF_PIXEL_FORMAT_RGB, 16, 1, ctypes.byref(out_pyr)) == OF_STATUS_OK
    try:
        out_bgra = np.empty((16, 16, 4), dtype=np.uint8)
        bad_vp = OfViewportSpec(struct_size=0, interp=0, src_x=0.0, src_y=0.0, zoom=1.0, bg_color=OfBgraColor(0, 0, 0, 255), reserved=0)
        assert c_api.of_canvas_render_viewport_bgra(out_pyr, out_bgra.ctypes.data, 16, 16, 0, ctypes.byref(bad_vp), 1) == OF_STATUS_INVALID_ARG

        bad_vp.struct_size = ctypes.sizeof(OfViewportSpec)
        bad_vp.reserved = 1
        assert c_api.of_canvas_render_viewport_bgra(out_pyr, out_bgra.ctypes.data, 16, 16, 0, ctypes.byref(bad_vp), 1) == OF_STATUS_UNSUPPORTED

        bad_dab = OfBrushDabSpec(
            struct_size=ctypes.sizeof(OfBrushDabSpec),
            mask_kind=OF_MASK_FLOAT32,
            cx=8.0, cy=8.0, radius=4.0, hardness=0.5, opacity=1.0,
            mask_data=None, mask_row_stride_elems=0, offset_x=0, offset_y=0, num_threads=1, reserved=0,
        )
        assert c_api.of_canvas_composite_brush_dab_u8(
            buf.ctypes.data, buf.ctypes.data, 16, 16, 3, 0, 0, ctypes.byref(bad_dab), None
        ) == OF_STATUS_INVALID_ARG
        assert b"mask_data" in c_api.of_last_error_message()
    finally:
        c_api.of_canvas_pyramid_destroy(out_pyr)


def _bilinear_sample_rgb(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    sx_c = np.clip(sx, 0.0, float(w - 1))
    sy_c = np.clip(sy, 0.0, float(h - 1))
    x0 = np.floor(sx_c).astype(np.int32)
    y0 = np.floor(sy_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx_c - x0)[:, :, None]
    fy = (sy_c - y0)[:, :, None]
    top = (1.0 - fx) * img[y0, x0] + fx * img[y0, x1]
    bot = (1.0 - fx) * img[y1, x0] + fx * img[y1, x1]
    return (1.0 - fy) * top + fy * bot


def _make_transformed_focus_stack(
    *,
    transforms: list[tuple[float, float, float, float]],
    exposure_scales: list[tuple[float, float, float]] | None = None,
    height: int = 180,
    width: int = 220,
    dtype: np.dtype = np.dtype(np.uint8),
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build ground-truth and transformed (dx, dy, rot_deg, mag) + exposure-drifted RGB stacks."""
    pad = 28
    big_h, big_w = height + 2 * pad, width + 2 * pad
    yy, xx = np.mgrid[0:big_h, 0:big_w].astype(np.float64)
    scale = 255.0 if dtype == np.uint8 else 65535.0

    rng = np.random.default_rng(20261222)
    r_tex = 0.36 + 0.08 * (xx / big_w) + 0.09 * np.sin(xx * 0.21 + 0.0018 * yy * yy) * np.cos(yy * 0.17)
    g_tex = 0.39 + 0.08 * (yy / big_h) + 0.09 * np.cos(xx * 0.16 - 0.0014 * xx * yy) * np.sin(yy * 0.24)
    b_tex = 0.41 - 0.07 * (xx / big_w) + 0.09 * np.sin((xx + 0.55 * yy) * 0.19)
    for _ in range(36):
        cx = float(rng.uniform(pad * 0.5, big_w - pad * 0.5))
        cy = float(rng.uniform(pad * 0.5, big_h - pad * 0.5))
        rad = float(rng.uniform(5.0, 18.0))
        amp = rng.uniform(-0.22, 0.22, size=3)
        blob = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (rad * rad)))
        r_tex += amp[0] * blob
        g_tex += amp[1] * blob
        b_tex += amp[2] * blob
    # Keep headroom below 0.75 so +25% exposure drift never clips.
    sharp = np.clip(np.stack([r_tex, g_tex, b_tex], axis=-1), 0.12, 0.74)

    kx = np.arange(-7, 8, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / 3.5) ** 2)
    kern /= kern.sum()
    padded_x = np.pad(sharp, ((0, 0), (7, 7), (0, 0)), mode="reflect")
    blur_x = sum(kern[k] * padded_x[:, k : k + big_w, :] for k in range(len(kern)))
    padded_y = np.pad(blur_x, ((7, 7), (0, 0), (0, 0)), mode="reflect")
    blurred = sum(kern[k] * padded_y[k : k + big_h, :, :] for k in range(len(kern)))

    num_frames = len(transforms)
    if exposure_scales is None:
        exposure_scales = [(1.0, 1.0, 1.0)] * num_frames
    centers = np.linspace(pad + 0.15 * width, pad + 0.85 * width, num_frames, dtype=np.float64)
    sigma = max(20.0, width / (num_frames * 0.90))

    oy, ox = np.mgrid[0:height, 0:width].astype(np.float64)
    rx = ox - (width - 1) * 0.5
    ry = oy - (height - 1) * 0.5
    cx_big = pad + (width - 1) * 0.5
    cy_big = pad + (height - 1) * 0.5

    gt_frames: list[np.ndarray] = []
    perturbed_frames: list[np.ndarray] = []
    for cx, (dx, dy, rot_deg, mag), rgb_gain in zip(centers, transforms, exposure_scales):
        focus_mask = (0.30 + 0.70 * np.exp(-0.5 * ((xx - cx) / sigma) ** 2))[:, :, None]
        blended = focus_mask * sharp + (1.0 - focus_mask) * blurred

        gt_crop = blended[pad : pad + height, pad : pad + width]
        gt_frames.append(np.ascontiguousarray(np.clip(np.rint(gt_crop * scale), 0.0, scale).astype(dtype)))

        if dx == 0.0 and dy == 0.0 and rot_deg == 0.0 and mag == 1.0:
            warped = gt_crop
        else:
            theta = np.deg2rad(rot_deg)
            ct = float(np.cos(theta))
            st = float(np.sin(theta))
            sx = cx_big + (ct * (rx - dx) + st * (ry - dy)) / mag
            sy = cy_big + (-st * (rx - dx) + ct * (ry - dy)) / mag
            warped = _bilinear_sample_rgb(blended, sx, sy)
        gain_arr = np.asarray(rgb_gain, dtype=np.float64)[None, None, :]
        drifted = warped * gain_arr
        perturbed_frames.append(np.ascontiguousarray(np.clip(np.rint(drifted * scale), 0.0, scale).astype(dtype)))
    return gt_frames, perturbed_frames


@pytest.mark.parametrize("method", [OF_METHOD_A, OF_METHOD_B, OF_METHOD_C])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["u8", "u16"])
def test_fuse_exposure_matching_recovers_drifted_stack(
    c_api: ctypes.CDLL,
    tmp_path: Path,
    method: int,
    dtype,
):
    drifts = [(0.75, 0.75, 0.75), (0.88, 0.88, 0.88), (1.0, 1.0, 1.0), (1.12, 1.12, 1.12), (1.25, 1.25, 1.25)]
    identity = [(0.0, 0.0, 0.0, 1.0)] * len(drifts)
    gt_frames, drifted_frames = _make_transformed_focus_stack(
        transforms=identity, exposure_scales=drifts, height=128, width=160, dtype=np.dtype(dtype)
    )

    gt_paths, dr_paths = [], []
    for idx, (g_img, d_img) in enumerate(zip(gt_frames, drifted_frames)):
        pg = tmp_path / f"exp_gt_{method}_{dtype.__name__}_{idx}.tif"
        pd = tmp_path / f"exp_dr_{method}_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(pg, g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pd, d_img, photometric="rgb", compression=None)
        gt_paths.append(pg)
        dr_paths.append(pd)

    def _run_c(paths: list[Path], flags: int) -> tuple[np.ndarray, list[str], float]:
        c_paths, _keep = _make_c_paths(paths)
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = method
        opts.flags = flags
        opts.num_threads = 2

        stages: list[str] = []

        @OF_PROGRESS_CB
        def on_prog(_cur: int, _tot: int, stage: bytes, _ud: int) -> None:
            stages.append(stage.decode("utf-8"))

        out_ptr = ctypes.POINTER(OfImageBuffer)()
        t0 = time.perf_counter()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), None, on_prog, None, ctypes.byref(out_ptr)
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert st == OF_STATUS_OK, f"fuse failed: {c_api.of_last_error_message().decode()}"
        try:
            return _image_buffer_to_numpy(out_ptr), stages, dt_ms
        finally:
            c_api.of_image_buffer_destroy(out_ptr)

    gt_img, _, _ = _run_c(gt_paths, OF_FUSE_FLAG_NONE)
    none_img, none_stages, _ = _run_c(dr_paths, OF_FUSE_FLAG_NONE)
    exp_img, exp_stages, exp_ms = _run_c(dr_paths, OF_FUSE_FLAG_MATCH_EXPOSURE)

    assert "exposure" not in none_stages
    assert exp_stages.count("exposure") == len(drifts)

    psnr_none, mse_none = _interior_psnr_mse(none_img, gt_img, margin=8)
    psnr_exp, mse_exp = _interior_psnr_mse(exp_img, gt_img, margin=8)
    print(
        f"[c-api-exposure] method={method} dtype={dtype.__name__}: "
        f"none PSNR={psnr_none:.2f} dB (MSE={mse_none:.2f}) -> "
        f"exp PSNR={psnr_exp:.2f} dB (MSE={mse_exp:.2f}), total_ms={exp_ms:.2f}"
    )
    assert psnr_exp >= 42.0, f"Expected exposure recovery >= 42 dB, got {psnr_exp:.2f} dB"
    assert psnr_exp > psnr_none + 18.0
    assert mse_exp < mse_none * 0.02


def test_fuse_exposure_rgb_recovers_color_cast(c_api: ctypes.CDLL, tmp_path: Path):
    rgb_drifts = [
        (0.78, 1.08, 1.22),
        (0.88, 1.04, 1.12),
        (1.00, 1.00, 1.00),
        (1.14, 0.96, 0.88),
        (1.24, 0.90, 0.76),
    ]
    identity = [(0.0, 0.0, 0.0, 1.0)] * len(rgb_drifts)
    gt_frames, drifted_frames = _make_transformed_focus_stack(
        transforms=identity, exposure_scales=rgb_drifts, height=128, width=160, dtype=np.dtype(np.uint8)
    )

    gt_paths, dr_paths = [], []
    for idx, (g_img, d_img) in enumerate(zip(gt_frames, drifted_frames)):
        pg = tmp_path / f"exprgb_gt_{idx}.tif"
        pd = tmp_path / f"exprgb_dr_{idx}.tif"
        tifffile.imwrite(pg, g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pd, d_img, photometric="rgb", compression=None)
        gt_paths.append(pg)
        dr_paths.append(pd)

    def _run_c(paths: list[Path], flags: int) -> np.ndarray:
        c_paths, _keep = _make_c_paths(paths)
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_B
        opts.flags = flags
        opts.num_threads = 2
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(out_ptr)
        )
        assert st == OF_STATUS_OK, c_api.of_last_error_message().decode()
        try:
            return _image_buffer_to_numpy(out_ptr)
        finally:
            c_api.of_image_buffer_destroy(out_ptr)

    gt_img = _run_c(gt_paths, OF_FUSE_FLAG_NONE)
    scalar_img = _run_c(dr_paths, OF_FUSE_FLAG_MATCH_EXPOSURE)
    rgb_img = _run_c(dr_paths, OF_FUSE_FLAG_MATCH_EXPOSURE_RGB)

    psnr_scalar, mse_scalar = _interior_psnr_mse(scalar_img, gt_img, margin=8)
    psnr_rgb, mse_rgb = _interior_psnr_mse(rgb_img, gt_img, margin=8)
    print(
        f"[c-api-exposure-rgb] scalar PSNR={psnr_scalar:.2f} dB (MSE={mse_scalar:.2f}) -> "
        f"rgb PSNR={psnr_rgb:.2f} dB (MSE={mse_rgb:.2f})"
    )
    assert psnr_rgb >= 42.0
    assert psnr_rgb > psnr_scalar + 12.0
    assert mse_rgb < mse_scalar * 0.05


@pytest.mark.parametrize("method", [OF_METHOD_A, OF_METHOD_B, OF_METHOD_C])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["u8", "u16"])
def test_fuse_align_openfocus_recovers_transformed_stack(
    c_api: ctypes.CDLL,
    tmp_path: Path,
    method: int,
    dtype,
):
    transforms = [
        (-5.0, -3.5, -2.0, 0.980),
        (-2.5, 1.5, -1.0, 0.990),
        (0.0, 0.0, 0.0, 1.000),
        (3.0, -2.0, 1.2, 1.010),
        (5.5, 3.5, 2.2, 1.020),
    ]
    gt_frames, perturbed_frames = _make_transformed_focus_stack(
        transforms=transforms, height=180, width=220, dtype=np.dtype(dtype)
    )

    gt_paths, pt_paths = [], []
    for idx, (g_img, p_img) in enumerate(zip(gt_frames, perturbed_frames)):
        pg = tmp_path / f"of_gt_{method}_{dtype.__name__}_{idx}.tif"
        pp = tmp_path / f"of_pt_{method}_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(pg, g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pp, p_img, photometric="rgb", compression=None)
        gt_paths.append(pg)
        pt_paths.append(pp)

    def _run_c(paths: list[Path], align_mode: int) -> tuple[np.ndarray, list[str], float]:
        c_paths, _keep = _make_c_paths(paths)
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = method
        opts.align_mode = align_mode
        opts.num_threads = 2

        stages: list[str] = []

        @OF_PROGRESS_CB
        def on_prog(_cur: int, _tot: int, stage: bytes, _ud: int) -> None:
            stages.append(stage.decode("utf-8"))

        out_ptr = ctypes.POINTER(OfImageBuffer)()
        t0 = time.perf_counter()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), None, on_prog, None, ctypes.byref(out_ptr)
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert st == OF_STATUS_OK, f"fuse failed: {c_api.of_last_error_message().decode()}"
        try:
            return _image_buffer_to_numpy(out_ptr), stages, dt_ms
        finally:
            c_api.of_image_buffer_destroy(out_ptr)

    gt_img, _, _ = _run_c(gt_paths, OF_ALIGN_NONE)
    none_img, none_stages, _ = _run_c(pt_paths, OF_ALIGN_NONE)
    of_img, of_stages, of_ms = _run_c(pt_paths, OF_ALIGN_OPENFOCUS)

    assert "align" not in none_stages
    assert of_stages.count("align") == len(transforms) - 1

    psnr_none, mse_none = _interior_psnr_mse(none_img, gt_img, margin=28)
    psnr_of, mse_of = _interior_psnr_mse(of_img, gt_img, margin=28)
    print(
        f"[c-api-openfocus] method={method} dtype={dtype.__name__}: "
        f"none PSNR={psnr_none:.2f} dB (MSE={mse_none:.2f}) -> "
        f"openfocus PSNR={psnr_of:.2f} dB (MSE={mse_of:.2f}), total_ms={of_ms:.2f}"
    )
    assert psnr_of >= 38.0, f"Expected sharp OpenFocusAlign recovery >= 38 dB, got {psnr_of:.2f} dB"
    assert psnr_of > psnr_none + 12.0
    assert mse_of < mse_none * 0.05


def test_fuse_align_openfocus_and_exposure_combined(c_api: ctypes.CDLL, tmp_path: Path):
    transforms = [
        (-4.5, -3.0, -1.8, 0.985),
        (-2.0, 1.5, -0.9, 0.992),
        (0.0, 0.0, 0.0, 1.000),
        (2.5, -1.5, 1.0, 1.008),
        (4.5, 3.0, 1.8, 1.015),
    ]
    drifts = [(0.75, 0.75, 0.75), (0.87, 0.87, 0.87), (1.0, 1.0, 1.0), (1.13, 1.13, 1.13), (1.25, 1.25, 1.25)]
    gt_frames, perturbed_frames = _make_transformed_focus_stack(
        transforms=transforms, exposure_scales=drifts, height=180, width=220, dtype=np.dtype(np.uint8)
    )

    gt_paths, pt_paths = [], []
    for idx, (g_img, p_img) in enumerate(zip(gt_frames, perturbed_frames)):
        pg = tmp_path / f"comb_gt_{idx}.tif"
        pp = tmp_path / f"comb_pt_{idx}.tif"
        tifffile.imwrite(pg, g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pp, p_img, photometric="rgb", compression=None)
        gt_paths.append(pg)
        pt_paths.append(pp)

    def _run_c(paths: list[Path], align_mode: int, flags: int) -> tuple[np.ndarray, list[str]]:
        c_paths, _keep = _make_c_paths(paths)
        opts = OfFuseOptions()
        assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_B
        opts.align_mode = align_mode
        opts.flags = flags
        opts.num_threads = 2

        stages: list[str] = []

        @OF_PROGRESS_CB
        def on_prog(_cur: int, _tot: int, stage: bytes, _ud: int) -> None:
            stages.append(stage.decode("utf-8"))

        out_ptr = ctypes.POINTER(OfImageBuffer)()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), None, on_prog, None, ctypes.byref(out_ptr)
        )
        assert st == OF_STATUS_OK, c_api.of_last_error_message().decode()
        try:
            return _image_buffer_to_numpy(out_ptr), stages
        finally:
            c_api.of_image_buffer_destroy(out_ptr)

    gt_img, _ = _run_c(gt_paths, OF_ALIGN_NONE, OF_FUSE_FLAG_NONE)
    raw_img, _ = _run_c(pt_paths, OF_ALIGN_NONE, OF_FUSE_FLAG_NONE)
    fixed_img, stages = _run_c(pt_paths, OF_ALIGN_OPENFOCUS, OF_FUSE_FLAG_MATCH_EXPOSURE)

    assert stages.count("align") == len(transforms) - 1
    assert "exposure" in stages

    psnr_raw, mse_raw = _interior_psnr_mse(raw_img, gt_img, margin=28)
    psnr_fixed, mse_fixed = _interior_psnr_mse(fixed_img, gt_img, margin=28)
    print(
        f"[c-api-combined] raw PSNR={psnr_raw:.2f} dB (MSE={mse_raw:.2f}) -> "
        f"openfocus+exposure PSNR={psnr_fixed:.2f} dB (MSE={mse_fixed:.2f})"
    )
    assert psnr_fixed >= 38.0
    assert psnr_fixed > psnr_raw + 15.0
    assert mse_fixed < mse_raw * 0.03


def test_align_openfocus_and_exposure_cancellation(c_api: ctypes.CDLL, tmp_path: Path):
    transforms = [(-4.0, -2.0, -1.5, 0.99), (0.0, 0.0, 0.0, 1.0), (3.0, 2.0, 1.2, 1.01), (5.0, -2.0, -1.0, 1.02), (-2.0, 4.0, 0.8, 0.98)]
    _, perturbed = _make_transformed_focus_stack(transforms=transforms, height=128, width=160, dtype=np.dtype(np.uint8))
    paths = []
    for idx, img in enumerate(perturbed):
        p = tmp_path / f"of_cancel_{idx}.tif"
        tifffile.imwrite(p, img, photometric="rgb", compression=None)
        paths.append(p)
    c_paths, _keep = _make_c_paths(paths)

    # 1. Cancel during OpenFocusAlign stage.
    opts = OfFuseOptions()
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = OF_METHOD_B
    opts.align_mode = OF_ALIGN_OPENFOCUS
    opts.num_threads = 2

    token = c_api.of_cancel_token_create()
    assert token is not None
    align_events: list[int] = []

    @OF_PROGRESS_CB
    def cancel_align(cur: int, _tot: int, stage: bytes, _ud: int) -> None:
        if stage.decode("utf-8") == "align":
            align_events.append(cur)
            if cur == 1:
                c_api.of_cancel_token_cancel(token)

    try:
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), token, cancel_align, None, ctypes.byref(out_ptr)
        )
        assert st == OF_STATUS_CANCELLED
        assert not bool(out_ptr)
        assert align_events == [1]
    finally:
        c_api.of_cancel_token_destroy(token)

    # 2. Cancel during standalone Exposure Matching stage.
    assert c_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = OF_METHOD_B
    opts.flags = OF_FUSE_FLAG_MATCH_EXPOSURE
    opts.num_threads = 2

    exp_token = c_api.of_cancel_token_create()
    assert exp_token is not None
    exp_events: list[int] = []

    @OF_PROGRESS_CB
    def cancel_exposure(cur: int, _tot: int, stage: bytes, _ud: int) -> None:
        if stage.decode("utf-8") == "exposure":
            exp_events.append(cur)
            if cur == 2:
                c_api.of_cancel_token_cancel(exp_token)

    try:
        out_ptr = ctypes.POINTER(OfImageBuffer)()
        st = c_api.of_fuse_tiff_stack(
            c_paths, len(paths), ctypes.byref(opts), exp_token, cancel_exposure, None, ctypes.byref(out_ptr)
        )
        assert st == OF_STATUS_CANCELLED
        assert not bool(out_ptr)
        assert exp_events == [1, 2]
    finally:
        c_api.of_cancel_token_destroy(exp_token)
