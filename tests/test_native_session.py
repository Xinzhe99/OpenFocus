"""End-to-end tests for C++17 NativeSession, C11 ABI v1.10.0 (of_session_* & of_gpu_*)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest
import tifffile

from core.canvas_engine import (
    DisplayPyramid as PyDisplayPyramid,
    render_viewport_bgra as py_render_viewport_bgra,
    render_wipe_viewport_bgra as py_render_wipe_viewport_bgra,
)
from tests.test_c_api import (
    EXPECTED_EXPORTED_SYMBOLS,
    OF_ALIGN_ECC,
    OF_ALIGN_NONE,
    OF_ALIGN_OPENFOCUS,
    OF_FUSE_FLAG_MATCH_EXPOSURE,
    OF_FUSE_FLAG_MATCH_EXPOSURE_RGB,
    OF_INTERP_AUTO,
    OF_INTERP_BILINEAR,
    OF_INTERP_NEAREST,
    OF_METHOD_A,
    OF_METHOD_B,
    OF_METHOD_C,
    OF_PROGRESS_CB,
    OF_STATUS_INVALID_ARG,
    OF_STATUS_IO_ERROR,
    OF_STATUS_NOT_FOUND,
    OF_STATUS_OK,
    OF_STATUS_UNSUPPORTED,
    OF_WIPE_HORIZONTAL,
    OF_WIPE_PEEK_NONE,
    OF_WIPE_PEEK_SHOW_A,
    OF_WIPE_PEEK_SHOW_B,
    OF_WIPE_VERTICAL,
    OfBgraColor,
    OfFuseOptions,
    OfFuseOptionsV10,
    OfImageBuffer,
    OfTiffInfo,
    OfViewportSpec,
    OfWipeSpec,
    _bind_c_api,
    _build_pure_c11_consumer_windows,
    _find_shared_lib,
    _image_buffer_to_numpy,
    _make_c_paths,
    _make_synthetic_focus_stack,
)


ROOT = Path(__file__).resolve().parents[1]

OF_SESSION_STATE_IDLE = 0
OF_SESSION_STATE_RUNNING = 1
OF_SESSION_STATE_COMPLETED = 2
OF_SESSION_STATE_CANCELLED = 3
OF_SESSION_STATE_FAILED = 4


class OfSessionRenderState(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("state", ctypes.c_int32),
        ("current_frame", ctypes.c_int32),
        ("total_frames", ctypes.c_int32),
        ("stage", ctypes.c_char * 32),
        ("last_error", ctypes.c_char * 256),
        ("elapsed_ms", ctypes.c_double),
    ]


class OfDepthInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("available", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("frame_count", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class OfToneSettings(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("exposure", ctypes.c_float),
        ("contrast", ctypes.c_float),
        ("highlights", ctypes.c_float),
        ("shadows", ctypes.c_float),
        ("saturation", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("sharpen", ctypes.c_float),
    ]


class OfGpuDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("compute_units", ctypes.c_uint32),
        ("global_mem_bytes", ctypes.c_uint64),
        ("max_alloc_bytes", ctypes.c_uint64),
        ("platform", ctypes.c_char * 128),
        ("name", ctypes.c_char * 128),
        ("vendor", ctypes.c_char * 128),
        ("has_fp64", ctypes.c_uint8),
        ("is_gpu", ctypes.c_uint8),
        ("unified_memory", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 5),
    ]


def _bind_session_c_api(lib_path: Path) -> ctypes.CDLL:
    lib = _bind_c_api(lib_path)

    lib.of_session_create.argtypes = []
    lib.of_session_create.restype = ctypes.c_void_p

    lib.of_session_destroy.argtypes = [ctypes.c_void_p]
    lib.of_session_destroy.restype = None

    lib.of_session_set_stack_paths.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
    ]
    lib.of_session_set_stack_paths.restype = ctypes.c_int

    lib.of_session_set_stack_tiff_pages.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.of_session_set_stack_tiff_pages.restype = ctypes.c_int

    lib.of_tiff_source_pages.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.of_tiff_source_pages.restype = ctypes.c_int

    lib.of_session_set_stack_rgb.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.of_session_set_stack_rgb.restype = ctypes.c_int

    lib.of_session_frame_count.argtypes = [ctypes.c_void_p]
    lib.of_session_frame_count.restype = ctypes.c_int32

    lib.of_session_frame_info.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(OfTiffInfo),
    ]
    lib.of_session_frame_info.restype = ctypes.c_int

    lib.of_session_start_render.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.of_session_start_render.restype = ctypes.c_int

    lib.of_session_get_render_state.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(OfSessionRenderState),
    ]
    lib.of_session_get_render_state.restype = ctypes.c_int

    lib.of_session_cancel_render.argtypes = [ctypes.c_void_p]
    lib.of_session_cancel_render.restype = None

    lib.of_session_wait_render.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(OfSessionRenderState),
    ]
    lib.of_session_wait_render.restype = ctypes.c_int

    lib.of_session_render_output_viewport_bgra.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(OfViewportSpec),
        ctypes.c_int32,
    ]
    lib.of_session_render_output_viewport_bgra.restype = ctypes.c_int

    lib.of_session_render_source_viewport_bgra.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(OfViewportSpec),
        ctypes.c_int32,
    ]
    lib.of_session_render_source_viewport_bgra.restype = ctypes.c_int

    lib.of_session_render_wipe_viewport_bgra.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(OfViewportSpec),
        ctypes.POINTER(OfWipeSpec),
        ctypes.c_int32,
    ]
    lib.of_session_render_wipe_viewport_bgra.restype = ctypes.c_int

    lib.of_session_export_output_tiff.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.of_session_export_output_tiff.restype = ctypes.c_int

    lib.of_session_export_output_png.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.of_session_export_output_png.restype = ctypes.c_int

    lib.of_session_export_output_region_tiff.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p
    ]
    lib.of_session_export_output_region_tiff.restype = ctypes.c_int

    lib.of_session_export_output_region_png.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p
    ]
    lib.of_session_export_output_region_png.restype = ctypes.c_int

    lib.of_session_set_output_calibration_um.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.of_session_set_output_calibration_um.restype = ctypes.c_int

    lib.of_session_get_output_calibration_um.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
    ]
    lib.of_session_get_output_calibration_um.restype = ctypes.c_int

    lib.of_session_save_project.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.of_session_save_project.restype = ctypes.c_int

    lib.of_session_load_project.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.of_session_load_project.restype = ctypes.c_int

    lib.of_session_get_options.argtypes = [ctypes.c_void_p, ctypes.POINTER(OfFuseOptions)]
    lib.of_session_get_options.restype = ctypes.c_int

    lib.of_session_set_depth_capture.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.of_session_set_depth_capture.restype = ctypes.c_int

    lib.of_session_get_depth_capture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.of_session_get_depth_capture.restype = ctypes.c_int

    lib.of_session_get_depth_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(OfDepthInfo)]
    lib.of_session_get_depth_info.restype = ctypes.c_int

    lib.of_session_copy_depth_normalized.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64
    ]
    lib.of_session_copy_depth_normalized.restype = ctypes.c_int

    lib.of_session_render_depth_bgra.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    ]
    lib.of_session_render_depth_bgra.restype = ctypes.c_int

    lib.of_session_export_depth_png.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.of_session_export_depth_png.restype = ctypes.c_int

    lib.of_tone_settings_init_defaults.argtypes = [ctypes.POINTER(OfToneSettings)]
    lib.of_tone_settings_init_defaults.restype = ctypes.c_int

    lib.of_session_set_tone_settings.argtypes = [ctypes.c_void_p, ctypes.POINTER(OfToneSettings)]
    lib.of_session_set_tone_settings.restype = ctypes.c_int

    lib.of_session_get_tone_settings.argtypes = [ctypes.c_void_p, ctypes.POINTER(OfToneSettings)]
    lib.of_session_get_tone_settings.restype = ctypes.c_int

    lib.of_gpu_opencl_available.argtypes = []
    lib.of_gpu_opencl_available.restype = ctypes.c_int

    lib.of_gpu_device_count.argtypes = []
    lib.of_gpu_device_count.restype = ctypes.c_uint32

    lib.of_gpu_get_device_info.argtypes = [ctypes.c_uint32, ctypes.POINTER(OfGpuDeviceInfo)]
    lib.of_gpu_get_device_info.restype = ctypes.c_int
    return lib


@pytest.fixture(scope="module")
def session_c_shared_lib():
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not available")
    assert cmake is not None

    tmp_root = ROOT / ".tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    build_dir = tmp_root / f"pytest-session-c-api-{os.getpid()}"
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


@pytest.fixture(scope="module")
def session_api(session_c_shared_lib: Path) -> ctypes.CDLL:
    return _bind_session_c_api(session_c_shared_lib)


def test_session_c11_consumer_end_to_end(session_c_shared_lib: Path, tmp_path: Path):
    """Compile and execute a strict C11 consumer driving of_session_* and of_gpu_*."""
    stack_dir = tmp_path / "stack"
    stack_dir.mkdir()
    frames = _make_synthetic_focus_stack(num_frames=4, height=64, width=80, dtype=np.dtype(np.uint8))
    for idx, frame in enumerate(frames):
        tifffile.imwrite(stack_dir / f"slice_{idx + 1}.tif", frame, photometric="rgb", compression=None)
    out_path = tmp_path / "session_c11_out.tif"

    c_source = tmp_path / "c11_session_consumer.c"
    c_source.write_text(
        r"""
#include "openfocus_c_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: c11_session_consumer <stack_dir> <out.tif>\n");
        return 2;
    }
    if (strcmp(of_c_api_version(), "1.10.0") != 0) {
        fprintf(stderr, "unexpected api version: %s\n", of_c_api_version());
        return 3;
    }
    if (sizeof(of_session_render_state_t) != 312u || sizeof(of_gpu_device_info_t) != 416u) {
        fprintf(stderr, "unexpected ABI struct sizes: state=%zu gpu=%zu\n",
                sizeof(of_session_render_state_t), sizeof(of_gpu_device_info_t));
        return 4;
    }

    /* Exercise GPU C11 ABI */
    int ocl_avail = of_gpu_opencl_available();
    uint32_t gpu_count = of_gpu_device_count();
    if ((ocl_avail != 0 && ocl_avail != 1) || (ocl_avail == 1 && gpu_count == 0u)) {
        fprintf(stderr, "inconsistent gpu discovery: avail=%d count=%u\n", ocl_avail, gpu_count);
        return 5;
    }
    for (uint32_t i = 0u; i < gpu_count; ++i) {
        of_gpu_device_info_t dev;
        if (of_gpu_get_device_info(i, &dev) != OF_STATUS_OK
                || dev.struct_size != (uint32_t)sizeof(of_gpu_device_info_t)) {
            fprintf(stderr, "of_gpu_get_device_info(%u) failed: %s\n", i, of_last_error_message());
            return 6;
        }
    }
    of_gpu_device_info_t oob;
    if (of_gpu_get_device_info(gpu_count + 10u, &oob) != OF_STATUS_INVALID_ARG) {
        fprintf(stderr, "expected INVALID_ARG for out-of-range GPU index\n");
        return 7;
    }

    /* Exercise Stateful Session C11 ABI */
    of_session_t* sess = of_session_create();
    if (sess == NULL) {
        return 8;
    }
    const char* inputs[1] = { argv[1] };
    of_status_t st = of_session_set_stack_paths(sess, inputs, 1);
    if (st != OF_STATUS_OK || of_session_frame_count(sess) != 4) {
        fprintf(stderr, "set_stack_paths failed (%d): %s\n", (int)st, of_last_error_message());
        of_session_destroy(sess);
        return 9;
    }

    of_tiff_info_t finfo;
    if (of_session_frame_info(sess, 0, &finfo) != OF_STATUS_OK
            || finfo.width != 80u || finfo.height != 64u || finfo.bits_per_sample != 8u) {
        fprintf(stderr, "frame_info failed: %s\n", of_last_error_message());
        of_session_destroy(sess);
        return 10;
    }

    of_fuse_options_t opts;
    if (of_fuse_options_init_defaults(&opts) != OF_STATUS_OK) {
        of_session_destroy(sess);
        return 11;
    }
    opts.method = OF_METHOD_B;
    opts.align_mode = OF_ALIGN_NONE;
    opts.num_threads = 2;

    if (of_session_start_render(sess, &opts) != OF_STATUS_OK) {
        fprintf(stderr, "start_render failed: %s\n", of_last_error_message());
        of_session_destroy(sess);
        return 12;
    }

    of_session_render_state_t rstate;
    if (of_session_get_render_state(sess, &rstate) != OF_STATUS_OK
            || rstate.struct_size != (uint32_t)sizeof(of_session_render_state_t)) {
        of_session_destroy(sess);
        return 13;
    }

    if (of_session_wait_render(sess, -1, &rstate) != OF_STATUS_OK
            || rstate.state != OF_SESSION_STATE_COMPLETED) {
        fprintf(stderr, "wait_render failed: state=%d err=%s\n", rstate.state, rstate.last_error);
        of_session_destroy(sess);
        return 14;
    }

    of_viewport_spec_t vp;
    memset(&vp, 0, sizeof(vp));
    vp.struct_size = (uint32_t)sizeof(vp);
    vp.interp = OF_INTERP_AUTO;
    vp.src_x = 0.0;
    vp.src_y = 0.0;
    vp.zoom = 1.0;
    vp.bg_color.b = 20;
    vp.bg_color.g = 20;
    vp.bg_color.r = 20;
    vp.bg_color.a = 255;

    uint8_t bgra[40 * 32 * 4];
    if (of_session_render_output_viewport_bgra(sess, bgra, 40, 32, 0, &vp, 2) != OF_STATUS_OK) {
        fprintf(stderr, "render_output_viewport failed: %s\n", of_last_error_message());
        of_session_destroy(sess);
        return 15;
    }

    of_wipe_spec_t wipe;
    memset(&wipe, 0, sizeof(wipe));
    wipe.struct_size = (uint32_t)sizeof(wipe);
    wipe.orientation = OF_WIPE_VERTICAL;
    wipe.peek = OF_WIPE_PEEK_NONE;
    wipe.divider_thickness = 2;
    wipe.split_pos = 0.5;
    wipe.divider_color.b = 255;
    wipe.divider_color.g = 255;
    wipe.divider_color.r = 255;
    wipe.divider_color.a = 255;

    if (of_session_render_wipe_viewport_bgra(sess, 1, bgra, 40, 32, 0, &vp, &wipe, 2) != OF_STATUS_OK) {
        fprintf(stderr, "render_wipe_viewport failed: %s\n", of_last_error_message());
        of_session_destroy(sess);
        return 16;
    }

    if (of_session_export_output_tiff(sess, argv[2]) != OF_STATUS_OK) {
        fprintf(stderr, "export_output_tiff failed: %s\n", of_last_error_message());
        of_session_destroy(sess);
        return 17;
    }

    of_session_destroy(sess);
    return 0;
}
""",
        encoding="utf-8",
    )

    if sys.platform == "win32":
        exe = _build_pure_c11_consumer_windows(
            c_source, session_c_shared_lib.parent, tmp_path / "c11_win_proj"
        )
        run_env = os.environ.copy()
        run_env["PATH"] = str(session_c_shared_lib.parent) + os.pathsep + run_env.get("PATH", "")
    else:
        cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if cc is None:
            pytest.skip("no C compiler available")
        assert cc is not None
        exe = tmp_path / "c11_session_consumer"
        compile_cmd = [
            cc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-Wstrict-prototypes",
            "-I", str(ROOT / "cpp"),
            str(c_source),
            str(session_c_shared_lib),
            f"-Wl,-rpath,{session_c_shared_lib.parent}",
            "-o", str(exe),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C11 compile failed:\n{comp.stderr}"
        run_env = os.environ.copy()

    run = subprocess.run([str(exe), str(stack_dir), str(out_path)], capture_output=True, text=True, env=run_env, check=False)
    assert run.returncode == 0, f"C11 session consumer failed ({run.returncode}):\n{run.stderr}"
    exported = tifffile.imread(out_path)
    assert exported.shape == (64, 80, 3)
    assert exported.dtype == np.uint8


def test_session_multipage_tiff_page_selection_matches_single_page_files(
        session_api: ctypes.CDLL, tmp_path: Path):
    page_pixels = [np.full((24, 32, 3), value, dtype=np.uint16) for value in (1000, 5000)]
    multi = tmp_path / "multi.tif"
    with tifffile.TiffWriter(multi) as writer:
        for pixels in page_pixels:
            writer.write(pixels, photometric="rgb")
    reduced = tmp_path / "reduced.tif"
    with tifffile.TiffWriter(reduced) as writer:
        for pixels in page_pixels:
            writer.write(pixels, photometric="rgb")
        writer.write(np.full((6, 8, 3), 33, dtype=np.uint8), photometric="rgb", subfiletype=1)

    count = ctypes.c_int32(0)
    assert session_api.of_tiff_source_pages(os.fsencode(str(multi)), None, 0, ctypes.byref(count)) == OF_STATUS_OK
    assert count.value == 2
    pages = (ctypes.c_int32 * 2)()
    assert session_api.of_tiff_source_pages(os.fsencode(str(multi)), pages, 2, ctypes.byref(count)) == OF_STATUS_OK
    assert list(pages) == [0, 1]
    one = (ctypes.c_int32 * 1)()
    assert session_api.of_tiff_source_pages(os.fsencode(str(multi)), one, 1, ctypes.byref(count)) == OF_STATUS_INVALID_ARG
    assert count.value == 2
    assert session_api.of_tiff_source_pages(os.fsencode(str(reduced)), one, 1, ctypes.byref(count)) == OF_STATUS_INVALID_ARG
    assert count.value == 2
    assert session_api.of_tiff_source_pages(None, None, 0, ctypes.byref(count)) == OF_STATUS_INVALID_ARG
    assert session_api.of_tiff_source_pages(os.fsencode(str(multi)), None, 0, None) == OF_STATUS_INVALID_ARG

    # Selected pages in reversed order must render identically to two single-page
    # TIFF files holding the same pages, and out-of-range pages must be rejected.
    single_paths = []
    for index, (page, pixels) in enumerate(((1, page_pixels[1]), (0, page_pixels[0]))):
        path = tmp_path / f"single_{index}.tif"
        tifffile.imwrite(path, pixels, photometric="rgb")
        single_paths.append(path)
    c_multi_paths, keep_multi = _make_c_paths([multi, multi])
    c_single_paths, keep_single = _make_c_paths(single_paths)
    c_pages = (ctypes.c_int32 * 2)(1, 0)
    outputs = []
    for use_pages in (True, False):
        sess = session_api.of_session_create()
        assert sess is not None
        try:
            if use_pages:
                assert session_api.of_session_set_stack_tiff_pages(sess, c_multi_paths, c_pages, 2) == OF_STATUS_OK
            else:
                assert session_api.of_session_set_stack_paths(sess, c_single_paths, 2) == OF_STATUS_OK
            assert session_api.of_session_frame_count(sess) == 2
            info = OfTiffInfo()
            assert session_api.of_session_frame_info(sess, 0, ctypes.byref(info)) == OF_STATUS_OK
            assert (info.width, info.height, info.bits_per_sample) == (32, 24, 16)
            opts = OfFuseOptions()
            assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
            opts.method = OF_METHOD_C
            opts.num_threads = 2
            assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
            state = OfSessionRenderState()
            assert session_api.of_session_wait_render(sess, -1, ctypes.byref(state)) == OF_STATUS_OK
            assert state.state == OF_SESSION_STATE_COMPLETED, state.last_error
            out_path = tmp_path / f"out_{'pages' if use_pages else 'single'}.tif"
            assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(out_path))) == OF_STATUS_OK
            outputs.append(tifffile.imread(out_path))
        finally:
            session_api.of_session_destroy(sess)
    np.testing.assert_array_equal(outputs[0], outputs[1])

    sess = session_api.of_session_create()
    assert sess is not None
    try:
        bad_high = (ctypes.c_int32 * 1)(7)
        assert session_api.of_session_set_stack_tiff_pages(sess, c_multi_paths, bad_high, 1) == OF_STATUS_IO_ERROR
        bad_low = (ctypes.c_int32 * 1)(-1)
        assert session_api.of_session_set_stack_tiff_pages(sess, c_multi_paths, bad_low, 1) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_tiff_pages(sess, c_multi_paths, None, 1) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_tiff_pages(sess, None, None, 0) == OF_STATUS_OK
        assert session_api.of_session_frame_count(sess) == 0
    finally:
        session_api.of_session_destroy(sess)
    assert keep_multi is not None and keep_single is not None


def test_session_oriented_tiff_frame_info_and_render_dimensions(session_api: ctypes.CDLL, tmp_path: Path):
    stored = np.zeros((24, 16, 3), dtype=np.uint8)
    stored[..., 0] = np.arange(24)[:, None] * 7 + np.arange(16)[None, :]
    paths = []
    for idx in range(2):
        path = tmp_path / f"oriented_{idx}.tif"
        tifffile.imwrite(path, stored, photometric="rgb", compression=None,
                         extratags=[(274, "H", 1, 6, False)])
        paths.append(path)
    c_paths, _keep = _make_c_paths(paths)
    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, 2) == OF_STATUS_OK
        assert session_api.of_session_frame_count(sess) == 2
        info = OfTiffInfo()
        assert session_api.of_session_frame_info(sess, 0, ctypes.byref(info)) == OF_STATUS_OK
        assert (info.width, info.height, info.bits_per_sample, info.orientation) == (24, 16, 8, 6)
        assert info.is_streamable == 1

        opts = OfFuseOptions()
        assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_C
        opts.num_threads = 2
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        state = OfSessionRenderState()
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(state)) == OF_STATUS_OK
        assert state.state == OF_SESSION_STATE_COMPLETED
        out_path = tmp_path / "oriented_out.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(out_path))) == OF_STATUS_OK
        rendered = tifffile.imread(out_path)
        assert rendered.shape == (16, 24, 3)
    finally:
        session_api.of_session_destroy(sess)


@pytest.mark.parametrize("dtype,orientation,compression,byteorder", [
    (np.uint8, 1, None, "<"),
    (np.uint16, 6, "packbits", ">"),
], ids=["u8_oriented1_raw", "u16_oriented6_pb_be"])
def test_session_grayscale_streamable_tiff_parity(
    session_api: ctypes.CDLL, tmp_path: Path, dtype, orientation: int, compression, byteorder: str,
):
    from core.image_loader import decode_image
    from tests.test_c_api import _run_python_reference

    rows, cols = 24, 32
    peak = 255 if dtype == np.uint8 else 65535
    yy, xx = np.mgrid[0:rows, 0:cols]
    frames = [
        ((yy * 9 + xx * 13 + 11 * idx + (xx * yy + idx) * 2) % (peak + 1)).astype(dtype)
        for idx in range(3)
    ]
    frame_paths = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"session_gray_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(
            path, frame, photometric="minisblack", compression=compression,
            rowsperstrip=6, byteorder=byteorder,
            resolution=(400, 400), resolutionunit="CENTIMETER",
            extratags=[(274, "H", 1, orientation, False)],
        )
        frame_paths.append(path)

    c_paths, _keep = _make_c_paths(frame_paths)
    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        assert session_api.of_session_frame_count(sess) == len(frame_paths)
        info = OfTiffInfo()
        assert session_api.of_session_frame_info(sess, 0, ctypes.byref(info)) == OF_STATUS_OK
        expected_dims = (rows, cols) if orientation >= 5 else (cols, rows)
        assert (info.width, info.height, info.channels, info.orientation) == (*expected_dims, 1, orientation)
        assert info.photometric == 1 and info.is_streamable == 1
        assert session_api.of_session_set_output_calibration_um(sess, 0.25) == OF_STATUS_OK

        opts = OfFuseOptions()
        assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_C
        opts.smoothing = 4.0
        opts.num_threads = 2
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        state = OfSessionRenderState()
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(state)) == OF_STATUS_OK
        assert state.state == OF_SESSION_STATE_COMPLETED, state.last_error.decode()
        out_path = tmp_path / f"session_gray_out_{dtype.__name__}.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(out_path))) == OF_STATUS_OK
        rendered = tifffile.imread(out_path)

        rgb_frames = [
            np.repeat(np.ascontiguousarray(decode_image(str(p), preserve_grayscale=True))[..., None], 3, axis=2)
            for p in frame_paths
        ]
        expected = _run_python_reference(OF_METHOD_C, rgb_frames, radius=8, smoothing=4.0)
        assert rendered.shape == expected.shape
        assert rendered.dtype == expected.dtype
        np.testing.assert_array_equal(rendered, expected)
        um = ctypes.c_double()
        assert session_api.of_detect_tiff_calibration_um(
            os.fsencode(str(out_path)), ctypes.byref(um)) == OF_STATUS_OK
        assert um.value == pytest.approx(0.25)
    finally:
        session_api.of_session_destroy(sess)


def test_session_directory_natural_sort_and_clear(session_api: ctypes.CDLL, tmp_path: Path):
    """Verify natural-sorted directory expansion, cached TiffInfo, and clean reset."""
    stack_dir = tmp_path / "nat_dir"
    stack_dir.mkdir()
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    # Use distinct rowsperstrip so strip_count uniquely identifies frame ordering:
    # frame_1 -> rowsperstrip=8 (8 strips), frame_2 -> 16 (4 strips), frame_10 -> 32 (2 strips)
    tifffile.imwrite(stack_dir / "frame_10.tif", img, photometric="rgb", compression=None, rowsperstrip=32)
    tifffile.imwrite(stack_dir / "frame_2.tif", img, photometric="rgb", compression=None, rowsperstrip=16)
    tifffile.imwrite(stack_dir / "frame_1.tif", img, photometric="rgb", compression=None, rowsperstrip=8)
    tifffile.imwrite(stack_dir / ".hidden.tif", img, photometric="rgb", compression=None, rowsperstrip=4)
    (stack_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    sess = session_api.of_session_create()
    assert sess is not None
    try:
        c_dir, _keep = _make_c_paths([stack_dir])
        assert session_api.of_session_set_stack_paths(sess, c_dir, 1) == OF_STATUS_OK
        assert session_api.of_session_frame_count(sess) == 3

        strip_counts = []
        for idx in range(3):
            info = OfTiffInfo()
            assert session_api.of_session_frame_info(sess, idx, ctypes.byref(info)) == OF_STATUS_OK
            assert info.struct_size == ctypes.sizeof(OfTiffInfo)
            assert (info.width, info.height, info.bits_per_sample, info.channels) == (64, 64, 8, 3)
            strip_counts.append(info.strip_count)
        assert strip_counts == [8, 4, 2]

        # Clear stack cleanly with count == 0
        assert session_api.of_session_set_stack_paths(sess, None, 0) == OF_STATUS_OK
        assert session_api.of_session_frame_count(sess) == 0
        rstate = OfSessionRenderState()
        assert session_api.of_session_get_render_state(sess, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_IDLE
    finally:
        session_api.of_session_destroy(sess)


def test_session_output_calibration_tags_roundtrip(
    session_api: ctypes.CDLL,
    tmp_path: Path,
):
    from PIL import Image
    from utils.scalebar import detect_px_size_um

    frames = _make_synthetic_focus_stack(
        num_frames=2, height=32, width=40, dtype=np.dtype(np.uint8))
    frame_paths = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"cal_{idx}.tif"
        tifffile.imwrite(path, frame, photometric="rgb", compression=None)
        frame_paths.append(path)
    c_paths, _keep_paths = _make_c_paths(frame_paths)
    opts = OfFuseOptions()
    assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.radius = 4
    opts.num_threads = 2
    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(
            sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        state = OfSessionRenderState()
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(state)) == OF_STATUS_OK
        assert state.state == OF_SESSION_STATE_COMPLETED

        calibrated = ctypes.c_double(-1.0)
        assert session_api.of_session_get_output_calibration_um(
            sess, ctypes.byref(calibrated)) == OF_STATUS_OK
        assert calibrated.value == 0.0
        off_tif = tmp_path / "uncalibrated.tif"
        off_png = tmp_path / "uncalibrated.png"
        assert session_api.of_session_export_output_tiff(
            sess, os.fsencode(str(off_tif))) == OF_STATUS_OK
        assert session_api.of_session_export_output_png(
            sess, os.fsencode(str(off_png))) == OF_STATUS_OK
        baseline_tif = off_tif.read_bytes()
        baseline_png = off_png.read_bytes()
        out = ctypes.c_double(99.0)
        assert session_api.of_detect_tiff_calibration_um(
            os.fsencode(str(off_tif)), ctypes.byref(out)) == OF_STATUS_NOT_FOUND
        assert not out.value

        for um in (0.25, 1.0, 400.0, 0.0001, 1000.0):
            assert session_api.of_session_set_output_calibration_um(sess, um) == OF_STATUS_OK
            assert session_api.of_session_get_output_calibration_um(
                sess, ctypes.byref(calibrated)) == OF_STATUS_OK
            assert calibrated.value == um
            out_tif = tmp_path / f"cal_{um}.tif"
            assert session_api.of_session_export_output_tiff(
                sess, os.fsencode(str(out_tif))) == OF_STATUS_OK
            out = ctypes.c_double(0.0)
            assert session_api.of_detect_tiff_calibration_um(
                os.fsencode(str(out_tif)), ctypes.byref(out)) == OF_STATUS_OK
            assert out.value == pytest.approx(um, rel=1e-5)
            assert detect_px_size_um(str(out_tif)) == pytest.approx(um, rel=1e-5)
            with Image.open(out_tif) as tagged:
                tags = tagged.tag_v2
                assert int(tags[296]) == 3
                assert float(tags[282]) == pytest.approx(1e4 / um, rel=1e-5)
                assert float(tags[283]) == pytest.approx(1e4 / um, rel=1e-5)
            cropped = tmp_path / f"cal_crop_{um}.tif"
            assert session_api.of_session_export_output_region_tiff(
                sess, 3, 4, 11, 9, os.fsencode(str(cropped))) == OF_STATUS_OK
            out = ctypes.c_double(0.0)
            assert session_api.of_detect_tiff_calibration_um(
                os.fsencode(str(cropped)), ctypes.byref(out)) == OF_STATUS_OK
            assert out.value == pytest.approx(um, rel=1e-5)
            png_path = tmp_path / f"cal_{um}.png"
            assert session_api.of_session_export_output_png(
                sess, os.fsencode(str(png_path))) == OF_STATUS_OK
            assert png_path.read_bytes() == baseline_png

        assert session_api.of_session_set_output_calibration_um(sess, 0.0) == OF_STATUS_OK
        off2_tif = tmp_path / "uncalibrated_again.tif"
        assert session_api.of_session_export_output_tiff(
            sess, os.fsencode(str(off2_tif))) == OF_STATUS_OK
        assert off2_tif.read_bytes() == baseline_tif
        assert session_api.of_detect_tiff_calibration_um(
            os.fsencode(str(off2_tif)), ctypes.byref(out)) == OF_STATUS_NOT_FOUND

        for bad in (-1.0, float("nan"), float("inf"), 1e-5, 1e3 * 2.0):
            assert session_api.of_session_set_output_calibration_um(sess, bad) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_get_output_calibration_um(
            sess, ctypes.byref(calibrated)) == OF_STATUS_OK
        assert calibrated.value == 0.0
        assert session_api.of_session_set_output_calibration_um(None, 0.25) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_get_output_calibration_um(
            None, ctypes.byref(calibrated)) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_get_output_calibration_um(sess, None) == OF_STATUS_INVALID_ARG
    finally:
        session_api.of_session_destroy(sess)


def test_session_memory_rgb_frames_match_tiff_reference(
    session_api: ctypes.CDLL,
    tmp_path: Path,
):
    """C ABI 1.8.0+ in-memory packed RGB frames render identically to TIFF files."""
    frames = _make_synthetic_focus_stack(
        num_frames=3, height=32, width=40, dtype=np.dtype(np.uint8))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"mem_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)
    c_paths, _keep_paths = _make_c_paths(frame_paths)

    payloads = [np.ascontiguousarray(frame).tobytes() for frame in frames]
    c_buffers = [(ctypes.c_uint8 * len(payload)).from_buffer_copy(payload) for payload in payloads]
    frame_ptrs = (ctypes.POINTER(ctypes.c_uint8) * len(c_buffers))(
        *[ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8)) for buf in c_buffers])
    frame_sizes = (ctypes.c_uint64 * len(payloads))(*[len(payload) for payload in payloads])

    opts = OfFuseOptions()
    assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.radius = 4
    opts.num_threads = 2

    tiff_sess = session_api.of_session_create()
    mem_sess = session_api.of_session_create()
    assert tiff_sess is not None and mem_sess is not None
    try:
        assert session_api.of_session_set_stack_paths(
            tiff_sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        assert session_api.of_session_set_stack_rgb(
            mem_sess, len(frames), frame_ptrs, frame_sizes,
            frames[0].shape[1], frames[0].shape[0], 8, c_paths) == OF_STATUS_OK
        assert session_api.of_session_frame_count(mem_sess) == len(frames)
        info = OfTiffInfo()
        assert session_api.of_session_frame_info(mem_sess, 0, ctypes.byref(info)) == OF_STATUS_OK
        assert (info.width, info.height, info.bits_per_sample, info.channels) == (40, 32, 8, 3)

        state = OfSessionRenderState()
        for sess in (tiff_sess, mem_sess):
            assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
            assert session_api.of_session_wait_render(sess, -1, ctypes.byref(state)) == OF_STATUS_OK
            assert state.state == OF_SESSION_STATE_COMPLETED
        tiff_out = tmp_path / "mem_ref_tiff.tif"
        mem_out = tmp_path / "mem_ref_memory.tif"
        assert session_api.of_session_export_output_tiff(
            tiff_sess, os.fsencode(str(tiff_out))) == OF_STATUS_OK
        assert session_api.of_session_export_output_tiff(
            mem_sess, os.fsencode(str(mem_out))) == OF_STATUS_OK
        assert np.array_equal(tifffile.imread(tiff_out), tifffile.imread(mem_out))

        # Caller buffers may be freed/reused immediately after safe ABI copy.
        for buf in c_buffers:
            ctypes.memset(buf, 0, ctypes.sizeof(buf))
        mem_out2 = tmp_path / "mem_ref_after_reuse.tif"
        assert session_api.of_session_export_output_tiff(
            mem_sess, os.fsencode(str(mem_out2))) == OF_STATUS_OK
        assert np.array_equal(tifffile.imread(mem_out), tifffile.imread(mem_out2))

        # Validation: null arrays, size mismatch, bad bits, bad dims, empty source path.
        one_ptr = (ctypes.POINTER(ctypes.c_uint8) * 1)(frame_ptrs[0])
        one_size = (ctypes.c_uint64 * 1)(len(payloads[0]))
        assert session_api.of_session_set_stack_rgb(
            mem_sess, 1, None, one_size, 40, 32, 8, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_rgb(
            mem_sess, 1, one_ptr, None, 40, 32, 8, None) == OF_STATUS_INVALID_ARG
        wrong_size = (ctypes.c_uint64 * 1)(len(payloads[0]) - 1)
        assert session_api.of_session_set_stack_rgb(
            mem_sess, 1, one_ptr, wrong_size, 40, 32, 8, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_rgb(
            mem_sess, 1, one_ptr, one_size, 40, 32, 12, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_rgb(
            mem_sess, 1, one_ptr, one_size, 0, 32, 8, None) == OF_STATUS_INVALID_ARG
        empty_source = (ctypes.c_char_p * 1)(b"")
        assert session_api.of_session_set_stack_rgb(
            mem_sess, 1, one_ptr, one_size, 40, 32, 8, empty_source) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_rgb(
            mem_sess, 0, None, None, 0, 0, 0, None) == OF_STATUS_OK
        assert session_api.of_session_frame_count(mem_sess) == 0
    finally:
        session_api.of_session_destroy(tiff_sess)
        session_api.of_session_destroy(mem_sess)


def test_session_project_roundtrip_preserves_stack_and_options(
    session_api: ctypes.CDLL,
    tmp_path: Path,
):
    """Save/load roundtrips stack metadata + render options; invalid projects stay isolated."""
    frames = _make_synthetic_focus_stack(
        num_frames=2, height=32, width=32, dtype=np.dtype(np.uint8))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"proj_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)
    c_paths, _keep = _make_c_paths(frame_paths)

    opts = OfFuseOptions()
    assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = OF_METHOD_B
    opts.radius = 12
    opts.feather = 2
    opts.smoothing = 5.5
    opts.num_threads = 2
    opts.flags = OF_FUSE_FLAG_MATCH_EXPOSURE
    opts.align_mode = OF_ALIGN_ECC
    opts.reverse_order = 1
    opts.base_frame_correct = 1
    opts.sharpen_output = 1
    opts.sharpen_strength = 77

    sess = session_api.of_session_create()
    assert sess is not None
    loaded = None
    project = tmp_path / "session.ofproj"
    try:
        assert session_api.of_session_set_stack_paths(
            sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        defaults = OfFuseOptions()
        assert session_api.of_session_get_options(sess, ctypes.byref(defaults)) == OF_STATUS_OK
        assert defaults.struct_size == ctypes.sizeof(OfFuseOptions)
        assert defaults.method == OF_METHOD_B
        assert defaults.radius == 8
        assert defaults.align_mode == OF_ALIGN_NONE

        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        rstate = OfSessionRenderState()
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED
        assert session_api.of_session_save_project(sess, os.fsencode(str(project))) == OF_STATUS_OK
        assert project.is_file()

        loaded = session_api.of_session_create()
        assert loaded is not None
        assert session_api.of_session_load_project(loaded, os.fsencode(str(project))) == OF_STATUS_OK
        assert session_api.of_session_frame_count(loaded) == len(frame_paths)
        info = OfTiffInfo()
        assert session_api.of_session_frame_info(loaded, 0, ctypes.byref(info)) == OF_STATUS_OK
        assert (info.width, info.height, info.bits_per_sample, info.channels) == (32, 32, 8, 3)

        restored = OfFuseOptions()
        assert session_api.of_session_get_options(loaded, ctypes.byref(restored)) == OF_STATUS_OK
        assert restored.struct_size == ctypes.sizeof(OfFuseOptions)
        assert restored.method == opts.method
        assert restored.radius == opts.radius
        assert restored.feather == opts.feather
        assert restored.smoothing == opts.smoothing
        assert restored.num_threads == opts.num_threads
        assert restored.flags == opts.flags
        assert restored.align_mode == opts.align_mode
        assert restored.reserved_v11 == 0
        assert restored.reverse_order == opts.reverse_order
        assert restored.base_frame_correct == opts.base_frame_correct
        assert restored.sharpen_output == opts.sharpen_output
        assert restored.sharpen_strength == opts.sharpen_strength

        assert session_api.of_session_start_render(loaded, ctypes.byref(restored)) == OF_STATUS_OK
        assert session_api.of_session_wait_render(loaded, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED

        corrupt = tmp_path / "corrupt.ofproj"
        corrupt.write_text("NOT A PROJECT\n", encoding="utf-8")
        assert session_api.of_session_load_project(loaded, os.fsencode(str(corrupt))) == OF_STATUS_IO_ERROR
        assert session_api.of_session_frame_count(loaded) == len(frame_paths)
        assert session_api.of_session_get_options(loaded, ctypes.byref(restored)) == OF_STATUS_OK
        assert restored.radius == opts.radius
        assert session_api.of_session_load_project(
            loaded, os.fsencode(str(tmp_path / "missing.ofproj"))) == OF_STATUS_IO_ERROR
    finally:
        session_api.of_session_destroy(loaded)
        session_api.of_session_destroy(sess)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_session_source_viewport_preview_matches_python_canvas(
    session_api: ctypes.CDLL,
    tmp_path: Path,
    dtype: Any,
):
    """Source preview renders before any render and matches Python canvas parity."""
    frames = _make_synthetic_focus_stack(
        num_frames=2, height=64, width=64, dtype=np.dtype(dtype))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"src_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)
    c_paths, _keep = _make_c_paths(frame_paths)

    ref_idx = 1
    py_pyramid = PyDisplayPyramid(frames[ref_idx], pixel_format="rgb", min_dim=64)
    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        vw = vh = 64
        c_buf = np.empty((vh, vw, 4), dtype=np.uint8)
        py_buf = np.empty((vh, vw, 4), dtype=np.uint8)
        vp = OfViewportSpec(
            struct_size=ctypes.sizeof(OfViewportSpec),
            interp=OF_INTERP_NEAREST,
            src_x=0.0,
            src_y=0.0,
            zoom=1.0,
            bg_color=OfBgraColor(24, 28, 32, 255),
            reserved=0,
        )
        st = session_api.of_session_render_source_viewport_bgra(
            sess, ref_idx, c_buf.ctypes.data, vw, vh, 0, ctypes.byref(vp), 2)
        assert st == OF_STATUS_OK, session_api.of_last_error_message().decode("utf-8")
        py_render_viewport_bgra(
            py_pyramid, py_buf, src_x=0.0, src_y=0.0, zoom=1.0,
            interp="nearest", bg_bgra=(24, 28, 32, 255))
        tol = 0 if py_pyramid.is_native else 1
        diff = np.abs(c_buf.astype(np.int16) - py_buf.astype(np.int16))
        assert int(diff.max()) <= tol

        assert session_api.of_session_render_source_viewport_bgra(
            sess, len(frame_paths), c_buf.ctypes.data, vw, vh, 0, ctypes.byref(vp), 2
        ) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_render_source_viewport_bgra(
            sess, -1, c_buf.ctypes.data, vw, vh, 0, ctypes.byref(vp), 2
        ) == OF_STATUS_INVALID_ARG
    finally:
        session_api.of_session_destroy(sess)


@pytest.mark.parametrize("method", [OF_METHOD_A, OF_METHOD_B, OF_METHOD_C])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_session_async_render_parity_vs_of_fuse_tiff_stack(
    session_api: ctypes.CDLL,
    tmp_path: Path,
    method: int,
    dtype: Any,
):
    """Async NativeSession output matches of_fuse_tiff_stack bit-for-bit across A/B/C & 8/16-bit."""
    frames = _make_synthetic_focus_stack(num_frames=5, height=96, width=128, dtype=np.dtype(dtype))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"s_m{method}_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)

    c_paths, _keep = _make_c_paths(frame_paths)
    opts = OfFuseOptions()
    assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = method
    opts.radius = 8
    opts.smoothing = 4.0
    opts.feather = 3
    opts.num_threads = 2

    # Reference via synchronous of_fuse_tiff_stack
    ref_ptr = ctypes.POINTER(OfImageBuffer)()
    st_ref = session_api.of_fuse_tiff_stack(
        c_paths, len(frame_paths), ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(ref_ptr)
    )
    assert st_ref == OF_STATUS_OK
    try:
        expected = _image_buffer_to_numpy(ref_ptr)
    finally:
        session_api.of_image_buffer_destroy(ref_ptr)

    # Async session render + atomic export
    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK

        rstate = OfSessionRenderState()
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.struct_size == ctypes.sizeof(OfSessionRenderState)
        assert rstate.state == OF_SESSION_STATE_COMPLETED
        assert rstate.stage.decode("utf-8") == "done"
        assert rstate.last_error == b""
        assert rstate.elapsed_ms >= 0.0

        out_tif = tmp_path / f"session_out_m{method}_{dtype.__name__}.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(out_tif))) == OF_STATUS_OK
        actual = tifffile.imread(out_tif)
        assert np.array_equal(actual, expected)
        out_png = tmp_path / f"session_out_m{method}_{dtype.__name__}.png"
        assert session_api.of_session_export_output_png(sess, os.fsencode(str(out_png))) == OF_STATUS_OK
        from PIL import Image
        with Image.open(out_png) as png_image:
            decoded = np.asarray(png_image)
        assert decoded.shape == expected.shape
        if expected.dtype == np.uint16:
            assert np.array_equal(decoded, (expected >> 8).astype(np.uint8))
        else:
            assert np.array_equal(decoded, expected)
        height, width = expected.shape[:2]
        x, y = width // 4, height // 4
        crop_w, crop_h = max(1, width // 2), max(1, height // 2)
        out_crop_tif = tmp_path / f"session_crop_m{method}_{dtype.__name__}.tif"
        assert session_api.of_session_export_output_region_tiff(
            sess, x, y, crop_w, crop_h, os.fsencode(str(out_crop_tif))) == OF_STATUS_OK
        assert np.array_equal(
            tifffile.imread(out_crop_tif),
            expected[y:y + crop_h, x:x + crop_w])
        out_crop_png = tmp_path / f"session_crop_m{method}_{dtype.__name__}.png"
        assert session_api.of_session_export_output_region_png(
            sess, x, y, crop_w, crop_h, os.fsencode(str(out_crop_png))) == OF_STATUS_OK
        with Image.open(out_crop_png) as crop_png_image:
            decoded_crop = np.asarray(crop_png_image)
        expected_crop = expected[y:y + crop_h, x:x + crop_w]
        assert decoded_crop.shape == expected_crop.shape
        if expected.dtype == np.uint16:
            assert np.array_equal(decoded_crop, (expected_crop >> 8).astype(np.uint8))
        else:
            assert np.array_equal(decoded_crop, expected_crop)
        assert session_api.of_session_export_output_region_tiff(
            sess, width - 1, 0, 2, 1, os.fsencode(str(tmp_path / "bad_crop.tif"))
        ) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_export_output_region_png(
            sess, 0, 0, 0, 1, os.fsencode(str(tmp_path / "bad_crop.png"))
        ) == OF_STATUS_INVALID_ARG
        assert not (tmp_path / "bad_crop.tif").exists()
        assert not (tmp_path / "bad_crop.png").exists()
    finally:
        session_api.of_session_destroy(sess)


@pytest.mark.parametrize(
    ("align_mode", "flags"),
    [
        (OF_ALIGN_ECC, OF_FUSE_FLAG_MATCH_EXPOSURE),
        (OF_ALIGN_OPENFOCUS, OF_FUSE_FLAG_MATCH_EXPOSURE_RGB),
    ],
)
def test_session_align_and_exposure_parity_and_v10_compat(
    session_api: ctypes.CDLL,
    tmp_path: Path,
    align_mode: int,
    flags: int,
):
    """Verify aligned + exposure-matched session renders match of_fuse_tiff_stack bit-for-bit."""
    frames = _make_synthetic_focus_stack(num_frames=4, height=96, width=128, dtype=np.dtype(np.uint8))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        # Apply gentle brightness variation to exercise exposure matching.
        gain = 0.88 + 0.08 * idx
        mod = np.clip(np.rint(frame.astype(np.float32) * gain), 0, 255).astype(np.uint8)
        p = tmp_path / f"ae_{align_mode}_{flags}_{idx}.tif"
        tifffile.imwrite(p, mod, photometric="rgb", compression=None)
        frame_paths.append(p)

    c_paths, _keep = _make_c_paths(frame_paths)
    opts = OfFuseOptions()
    assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = OF_METHOD_B
    opts.align_mode = align_mode
    opts.flags = flags
    opts.num_threads = 2

    ref_ptr = ctypes.POINTER(OfImageBuffer)()
    assert session_api.of_fuse_tiff_stack(
        c_paths, len(frame_paths), ctypes.byref(opts), None, OF_PROGRESS_CB(0), None, ctypes.byref(ref_ptr)
    ) == OF_STATUS_OK
    try:
        expected = _image_buffer_to_numpy(ref_ptr)
    finally:
        session_api.of_image_buffer_destroy(ref_ptr)

    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        rstate = OfSessionRenderState()
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED

        out_tif = tmp_path / f"session_ae_{align_mode}_{flags}.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(out_tif))) == OF_STATUS_OK
        assert np.array_equal(tifffile.imread(out_tif), expected)

        # Also verify v1.0 OfFuseOptionsV10 binary compatibility on session start_render
        v10 = OfFuseOptionsV10()
        v10.struct_size = ctypes.sizeof(OfFuseOptionsV10)
        v10.method = OF_METHOD_C
        v10.radius = 8
        v10.feather = 3
        v10.smoothing = 4.0
        v10.num_threads = 2
        v10.flags = 0
        assert session_api.of_session_start_render(sess, ctypes.byref(v10)) == OF_STATUS_OK
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED
    finally:
        session_api.of_session_destroy(sess)


def test_session_mid_render_cancel_rerender_and_destroy_while_running(
    session_api: ctypes.CDLL,
    tmp_path: Path,
):
    """Exercise mid-render cancellation, clean re-render, and destroy-while-running (zero hang/crash)."""
    frames = _make_synthetic_focus_stack(num_frames=12, height=256, width=320, dtype=np.dtype(np.uint8))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"heavy_{idx:02d}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)
    c_paths, _keep = _make_c_paths(frame_paths)

    heavy_opts = OfFuseOptions()
    assert session_api.of_fuse_options_init_defaults(ctypes.byref(heavy_opts)) == OF_STATUS_OK
    heavy_opts.method = OF_METHOD_B
    heavy_opts.align_mode = OF_ALIGN_OPENFOCUS
    heavy_opts.num_threads = 1

    # 1. Mid-render cancellation + clean re-render
    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        assert session_api.of_session_start_render(sess, ctypes.byref(heavy_opts)) == OF_STATUS_OK

        # Starting a second render while one is actively running must be rejected cleanly.
        rstate = OfSessionRenderState()
        assert session_api.of_session_get_render_state(sess, ctypes.byref(rstate)) == OF_STATUS_OK
        if rstate.state == OF_SESSION_STATE_RUNNING:
            assert session_api.of_session_start_render(sess, ctypes.byref(heavy_opts)) == OF_STATUS_INVALID_ARG

        session_api.of_session_cancel_render(sess)
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_CANCELLED, (
            f"expected CANCELLED after immediate cancel on 12x320x256 OpenFocusAlign stack, got {rstate.state}"
        )
        assert rstate.stage.decode("utf-8") == "cancelled"
        assert len(rstate.last_error) > 0

        # Output should not be exportable after cancelled render.
        assert session_api.of_session_export_output_tiff(
            sess, os.fsencode(str(tmp_path / "should_not_exist.tif"))
        ) == OF_STATUS_INVALID_ARG

        # Clean re-render on the same session must succeed completely.
        fast_opts = OfFuseOptions()
        assert session_api.of_fuse_options_init_defaults(ctypes.byref(fast_opts)) == OF_STATUS_OK
        fast_opts.method = OF_METHOD_C
        fast_opts.align_mode = OF_ALIGN_NONE
        fast_opts.num_threads = 2
        assert session_api.of_session_start_render(sess, ctypes.byref(fast_opts)) == OF_STATUS_OK
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED

        out_tif = tmp_path / "after_cancel_rerender.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(out_tif))) == OF_STATUS_OK
        assert tifffile.imread(out_tif).shape == (256, 320, 3)
    finally:
        session_api.of_session_destroy(sess)

    # 2. Session destruction while actively rendering (must join cleanly with zero crash/hang).
    for _ in range(3):
        s_live = session_api.of_session_create()
        assert s_live is not None
        assert session_api.of_session_set_stack_paths(s_live, c_paths, len(frame_paths)) == OF_STATUS_OK
        assert session_api.of_session_start_render(s_live, ctypes.byref(heavy_opts)) == OF_STATUS_OK
        time.sleep(0.005)
        session_api.of_session_destroy(s_live)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_session_viewport_and_wipe_parity_with_python_canvas_engine(
    session_api: ctypes.CDLL,
    tmp_path: Path,
    dtype: Any,
):
    """Session viewport and wipe BGRA rendering match core/canvas_engine.py bit-for-bit."""
    frames = _make_synthetic_focus_stack(num_frames=4, height=192, width=256, dtype=np.dtype(dtype))
    frame_paths: list[Path] = []
    for idx, frame in enumerate(frames):
        p = tmp_path / f"vp_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(p, frame, photometric="rgb", compression=None)
        frame_paths.append(p)
    c_paths, _keep = _make_c_paths(frame_paths)

    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, len(frame_paths)) == OF_STATUS_OK
        opts = OfFuseOptions()
        assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_C
        opts.align_mode = OF_ALIGN_NONE
        opts.num_threads = 2

        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        rstate = OfSessionRenderState()
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED

        out_tif = tmp_path / f"vp_out_{dtype.__name__}.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(out_tif))) == OF_STATUS_OK
        out_rgb = tifffile.imread(out_tif)

        py_out_pyr = PyDisplayPyramid(out_rgb, pixel_format="rgb", min_dim=256)
        ref_idx = 2
        py_ref_pyr = PyDisplayPyramid(frames[ref_idx], pixel_format="rgb", min_dim=256)

        vw, vh = 160, 120
        c_buf = np.empty((vh, vw, 4), dtype=np.uint8)
        py_buf = np.empty((vh, vw, 4), dtype=np.uint8)

        for zoom, interp_c, interp_py in (
            (0.45, OF_INTERP_AUTO, "auto"),
            (1.0, OF_INTERP_BILINEAR, "bilinear"),
            (2.5, OF_INTERP_NEAREST, "nearest"),
        ):
            vp = OfViewportSpec(
                struct_size=ctypes.sizeof(OfViewportSpec),
                interp=interp_c,
                src_x=17.5,
                src_y=11.25,
                zoom=zoom,
                bg_color=OfBgraColor(24, 28, 32, 255),
                reserved=0,
            )
            st = session_api.of_session_render_output_viewport_bgra(
                sess, c_buf.ctypes.data, vw, vh, 0, ctypes.byref(vp), 2
            )
            assert st == OF_STATUS_OK, session_api.of_last_error_message().decode("utf-8")
            py_render_viewport_bgra(
                py_out_pyr, py_buf,
                src_x=17.5, src_y=11.25, zoom=zoom, interp=interp_py, bg_bgra=(24, 28, 32, 255),
            )
            tol = 0 if (py_out_pyr.is_native or interp_py == "nearest") else 1
            diff = np.abs(c_buf.astype(np.int16) - py_buf.astype(np.int16))
            assert int(diff.max()) <= tol

            for orient_c, orient_py, peek_c, peek_py, div_t in (
                (OF_WIPE_VERTICAL, "vertical", OF_WIPE_PEEK_NONE, "none", 2),
                (OF_WIPE_HORIZONTAL, "horizontal", OF_WIPE_PEEK_NONE, "none", 0),
                (OF_WIPE_VERTICAL, "vertical", OF_WIPE_PEEK_SHOW_A, "a", 0),
                (OF_WIPE_VERTICAL, "vertical", OF_WIPE_PEEK_SHOW_B, "b", 0),
            ):
                wipe = OfWipeSpec(
                    struct_size=ctypes.sizeof(OfWipeSpec),
                    orientation=orient_c,
                    peek=peek_c,
                    divider_thickness=div_t,
                    split_pos=0.42,
                    divider_color=OfBgraColor(240, 240, 240, 255),
                    reserved=0,
                )
                st_w = session_api.of_session_render_wipe_viewport_bgra(
                    sess, ref_idx, c_buf.ctypes.data, vw, vh, 0,
                    ctypes.byref(vp), ctypes.byref(wipe), 2,
                )
                assert st_w == OF_STATUS_OK, session_api.of_last_error_message().decode("utf-8")
                py_render_wipe_viewport_bgra(
                    py_ref_pyr, py_out_pyr, py_buf,
                    src_x=17.5, src_y=11.25, zoom=zoom,
                    split_pos=0.42, orientation=orient_py, peek=peek_py,
                    divider_thickness=div_t, divider_bgra=(240, 240, 240, 255),
                    interp=interp_py, bg_bgra=(24, 28, 32, 255),
                )
                wdiff = np.abs(c_buf.astype(np.int16) - py_buf.astype(np.int16))
                assert int(wdiff.max()) <= tol
    finally:
        session_api.of_session_destroy(sess)


def test_session_error_handling_and_gpu_discovery_abi(
    session_api: ctypes.CDLL,
    session_c_shared_lib: Path,
    tmp_path: Path,
):
    """Verify session null-safety, invalid arg errors, GPU discovery C ABI, and nm -D audit."""
    # Null safety
    session_api.of_session_destroy(None)
    session_api.of_session_cancel_render(None)
    assert session_api.of_session_frame_count(None) == 0

    info = OfTiffInfo()
    rstate = OfSessionRenderState()
    opts = OfFuseOptions()
    assert session_api.of_session_set_stack_paths(None, None, 0) == OF_STATUS_INVALID_ARG
    assert session_api.of_session_frame_info(None, 0, ctypes.byref(info)) == OF_STATUS_INVALID_ARG
    assert session_api.of_session_start_render(None, None) == OF_STATUS_INVALID_ARG
    assert session_api.of_session_get_render_state(None, ctypes.byref(rstate)) == OF_STATUS_INVALID_ARG
    assert session_api.of_session_wait_render(None, 0, ctypes.byref(rstate)) == OF_STATUS_INVALID_ARG
    assert session_api.of_session_export_output_tiff(None, b"out.tif") == OF_STATUS_INVALID_ARG
    assert session_api.of_session_render_source_viewport_bgra(
        None, 0, None, 1, 1, 0, None, 0) == OF_STATUS_INVALID_ARG
    assert session_api.of_session_save_project(None, b"out.ofproj") == OF_STATUS_INVALID_ARG
    assert session_api.of_session_load_project(None, b"in.ofproj") == OF_STATUS_INVALID_ARG
    assert session_api.of_session_get_options(None, ctypes.byref(opts)) == OF_STATUS_INVALID_ARG

    sess = session_api.of_session_create()
    assert sess is not None
    try:
        # Start render on empty stack -> INVALID_ARG
        assert session_api.of_session_start_render(sess, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_frame_info(sess, 0, ctypes.byref(info)) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_paths(sess, None, 2) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_stack_paths(sess, None, -1) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_save_project(sess, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_load_project(sess, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_get_options(sess, None) == OF_STATUS_INVALID_ARG

        # Corrupt / unsupported TIFFs rejected cleanly without mutating session
        corrupt = tmp_path / "bad.tif"
        corrupt.write_bytes(b"not a tiff")
        gray_tiled = tmp_path / "gray_tiled.tif"
        tifffile.imwrite(gray_tiled, np.zeros((32, 32), dtype=np.uint8),
                         photometric="minisblack", tile=(16, 16))

        c_bad, _k1 = _make_c_paths([corrupt])
        assert session_api.of_session_set_stack_paths(sess, c_bad, 1) == OF_STATUS_IO_ERROR
        c_gray, _k2 = _make_c_paths([gray_tiled])
        assert session_api.of_session_set_stack_paths(sess, c_gray, 1) == OF_STATUS_UNSUPPORTED
        assert session_api.of_session_frame_count(sess) == 0
    finally:
        session_api.of_session_destroy(sess)

    # GPU C ABI checks
    avail = session_api.of_gpu_opencl_available()
    count = session_api.of_gpu_device_count()
    assert avail in (0, 1)
    assert (avail == 1) == (count > 0)
    assert session_api.of_gpu_get_device_info(0, None) == OF_STATUS_INVALID_ARG
    dev = OfGpuDeviceInfo()
    assert session_api.of_gpu_get_device_info(count + 1, ctypes.byref(dev)) == OF_STATUS_INVALID_ARG
    for idx in range(count):
        assert session_api.of_gpu_get_device_info(idx, ctypes.byref(dev)) == OF_STATUS_OK
        assert dev.struct_size == ctypes.sizeof(OfGpuDeviceInfo)
        assert dev.has_fp64 in (0, 1)
        assert dev.is_gpu in (0, 1)
        assert dev.unified_memory in (0, 1)

    # Exact exported C symbols + zero mangled C++ (_Z*) symbols on Linux
    if sys.platform.startswith("linux") and shutil.which("nm"):
        nm = subprocess.run(
            ["nm", "-D", "--defined-only", str(session_c_shared_lib)],
            capture_output=True, text=True, check=True,
        )
        exported: set[str] = set()
        for line in nm.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                sym_type, sym_name = parts[-2], parts[-1].split("@", 1)[0]
                if sym_type in ("T", "W"):
                    exported.add(sym_name)
                assert not sym_name.startswith("_Z"), f"leaked C++ symbol: {line}"
        assert exported == EXPECTED_EXPORTED_SYMBOLS
        assert len(exported) == len(EXPECTED_EXPORTED_SYMBOLS)


def test_session_depth_capture_preview_and_export(session_api: ctypes.CDLL, tmp_path: Path):
    """Optional OpenFocus B depth capture exposes normalized, Turbo BGRA, and PNG depth."""
    frames = _make_synthetic_focus_stack(num_frames=4, height=64, width=80, dtype=np.dtype(np.uint8))
    paths: list[Path] = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"depth_{idx}.tif"
        tifffile.imwrite(path, frame, photometric="rgb", compression=None)
        paths.append(path)
    c_paths, _keep = _make_c_paths(paths)

    opts = OfFuseOptions()
    assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
    opts.method = OF_METHOD_B
    sess = session_api.of_session_create()
    assert sess is not None
    try:
        assert session_api.of_session_set_stack_paths(sess, c_paths, len(paths)) == OF_STATUS_OK
        enabled = ctypes.c_int32(-1)
        assert session_api.of_session_get_depth_capture(sess, ctypes.byref(enabled)) == OF_STATUS_OK
        assert enabled.value == 0

        rstate = OfSessionRenderState()
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED
        info = OfDepthInfo()
        assert session_api.of_session_get_depth_info(sess, ctypes.byref(info)) == OF_STATUS_OK
        assert info.struct_size == ctypes.sizeof(OfDepthInfo)
        assert info.available == 0 and info.width == 0 and info.height == 0
        normal_png = tmp_path / "normal_depth.png"
        assert session_api.of_session_export_depth_png(sess, os.fsencode(str(normal_png))) == OF_STATUS_UNSUPPORTED
        assert not normal_png.exists()

        assert session_api.of_session_set_depth_capture(sess, 1) == OF_STATUS_OK
        assert session_api.of_session_get_depth_capture(sess, ctypes.byref(enabled)) == OF_STATUS_OK
        assert enabled.value == 1
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED
        info = OfDepthInfo()
        assert session_api.of_session_get_depth_info(sess, ctypes.byref(info)) == OF_STATUS_OK
        assert info.struct_size == ctypes.sizeof(OfDepthInfo)
        assert (info.available, info.width, info.height, info.frame_count) == (1, 80, 64, 4)

        normalized = np.empty((64, 80), dtype=np.float32)
        assert session_api.of_session_copy_depth_normalized(
            sess,
            normalized.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            normalized.size,
        ) == OF_STATUS_OK
        assert np.isfinite(normalized).all()
        assert float(normalized.min()) >= 0.0 and float(normalized.max()) <= 1.0

        from utils.colormap import get_lut
        lut = get_lut("turbo")
        idx = np.clip(normalized * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
        expected_bgr = lut[idx]
        preview = np.empty((64, 80, 4), dtype=np.uint8)
        assert session_api.of_session_render_depth_bgra(
            sess, preview.ctypes.data, preview.strides[0], 0
        ) == OF_STATUS_OK
        assert np.array_equal(preview[..., :3], expected_bgr)
        assert np.all(preview[..., 3] == 255)
        depth_png = tmp_path / "depth.png"
        assert session_api.of_session_export_depth_png(sess, os.fsencode(str(depth_png))) == OF_STATUS_OK
        from PIL import Image
        with Image.open(depth_png) as image:
            decoded = np.asarray(image.convert("RGB"))
        assert np.array_equal(decoded, expected_bgr[..., ::-1])

        assert session_api.of_session_set_depth_capture(sess, 0) == OF_STATUS_OK
        assert session_api.of_session_get_depth_info(sess, ctypes.byref(info)) == OF_STATUS_OK
        assert info.available == 0
        assert session_api.of_session_export_depth_png(sess, os.fsencode(str(depth_png))) == OF_STATUS_UNSUPPORTED

        assert session_api.of_session_set_depth_capture(sess, 1) == OF_STATUS_OK
        opts.method = OF_METHOD_A
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED
        assert session_api.of_session_get_depth_info(sess, ctypes.byref(info)) == OF_STATUS_OK
        assert info.available == 0
        assert session_api.of_session_export_depth_png(sess, os.fsencode(str(depth_png))) == OF_STATUS_UNSUPPORTED
        assert session_api.of_session_copy_depth_normalized(
            sess, normalized.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), normalized.size
        ) == OF_STATUS_UNSUPPORTED
        assert session_api.of_session_render_depth_bgra(
            sess, preview.ctypes.data, preview.strides[0], 0
        ) == OF_STATUS_UNSUPPORTED
        assert session_api.of_last_error_message()
    finally:
        session_api.of_session_destroy(sess)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_session_tone_settings_preview_export_and_reset(
    session_api: ctypes.CDLL,
    tmp_path: Path,
    dtype: Any,
):
    """Global retouch tones match native adjust_tones, drive previews/exports, and reset exactly."""
    frames = _make_synthetic_focus_stack(num_frames=4, height=64, width=80, dtype=np.dtype(dtype))
    paths: list[Path] = []
    for idx, frame in enumerate(frames):
        path = tmp_path / f"tone_{dtype.__name__}_{idx}.tif"
        tifffile.imwrite(path, frame, photometric="rgb", compression=None)
        paths.append(path)
    c_paths, _keep = _make_c_paths(paths)

    sess = session_api.of_session_create()
    assert sess is not None
    try:
        defaults = OfToneSettings()
        assert session_api.of_tone_settings_init_defaults(ctypes.byref(defaults)) == OF_STATUS_OK
        assert defaults.struct_size == ctypes.sizeof(OfToneSettings)
        assert (defaults.exposure, defaults.contrast, defaults.highlights, defaults.shadows,
                defaults.saturation, defaults.temperature, defaults.sharpen) == (0.0,) * 7

        current = OfToneSettings()
        assert session_api.of_session_get_tone_settings(sess, ctypes.byref(current)) == OF_STATUS_OK
        assert session_api.of_session_get_tone_settings(sess, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_tone_settings(sess, None) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_set_tone_settings(None, ctypes.byref(defaults)) == OF_STATUS_INVALID_ARG

        assert session_api.of_session_set_stack_paths(sess, c_paths, len(paths)) == OF_STATUS_OK
        opts = OfFuseOptions()
        assert session_api.of_fuse_options_init_defaults(ctypes.byref(opts)) == OF_STATUS_OK
        opts.method = OF_METHOD_B
        rstate = OfSessionRenderState()
        assert session_api.of_session_start_render(sess, ctypes.byref(opts)) == OF_STATUS_OK
        assert session_api.of_session_wait_render(sess, -1, ctypes.byref(rstate)) == OF_STATUS_OK
        assert rstate.state == OF_SESSION_STATE_COMPLETED

        original_tif = tmp_path / f"tone_original_{dtype.__name__}.tif"
        original_png = tmp_path / f"tone_original_{dtype.__name__}.png"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(original_tif))) == OF_STATUS_OK
        assert session_api.of_session_export_output_png(sess, os.fsencode(str(original_png))) == OF_STATUS_OK
        original = tifffile.imread(original_tif)

        bad = OfToneSettings()
        assert session_api.of_tone_settings_init_defaults(ctypes.byref(bad)) == OF_STATUS_OK
        bad.saturation = 1.5
        assert session_api.of_session_set_tone_settings(sess, ctypes.byref(bad)) == OF_STATUS_INVALID_ARG
        bad = OfToneSettings()
        assert session_api.of_tone_settings_init_defaults(ctypes.byref(bad)) == OF_STATUS_OK
        bad.struct_size = 4
        assert session_api.of_session_set_tone_settings(sess, ctypes.byref(bad)) == OF_STATUS_INVALID_ARG
        assert session_api.of_session_get_tone_settings(sess, ctypes.byref(current)) == OF_STATUS_OK
        assert (current.exposure, current.contrast, current.highlights, current.shadows,
                current.saturation, current.temperature, current.sharpen) == (0.0,) * 7

        tone = OfToneSettings()
        assert session_api.of_tone_settings_init_defaults(ctypes.byref(tone)) == OF_STATUS_OK
        tone.exposure = 0.35
        tone.contrast = -0.2
        tone.highlights = 0.4
        tone.shadows = -0.3
        tone.saturation = 0.5
        tone.temperature = -0.25
        assert session_api.of_session_set_tone_settings(sess, ctypes.byref(tone)) == OF_STATUS_OK
        assert session_api.of_session_get_tone_settings(sess, ctypes.byref(current)) == OF_STATUS_OK
        assert current.exposure == pytest.approx(tone.exposure)
        assert current.contrast == pytest.approx(tone.contrast)
        assert current.highlights == pytest.approx(tone.highlights)
        assert current.shadows == pytest.approx(tone.shadows)
        assert current.saturation == pytest.approx(tone.saturation)
        assert current.temperature == pytest.approx(tone.temperature)
        assert current.sharpen == 0.0

        toned_tif = tmp_path / f"tone_toned_{dtype.__name__}.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(toned_tif))) == OF_STATUS_OK
        from utils.retouch import adjust_tones
        expected = adjust_tones(
            original, 0.35, -0.2,
            highlights=0.4, shadows=-0.3, saturation=0.5, temperature=-0.25,
        )
        actual = tifffile.imread(toned_tif)
        assert actual.dtype == expected.dtype
        assert np.array_equal(actual, expected)

        preview = np.empty((64, 80, 4), dtype=np.uint8)
        vp = OfViewportSpec(
            struct_size=ctypes.sizeof(OfViewportSpec),
            interp=OF_INTERP_NEAREST,
            src_x=0.0,
            src_y=0.0,
            zoom=1.0,
            bg_color=OfBgraColor(0, 0, 0, 255),
            reserved=0,
        )
        assert session_api.of_session_render_output_viewport_bgra(
            sess, preview.ctypes.data, 80, 64, 0, ctypes.byref(vp), 0
        ) == OF_STATUS_OK
        expected_bgr = expected[..., ::-1]
        if expected.dtype == np.uint16:
            expected_bgr = ((expected_bgr.astype(np.uint32) + 128) // 257).astype(np.uint8)
        assert np.array_equal(preview[..., :3], expected_bgr)
        assert np.all(preview[..., 3] == 255)

        assert session_api.of_session_set_tone_settings(sess, ctypes.byref(defaults)) == OF_STATUS_OK
        reset_tif = tmp_path / f"tone_reset_{dtype.__name__}.tif"
        reset_png = tmp_path / f"tone_reset_{dtype.__name__}.png"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(reset_tif))) == OF_STATUS_OK
        assert session_api.of_session_export_output_png(sess, os.fsencode(str(reset_png))) == OF_STATUS_OK
        assert np.array_equal(tifffile.imread(reset_tif), original)
        assert reset_png.read_bytes() == original_png.read_bytes()

        sharpen = OfToneSettings()
        assert session_api.of_tone_settings_init_defaults(ctypes.byref(sharpen)) == OF_STATUS_OK
        sharpen.sharpen = 120.0
        assert session_api.of_session_set_tone_settings(sess, ctypes.byref(sharpen)) == OF_STATUS_OK
        assert session_api.of_session_get_tone_settings(sess, ctypes.byref(current)) == OF_STATUS_OK
        assert current.sharpen == pytest.approx(120.0)
        sharpened_tif = tmp_path / f"tone_sharpen_{dtype.__name__}.tif"
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(sharpened_tif))) == OF_STATUS_OK
        assert not np.array_equal(tifffile.imread(sharpened_tif), original)
        assert session_api.of_session_set_tone_settings(sess, ctypes.byref(defaults)) == OF_STATUS_OK
        assert session_api.of_session_export_output_tiff(sess, os.fsencode(str(reset_tif))) == OF_STATUS_OK
        assert np.array_equal(tifffile.imread(reset_tif), original)
    finally:
        session_api.of_session_destroy(sess)
