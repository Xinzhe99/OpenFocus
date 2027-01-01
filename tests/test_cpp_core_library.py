"""C++17 M8 Step 1: pure C++ openfocus_core static library decoupled from nanobind."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

from core import _native


ROOT = Path(__file__).resolve().parents[1]
CMAKE = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

CORE_SOURCES = (
    "cpp/background_area.cpp",
    "cpp/bayer_ahd.cpp",
    "cpp/bayer_ahd_avx2.cpp",
    "cpp/canvas_engine.cpp",
    "cpp/compositing_kernels.cpp",
    "cpp/dtcwt_kernels.cpp",
    "cpp/ecc_solver.cpp",
    "cpp/fast_header_scan.cpp",
    "cpp/fused_saliency_simd.cpp",
    "cpp/gff_kernels.cpp",
    "cpp/gfg_kernels.cpp",
    "cpp/gpu_opencl_runtime.cpp",
    "cpp/image_post_kernels.cpp",
    "cpp/live_preview_kernels.cpp",
    "cpp/mosaic_finalize_kernels.cpp",
    "cpp/mosaic_kernels.cpp",
    "cpp/native_ecc_align.cpp",
    "cpp/native_exposure.cpp",
    "cpp/native_openfocus_align.cpp",
    "cpp/native_session.cpp",
    "cpp/native_session_project.cpp",
    "cpp/native_session_depth.cpp",
    "cpp/native_session_tones.cpp",
    "cpp/native_tiff_io.cpp",
    "cpp/openfocus_ab.cpp",
    "cpp/openfocus_b_background.cpp",
    "cpp/openfocus_b_depth.cpp",
    "cpp/openfocus_c.cpp",
    "cpp/openfocus_c_api.cpp",
    "cpp/openfocus_c_api_canvas.cpp",
    "cpp/openfocus_c_api_session.cpp",
    "cpp/openfocus_c_fuse.cpp",
    "cpp/openfocus_pipeline.cpp",
    "cpp/pipeline_ring.cpp",
    "cpp/alignment_kernels.cpp",
    "cpp/lanczos_warp.cpp",
    "cpp/raw_kernels.cpp",
    "cpp/retouch_kernels.cpp",
    "cpp/sensor_cleanup.cpp",
    "cpp/stack_ops_kernels.cpp",
    "cpp/stackmff_v3_native.cpp",
    "cpp/stackmff_v4_native.cpp",
    "cpp/stereo_3d_kernels.cpp",
    "cpp/surface_smooth.cpp",
    "cpp/timeseries_kernels.cpp",
    "cpp/misc_kernels.cpp",
    "cpp/io_kernels.cpp",
    "cpp/openfocus_a_weber.cpp",
    "cpp/weber_avx2.cpp",
    "cpp/simd_avx2_align.cpp",
    "cpp/simd_avx2_filters.cpp",
    "cpp/simd_avx2_fusion.cpp",
    "cpp/simd_avx2_pyramid.cpp",
    "cpp/simd_avx2_warp_ecc.cpp",
    "cpp/simd_avx512.cpp",
    "cpp/simd_neon.cpp",
)


@pytest.mark.parametrize("source", CORE_SOURCES)
def test_core_sources_have_no_python_or_nanobind_includes(source):
    text = (ROOT / source).read_text(encoding="utf-8", errors="replace")
    assert not re.search(r'#\s*include\s*[<"](?:nanobind|Python\.h)', text), (
        f"{source} must stay pure C++17 without nanobind/Python includes"
    )
    assert "NB_MODULE" not in text


@pytest.mark.parametrize("header", (
    "cpp/canvas_engine.hpp",
    "cpp/dtcwt_kernels.hpp",
    "cpp/fused_saliency_simd.hpp",
    "cpp/gff_kernels.hpp",
    "cpp/gfg_kernels.hpp",
    "cpp/gpu_opencl_runtime.hpp",
    "cpp/io_kernels.hpp",
    "cpp/live_preview_kernels.hpp",
    "cpp/native_ecc_align.hpp",
    "cpp/native_exposure.hpp",
    "cpp/native_openfocus_align.hpp",
    "cpp/native_session.hpp",
    "cpp/native_tiff_io.hpp",
    "cpp/openfocus_a_weber.hpp",
    "cpp/openfocus_ab_internal.hpp",
    "cpp/openfocus_c_api.h",
    "cpp/openfocus_c_api_internal.hpp",
    "cpp/openfocus_c_internal.hpp",
    "cpp/simd_avx2_common.hpp",
    "cpp/weber_avx2.hpp",
))
def test_pure_headers_have_no_python_or_nanobind_includes(header):
    text = (ROOT / header).read_text(encoding="utf-8", errors="replace")
    assert not re.search(r'#\s*include\s*[<"](?:nanobind|Python\.h)', text), (
        f"{header} must stay pure C++17 without nanobind/Python includes"
    )


def test_cmake_defines_openfocus_core_static_pic_library():
    match = re.search(
        r"add_library\s*\(\s*openfocus_core\s+STATIC\s+(.*?)\)",
        CMAKE,
        re.DOTALL,
    )
    assert match, "CMakeLists.txt must declare openfocus_core as a STATIC library"
    listed = set(re.findall(r"cpp/[A-Za-z0-9_]+\.cpp", match.group(1)))
    assert listed == set(CORE_SOURCES)
    assert re.search(
        r"set_target_properties\s*\(\s*openfocus_core\s+PROPERTIES\s+POSITION_INDEPENDENT_CODE\s+ON\s*\)",
        CMAKE,
    )
    assert re.search(
        r'target_include_directories\s*\(\s*openfocus_core\s+PUBLIC\s+"\$\{CMAKE_CURRENT_SOURCE_DIR\}/cpp"\s*\)',
        CMAKE,
    )


def _option_blocks(text):
    blocks = []
    for start in re.finditer(r"if\s*\(\s*OPENFOCUS_BUILD_PYTHON\s*\)", text):
        depth = 0
        for token in re.finditer(r"\bif\s*\(|\bendif\s*\(", text[start.start():]):
            depth += 1 if token.group(0).startswith("if") else -1
            if depth == 0:
                end = start.start() + token.start()
                blocks.append(text[start.end():end])
                break
        else:
            raise AssertionError("unterminated OPENFOCUS_BUILD_PYTHON block")
    assert blocks, "Python/nanobind configuration must be guarded by OPENFOCUS_BUILD_PYTHON"
    return blocks


def test_cmake_guards_python_and_nanobind_under_option():
    assert re.search(
        r'option\s*\(\s*OPENFOCUS_BUILD_PYTHON\s+"[^"]*"\s+ON\s*\)',
        CMAKE,
    )
    blocks = _option_blocks(CMAKE)
    block = blocks[0]
    assert "find_package(Python" in block
    assert "find_package(nanobind" in block
    assert "nanobind_add_module(" in block
    assert "target_link_libraries(_openfocus_native PRIVATE openfocus_core)" in block
    assert any("install(TARGETS _openfocus_native" in b for b in blocks)
    # The module only compiles binding glue; core kernels come from openfocus_core.
    module_sources = set(re.findall(r"cpp/[A-Za-z0-9_]+\.cpp", block))
    assert "cpp/module.cpp" in module_sources
    assert not module_sources.intersection(CORE_SOURCES)


def test_native_module_exposes_core_backed_entrypoints():
    mod = _native.load_native()
    if mod is None:
        pytest.skip("Native Python extension not built")
    for name in (
        "of_pyr_process_frame_raw",
        "of_lanczos4_warp_rows",
        "of_fuse_openfocus_c_tiff_ring",
        "of_dtcwt_vote_rows",
        "of_gfg_extract_channel_rows",
        "of_gff_sum_to_f32_rows",
        "of_lp_update_max",
        "of_gff_fused_saliency_map",
        "OfDisplayPyramid",
        "of_canvas_render_viewport_bgra",
        "of_canvas_render_wipe_viewport_bgra",
        "of_canvas_composite_brush_dab",
        "of_gpu_opencl_available",
        "of_gpu_device_count",
        "of_gpu_get_device_info",
        "of_gpu_discover_devices",
        "OfGpuBufferPool",
    ):
        assert hasattr(mod, name), f"_openfocus_native missing {name}"
        assert callable(getattr(mod, name))
