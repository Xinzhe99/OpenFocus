cmake_minimum_required(VERSION 3.18)
project(openfocus_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OPENFOCUS_BUILD_PYTHON "Build the _openfocus_native Python extension" ON)
option(OPENFOCUS_BUILD_NATIVE_CLI "Build the standalone pure-C++17 openfocus-native CLI" OFF)
option(OPENFOCUS_BUILD_C_API_SHARED "Build libopenfocus_c shared library exposing openfocus_c_api.h" OFF)
option(OPENFOCUS_BUILD_NATIVE_GUI "Build the native Qt6 C++ desktop GUI" OFF)

set(OPENFOCUS_NATIVE_VERSION "0.0.0")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/constants.py")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/constants.py" _openfocus_constants_py)
  string(REGEX MATCH "APP_VERSION[ \t]*=[ \t]*\"([^\"]+)\"" _openfocus_ver_match "${_openfocus_constants_py}")
  if(CMAKE_MATCH_1)
    set(OPENFOCUS_NATIVE_VERSION "${CMAKE_MATCH_1}")
  endif()
endif()

add_library(
  openfocus_core
  STATIC
  cpp/background_area.cpp
  cpp/bayer_ahd.cpp
  cpp/bayer_ahd_avx2.cpp
  cpp/canvas_engine.cpp
  cpp/compositing_kernels.cpp
  cpp/dtcwt_kernels.cpp
  cpp/ecc_solver.cpp
  cpp/fast_header_scan.cpp
  cpp/fused_saliency_simd.cpp

  cpp/gff_kernels.cpp
  cpp/gfg_kernels.cpp
  cpp/gpu_opencl_runtime.cpp
  cpp/image_post_kernels.cpp
  cpp/live_preview_kernels.cpp
  cpp/mosaic_finalize_kernels.cpp
  cpp/mosaic_kernels.cpp
  cpp/native_ecc_align.cpp
  cpp/native_exposure.cpp
  cpp/native_openfocus_align.cpp
  cpp/native_session.cpp
  cpp/native_session_project.cpp
  cpp/native_session_depth.cpp
  cpp/native_session_tones.cpp
  cpp/native_tiff_io.cpp
  cpp/openfocus_ab.cpp
  cpp/openfocus_b_background.cpp
  cpp/openfocus_b_depth.cpp
  cpp/openfocus_c.cpp
  cpp/openfocus_c_api.cpp
  cpp/openfocus_c_api_canvas.cpp
  cpp/openfocus_c_api_session.cpp
  cpp/openfocus_c_fuse.cpp
  cpp/openfocus_pipeline.cpp
  cpp/pipeline_ring.cpp
  cpp/alignment_kernels.cpp
  cpp/lanczos_warp.cpp
  cpp/raw_kernels.cpp
  cpp/retouch_kernels.cpp
  cpp/sensor_cleanup.cpp
  cpp/stack_ops_kernels.cpp
  cpp/stackmff_v3_native.cpp
  cpp/stackmff_v4_native.cpp
  cpp/stereo_3d_kernels.cpp
  cpp/surface_smooth.cpp
  cpp/timeseries_kernels.cpp
  cpp/misc_kernels.cpp
  cpp/io_kernels.cpp
  cpp/openfocus_a_weber.cpp
  cpp/weber_avx2.cpp
  cpp/simd_avx2_align.cpp
  cpp/simd_avx2_filters.cpp
  cpp/simd_avx2_fusion.cpp
  cpp/simd_avx2_pyramid.cpp
  cpp/simd_avx2_warp_ecc.cpp
  cpp/simd_avx512.cpp
  cpp/simd_neon.cpp
)

set(
  OPENFOCUS_SIMD_AVX2_SOURCES
  cpp/simd_avx2_align.cpp
  cpp/simd_avx2_filters.cpp
  cpp/simd_avx2_fusion.cpp
  cpp/simd_avx2_pyramid.cpp
  cpp/simd_avx2_warp_ecc.cpp
)

set_target_properties(openfocus_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(openfocus_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
if(UNIX AND CMAKE_DL_LIBS)
  target_link_libraries(openfocus_core PUBLIC ${CMAKE_DL_LIBS})
endif()
target_compile_definitions(
  openfocus_core
  PRIVATE
  "OPENFOCUS_NATIVE_VERSION=\"${OPENFOCUS_NATIVE_VERSION}\""
)

# The SIMD implementation files keep their own AVX2/AVX-512 symbol names; every
# other translation unit dispatches to them through simd_dispatch.hpp.
set_property(SOURCE ${OPENFOCUS_SIMD_AVX2_SOURCES} cpp/simd_avx512.cpp cpp/simd_neon.cpp APPEND PROPERTY COMPILE_DEFINITIONS OPENFOCUS_SIMD_IMPL_TU)

if(OPENFOCUS_BUILD_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE _nanobind_cmake_res
  )
  if(NOT _nanobind_cmake_res EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind CMake directory via ${Python_EXECUTABLE}")
  endif()

  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(
    _openfocus_native
    NB_STATIC
    cpp/module.cpp
    cpp/module_alignment_py.cpp
    cpp/module_fusion_py.cpp
    cpp/module_pipeline_py.cpp
    cpp/module_misc_py.cpp
    cpp/canvas_engine_py.cpp
    cpp/compositing_kernels_py.cpp
    cpp/dtcwt_kernels_py.cpp
    cpp/fast_header_scan_py.cpp
    cpp/gfg_kernels_py.cpp
    cpp/gff_kernels_py.cpp
    cpp/gpu_opencl_runtime_py.cpp
    cpp/io_kernels_py.cpp
    cpp/live_preview_kernels_py.cpp
    cpp/openfocus_a_weber_py.cpp
    cpp/fused_saliency_simd_py.cpp
    cpp/image_post_kernels_py.cpp
    cpp/mosaic_finalize_kernels_py.cpp
    cpp/mosaic_kernels_py.cpp
    cpp/retouch_kernels_py.cpp
    cpp/stack_ops_kernels_py.cpp
    cpp/stackmff_native_py.cpp
    cpp/stereo_3d_kernels_py.cpp
    cpp/surface_smooth_py.cpp
    cpp/timeseries_kernels_py.cpp
  )

  target_link_libraries(_openfocus_native PRIVATE openfocus_core)
endif()

if(OPENFOCUS_BUILD_NATIVE_CLI)
  find_package(Threads REQUIRED)
  add_executable(
    openfocus-native
    cpp/native_cli_main.cpp
  )
  target_link_libraries(openfocus-native PRIVATE openfocus_core Threads::Threads)
  if(WIN32)
    target_link_libraries(openfocus-native PRIVATE shell32)
  endif()
  target_compile_definitions(
    openfocus-native
    PRIVATE
    "OPENFOCUS_NATIVE_VERSION=\"${OPENFOCUS_NATIVE_VERSION}\""
  )
endif()

if(OPENFOCUS_BUILD_C_API_SHARED)
  find_package(Threads REQUIRED)
  add_library(
    openfocus_c
    SHARED
    cpp/openfocus_c_api.cpp
    cpp/openfocus_c_api_canvas.cpp
    cpp/openfocus_c_api_session.cpp
  )
  target_include_directories(openfocus_c PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
  target_link_libraries(openfocus_c PRIVATE openfocus_core Threads::Threads)
  target_compile_definitions(
    openfocus_c
    PRIVATE
    OPENFOCUS_C_API_BUILDING_SHARED=1
    "OPENFOCUS_NATIVE_VERSION=\"${OPENFOCUS_NATIVE_VERSION}\""
    INTERFACE
    OPENFOCUS_C_API_USING_SHARED=1
  )
  set_target_properties(
    openfocus_c
    PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    VERSION 1.10.0
    SOVERSION 1
  )
  add_custom_target(openfocus_c_shared DEPENDS openfocus_c)
endif()
if(OPENFOCUS_BUILD_NATIVE_GUI)
  find_package(Threads REQUIRED)
  find_package(Qt6 COMPONENTS Core Gui Widgets Network REQUIRED)
  set(CMAKE_AUTOMOC ON)
  add_executable(
    openfocus-gui
    WIN32
    cpp/native_gui_main.cpp
    cpp/native_gui_annotation.cpp
    cpp/native_gui_annotation.hpp
    cpp/native_gui_annotation_metadata.cpp
    cpp/native_gui_annotation_macros.hpp
    cpp/native_gui_brush.cpp
    cpp/native_gui_brush.hpp
    cpp/native_gui_exclude.cpp
    cpp/native_gui_exclude.hpp
    cpp/native_gui_batch.cpp
    cpp/native_gui_batch.hpp
    cpp/native_gui_canvas.cpp
    cpp/native_gui_canvas.hpp
    cpp/native_gui_control.cpp
    cpp/native_gui_control.hpp
    cpp/native_gui_control_commands.cpp
    cpp/native_gui_control_commands.hpp
    cpp/native_gui_outputs.cpp
    cpp/native_gui_outputs.hpp
    cpp/native_gui_depth.cpp
    cpp/native_gui_depth.hpp
    cpp/native_gui_i18n.cpp
    cpp/native_gui_i18n.hpp
    cpp/native_gui_instance.cpp
    cpp/native_gui_instance.hpp
    cpp/native_gui_shell_server.cpp
    cpp/native_gui_shell_server.hpp
    cpp/native_gui_profiles.cpp
    cpp/native_gui_profiles.hpp
    cpp/native_gui_psd.cpp
    cpp/native_gui_psd.hpp
    cpp/native_gui_project_guard.cpp
    cpp/native_gui_project_guard.hpp
    cpp/native_gui_rasters.cpp
    cpp/native_gui_rasters.hpp
    cpp/native_gui_render_settings.cpp
    cpp/native_gui_render_settings.hpp
    cpp/native_gui_filename_template.cpp
    cpp/native_gui_filename_template.hpp
    cpp/native_gui_labels.cpp
    cpp/native_gui_labels.hpp
    cpp/native_gui_scalebar.cpp
    cpp/native_gui_scalebar.hpp
    cpp/native_gui_templates.cpp
    cpp/native_gui_templates.hpp
    cpp/native_gui_tone.cpp
    cpp/native_gui_tone.hpp
    cpp/native_gui_theme.cpp
    cpp/native_gui_theme.hpp
    cpp/native_gui_support.hpp
    cpp/native_gui_watch.cpp
    cpp/native_gui_watch.hpp
  )
  target_link_libraries(
    openfocus-gui
    PRIVATE
    openfocus_core
    Threads::Threads
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::Network
  )
  target_compile_definitions(
    openfocus-gui
    PRIVATE
    "OPENFOCUS_NATIVE_VERSION=\"${OPENFOCUS_NATIVE_VERSION}\""
  )
  if(WIN32)
    set(_openfocus_gui_rc "${CMAKE_CURRENT_BINARY_DIR}/openfocus_gui.rc")
    file(GENERATE
      OUTPUT "${_openfocus_gui_rc}"
      CONTENT "IDI_ICON1 ICON \"${CMAKE_CURRENT_SOURCE_DIR}/assets/OpenFocus.ico\"\n"
    )
    target_sources(openfocus-gui PRIVATE "${_openfocus_gui_rc}")
    target_link_libraries(openfocus-gui PRIVATE ole32 shell32 user32)
  endif()
  add_executable(
    openfocus-gui-project-guard-test
    cpp/native_gui_project_guard_test.cpp
    cpp/native_gui_project_guard.cpp
    cpp/native_gui_project_guard.hpp
    cpp/native_gui_labels.cpp
    cpp/native_gui_labels.hpp
  )
  target_link_libraries(openfocus-gui-project-guard-test PRIVATE Qt6::Core Qt6::Gui Qt6::Widgets)
  target_compile_definitions(openfocus-gui-project-guard-test PRIVATE OPENFOCUS_LABELS_PROJECT_ONLY)
  add_executable(
    openfocus-gui-filename-template-test
    cpp/native_gui_filename_template_test.cpp
    cpp/native_gui_filename_template.cpp
    cpp/native_gui_filename_template.hpp
  )
  target_link_libraries(openfocus-gui-filename-template-test PRIVATE Qt6::Core)
  add_executable(
    openfocus-gui-batch-test
    cpp/native_gui_batch_test.cpp
    cpp/native_gui_batch.cpp
    cpp/native_gui_batch.hpp
    cpp/native_gui_filename_template.cpp
    cpp/native_gui_filename_template.hpp
    cpp/native_gui_rasters.cpp
    cpp/native_gui_rasters.hpp
    cpp/native_gui_scalebar.cpp
    cpp/native_gui_scalebar.hpp
    cpp/native_gui_annotation.cpp
    cpp/native_gui_annotation.hpp
    cpp/native_gui_annotation_metadata.cpp
    cpp/native_gui_exclude.cpp
    cpp/native_gui_exclude.hpp
    cpp/native_gui_psd.cpp
    cpp/native_gui_psd.hpp
    cpp/native_gui_canvas.cpp
    cpp/native_gui_canvas.hpp
    cpp/native_gui_brush.cpp
    cpp/native_gui_brush.hpp
    cpp/native_gui_theme.cpp
    cpp/native_gui_theme.hpp
    cpp/native_gui_labels.cpp
    cpp/native_gui_labels.hpp
    cpp/native_gui_i18n.cpp
    cpp/native_gui_i18n.hpp
  )
  target_link_libraries(openfocus-gui-batch-test PRIVATE Qt6::Core Qt6::Gui Qt6::Widgets openfocus_core)
  target_compile_definitions(
    openfocus-gui-batch-test
    PRIVATE
    "OPENFOCUS_NATIVE_VERSION=\"${OPENFOCUS_NATIVE_VERSION}\""
  )
  add_executable(
    openfocus-gui-shell-server-test
    cpp/native_gui_shell_server_test.cpp
    cpp/native_gui_shell_server.cpp
    cpp/native_gui_shell_server.hpp
  )
  target_link_libraries(openfocus-gui-shell-server-test PRIVATE Qt6::Core)
  if(WIN32)
    target_link_libraries(openfocus-gui-shell-server-test PRIVATE ole32 shell32 user32)
  endif()
endif()

if(MSVC)
  target_compile_options(openfocus_core PRIVATE /O2 /fp:precise /EHsc /utf-8)
  target_compile_definitions(openfocus_core PRIVATE NOMINMAX)
  if(OPENFOCUS_BUILD_PYTHON)
    target_compile_options(_openfocus_native PRIVATE /O2 /fp:precise /EHsc /utf-8)
  endif()
  if(OPENFOCUS_BUILD_NATIVE_CLI)
    target_compile_options(openfocus-native PRIVATE /O2 /fp:precise /EHsc /utf-8)
    target_compile_definitions(openfocus-native PRIVATE NOMINMAX)
  endif()
  if(OPENFOCUS_BUILD_C_API_SHARED)
    target_compile_options(openfocus_c PRIVATE /O2 /fp:precise /EHsc /utf-8)
  endif()
  if(OPENFOCUS_BUILD_NATIVE_GUI)
    target_compile_options(openfocus-gui PRIVATE /O2 /fp:precise /EHsc /utf-8)
    target_compile_definitions(openfocus-gui PRIVATE NOMINMAX)
    target_compile_options(openfocus-gui-project-guard-test PRIVATE /O2 /fp:precise /EHsc /utf-8)
    target_compile_options(openfocus-gui-filename-template-test PRIVATE /O2 /fp:precise /EHsc /utf-8)
    target_compile_options(openfocus-gui-batch-test PRIVATE /O2 /fp:precise /EHsc /utf-8)
    target_compile_definitions(openfocus-gui-batch-test PRIVATE NOMINMAX)
    target_compile_options(openfocus-gui-shell-server-test PRIVATE /O2 /fp:precise /EHsc /utf-8)
    target_compile_definitions(openfocus-gui-shell-server-test PRIVATE NOMINMAX)
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set_property(SOURCE cpp/background_area.cpp cpp/bayer_ahd.cpp cpp/canvas_engine.cpp cpp/compositing_kernels.cpp cpp/misc_kernels.cpp cpp/dtcwt_kernels.cpp cpp/gfg_kernels.cpp cpp/gff_kernels.cpp cpp/image_post_kernels.cpp cpp/io_kernels.cpp cpp/live_preview_kernels.cpp cpp/mosaic_finalize_kernels.cpp cpp/mosaic_kernels.cpp cpp/raw_kernels.cpp cpp/openfocus_a_weber.cpp cpp/fused_saliency_simd.cpp cpp/retouch_kernels.cpp cpp/stack_ops_kernels.cpp cpp/stereo_3d_kernels.cpp cpp/surface_smooth.cpp cpp/timeseries_kernels.cpp cpp/pipeline_ring.cpp cpp/openfocus_ab.cpp cpp/openfocus_b_background.cpp cpp/openfocus_b_depth.cpp cpp/openfocus_c.cpp cpp/openfocus_c_api.cpp cpp/openfocus_c_api_canvas.cpp cpp/openfocus_c_api_session.cpp cpp/openfocus_c_fuse.cpp cpp/openfocus_pipeline.cpp cpp/alignment_kernels.cpp cpp/lanczos_warp.cpp cpp/native_ecc_align.cpp cpp/native_exposure.cpp cpp/native_openfocus_align.cpp cpp/native_session.cpp cpp/native_cli_main.cpp APPEND PROPERTY COMPILE_OPTIONS /clang:-ffp-contract=off)
  else()
    set_property(SOURCE cpp/background_area.cpp cpp/bayer_ahd.cpp cpp/canvas_engine.cpp cpp/compositing_kernels.cpp cpp/misc_kernels.cpp cpp/dtcwt_kernels.cpp cpp/gfg_kernels.cpp cpp/gff_kernels.cpp cpp/image_post_kernels.cpp cpp/io_kernels.cpp cpp/live_preview_kernels.cpp cpp/mosaic_finalize_kernels.cpp cpp/mosaic_kernels.cpp cpp/raw_kernels.cpp cpp/openfocus_a_weber.cpp cpp/fused_saliency_simd.cpp cpp/retouch_kernels.cpp cpp/stack_ops_kernels.cpp cpp/stereo_3d_kernels.cpp cpp/surface_smooth.cpp cpp/timeseries_kernels.cpp cpp/pipeline_ring.cpp cpp/openfocus_ab.cpp cpp/openfocus_b_background.cpp cpp/openfocus_b_depth.cpp cpp/openfocus_c.cpp cpp/openfocus_c_api.cpp cpp/openfocus_c_api_canvas.cpp cpp/openfocus_c_api_session.cpp cpp/openfocus_c_fuse.cpp cpp/openfocus_pipeline.cpp cpp/alignment_kernels.cpp cpp/lanczos_warp.cpp cpp/native_ecc_align.cpp cpp/native_exposure.cpp cpp/native_openfocus_align.cpp cpp/native_session.cpp cpp/native_cli_main.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
  endif()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    # SIMD and scalar kernels use separate rounding for multiply and add.
    set_property(SOURCE ${OPENFOCUS_SIMD_AVX2_SOURCES} cpp/bayer_ahd_avx2.cpp cpp/weber_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS /arch:AVX2)
    if(MSVC_VERSION GREATER_EQUAL 1937)
      set_property(SOURCE cpp/simd_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS /arch:AVX512)
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      set_property(SOURCE ${OPENFOCUS_SIMD_AVX2_SOURCES} cpp/bayer_ahd_avx2.cpp cpp/weber_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS /clang:-ffp-contract=off)
      if(NOT MSVC_VERSION GREATER_EQUAL 1937)
        set_property(SOURCE cpp/simd_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS /clang:-mavx512f /clang:-mavx512bw /clang:-mavx512vl)
      endif()
      set_property(SOURCE cpp/simd_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS /clang:-ffp-contract=off)
    else()
      set_property(SOURCE ${OPENFOCUS_SIMD_AVX2_SOURCES} cpp/bayer_ahd_avx2.cpp cpp/weber_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
      set_property(SOURCE cpp/simd_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
    endif()
  endif()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|AARCH64|arm64|ARM64)$")
    # The NEON file rounds multiply and add separately, like the AVX2 file.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
      set_property(SOURCE cpp/simd_neon.cpp APPEND PROPERTY COMPILE_OPTIONS /clang:-ffp-contract=off)
    else()
      set_property(SOURCE cpp/simd_neon.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
    endif()
  endif()
else()
  target_compile_options(openfocus_core PRIVATE -O3 -fno-fast-math)
  if(OPENFOCUS_BUILD_PYTHON)
    target_compile_options(_openfocus_native PRIVATE -O3 -fno-fast-math)
  endif()
  if(OPENFOCUS_BUILD_NATIVE_CLI)
    target_compile_options(openfocus-native PRIVATE -O3 -fno-fast-math)
  endif()
  if(OPENFOCUS_BUILD_C_API_SHARED)
    target_compile_options(openfocus_c PRIVATE -O3 -fno-fast-math)
  endif()
  set_property(SOURCE cpp/background_area.cpp cpp/bayer_ahd.cpp cpp/canvas_engine.cpp cpp/compositing_kernels.cpp cpp/misc_kernels.cpp cpp/dtcwt_kernels.cpp cpp/gfg_kernels.cpp cpp/gff_kernels.cpp cpp/image_post_kernels.cpp cpp/io_kernels.cpp cpp/live_preview_kernels.cpp cpp/mosaic_finalize_kernels.cpp cpp/mosaic_kernels.cpp cpp/raw_kernels.cpp cpp/fused_saliency_simd.cpp cpp/retouch_kernels.cpp cpp/stack_ops_kernels.cpp cpp/stereo_3d_kernels.cpp cpp/surface_smooth.cpp cpp/timeseries_kernels.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
  # Select A background blending and resampling round multiplication and addition separately.
  set_property(SOURCE cpp/openfocus_ab.cpp cpp/openfocus_b_background.cpp cpp/openfocus_b_depth.cpp cpp/openfocus_c.cpp cpp/openfocus_c_api.cpp cpp/openfocus_c_api_canvas.cpp cpp/openfocus_c_api_session.cpp cpp/openfocus_c_fuse.cpp cpp/openfocus_pipeline.cpp cpp/pipeline_ring.cpp cpp/alignment_kernels.cpp cpp/lanczos_warp.cpp cpp/native_ecc_align.cpp cpp/native_exposure.cpp cpp/native_openfocus_align.cpp cpp/native_session.cpp cpp/simd_neon.cpp cpp/openfocus_a_weber.cpp cpp/native_cli_main.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set_property(SOURCE ${OPENFOCUS_SIMD_AVX2_SOURCES} cpp/bayer_ahd_avx2.cpp cpp/weber_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS -mavx2 -ffp-contract=off)
    # Only the AVX-512 file is built for the wide target; runtime CPUID decides
    # whether its entry points are used. Contraction stays off so every lane
    # rounds exactly like the AVX2 and scalar kernels.
    set_property(SOURCE cpp/simd_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS -mavx512f -mavx512bw -mavx512vl -ffp-contract=off)
  endif()
endif()

# Binary-size hygiene: keep /O2 and -O3 code generation, but drop unused
# sections and fold identical code. nanobind's NB_MODULE exports PyInit with
# default visibility, so hidden visibility stays safe for the loader.
if(MSVC)
  if(OPENFOCUS_BUILD_PYTHON)
    target_link_options(_openfocus_native PRIVATE /OPT:REF /OPT:ICF)
  endif()
  if(OPENFOCUS_BUILD_NATIVE_CLI)
    target_link_options(openfocus-native PRIVATE /OPT:REF /OPT:ICF)
  endif()
  if(OPENFOCUS_BUILD_C_API_SHARED)
    target_link_options(openfocus_c PRIVATE /OPT:REF /OPT:ICF)
  endif()
  if(OPENFOCUS_BUILD_NATIVE_GUI)
    target_link_options(openfocus-gui PRIVATE /OPT:REF /OPT:ICF)
  endif()
elseif(APPLE)
  target_compile_options(openfocus_core PRIVATE -fvisibility=hidden)
  if(OPENFOCUS_BUILD_PYTHON)
    target_compile_options(_openfocus_native PRIVATE -fvisibility=hidden)
    target_link_options(_openfocus_native PRIVATE -Wl,-dead_strip -Wl,-x)
  endif()
  if(OPENFOCUS_BUILD_NATIVE_CLI)
    target_compile_options(openfocus-native PRIVATE -fvisibility=hidden)
    target_link_options(openfocus-native PRIVATE -Wl,-dead_strip -Wl,-x)
  endif()
  if(OPENFOCUS_BUILD_C_API_SHARED)
    target_compile_options(openfocus_c PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
    target_link_options(openfocus_c PRIVATE -Wl,-dead_strip -Wl,-x -Wl,-exported_symbol,_of_*)
  endif()
elseif(UNIX AND NOT MINGW)
  target_compile_options(openfocus_core PRIVATE -fvisibility=hidden -ffunction-sections -fdata-sections)
  if(OPENFOCUS_BUILD_PYTHON)
    target_compile_options(_openfocus_native PRIVATE -fvisibility=hidden -ffunction-sections -fdata-sections)
    target_link_options(_openfocus_native PRIVATE -Wl,--gc-sections -Wl,-s)
  endif()
  if(OPENFOCUS_BUILD_NATIVE_CLI)
    target_compile_options(openfocus-native PRIVATE -fvisibility=hidden -ffunction-sections -fdata-sections)
    target_link_options(openfocus-native PRIVATE -Wl,--gc-sections -Wl,-s)
  endif()
  if(OPENFOCUS_BUILD_C_API_SHARED)
    set(_openfocus_c_version_script "${CMAKE_CURRENT_BINARY_DIR}/openfocus_c.map")
    file(WRITE "${_openfocus_c_version_script}" "{\n  global:\n    of_*;\n  local:\n    *;\n};\n")
    target_compile_options(openfocus_c PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections)
    target_link_options(
      openfocus_c
      PRIVATE
      -Wl,--gc-sections
      -Wl,--exclude-libs,ALL
      "-Wl,--version-script=${_openfocus_c_version_script}"
      -Wl,-s
    )
  endif()
endif()

if(MINGW)
  target_compile_options(openfocus_core PRIVATE -ffunction-sections -fdata-sections)
  if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    # Older CPython headers select the 32-bit object layout under MinGW.
    if(OPENFOCUS_BUILD_PYTHON)
      target_compile_definitions(nanobind-static PUBLIC "MS_WIN64=")
    endif()
  endif()
  if(OPENFOCUS_BUILD_PYTHON)
    target_compile_options(_openfocus_native PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(
      _openfocus_native
      PRIVATE
      -static
      -static-libgcc
      -static-libstdc++
      -Wl,--gc-sections
      -Wl,-s
    )
  endif()
  if(OPENFOCUS_BUILD_NATIVE_CLI)
    target_compile_options(openfocus-native PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(
      openfocus-native
      PRIVATE
      -static
      -static-libgcc
      -static-libstdc++
      -Wl,--gc-sections
      -Wl,-s
    )
  endif()
  if(OPENFOCUS_BUILD_NATIVE_GUI)
    target_compile_options(openfocus-gui PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(openfocus-gui PRIVATE -Wl,--gc-sections -Wl,-s)
  endif()
  if(OPENFOCUS_BUILD_C_API_SHARED)
    target_compile_options(openfocus_c PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections)
    target_link_options(
      openfocus_c
      PRIVATE
      -static
      -static-libgcc
      -static-libstdc++
      -Wl,--gc-sections
      -Wl,--exclude-libs,ALL
      -Wl,-s
    )
  endif()
endif()

if(OPENFOCUS_BUILD_PYTHON)
  install(TARGETS _openfocus_native LIBRARY DESTINATION core)

  if(SKBUILD)
    install(FILES constants.py build_identity.py DESTINATION .)
  endif()
endif()
