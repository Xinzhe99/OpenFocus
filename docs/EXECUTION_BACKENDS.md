# OpenFocus Execution Backends

Authoritative map of OpenFocus's three execution backend families, fast-path
decision tree, and invariants for contributors and AI agents.

## Three Execution Backend Families

| Family ID | Target Algorithms | Core Modules | Device / Fallback Rule |
|---|---|---|---|
| `classical_cpu` | OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT | `core/_native.py`, `fusion_methods/_cpu_common.py`, `fusion_methods/_cpp_tiff_ring.py`, `fusion_methods/_openfocus_execution.py`, `fusion_methods/_openfocus_kernels.py`, `fusion_methods/_openfocus_depth_rows.py`, `fusion_methods/_openfocus_axes.py`, `fusion_methods/_openfocus_pixels.py`, `fusion_methods/_openfocus_pyramid.py`, `fusion_methods/_openfocus_resample.py`, `fusion_methods/openfocus_a.py`, `fusion_methods/openfocus_ab.py`, `fusion_methods/openfocus_bc.py`, `fusion_methods/openfocus_depth.py`, `fusion_methods/gff.py`, `fusion_methods/gfg_fgf.py`, `fusion_methods/dct.py`, `fusion_methods/dtcwt.py`, `fusion_methods/_dct_kernels.py`, `fusion_methods/_depth_kernel.py`, `fusion_methods/_dtcwt_kernels.py`, `fusion_methods/_dtcwt_native.py`, `fusion_methods/_dtcwt_transform.py`, `fusion_methods/_gff_kernels.py`, `fusion_methods/_gfg_kernels.py` | Always available; bounded row/band pools and spill-backed scratch. |
| `classical_opencl` | Same 7 classical algorithms when `use_gpu=True` | `core/execution_backends.py`, `core/gpu_runtime.py`, `cpp/gpu_opencl_runtime.hpp`, `cpp/gpu_opencl_runtime.cpp`, `fusion_methods/_openfocus_gpu_base.py`, `fusion_methods/_openfocus_gpu_post.py`, `fusion_methods/_openfocus_gpu_lanczos.py`, `fusion_methods/_openfocus_gpu_dispatch.py`, `fusion_methods/_openfocus_gpu_preview.py`, `fusion_methods/_gpu_ingest_helper.py`, `fusion_methods/_pinned_host.py`, `fusion_methods/_openfocus_gpu.py`, `fusion_methods/_openfocus_gpu_a.py`, `fusion_methods/_openfocus_gpu_c.py`, `fusion_methods/_openfocus_gpu_gff.py`, `fusion_methods/_openfocus_gpu_gfg.py`, `fusion_methods/_openfocus_gpu_dct.py`, `fusion_methods/_openfocus_gpu_dtcwt.py`, `fusion_methods/_openfocus_scales_gpu.py`, `core/raw_gpu_develop.py`, `core/_raw_develop_gpu.py` | RAW develop falls back to LibRaw. Falls back to `classical_cpu` on `GpuError` except streaming ingest, which fails closed (`require_streaming_device_path`) so unaligned raw frames are never silently fused. |
| `neural` | StackMFF V1–V4 | `fusion_methods/neural_common.py`, `fusion_methods/_neural_state.py`, `fusion_methods/neural_runtime.py`, `fusion_methods/_neural_sessions.py`, `fusion_methods/inference_client.py`, `fusion_methods/stackmff_v1.py`, `fusion_methods/stackmff_v2.py`, `fusion_methods/stackmff_v2_tiled.py`, `fusion_methods/stackmffv3.py`, `fusion_methods/stackmffv4.py`, `fusion_methods/_stackmff_kernels.py`, `fusion_methods/_stackmff_v4_sparse.py`, `core/inference_pack.py`, `core/inference_process.py`, `core/inference_worker.py`, `core/inference_tensorrt.py`, `core/torch_backend.py` | Built-in native C++ StackMFF engine plus optional isolated ONNX/PyTorch/TensorRT worker when installed; VRAM-gated with automatic CPU fallback. |

## Native C++17 Layer (`openfocus_core`, `openfocus_c`, `_openfocus_native`)

- **`openfocus-gui` (native Qt6 frontend)** — built with `-DOPENFOCUS_BUILD_NATIVE_GUI=ON` over the zero-Python C ABI; includes the token-authenticated control server (status/render/output commands plus incremental `output.display`, `output.delete`, and `batch.cancel`), native single-instance forwarding, the bounded Windows Explorer `--shell-import` request-file handoff, and bounded GUI-side output overlays (labels, text watermark, manual scale bar, retouch brush) applied after render without changing core fusion algorithms.

- **Output TIFF Calibration Tags (C ABI 1.9.0)** — `of_session_set_output_calibration_um` / `of_session_get_output_calibration_um` attach optional IFD0 calibration tags (ResolutionUnit=3, XResolution/YResolution=1e4/um_per_px) to full/region native TIFF exports and GUI/batch overlay TIFF writers; default 0 preserves exact existing TIFF bytes and PNG/other exports are unchanged.
- **Multi-page TIFF Stacks (C ABI 1.10.0)** — `of_tiff_source_pages` lists source-frame IFD indices using Python-compatible auxiliary/reduced-page filtering, and `of_session_set_stack_tiff_pages` loads explicit `(path, page)` frames through the existing streaming TIFF `TiffFrameSpec` path. The native GUI expands multi-page TIFF inputs into frames, maps v4 `frame_order[].page`, preserves pages on project save/exclusion/batch, and the project guard accepts integral page indices.
- **`openfocus_core` (pure C++17 static library, zero Python/nanobind headers)** — built standalone with `-DOPENFOCUS_BUILD_PYTHON=OFF`: `cpp/openfocus_ab.cpp`, `cpp/openfocus_b_depth.cpp`, `cpp/openfocus_a_weber.cpp`, `cpp/openfocus_c.cpp`, `cpp/openfocus_c_api.cpp`, `cpp/openfocus_c_api_canvas.cpp`, `cpp/openfocus_c_api_session.cpp`, `cpp/openfocus_c_fuse.cpp`, `cpp/openfocus_pipeline.cpp`, `cpp/pipeline_ring.cpp`, `cpp/native_ecc_align.cpp`, `cpp/native_exposure.cpp`, `cpp/native_openfocus_align.cpp`, `cpp/native_session.cpp`, `cpp/native_session_project.cpp`, `cpp/native_tiff_io.cpp`, `cpp/io_kernels.cpp`, `cpp/lanczos_warp.cpp`, `cpp/alignment_kernels.cpp`, `cpp/ecc_solver.cpp`, `cpp/background_area.cpp`, `cpp/bayer_ahd.cpp`, `cpp/bayer_ahd_avx2.cpp`, `cpp/canvas_engine.cpp`, `cpp/compositing_kernels.cpp`, `cpp/raw_kernels.cpp`, `cpp/sensor_cleanup.cpp`, `cpp/misc_kernels.cpp`, `cpp/dtcwt_kernels.cpp`, `cpp/gff_kernels.cpp`, `cpp/gfg_kernels.cpp`, `cpp/gpu_opencl_runtime.cpp`, `cpp/live_preview_kernels.cpp`, `cpp/fused_saliency_simd.cpp`, `cpp/image_post_kernels.cpp`, `cpp/mosaic_finalize_kernels.cpp`, `cpp/mosaic_kernels.cpp`, `cpp/retouch_kernels.cpp`, `cpp/stack_ops_kernels.cpp`, `cpp/stereo_3d_kernels.cpp`, `cpp/surface_smooth.cpp`, `cpp/timeseries_kernels.cpp`, `cpp/weber_avx2.cpp`, `cpp/simd_avx2_align.cpp`, `cpp/simd_avx2_filters.cpp`, `cpp/simd_avx2_fusion.cpp`, `cpp/simd_avx2_pyramid.cpp`, `cpp/simd_avx2_warp_ecc.cpp`, `cpp/simd_avx512.cpp`, `cpp/simd_neon.cpp`, plus headers `cpp/openfocus_ab_internal.hpp`, `cpp/openfocus_c_internal.hpp`, `cpp/openfocus_c_api.h`, `cpp/openfocus_c_api_internal.hpp`, `cpp/native_ecc_align.hpp`, `cpp/native_exposure.hpp`, `cpp/native_openfocus_align.hpp`, `cpp/native_session.hpp`, `cpp/native_tiff_io.hpp`, `cpp/gpu_opencl_runtime.hpp`, `cpp/thread_pool.hpp`, `cpp/thread_scratch.hpp`, `cpp/async_pipeline.hpp`, `cpp/simd_dispatch.hpp`, and `cpp/simd_avx2_common.hpp`.
  - Per-thread scratch buffers in `openfocus_core` MUST use `openfocus::thread_scratch<T>()` (`cpp/thread_scratch.hpp`), which uses Windows FLS destructors on MinGW to avoid emulated-TLS teardown corruption when short-lived worker threads exit.
  - Zero-SDK dynamic OpenCL 1.2 runtime (`cpp/gpu_opencl_runtime.hpp`, `cpp/gpu_opencl_runtime.cpp`): defines the OpenCL 1.2 C ABI inline with zero OpenCL SDK headers, probes the platform ICD (`OpenCL.dll`, the macOS OpenCL framework, `libOpenCL.so.1`, or `libOpenCL.so`) via `LoadLibraryA` or `dlopen` with graceful fallback when unavailable, and provides `OpenClContext`, a bounded O(1) LRU `DeviceBufferPool`, and a SHA-256 `ProgramCache` with build-log diagnostics.
- **`openfocus_c` (optional C11 shared library linking `openfocus_core`)** — enabled via `-DOPENFOCUS_BUILD_C_API_SHARED=ON` (default `OFF`): exposes the versioned C11 ABI (1.10.0) in `cpp/openfocus_c_api.h` (`cpp/openfocus_c_api.cpp`, `cpp/openfocus_c_api_canvas.cpp`, `cpp/openfocus_c_api_session.cpp`) with hidden internal visibility and zero Python/Qt/OpenCV/libtiff runtime dependencies so any native frontend (C, C++, Qt6 C++, Rust, Swift, `ctypes`) can drive the stateful async `NativeSession` lifecycle, optional OpenFocus B depth-map capture/preview/PNG export, global non-destructive retouch tone controls, OpenCL device discovery, streaming ECC / OpenFocusAlign alignment, exposure matching, reverse frame order, first-frame low-frequency base correction, output unsharp sharpening (strength 0–200), fusion, TIFF microscopy calibration metadata detection (IFD0 ImageDescription/XResolution/ResolutionUnit), in-memory packed RGB stack frames (`of_session_set_stack_rgb`, additive C ABI 1.8.0), and the interactive canvas engine directly.
- **`_openfocus_native` (Python nanobind extension linking `openfocus_core`)** — thin binding & Python-interop layer: `cpp/module.cpp`, `cpp/module_bindings.hpp`, `cpp/module_alignment_py.cpp`, `cpp/module_fusion_py.cpp`, `cpp/module_pipeline_py.cpp`, `cpp/module_misc_py.cpp`, `cpp/canvas_engine_py.cpp` (wrapped by `core/canvas_engine.py`), `cpp/compositing_kernels_py.cpp`, `cpp/gpu_opencl_runtime_py.cpp` (wrapped by `core/gpu_runtime.py`), `cpp/io_kernels_py.cpp`, `cpp/openfocus_a_weber_py.cpp`, `cpp/dtcwt_kernels_py.cpp`, `cpp/gff_kernels_py.cpp`, `cpp/gfg_kernels_py.cpp`, `cpp/live_preview_kernels_py.cpp`, `cpp/fused_saliency_simd_py.cpp`, `cpp/image_post_kernels_py.cpp`, `cpp/mosaic_finalize_kernels_py.cpp`, `cpp/mosaic_kernels_py.cpp`, `cpp/retouch_kernels_py.cpp`, `cpp/stack_ops_kernels_py.cpp`, `cpp/stereo_3d_kernels_py.cpp`, `cpp/surface_smooth_py.cpp`, `cpp/timeseries_kernels_py.cpp`.

## Single Sources of Truth & Observability

- **Algorithm capabilities** — `core/algorithms.py` (`FusionAlgorithm` flags `opencl`, `device_epilogue`, `native_u16`, `family`) is the single source of truth; `CLASSICAL_OPENCL_ALGORITHMS` & `OPENFOCUS_EPILOGUE_ALGORITHMS` (`core/execution_backends.py`), `_STREAM_ALGORITHMS` (`core/stream_align_fuse.py`), and `_OPENFOCUS_FAMILY` & `_NATIVE_U16_ALGOS` (`core/multi_focus_fusion.py`) are all derived from `core/algorithms.py`.

- **Backend inspection & route planning** — `core/execution_backends.py` exposes
  `backend_family_for`, `inspect_backends`, `plan_classical_device_route`, and
  `ExecutionRoute`. Every `MultiFocusFusion.fuse()` run stores `fusion.last_route`
  and emits `log_action('fusion.route', ...)`.
- **Streaming align+fuse gate** — `core/stream_align_fuse.py` exposes
  `check_streaming_eligibility`, `resolve_streaming_tiling`, and
  `StreamingEligibility`. All four entry surfaces (`core/_cli/fusion.py`,
  `core/_stream_worker_bridge.py`, `core/_stream_batch_bridge.py`,
  `core/watch_folder.py`) MUST delegate here instead of duplicating tiling or
  feature guards.
- **Zero-copy handoff & pixel layout** — `core/_device_ingest_handoff.py`
  (`build_device_ingest_plan`), `fusion_methods/_gpu_ingest_helper.py`
  (`PreparedUpload`, `PreparedDepthUpload`), and
  `fusion_methods/_openfocus_gpu_post.py` (`GpuPostChain.ingest_and_capture_base`).

## Fusion Fast-Path Decision Tree

```text
MultiFocusFusion.fuse(algorithm, use_gpu, ...)
│
├─ neural (StackMFF V1–V4) ─────────────→ family = neural
│    optional isolated PyTorch/TensorRT worker (when installed & VRAM-admitted)
│      └─ unavailable / declined → in-process ONNX Runtime GPU (VRAM gate)
│           └─ unavailable / declined → CPU fallback
│
└─ classical
     ├─ use_gpu and the algorithm has OpenCL kernels ─→ family = classical_opencl
     │    plan_classical_device_route() decides resident ingest/epilogue fast path;
     │    decline recorded as device_fallback_reason: tiling | mask_regions |
     │    img_resize | small_frame | gpu_unavailable |
     │    opencl_init_error (declining falls back to host_baked ingest / host
     │    epilogue, while runtime GpuError falls back to classical_cpu)
     │    Exception: device_ingest.is_streaming → FAIL CLOSED via
     │    require_streaming_device_path (never silently host-fuse raw
     │    unaligned frames)
     └─ otherwise ──────────────────────→ classical_cpu (core/_native.py)

After device planning (classical_opencl), the ExecutionRoute records:
  ingest_mode   : streaming chain reused?        → streaming_passthrough
                  device plan, passthrough?      → deferred_passthrough
                  otherwise                      → host_baked
  exposure_mode : no exposure gains?             → none
                  streaming ingest owns gains?   → streaming_rgb | streaming_luma
                  deferred device + gains?       → deferred_device
                  otherwise                      → host_baked
  epilogue_mode : OpenFocus base/sharpen plan?   → device | host
```

Every route is observable: `MultiFocusFusion.fuse()` stores the `ExecutionRoute`
in `fusion.last_route` and emits `log_action('fusion.route', ...)`, so
`device_fallback_reason` always explains a `classical_opencl` → `classical_cpu`
demotion.

## Non-Negotiable Invariants for Agents

- **Channel order (`reverse_rgb` / `bgr_rev`)** — direct-RGB TIFF mmap frames are
  uploaded without host RGB→BGR copies; always use `PreparedUpload` /
  `PreparedDepthUpload` and `GpuPostChain.ingest_and_capture_base(...)` so
  exposure gain and base-frame downsampling share one `reverse_rgb` flag.
- **Direct-RGB TIFF invalidation** — any geometric mutation (`transform_frame`)
  must clear `_direct_tiff_hint` / `_rgb_tiff_offset` / `_rgb_tiff_generation`,
  and raw mmap readers must validate via `_direct_tiff_mmap_spec` in
  `core/_fast_header_scan.py`.
- **Streaming fail-closed** — when `device_ingest.is_streaming` is True, never
  fall back silently to host fusion on raw unaligned frames; call
  `require_streaming_device_path`.
- **Background thread context** — worker threads spawned during alignment/fusion
  must inherit both `contextvars` (e.g. retention flags) and scratch
  directory context (`capture_scratch` / `run_with_scratch`).
- **Non-probing introspection** — `inspect_backends()` must not eagerly import
  `torch` or create OpenCL contexts unless `probe_opencl=True` /
  `probe_neural=True`.
- **Verification contract** — run `python tools/verify.py arch` and
  `tests/test_execution_backend_contracts.py` after any change to routing,
  streaming gates, pixel layout, or backend state.

## Related Documents

- Layer boundaries, import rules, and pipeline data flow:
  [ARCHITECTURE.md](ARCHITECTURE.md).
- Feature-to-file ownership: [FEATURE_MAP.md](FEATURE_MAP.md).
- GPU support scope and OpenCL kernels: [GPU_SUPPORT.md](GPU_SUPPORT.md).
