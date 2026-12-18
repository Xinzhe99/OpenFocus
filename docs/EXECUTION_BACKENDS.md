# OpenFocus Execution Backends

Authoritative map of OpenFocus's three execution backend families, fast-path
decision tree, and invariants for contributors and AI agents.

## Three Execution Backend Families

| Family ID | Target Algorithms | Core Modules | Device / Fallback Rule |
|---|---|---|---|
| `classical_cpu` | OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT | `core/_native.py`, `fusion_methods/_openfocus_execution.py`, `fusion_methods/openfocus_a.py`, `fusion_methods/openfocus_bc.py`, `fusion_methods/openfocus_depth.py`, `fusion_methods/gff.py`, `fusion_methods/gfg_fgf.py`, `fusion_methods/dct.py`, `fusion_methods/dtcwt.py` | Always available; bounded row/band pools and spill-backed scratch. |
| `classical_opencl` | Same 7 classical algorithms when `use_gpu=True` | `core/execution_backends.py`, `fusion_methods/_openfocus_gpu_base.py`, `fusion_methods/_openfocus_gpu_post.py`, `fusion_methods/_openfocus_gpu_lanczos.py`, `fusion_methods/_gpu_ingest_helper.py`, `fusion_methods/_openfocus_gpu.py`, `fusion_methods/_openfocus_gpu_a.py`, `fusion_methods/_openfocus_gpu_c.py`, `fusion_methods/_openfocus_gpu_gff.py`, `fusion_methods/_openfocus_gpu_gfg.py`, `fusion_methods/_openfocus_gpu_dct.py`, `fusion_methods/_openfocus_gpu_dtcwt.py` | Falls back to `classical_cpu` on `GpuError` except streaming ingest, which fails closed (`require_streaming_device_path`) so unaligned raw frames are never silently fused. |
| `neural` | StackMFF V1–V4 | `fusion_methods/_neural_state.py`, `fusion_methods/neural_runtime.py`, `fusion_methods/_neural_sessions.py`, `fusion_methods/inference_client.py`, `core/inference_pack.py`, `core/inference_process.py`, `core/inference_worker.py`, `core/inference_tensorrt.py`, `core/torch_backend.py` | In-process ONNX Runtime plus optional isolated PyTorch/TensorRT worker; VRAM-gated with automatic CPU fallback. |

## Single Sources of Truth & Observability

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
     │    img_resize | small_frame | precision_not_fast | gpu_unavailable |
     │    opencl_init_error (declining falls back to host_baked ingest / host
     │    epilogue, while runtime GpuError falls back to classical_cpu)
     │    Exception: device_ingest.is_streaming → FAIL CLOSED via
     │    require_streaming_device_path (never silently host-fuse raw
     │    unaligned frames)
     └─ otherwise ──────────────────────→ classical_cpu (core/_native.py)

Precision gate: is_fast() → FAST | BIT_EXACT
  (BIT_EXACT disables the resident ingest/epilogue fast path: precision_not_fast)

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
  must inherit both `contextvars` (e.g. `precision_scope(FAST)`) and scratch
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
