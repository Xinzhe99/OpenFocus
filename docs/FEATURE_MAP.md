# OpenFocus Repository Feature Map

Authoritative index mapping user-facing OpenFocus capabilities to source entrypoints, CLI / agent-control commands, and primary regression suites.

> Every backticked repository file or directory path in this document (outside fenced code blocks) is checked automatically by `OF-DOCS-001` in `tools/check_arch.py`. Update this map in the same PR when adding, moving, or retiring modules.

> Layer boundaries, import rules, and the pipeline data flow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); execution backend families, streaming gates, and fast-path routing: [docs/EXECUTION_BACKENDS.md](docs/EXECUTION_BACKENDS.md). `widgets/` holds reusable Qt display widgets (overlays, showcases, magnifiers) consumed by controllers and dialogs; each maps under the feature section that owns it.

## 1. Main Workspace, Source Loading & Stack Management

- **Source Modules**: `main.py`, `ui/app_bootstrap.py`, `ui/window_shutdown.py`, `ui/source_preview.py`, `ui/roi_alignment.py`, `controllers/source_manager.py`, `controllers/transform_manager.py`, `core/image_loader.py`, `core/source_frames.py`, `core/_source_frame_exposure.py`, `core/_source_frame_preview.py`, `core/_source_frame_raw.py`, `core/_source_frame_regions.py`, `core/_source_frame_tiff.py`, `core/source_previews.py`, `core/raw_develop.py`, `core/video_import.py`, `ui/image_panels.py`, `ui/menus.py`, `ui/status_bar.py`
- **Agent Control (`ctl`)**: `stack.load`, `stack.frames`, `stack.include`, `stack.clear`
- **Primary Tests**: `tests/test_source_frames.py`, `tests/test_input_formats.py`, `tests/test_frame_list.py`, `tests/test_gui_lifecycle.py`

## 2. Registration, Fusion Algorithms & Neural Runtime

- **Source Modules**: `core/algorithms.py`, `core/registration.py`, `core/_registration_ecc.py`, `core/_registration_homography.py`, `core/_registration_perspective.py`, `core/openfocus_alignment.py`, `core/stack_align_crop.py`, `core/multi_focus_fusion.py`, `core/execution_backends.py`, `core/gpu_runtime.py`, `core/stream_align_fuse.py`, `core/_fast_header_scan.py`, `core/_native.py`, `core/live_preview.py`, `core/background_fill.py`, `core/workers.py`, `controllers/render_manager.py`, `fusion_methods/openfocus_a.py`, `fusion_methods/openfocus_ab.py`, `fusion_methods/openfocus_bc.py`, `fusion_methods/openfocus_depth.py`, `fusion_methods/dct.py`, `fusion_methods/dtcwt.py`, `fusion_methods/gff.py`, `fusion_methods/gfg_fgf.py`, `fusion_methods/neural_common.py`, `fusion_methods/neural_runtime.py`, `fusion_methods/inference_client.py`, `fusion_methods/stackmff_v1.py`, `fusion_methods/stackmff_v2.py`, `fusion_methods/stackmff_v2_tiled.py`, `fusion_methods/stackmffv3.py`, `fusion_methods/stackmffv4.py`, `fusion_methods/_cpu_common.py`, `fusion_methods/_cpp_tiff_ring.py`, `fusion_methods/_dct_kernels.py`, `fusion_methods/_depth_kernel.py`, `fusion_methods/_dtcwt_kernels.py`, `fusion_methods/_dtcwt_native.py`, `fusion_methods/_dtcwt_transform.py`, `fusion_methods/_frame_prefetch.py`, `fusion_methods/_gff_kernels.py`, `fusion_methods/_gfg_kernels.py`, `fusion_methods/_gpu_ingest_helper.py`, `fusion_methods/_neural_sessions.py`, `fusion_methods/_neural_state.py`, `fusion_methods/_openfocus_axes.py`, `fusion_methods/_openfocus_depth_rows.py`, `fusion_methods/_openfocus_execution.py`, `fusion_methods/_openfocus_gpu.py`, `fusion_methods/_openfocus_gpu_a.py`, `fusion_methods/_openfocus_gpu_base.py`, `fusion_methods/_openfocus_gpu_c.py`, `fusion_methods/_openfocus_gpu_dct.py`, `fusion_methods/_openfocus_gpu_dispatch.py`, `fusion_methods/_openfocus_gpu_dtcwt.py`, `fusion_methods/_openfocus_gpu_gff.py`, `fusion_methods/_openfocus_gpu_gfg.py`, `fusion_methods/_openfocus_gpu_lanczos.py`, `fusion_methods/_openfocus_gpu_post.py`, `fusion_methods/_openfocus_gpu_preview.py`, `fusion_methods/_openfocus_kernels.py`, `fusion_methods/_openfocus_pixels.py`, `fusion_methods/_openfocus_pyramid.py`, `fusion_methods/_openfocus_resample.py`, `fusion_methods/_pinned_host.py`, `fusion_methods/_stackmff_kernels.py`, `fusion_methods/_stackmff_v4_sparse.py`, `cpp/openfocus_ab.cpp`, `cpp/openfocus_ab_internal.hpp`, `cpp/openfocus_b_depth.cpp`, `cpp/openfocus_a_weber.cpp`, `cpp/openfocus_c.cpp`, `cpp/openfocus_c_internal.hpp`, `cpp/openfocus_c_fuse.cpp`, `cpp/openfocus_pipeline.cpp`, `cpp/pipeline_ring.cpp`, `cpp/io_kernels.cpp`, `cpp/lanczos_warp.cpp`, `cpp/alignment_kernels.cpp`, `cpp/ecc_solver.cpp`, `cpp/background_area.cpp`, `cpp/bayer_ahd.cpp`, `cpp/raw_kernels.cpp`, `cpp/sensor_cleanup.cpp`, `cpp/misc_kernels.cpp`, `cpp/dtcwt_kernels.cpp`, `cpp/gff_kernels.cpp`, `cpp/gfg_kernels.cpp`, `cpp/gpu_opencl_runtime.hpp`, `cpp/gpu_opencl_runtime.cpp`, `cpp/live_preview_kernels.cpp`, `cpp/fused_saliency_simd.cpp`, `cpp/simd_avx2_common.hpp`, `cpp/simd_avx2_align.cpp`, `cpp/simd_avx2_filters.cpp`, `cpp/simd_avx2_fusion.cpp`, `cpp/simd_avx2_pyramid.cpp`, `cpp/simd_avx2_warp_ecc.cpp`, `cpp/simd_avx512.cpp`, `cpp/simd_neon.cpp`, `cpp/weber_avx2.cpp`, `cpp/bayer_ahd_avx2.cpp`, `cpp/thread_pool.hpp`, `cpp/thread_scratch.hpp`, `cpp/module.cpp`, `cpp/module_bindings.hpp`, `cpp/module_alignment_py.cpp`, `cpp/module_fusion_py.cpp`, `cpp/module_pipeline_py.cpp`, `cpp/module_misc_py.cpp`, `cpp/gpu_opencl_runtime_py.hpp`, `cpp/gpu_opencl_runtime_py.cpp`, `cpp/io_kernels_py.cpp`, `cpp/openfocus_a_weber_py.cpp`, `cpp/dtcwt_kernels_py.cpp`, `cpp/gff_kernels_py.cpp`, `cpp/gfg_kernels_py.cpp`, `cpp/live_preview_kernels_py.cpp`, `cpp/fused_saliency_simd_py.cpp`, `core/models/stackmff_v4/network.py`, `core/inference_worker.py`, `utils/sensor_cleanup.py`
- **Agent Control (`ctl`)**: `method.set`, `method.parameters`, `align.set`, `render.start`, `render.cancel`, `render.state`
- **Primary Tests**: `tests/test_algorithms.py`, `tests/test_fusion_methods.py`, `tests/test_stackmffv4.py`, `tests/test_sensor_cleanup.py`, `tests/test_execution_backend_contracts.py`, `tests/test_cpp_gpu_runtime.py`

## 3. Outputs, Export, Projects, Recovery & Annotations

- **Source Modules**: `ui/project_session.py`, `controllers/output_manager.py`, `controllers/export_manager.py`, `controllers/label_manager.py`, `utils/image_utils.py`, `utils/project_file.py`, `utils/recovery.py`, `utils/scalebar.py`, `utils/watermark.py`, `core/psd_export.py`, `core/ome_tiff.py`, `core/stack_video_export.py`, `dialogs/stack_video_export.py`, `dialogs/scalebar.py`, `dialogs/watermark.py`, `widgets/magnifier_label.py`, `dialogs/roi.py`
- **Agent Control (`ctl`)**: `output.list`, `output.select`, `output.export`, `project.save`, `project.open`
- **Primary Tests**: `tests/test_atomic_image_export.py`, `tests/test_stack_video_export.py`, `tests/test_workflow_project_contract.py`, `tests/test_labels.py`, `tests/test_watermark.py`

## 4. Interactive Tools (Retouch, Compare, Live Preview, Depth/3D, Mosaic, Dust Map)

- **Source Modules**: `ui/wipe_compare.py`, `widgets/wipe_compare.py`, `widgets/_canvas_pyramid.py`, `widgets/compare_canvas.py`, `ui/tool_dialogs.py`, `core/canvas_engine.py`, `cpp/canvas_engine.cpp`, `cpp/canvas_engine_py.cpp`, `dialogs/retouch.py`, `dialogs/_retouch_widgets.py`, `dialogs/_retouch_workers.py`, `dialogs/retouch_export.py`, `utils/retouch.py`, `utils/_retouch_canvas.py`, `dialogs/compare.py`, `ui/compare_worker.py`, `dialogs/live_preview.py`, `core/fusion_live_preview.py`, `dialogs/depthmap.py`, `dialogs/_depthmap_workers.py`, `dialogs/_depthmap_widgets.py`, `dialogs/_depthmap_calibration.py`, `dialogs/_depthmap_export.py`, `dialogs/depth_measurement.py`, `core/depth_map.py`, `core/depth_measurement.py`, `core/html_3d_export.py`, `core/stereo_3d_export.py`, `dialogs/mosaic.py`, `dialogs/mosaic_control_points.py`, `utils/dust_map.py`
- **Agent Control (`ctl`)**: `dialog.open`, `dialog.list`, `dialog.close`
- **Primary Tests**: `tests/test_canvas_engine.py`, `tests/test_canvas_ui_wiring.py`, `tests/test_canvas_main_and_compare.py`, `tests/test_wipe_compare.py`, `tests/test_retouch.py`, `tests/test_compare_dialog.py`, `tests/test_depth_dialog.py`, `tests/test_depth_map.py`, `tests/test_flat_field_workflow.py`, `tests/test_3d_stereo_and_html_export.py`

## 5. Batch Processing, Render Queue, Recipes & Watch Folder

- **Source Modules**: `ui/queue_batch_bridge.py`, `controllers/batch_manager.py`, `dialogs/batch.py`, `dialogs/batch_converter.py`, `dialogs/render_queue.py`, `dialogs/render_substacks.py`, `dialogs/watch_folder.py`, `core/batch_converter.py`, `core/render_queue.py`, `ui/render_queue_manager.py`, `core/recipes.py`, `core/watch_folder.py`, `ui/watch_folder_engine.py`, `core/capture_review.py`, `ui/capture_review.py`, `core/filename_template.py`
- **CLI Subcommands**: `recipe create`, `recipe run`, `retouch replay`
- **Agent Control (`ctl`)**: `batch.state`, `batch.cancel`
- **Primary Tests**: `tests/test_batch_export_contract.py`, `tests/test_batch_video.py`, `tests/test_batch_video_formats.py`, `tests/test_batch_converter.py`, `tests/test_watch_folder_and_templates.py`, `tests/test_substacks_and_stack_outputs.py`

## 6. Community Gallery, Account, Feedback & Self-Update

- **Source Modules**: `ui/account_bridge.py`, `ui/update_ui.py`, `controllers/gallery_controller.py`, `controllers/update_manager.py`, `dialogs/gallery_hub.py`, `dialogs/_gallery_common.py`, `dialogs/_gallery_media.py`, `dialogs/_gallery_workers.py`, `dialogs/_gallery_companions.py`, `dialogs/_gallery_detail.py`, `dialogs/_gallery_publish.py`, `widgets/gallery_showcase.py`, `widgets/danmaku_overlay.py`, `dialogs/account.py`, `dialogs/account_center.py`, `dialogs/feedback.py`, `core/gallery_cache.py`, `core/gallery_state.py`, `ui/gallery_state_store.py`, `ui/community_icons.py`, `ui/desktop_access.py`, `utils/gallery_client.py`, `utils/account_client.py`, `utils/updater.py`, `utils/self_update.py`
- **Primary Tests**: `tests/test_gallery_hub_dialog.py`, `tests/test_gallery_cache.py`, `tests/test_account_center_dialog.py`, `tests/test_required_account.py`, `tests/test_updater.py`

## 7. Desktop UI Shell, Design Tokens, Themes, i18n & Context Help

- **Source Modules**: `ui/_main_hooks.py`, `ui/workspace_appearance.py`, `ui/app.py`, `ui/qt_runtime.py`, `ui/ui_utils.py`, `ui/file_dialogs.py`, `ui/file_manager.py`, `ui/output_share.py`, `ui/frame_pixels.py`, `ui/display_profiles.py`, `ui/qt_color_management.py`, `ui/qt_image_utils.py`, `ui/project_dialogs.py`, `ui/source_preview_workers.py`, `ui/usage_analytics.py`, `ui/workers/`, `ui/styles.py`, `utils/design_tokens.py`, `ui/_qt_builders.py`, `ui/native_titlebar.py`, `ui/utility_pills.py`, `ui/right_panel.py`, `ui/context_help.py`, `ui/algorithm_parameters.py`, `ui/onboarding_tour.py`, `locales/__init__.py`, `locales/context_help_i18n.py`, `dialogs/settings.py`, `dialogs/advanced_settings.py`
- **Agent Control (`ctl`)**: `ui.actions`, `ui.trigger`, `ui.tree`, `ui.click`, `ui.grab`
- **Primary Tests**: `tests/test_ui_themes.py`, `tests/test_context_help.py`, `tests/test_locale_duplicate_keys.py`, `tests/test_i18n_placeholders.py`

## 8. Headless CLI, Native C ABI, PyPI Distribution & Agent Control Channel

- **Source Modules**: `core/cli.py`, `core/_render_runner.py`, `core/_runtime_hooks.py`, `ui/control/server.py`, `ui/control/_workflow_handlers.py`, `ui/control/_ui_handlers.py`, `ui/control/_helpers.py`, `ui/control/color_dialogs.py`, `core/control/client.py`, `core/control/protocol.py`, `core/resource_policy.py`, `utils/app_paths.py`, `utils/_ini_settings.py`, `cpp/native_cli_main.cpp`, `cpp/native_ecc_align.hpp`, `cpp/native_ecc_align.cpp`, `cpp/native_exposure.hpp`, `cpp/native_exposure.cpp`, `cpp/native_openfocus_align.hpp`, `cpp/native_openfocus_align.cpp`, `cpp/native_tiff_io.hpp`, `cpp/native_tiff_io.cpp`, `cpp/openfocus_c_api.h`, `cpp/openfocus_c_api_internal.hpp`, `cpp/openfocus_c_api.cpp`, `cpp/openfocus_c_api_canvas.cpp`, `pyproject.toml`
- **CLI Subcommands**: default fusion CLI, `version`, `describe`, `gui`, `ctl`, `recipe`, `retouch`, standalone `openfocus-native` (`info`, `fuse`)
- **Primary Tests**: `tests/test_cli.py`, `tests/test_cli_fusion_color.py`, `tests/test_control_channel.py`, `tests/test_native_cli.py`, `tests/test_c_api.py`, `tests/test_packaging_contract.py`

## 9. Verification, Guardrails & Developer Tooling

- **Tooling & Workflows**: `tools/verify.py`, `tools/check_arch.py`, `tools/arch_baseline.json`, `tools/verify_manuals.py`, `tools/ui_audit.py`, `tools/parallel_tests.py`, `.github/workflows/pr-checks.yml`
- **Primary Tests**: `tests/test_architecture.py`, `tests/test_verify_cli.py`, `tests/test_arch_weeds_cleanup.py`

## How to Keep This Map Accurate

- `tools/check_arch.py` (`OF-DOCS-001`) scans inline backtick path tokens here and fails CI if any listed file or directory is missing.
- Keep entries focused on OpenFocus modules, specs (`docs/AGENT_CONTROL_SPEC.md`, `docs/PERFORMANCE.md`), and real test files.
