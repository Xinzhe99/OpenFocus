# OpenFocus Architecture

One-page map of the layers, import boundaries, pipeline data flow, and the
static guardrails that enforce them. Feature-to-file ownership lives in
[FEATURE_MAP.md](FEATURE_MAP.md); rule texts and fix guidance live in
`tools/check_arch.py`. Execution backend families, streaming gates, and
fast-path routing: [EXECUTION_BACKENDS.md](EXECUTION_BACKENDS.md).

## Layers and import boundaries

| Layer | Packages | Role |
|---|---|---|
| Root | `main.py`, `constants.py`, `build_identity.py` | Desktop entry point and global constants |
| Desktop UI | `ui/`, `dialogs/`, `widgets/`, `controllers/` | Qt panels, modals, reusable widgets, window managers |
| Headless core | `core/`, `utils/`, `locales/` | Decoding, registration, fusion, export, CLI, control channel, i18n |
| Algorithms | `fusion_methods/` (with `core/models/`) | Fusion, depth, and neural kernels consumed headless |

Enforced by `tools/check_arch.py` (production scope = the four layers above
plus `main.py`, `constants.py`, `build_identity.py`; tests are exempt):

- **Headless discipline (OF-ARCH-001/002)** — `fusion_methods/` ships in the
  headless PyPI wheel: no PyQt6/PySide6 or desktop-UI imports
  (`fusion_qt` rule); `core/`, `utils/`, `locales/` never import `ui/`,
  `dialogs/`, `widgets/`, `controllers/` (`headless_qt_desktop_imports`
  baseline). Imports flow desktop → headless only.
- **Stdlib-only leaves (OF-ARCH-003)** — `core/algorithms.py`,
  `core/control/protocol.py`, and `utils/app_paths.py` import stdlib only, so
  CLI and agent-control consumers load them without Qt, NumPy, OpenCV, or
  torch.
- **FileDialog wrapper (OF-IO-001)** — file pickers go through
  `ui/file_dialogs.py` (allowlisted: `ui/ui_utils.py`,
  `ui/control/server.py`, `ui/control/_ui_handlers.py`, `ui/control/_helpers.py`)
  so the agent control channel and cross-platform pickers behave consistently.
- **Line budgets (OF-ARCH-004 & OF-CPP-002)** — `tools/arch_baseline.json`
  `file_line_budgets` (Python default 1500) and `cpp_file_line_budgets` (`cpp/`
  default 2000) anchor per-file line ceilings. Existing budgets ratchet down
  only; a fresh anchor may only seed at or below the default ceiling, so
  registering or splitting a file never loosens the map
  (`check_arch.py --check-baseline-ratchet` compares against the base commit).

## Pipeline data flow

1. **Ingest** — source paths → `core/image_loader.py` and
   `core/source_frames.py` decode (RAW, TIFF/DNG, PNG, JPEG; video via
   `core/video_import.py`) with previews and the frame cache →
   `controllers/source_manager.py` builds the stack list and load workers.
2. **Registration** — `core/registration.py` (homography, ECC, perspective;
   deferred plans in `core/_alignment_*`) computes transforms against a base
   frame.
3. **Fusion** — `core/multi_focus_fusion.py` dispatches `fusion_methods/`
   (OpenFocus A/B/C, StackMFF V1–V4 via `fusion_methods/neural_runtime.py`,
   guided filter, GFG-FGF, DCT, DTCWT; GPU kernels in
   `fusion_methods/_openfocus_gpu*`), with `core/background_fill.py` for
   auto-background.
4. **Render orchestration** — `controllers/render_manager.py` runs one job
   (optionally in `core/render_process.py`), streaming progressive results
   through `core/live_preview.py` + `dialogs/live_preview.py`; wipe and method
   compare live in `dialogs/compare.py`.
5. **Output** — `controllers/output_manager.py` and
   `controllers/export_manager.py` write through `utils/image_utils.py`
   (TIFF/PNG/JPEG/WebP, OME-TIFF, PSD) plus `core/stack_video_export.py` and
   the 3D/HTML exporters; retouch edits use the `utils/retouch.py` document
   model with the `dialogs/retouch.py` canvas.

**Side channels** — `core/cli.py` reuses stages 1–5 headless;
`core/control/protocol.py`, `ui/control/server.py`, and
`core/control/client.py` expose the same surfaces over the `ctl` socket;
`controllers/batch_manager.py` + `core/watch_folder.py` + `ui/watch_folder_engine.py` drive batch and watch
runs; `core/gallery_state.py`, `ui/gallery_state_store.py`, `core/gallery_cache.py`, and
`utils/gallery_client.py` back the community gallery.

## Verification

`python tools/verify.py arch|fast|headless|gui|full` (add `--changed` to map
changed paths to targeted tests) is the unified gate: whitespace, ruff, mypy,
`tools/check_arch.py` plus the baseline ratchet, manual checks, and static
pytest. Run `tools/check_arch.py` alone for per-rule violations with fix
guidance.
