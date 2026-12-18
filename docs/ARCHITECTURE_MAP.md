# OpenFocus Architecture Map

Machine-scannable agent map: subsystem owners, layer rules, and automated guardrails.
Prose pipeline walkthrough: [ARCHITECTURE.md](ARCHITECTURE.md) - feature-to-file index: [FEATURE_MAP.md](FEATURE_MAP.md) - rule texts and fix guidance: `tools/check_arch.py`.

## 1. Subsystem owners (single source of truth)

| Subsystem | Owner | Guardrail |
|---|---|---|
| Algorithm & parameter registry (`FusionAlgorithm`, `RegistrationAlgorithm`) | `core/algorithms.py` | OF-ARCH-002, OF-ARCH-003 |
| Image & RAW decode (DNG, TIFF, PNG, JPEG) | `core/image_loader.py` | OF-ARCH-005 |
| Frame resolution & display previews (`resolve_frame`, `ensure_display_preview`) | `core/source_frames.py` | OF-ARCH-006 |
| Memory & budget policy (worker counts, cache caps) | `core/resource_policy.py` | - |
| Disk-backed frame store (blocks, RAM/LRU eviction) | `core/frame_storage.py` | - |
| Filename templates (batch/watch output naming) | `core/filename_template.py` | - |
| Native C++17 kernel registry | `cpp/module.cpp` + `core/_native.py` | - |
| Unicode-safe image I/O (`imread_unicode`, `imwrite_auto`) | `utils/image_utils.py` | OF-ARCH-005 |
| Registration & alignment | `core/registration.py` | - |
| Fusion dispatch | `core/multi_focus_fusion.py` | - |
| Fusion kernels (headless PyPI wheel) | `fusion_methods/` | OF-ARCH-001 |
| Execution backends & route planning (`ExecutionRoute`, `inspect_backends`) | `core/execution_backends.py` | OF-ARCH-001 |
| Single-pass streaming align+fuse gate (`check_streaming_eligibility`) | `core/stream_align_fuse.py` | - |
| Fast header scan & zero-copy TIFF mmap | `core/_fast_header_scan.py` | - |
| Neural inference runtime & shared state | `fusion_methods/_neural_state.py`, `fusion_methods/neural_runtime.py` | OF-ARCH-001 |
| Render orchestration | `controllers/render_manager.py` | - |
| Output listing & export | `controllers/output_manager.py`, `controllers/export_manager.py` | - |
| Live preview engine | `core/live_preview.py` | OF-ARCH-006 |
| Agent control channel | `core/control/protocol.py` (+ `core/control/server.py`, `core/control/client.py`) | OF-CTRL-001 |
| Headless & unified CLI (`fuse`/`batch`/`preview`/`inspect`/`video`/`doctor`/`ctl`) | `core/cli.py` + `core/_cli/` | OF-ARCH-007 |
| i18n tables (12 locales) | `locales/` | OF-UI-002 |
| Theme tokens & styles | `utils/design_tokens.py`, `ui/styles.py` | OF-UI-001 |
| Desktop shell & entry point | `main.py`, `ui/` | OF-CONC-001 |

## 2. Layer dependency rules

Layers, top to bottom: entry (`main.py`) -> desktop (`ui/`, `dialogs/`, `widgets/`, `controllers/`) -> headless (`core/`, `utils/`, `locales/`) -> algorithms (`fusion_methods/`, `core/models/`).

1. Imports flow downward only: desktop may import headless; headless never imports desktop (OF-ARCH-001).
2. `fusion_methods/` ships in the headless PyPI wheel: no PyQt6/PySide6 and no desktop imports (OF-ARCH-001).
3. No top-level import cycles between packages (OF-ARCH-001).
4. Stdlib-only leaves: `core/algorithms.py`, `core/control/protocol.py`, `utils/app_paths.py` (OF-ARCH-003).
5. Product image I/O goes through the `utils/image_utils.py` / `core/image_loader.py` wrappers, never raw `cv2.imread`/`cv2.imwrite` (OF-ARCH-005, OF-IO-001).
6. File pickers go through `utils/file_dialogs.py` (OF-IO-001).
7. Per-file line budgets ratchet monoliths down; brand-new modules cap at 700 lines (OF-ARCH-004, OF-ARCH-007).

## 3. Automated guardrails (OF-ARCH-001..007)

| Rule | Enforces |
|---|---|
| OF-ARCH-001 | `fusion_methods/` headless and Qt-free; headless packages never import desktop; no top-level import cycles |
| OF-ARCH-002 | No hardcoded algorithm-ID comparisons in consumers; capability flags live on descriptors in `core/algorithms.py` |
| OF-ARCH-003 | Stdlib-only leaves: `core/algorithms.py`, `core/control/protocol.py`, `utils/app_paths.py` |
| OF-ARCH-004 | Per-file line budgets in `tools/arch_baseline.json` ratchet monoliths down; default ceiling 1500 lines |
| OF-ARCH-005 | Product code uses Unicode-safe image I/O; direct `cv2.imread`/`cv2.imwrite` outside the wrappers ratchets to zero |
| OF-ARCH-006 | No `with <lock>` block directly wrapping `cv2.imdecode`, `resolve_frame`, or `ensure_display_preview` (parallel decode stays parallel) |
| OF-ARCH-007 | Brand-new Python modules outside `tests/` and `locales/` stay <= 700 lines |

Legacy call sites live in `tools/arch_baseline.json` and may only shrink; a brand-new violation always fails.

## 4. How to verify

```text
python tools/verify.py arch --base origin/main   # gate: whitespace, ruff, mypy, arch rules, baseline ratchet, manuals, static pytest
python tools/check_arch.py                       # per-rule violations with WHY/FIX guidance
python tools/check_arch.py --write-baseline      # re-seed tools/arch_baseline.json (ratchet-only)
```

- `tests/test_architecture.py` and `tests/test_arch_guardrails.py` cover every rule with synthetic AST fixtures.
- Related specs: `docs/FEATURE_MAP.md`, `docs/ARCHITECTURE.md`, `docs/EXECUTION_BACKENDS.md`, `docs/AGENT_CONTROL_SPEC.md`, `docs/ALGORITHM_EXTENSIBILITY_SPEC.md`, `docs/FUSION_METHODS.md`.
