# Contributing to OpenFocus

OpenFocus is driven by explicit metadata descriptors in `core/algorithms.py`, checked alongside layer, I/O, theme, concurrency, logging, and control-surface invariants by `python tools/verify.py arch`.

Every merged external contribution (code, bug reports, reproduction stacks, usability feedback) is recorded in `CONTRIBUTORS.md` with merge date, affected areas, and PR number.

## Architecture & algorithm extensibility

- **Single source of truth**: Register every fusion or registration algorithm in `core/algorithms.py` (`FusionAlgorithm`, `RegistrationAlgorithm`, `ParameterSpec`, `DepthSpec`) using lazy `module:callable` entrypoints. Main rendering, batch, comparison, CLI, settings, projects, export names, and parameter editors consume descriptors directly—never add consumer algorithm-ID branches.
- **Headless boundaries**: Keep `core/algorithms.py`, `core/control/protocol.py`, and `utils/app_paths.py` stdlib-only, and keep `fusion_methods/` free of PyQt/desktop UI imports. Use lazy exports in `core/` and `utils/` so importing metadata or paths never initializes Qt, imports `torch`/`numpy`, or mutates process exception hooks.
- **Numerical & streaming contracts**: Reuse shared OpenFocus frame-loading/conversion helpers and keep fusion working outputs in the float32 `0–255` domain (never clip to `uint8` inside a backend; shared boundaries restore 16-bit output). Depth runners return raw frame indices (`0..N-1`); `compute_focus_index` normalizes. Declare `streaming_sources=True` only when the runner resolves `SourceFrame`/`ProcessedFrame` descriptors on demand via `core.source_frames` with bounded working set. Supply `resource_estimator`, `roi` (only when halo/grid is proven, never guessed), `environment`, `tile_decider`, or specialized `tile_runner`/`depth_planner` hooks as needed on the descriptor.
- **Registration descriptors**: Atomic methods take `(registration, images, thread_count=..., should_cancel=..., **parameters)` and raise `core.registration.RegistrationCancelled`; composite methods declare `steps=(...)`. Preserve every atomic ID and parameter in cache/provenance identity.
- **Translations, persistence & packaging**: Add all new algorithm, parameter, hint, and choice keys across all 12 locale packs in `locales/` (verified mechanically by `OF-I18N-001`). Use `fusion_parameters_for` / `set_fusion_parameters` and `registration_parameters_for` / `set_registration_parameters` on the main window rather than ad-hoc scalars. Packaging hooks (`hooks/hook-core.algorithms.py`, `hooks/hook-utils.py`, `docs/BUILD_COMMANDS.md`) collect registered entrypoints and lazy utils automatically; verify frozen builds before release.

## Agent control surface

`core/control/` exposes the local GUI command server (`openfocus/control/1`; contract in [docs/AGENT_CONTROL_SPEC.md](docs/AGENT_CONTROL_SPEC.md), playbook in [skills/openfocus-control/SKILL.md](skills/openfocus-control/SKILL.md)):

- Keep every new user-visible control reachable via a language-neutral `controlId` dynamic property (or `objectName` when not stylesheet-owned) and store menu actions in `window.ui_objs[key]`.
- Use `utils.file_dialogs.FileDialog` for all file/folder pickers so the control channel can address them cleanly (`dialog.file` / `dialog.color`).
- Open managed dialogs modelessly (`dialog.open`), never call `.exec()` inside `_cmd_*` handlers, return immediately from long operations with pollable state, and factor post-accept dialog work into methods callable from the control channel. Document `ui.click --async` for buttons whose slots run modal dialogs.

## Workers, logging & profiling

- Controllers snapshot UI state before launching workers; workers never touch live widgets, preserve cooperative cancellation and heavy-job leases, and never publish partial outputs after cancel.
- Use `get_logger(__name__)`, `log_operation(...)`, and `log_debug("event_name", **facts)` from `utils/logging_setup.py` (never log raw image arrays or per-pixel ticks; keep `logger.exception()` inside `except` blocks).
- Instrument significant processing stages with `utils.performance_profile.current().stage(...)` (see [docs/PERFORMANCE.md](docs/PERFORMANCE.md)) without altering control flow.

## Testing & localized release notes

- Run `python tools/verify.py arch`, `python tools/verify.py fast --changed`, and `QT_QPA_PLATFORM=offscreen pytest ...` (prefer observable behavioral tests covering cancellation, error paths, Unicode paths, and 16-bit preservation over source-text assertions).
- Before tagging stable/beta releases, update `CHANGELOG.md` and add concise user-facing summaries in all 12 languages to `utils/release_notes.py` (see [docs/BUILD_COMMANDS.md](docs/BUILD_COMMANDS.md)).

## Writing the user manuals

Write the manuals (`docs/USER_MANUAL_*.md`) for a first-time everyday user, not for a specialist: lead with what to do, in short everyday sentences, and explain a technical term once in plain words where it first appears (for example alignment = lining the photos up). Keep formulas, paper details, and deep parameter/edge-case discussion in clearly marked advanced sections or the appendices, so a new user can finish a first result by following the quick-start steps alone. Keep all 12 languages' quick-start sections and Chapter 1 introductions plain and in sync, with the English and Chinese manuals as the full reference. Guarded by `tests/test_manual_plain_language.py` and `python tools/verify_manuals.py`.
