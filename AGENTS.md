# OpenFocus Agent & Contributor Guide

## Repository map and deterministic verification

- **Codebase map**: Read [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md) first (paths checked mechanically by `OF-DOCS-001`), along with [CONTRIBUTING.md](CONTRIBUTING.md), [docs/AGENT_CONTROL_SPEC.md](docs/AGENT_CONTROL_SPEC.md), [docs/UI_UX_GUIDELINES.md](docs/UI_UX_GUIDELINES.md), and [LESSONS.md](LESSONS.md).
- **Automated guardrails**: Layer boundaries (`OF-ARCH-001`/`002`), Unicode disk I/O (`OF-IO-001`), theme token discipline (`OF-UI-001`), concurrency (`OF-CONC-001`), and doc path links (`OF-DOCS-001`) are enforced by `tools/check_arch.py` (with ratchet-only `tools/arch_baseline.json`); `ruff` lint and `mypy` type-check rules are configured in `pyproject.toml` and run alongside `check_arch.py` by `tools/verify.py` and CI.
- **Verification CLI**: Prefer `python tools/verify.py <arch|fast|headless|gui|full>` (supports `--changed`, `--paths`, `--screenshots`, `--json`); it isolates `OPENFOCUS_DATA_DIR`, logs, caches, and temp directories automatically.

## Public project materials

Keep public project materials focused on OpenFocus behavior and documented open-source dependencies. Do not name or compare proprietary competing focus stacking products, or describe investigations of proprietary implementations. Apply this rule to source code, comments, documentation, tests, fixture names, commit messages, pull requests, issues, releases, and all other public project materials.

## GitHub closeout & PR workflow

- Run focused local tests (`tools/verify.py fast --changed` / targeted `pytest`) before pushing; merge using GitHub's required `PR static checks` (track checks in the background while continuing independent work).
- After verification, merge completed PRs (or close superseded ones with reason), close resolved issues linked to the fix, and delete temporary remote branches promptly while keeping branches/issues open if work still depends on them.
- Batch & end-of-day closeout: when the maintainer confirms the day's PRs are handled, run `gh workflow run tests.yml --ref main -f run_suite=true` (release workflow runs the full matrix against the exact release commit), investigate failures across platforms, verify fixes locally, and rerun the matrix on the corrected `main` when needed. Remove surplus local/remote branches, work open PR/issue queues to zero (recording any unresolved item and its blocker), archive needed review artifacts, and remove leftover temp dirs/worktrees.

## New feature performance

Deeply optimize every new feature, including work in progress. Profile the normal user workflow with representative inputs and realistic large/long-running workloads; optimize dominant latency, throughput, and resource stages while keeping interaction responsive and bounding the working set. Verify correctness after tuning, compare results with the same workload, and record end-to-end time, peak RAM, and any material scratch I/O (plus peak device memory and actual backend for accelerated workloads). Include the workload, results, and material tradeoffs in the PR verification.

## Temporary workspace

- Put task scripts, screenshots, fixtures, and outputs under `.tmp/` and temporary Git worktrees under `.tmp/worktrees/`; use OpenFocus's configured scratch directory for runtime files. Keep the system drive, drive root, workspace parent, and OS user profile/temp dirs (`%LOCALAPPDATA%`, `%APPDATA%`, `%TEMP%`, and equivalent user caches) clear of temporary files, preview profiles, inference packs, build outputs, and tool caches.
- When running tests/builds/packaging outside `tools/verify.py`, redirect `TMPDIR`, `TEMP`, `TMP`, `OPENFOCUS_DATA_DIR`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `PYINSTALLER_CONFIG_DIR`, and `CONDA_PKGS_DIRS` under `.tmp/` or a non-system workspace cache, and create virtual/Conda envs on the same non-system workspace volume. On completion, archive recovery artifacts, clean temp files/profiles/packs, and use `git worktree remove` to retire temporary worktrees after preserving any local changes.

## Desktop UI visual consistency

Keep desktop UI controls, overlays, and status badges visually restrained and consistent with OpenFocus's primary blue accent and neutral surface, border, and text tokens across Light, Dark, and Neutral Gray themes:
- Do not use high-saturation orange, amber, or yellow fills, borders, or pills on normal buttons, toggles, canvas selection overlays, non-critical status states (paused/cancelled), or chart indicators; reserve `warning` and `danger` colors strictly for destructive actions, blocking errors, or explicit failure states.
- Reuse standard shared styles (`ui/styles.py`, `panelToggle`, `secondaryButton`, and `utils/design_tokens.py`) rather than ad-hoc per-control accent colors.
- Never add static inline explanatory subtitles, helper paragraphs, or footnote captions under checkboxes, inputs, or sections. Put concise explanations in tooltips (`setToolTip`) and interactive context help (`register_help_target` in `ui/context_help.py` and bilingual entries in `locales/context_help_i18n.py` for `?` beacon / `H`), keeping inline muted labels strictly for live dynamic state (resolved filename previews, tiling/cache readouts, or contextual warnings/errors).
