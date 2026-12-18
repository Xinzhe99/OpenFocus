# OpenFocus Agent & Contributor Guide

See [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md), [docs/EXECUTION_BACKENDS.md](docs/EXECUTION_BACKENDS.md) and [CONTRIBUTING.md](CONTRIBUTING.md); run `python tools/verify.py arch` (plus `fast --changed` / targeted `pytest`) before pushing.

## Public materials & workflow

- **Public neutrality**: Keep all public materials (code, comments, docs, tests, fixtures, commits, PRs, issues, releases) focused on OpenFocus and open-source dependencies. Never name or compare proprietary competing focus-stacking products or describe investigations of them.
- **Performance**: Profile every new feature (incl. WIP) on representative and large workloads; optimize dominant latency/throughput/memory stages while bounding working set; re-verify correctness and report workload, time, peak RAM, scratch I/O (and GPU memory/backend), and tradeoffs in PR verification.
- **PR & closeout**: Merge on green `PR static checks`, close linked issues, delete surplus branches/worktrees; on end-of-day closeout run `gh workflow run tests.yml --ref main -f run_suite=true` and clear PR/issue queues.
- **Temporary workspace**: Never write temporary files or caches to the system
  drive (`C:` on Windows). This includes build and test output, generated
  fixtures, logs, and application scratch files. Redirect `TEMP`, `TMP`,
  `TMPDIR`, `OPENFOCUS_DATA_DIR`, `OPENFOCUS_LOG_DIR`, and tool caches to a
  task directory under the checkout's ignored `.tmp/` on a non-system drive
  before running tools. Use non-system storage for application scratch and
  clean up temporary files on completion. Put temporary Git worktrees for any
  purpose in `.tmp/worktrees/` on the checkout's drive. Before `git worktree add`,
  resolve the destination and verify that it is on that non-system drive.
  On Windows, check the drive against `%SystemDrive%`.

## UI & engineering heuristics

- Use OpenFocus's primary blue accent and neutral tokens across Light/Dark/Neutral Gray themes (warning/danger strictly for destructive actions or explicit errors).
- Never add static inline explanatory subtitles, helper paragraphs, or footnotes under controls; use `setToolTip` + `register_help_target` (`locales/context_help_i18n.py`) and reserve inline muted labels for live dynamic state.
- Separate observations from root causes, preserve diagnostics, and verify the real user path (rendered GUI, accelerator execution/fallback, race/cancel boundaries).
- Tie async callbacks and timers to owner/state lifetime, ignore stale completions, and enforce feature/access gates consistently across GUI, batch, and control channel.
- **Cross-feature integration**: Never add or modify a feature in isolation—audit and update every connected workflow and surface (live preview, wipe/method compare, ROI, crop-only, project save/restore, undo/redo, render queue, batch, watch folder, retouch, CLI, control channel, settings reset/profiles, and all locales) so state and behavior stay consistent end-to-end.
- Land focused behavioral diffs onto `main` with zero unrelated formatting or line-ending churn.
