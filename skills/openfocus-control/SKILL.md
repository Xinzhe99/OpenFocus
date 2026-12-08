---
name: openfocus-control
description: Operate the live OpenFocus desktop GUI as a user would. Use for loading focus stacks, fusing, comparing methods, retouching, batch jobs, exports, screenshots and any menu action, including dialogs and file pickers. Prefer this over guessing CLI flags when the task needs the running application.
allowed-tools: Read, Grep, Glob, Bash(openfocus *), Bash(python main.py *), Bash(python -c *), Bash(python tools/agent_gui_smoke.py *), Bash(python tools/agent_action_sweep.py *)
---

# OpenFocus GUI control

Drive a running `OpenFocus` window over its local Qt control channel (`openfocus/control/1`; full command/error contract in `docs/AGENT_CONTROL_SPEC.md` and `core/control/protocol.py`). Every command runs on the GUI thread through the same controllers and widgets a user interacts with.

## 1. Connect & orient

```bash
openfocus gui                     # launch desktop app (checkout: python main.py)
openfocus ctl ping --pretty       # verify connection (or --launch if none running)
openfocus ctl ui.context          # level (main/dialog/popup/modal), focus, roots
openfocus ctl app.state           # stack, method, render, outputs, dialogs
```

The headless PyPI wheel needs `pip install PyQt6` to run `openfocus ctl` against a desktop window. Keep one agent per window; never connect to a window you did not start unless asked. Call `ui.context` before acting and after dialog transitions; inspect `app.info` for methods/commands.

## 2. Address & drive widgets

Discover paths with `ui.tree --window main --depth 3` or `ui.find --window <root> --control-id <id>` (`--object-name`, `--class`, `--text`) and copy returned paths verbatim (`main/...`, `dialog[0]/...`, `popup[0]/...`). Prefer language-neutral `controlId`/`objectName` over localized text; re-query `ui.find` after tree changes.

- **Semantic controls**: `ui.click`, `ui.set` (combos, checkboxes, spins, sliders, edits, 0-based tabs, lists), `ui.focus`, `ui.trigger --key <action>` (`ui.actions`), `ui.menu` (`popup[N]`).
- **Input & proof**: `ui.mouse` (widget-relative `click`/`right_click`/`drag`/`wheel`), `ui.key`, `ui.type --text ... --submit`, and `ui.grab --output <png>` (captures the Qt surface).
- **Modal clicks**: Pass `--async` to `ui.click` when a button opens a modal dialog, then poll `ui.context`/`dialog.list`. For context menus, `right_click` then poll `ui.context` for `popup[N]` and call `ui.menu`.

## 3. Core workflow

```bash
openfocus ctl stack.load --folder 'F:/stacks/session'   # add --linear-raw for linear RAW
# poll stack.frames until load.finished for load_id
openfocus ctl method.set --id openfocus_b
openfocus ctl align.set --id ecc
openfocus ctl option.set --name resource_preference --value balanced
openfocus ctl option.set --name sharpen_output --value true  # sharpen_strength: 0..200
openfocus ctl render.start --wait --timeout 300
openfocus ctl output.list
openfocus ctl output.export --path 'F:/out/result.tif' --index 0
```

- **Settings & profiling**: Open `dialog.open --name settings` (`advanced_settings_tabs`: 0 General, 1 Fusion, 2 Registration, 3 Startup & updates; experimental DCT/AI require `chk_experimental_features`). Profile a render via `option.set --name profile_performance --value true` (+ optional `debug_logging`), then read `render.result`.
- **Projects & batch**: `project.save`/`project.open` (`force=true` only to discard unsaved edits); `dialog.open --name batch --args-json ...`, accept, poll `batch.state`.
- **Managed dialogs** (`dialog.open --name <name>`) include `settings`, `batch`, `compare`, `depth`, `feedback`, `scalebar`, `watermark`, `converter`, `retouch`, `welcome`, `method_help`, `registration_help`, `environment`, `contact`, and `mosaic`. Opening `mosaic` requires experimental features. `dust` remains disabled.
- **File & color pickers**: Wait for `QFileDialog` in `dialog.list`, then answer with `dialog.file --path ...` (or `--cancel`; pick `fileTypeCombo` first for layered TIFF saves). Use `dialog.color --color '#336699'` for color pickers.

## 4. Async, safety & CI

- Long jobs return immediately; poll `render.state` / `batch.state` / `dialog.list` (`busy`). Cancel via `render.cancel` or `batch.cancel`—never kill the process.
- Treat `app.quit` (`--force`), `action_install_update`, update checks, and opening OS folders as destructive/external; confirm unless explicitly requested, and never leak `control.json` tokens.
- Isolate CI/automated runs with `OPENFOCUS_CONTROL_FILE`, `OPENFOCUS_INSTANCE_NAME`, and `OPENFOCUS_DATA_DIR`. Smoke tools: `python tools/agent_gui_smoke.py --launch --quit`, `python tools/agent_action_sweep.py --launch --quit` (reuse `core.control.client.Session` in Python scripts).
