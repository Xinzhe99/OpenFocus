# Agent control surface (GUI + CLI)

Status: implemented. Protocol id `openfocus/control/1`.

## 1. Goal

Let a local agent or script drive **the running OpenFocus GUI** the way a
person does: load a stack, choose a method, render, inspect outputs, open a
dialog, change its controls, export, compare, batch-process and save a
project. The headless CLI remains the path for CI; this channel adds the live
session.

Non-goals: network access, multi-user authentication, remote hosts, a second
fusion engine, or a plugin API. The channel is local IPC only.

## 2. Why an in-process command server

The GUI already owns every capability in its controllers and dialogs. Driving
the widgets through accessibility or synthetic mouse events is slow, depends
on screen layout, and cannot read state reliably. Instead the application
hosts a small command server on a local socket, executed on the GUI thread, so
commands call the same managers the buttons call. A generic UI layer covers
dialogs that have no dedicated command, which is what makes the surface
complete.

```
agent ── openfocus ctl … ──QLocalSocket──▶ ControlServer (GUI thread)
                                             ├─ typed commands → controllers
                                             └─ ui.* → widgets/actions
```

## 3. Lifecycle and discovery

The control channel starts automatically with the desktop application:

```bash
openfocus gui                           # detached
python main.py                          # from a checkout
```

`openfocus gui --control` waits for discovery and prints connection info. The
control channel starts with the workspace, so commands are accepted from the
first launch without an account; an optional sign-in only unlocks account and
community features. A failed readiness wait closes the process started by that
command.

At startup the server writes `<user-data>/control.json`:

```json
{
  "schema": "openfocus/control/1",
  "version": "1.75.0",
  "pid": 12345,
  "socket": "OpenFocus-control-12345",
  "token": "…",
  "started_at": "2026-10-27T12:00:00"
}
```

`openfocus ctl` reads this file, connects to the named socket and sends the
token. A stale file (process gone) is reported as `not_running`; `--launch`
starts a new GUI first. The file is removed on a clean quit.

The socket is per-user local IPC (Windows named pipe, Unix-domain socket).
On Unix, discovery records the absolute path of the default socket so that a
client with a different temporary directory can connect.
Requests without the token are rejected with `unauthorized`. The discovery
file is created with owner-only permissions from the first byte (a restricted
ACL on Windows, mode `0600` elsewhere). On Windows the server also compares
the named-pipe client's computer with `GetComputerNameW` and rejects a remote
or unidentifiable client; `ERROR_PIPE_LOCAL` is treated as local.
On POSIX, a socket-name conflict does not remove the existing endpoint. Choose
another name or manually clean it only after confirming it has no owner.
Unix control socket paths can use up to 106 encoded bytes on Linux and 103 on macOS.
The server normally publishes the owner-only socket with an exclusive hard
link, which requires a filesystem that supports hard links to Unix sockets.
If the requested path fits but the staging path is too long, it binds
directly in a user-owned directory with group and other writes disabled.
On shutdown the server removes its path if it still identifies the socket it
created.

### Native Qt6 frontend opt-in subset

The optional native Qt6 frontend (`openfocus gui --native-gui`) uses the same
discovery file, `openfocus/control/1` JSON framing, token authentication,
request/response ids, and error envelope. Unlike the PyQt desktop it is
opt-in: pass `--control` (default socket `OpenFocus-control-<pid>`) or
`--socket NAME` (also accepted as `--control-socket NAME`) to enable the
server. `OPENFOCUS_CONTROL_FILE` and `OPENFOCUS_DATA_DIR` isolate discovery
files; the discovery file is removed on clean quit. Normal native launches
also implement opt-out single-instance file forwarding over a separate hashed
per-data-directory local server: a second launch sends positional paths as a
bounded JSON line to the running GUI, which opens the stack and raises its
window, then the second process exits 0. `--control` launches never forward
(and may still host the instance server when no normal primary owns it);
`--smoke`, `--shot`, `--help`, `--version`, `--no-single-instance`, and
`OPENFOCUS_NATIVE_GUI_NO_SINGLE_INSTANCE=1` bypass single-instance handling so
control and test runs remain independent.

The native server supports the handshake/status commands `ping`, `app.info`,
`app.state`, `stack.frames`, `render.state`, `output.list`, and `batch.state`,
plus `app.quit` (`{force}`; closes the window after the reply) and the
write/workflow subset `stack.load`, `stack.clear`, `stack.include`,
`method.set`, `method.parameters`, `align.set`, `option.set`, `render.start`,
`render.cancel`, `render.result`, `output.select`, `output.display`,
`output.export`, `output.delete`, `project.save`, `project.open`,
`batch.cancel`, `dialog.list`, `dialog.close`, `ui.actions`, `ui.trigger`,
`ui.tree`, `ui.find`, `ui.context`, `ui.click`, and `ui.set`. `app.info.control.commands` lists only
those supported commands. Native status values map the loaded stack, excluded
frames, selected method/alignment, session render progress/state, retained
fused outputs, and batch activity; `output.list` reports the bounded native
output store and its selected index (each record includes an `id` and the
stored snapshot shape/dtype).

Native `stack.load` accepts `folder` or explicit `files` with `scale:1`,
`append:false`, and `linear_raw:false`; loading runs synchronously on the GUI
thread, increments `load_id`, and reports `finished:true` in `stack.frames`
with `load.error` on a failed path decode while retaining the previous stack.
Native `stack.load` also accepts PNG, JPEG, BMP, and WebP raster stacks (and
mixed TIFF+raster stacks): 8-bit RGB/grayscale frames or exact 16-bit
RGBX64/Grayscale16 (or fully opaque RGBA64) are decoded through Qt
`QImageReader` and installed with the original source paths, without temp TIFF
files; alpha/transparent images, unknown extensions, corrupt images, and
dimension/frame-size mismatches fail with `load.error` while retaining the
previous stack. Format coverage follows the linked Qt runtime's image plugins
(PNG/JPEG/BMP are available in the bundled runtime; WebP and mixed
TIFF+raster decoding require Qt WebP/TIFF plugins and otherwise fail clearly).
Folder loads expand TIFF and raster extensions together in natural order.
Native `project.save` / `project.open` support raster and mixed stacks too:
sources are saved as absolute paths and loaded from absolute or relative
`sources` + `source_folders` (relative entries resolve against the project
directory), while excluded frames, render options, ROI, tone, watermark,
scale-bar, brush, and supported output-label settings are restored; invalid, missing, corrupt, or
unsupported raster projects fail closed with an error and leave the previous
stack intact. Native watermark settings support custom single-mode positions
(normalized custom_x/custom_y in 0..1), optional font_family, and a bounded
EXIF/file macro subset (`{value}`, `{filename}`, `{date}`,
`{date_compact}`, `{time}`, `{time_short}`, `{time_ms}`, `{datetime}`,
`{camera}`, `{lens}`, `{aperture}`, `{shutter}`, `{iso}`, `{focal_length}`,
`{method}`, `{frames}`) supported in single and tiled modes and resolved from
the first included stack frame's TIFF/EXIF tags, filename timestamp subset,
frame count, and fusion method display name;
persisting them in native-gui/annotation QSettings JSON and openfocus_project
settings.watermark. Unsupported scopes, wrong-case token spellings,
out-of-range coordinates, and unknown fields fail closed. Native batch jobs queued from the UI or watch folder use the optional QSettings `native-gui/batch_filename_template` subset (`core/filename_template.py` tokens, sanitization, default empty `<stem>_fused` naming, `_2` collision suffixes); the control channel exposes `batch.state`/`batch.cancel` but no batch-template mutation command, so template changes are performed in the Batch / Watch Queue dialog. Native output and input labels share the bounded EXIF/file macro subset used by
native watermarks (`{value}`, `{filename}`, `{date}`, `{date_compact}`,
`{time}`, `{time_short}`, `{time_ms}`, `{datetime}`, `{camera}`, `{lens}`,
`{aperture}`, `{shutter}`, `{iso}`, `{focal_length}`, `{method}`, `{frames}`),
resolved from the first included stack frame's TIFF/EXIF tags, filename
timestamp, frame count, and fusion method display name; `{value}` keeps label
range semantics (`starting_value + frame_index * interval`, with frame index
for input labels). Supported native output labels persist in project root
`labels` as `{"version":2,"labels_v2":[...]}` with `target:"output"`,
`target_stack:1`, and `range:"All"`, storing raw macro templates unchanged;
input labels serialize `target:"input"`, `target_stack:0`. Unsupported targets,
ranges, per-output IDs, non-empty `frame_ids`, unsupported or wrong-case macro
tokens, unknown fields, and malformed numbers or colors fail closed. Watch-folder scanning accepts TIFF/raster files in natural order,
groups flat files and child stack folders, ignores derived `*_fused` outputs,
settle-time, hidden, temp, and symlink entries, and renders watched raster jobs
through the batch worker.
`stack.include` validates every index before mutation. `method.set` and
`method.parameters` cover native OpenFocus A/B/C (`radius`, `smoothing`,
`feather`); `align.set` covers `none`/`ecc`/`openfocus` without alignment
parameters. `option.set` supports the native render options `base_correct`,
`exposure_match`, `reverse_order`, `sharpen_output`, `sharpen_strength`,
`preview`, and `thread_count`; other option names remain invalid arguments.
`render.start` starts a full native render (no preview, ROI, confirmation
warnings, or storage estimate), `render.cancel` reports `cancelling:false`
when idle, and `render.result` merges completed metadata with the selected
output record. `output.select` changes the current stored output;
`output.display` selects and displays an output and returns `{displayed:true}`;
`output.export` writes the selected or indexed output through the normal
native writer; active output labels compose before watermark and scale-bar
overlays, while disabled or empty labels preserve exact baseline bytes. Native TIFF exports (full/region and overlay/batch writers) also attach IFD0 calibration tags when a positive plausible value is known: scale-bar `scale_um_per_px_manual` (manual/From metadata, including disabled scale bar) takes precedence, else first-frame TIFF metadata, else no tags; PNG/other formats are unchanged and disabled/0 preserves exact TIFF bytes. `output.delete` removes the indexed stored output with fallback
selection (`min(index, count-2)` after removal) and returns
`{deleted:true,index}`; native outputs have no protected/exported flag, so
`force` is accepted as a parity no-op, and deleting the last stored output is
rejected with `invalid_argument` (`confirm_required` is reserved for the
Python retouch/compare protection subset). `batch.cancel` returns
`{cancelling:true}` only when a batch worker is running and
`{cancelling:false}` when idle. `project.save`/`project.open` use the native
project writer and loader; native dirty tracking covers control-driven
method/alignment/option/include changes, and `project.open` refuses those dirty
projects with `confirm_required` unless `force:true`. The native GUI also
implements a generic UI/dialog subset: `ui.actions` inventories every
non-separator leaf menu `QAction` in deterministic depth-first menu-bar order
with keys `menu_action_<n>` (assigned in deterministic menu order and retained
on existing actions across language changes and dynamic recent-menu updates),
reporting `key`, `text`, `enabled`, `checkable`, `checked`,
`shortcut`, `source:"menu"`, and `menu` (the cleaned menu path); `ui.trigger`
requires a non-empty string `key`, returns `not_found` for unknown keys and
`busy` for disabled actions, and schedules enabled actions through
`QTimer::singleShot` returning `{scheduled:true}`. `dialog.list` returns
`{dialogs:[...]}` for every visible non-main top-level Qt window (dialogs
sorted by title, then popups sorted by object name), each with `index`, `root`
(`dialog[N]`/`popup[N]`), `title`, `class`, `visible`, `modal`, `popup`, and
`active`; `dialog.close` accepts optional `index`, `title`, or `root`
selectors, rejects malformed arguments, and closes the single matching visible
window (`title` matches case-insensitively), returning `{closed}`. Native
`ui.tree` returns a bounded read-only widget snapshot: with `window` it returns
one root node, otherwise an array of roots in deterministic `main`,
`dialog[N]`, `popup[N]` order. `window` must be a non-empty string naming a
current root (`not_found` otherwise), and `depth` defaults to 8 and must be an
integer in 0..16 (`invalid_argument` otherwise). Nodes include `path`, `class`,
`objectName`/`object_name`, `controlId`/`control_id`, `text`, `enabled`,
`visible`, `focus`, `checkable`, `checked`, `value`, `geometry`, `global_origin`,
and `children` (plus `tabs` for `QTabWidget`), and `truncated:true` when the
4096-node budget is exhausted. Paths use
`controlId`/`objectName`/`Class[n]` segments with occurrence suffixes for
duplicate siblings. `ui.find` accepts optional non-empty string filters
`object_name` (also matches `controlId`), `control_id` (takes precedence),
`class`, `text` (case-insensitive substring), and `window`; it walks the
selected roots up to depth 24 and 20,000 visited nodes, returns `{matches:[...]}`
with at most 256 summary nodes (no `children`), and adds `truncated:true` when a
bound is reached. `ui.context` reports `level` (`main`, `dialog`, `popup`, or
`modal`), `active` (`root`, `path`, `title`, `class`), `focus` (`path`,
`class`, `object_name`/`objectName`, `control_id`/`controlId`, `text`),
`roots`, `dialogs`, `view`, `stack`, and `render`, so an agent can see whether
input is aimed at the main window, a dialog, or a modal box. Native `ui.click`
accepts either a non-empty `path` (a current `ui.tree`/`ui.find` widget path) or
a non-empty `key` (a `ui.actions` menu key), never both, and optional boolean
`async` that must be omitted or `true` because the native implementation always
queues the click. It resolves paths through the current roots with a 4096
character/64-segment bound, accepts only enabled and visible
`QAbstractButton` widgets (`QPushButton`, `QToolButton`, `QCheckBox`,
`QRadioButton`) or enabled menu actions, schedules the click or
`action->trigger()` after 100 ms via `QTimer::singleShot` with a `QPointer`
lifetime guard, and returns `{scheduled:true}` before the slot runs. Malformed
or oversized paths, unsupported widget classes, hidden widgets, and `async:false`
fail with `invalid_argument`; unknown paths/keys fail with `not_found`; disabled
widgets/actions fail with `busy`. Native `ui.set` accepts a non-empty `path`
(a current `ui.tree`/`ui.find` widget path) and a non-null `value`, resolves the
path through the same bounded roots, and fails closed for unsupported classes,
malformed arguments, widgets that are not visible/read-only, non-checkable
buttons, out-of-range indices, or unavailable tabs with `invalid_argument`,
unknown paths with `not_found`, and disabled widgets with `busy`. It supports:
`QLineEdit` text (a string bounded by the widget's `maxLength`, capped at
65536 characters; read-only edits are rejected); checkable
`QAbstractButton` widgets including `QCheckBox` and `QRadioButton` (a JSON
boolean written with `setChecked`, returning the resulting checked state;
non-checkable buttons such as `QPushButton` must use `ui.click`); `QComboBox`
(either a zero-based integer index or an exact item text/data string, returning
the new `currentIndex` in `value` and `currentText` in `text`); and
`QTabWidget` (a zero-based index for an enabled, visible tab). Writes are
synchronous direct Qt setters on the GUI thread (no queued delay), so signals
such as `toggled`, `textChanged`, and `currentIndexChanged` run before the reply
and a following `ui.tree`/`ui.find` observes the new state. The result is
`{path, value}` (plus `text` for `QComboBox`). Video, scaled,
appended, or linear-RAW loads, alignment parameters, and the remaining dialog/ui
write and input automation (`dialog.open`, `dialog.accept`, `dialog.reject`,
`dialog.file`, `dialog.color`, `ui.grab`, `ui.focus`,
`ui.mouse`, `ui.key`, `ui.type`, and `ui.menu`) remain unsupported or rejected;
commands outside the protocol return `not_found`.
`openfocus gui --native-gui --control` and `--socket NAME` wait for discovery
and a successful `ping` before printing `{ready, backend: "native", socket,
pid, version, discovery}`. Native Explorer activation via
`--shell-server` runs the native OLE LocalServer before QApplication (fixed
CLSID, STA, CF_HDROP request file in user temp, detached same-exe
`--shell-import`, 60-second message pump) and exits 0; smoke/shot/control flags
bypass it. `--shell-import <request.json>` bypasses generic client argument forwarding:
the request must be a regular non-symlink `openfocus-shell-*.json` file in the
user's temp directory containing a bounded (1 MiB, 256-path) JSON array of
non-empty path strings. The consumed request is removed, decoded paths are
forwarded to the live primary (or opened directly when no primary exists or
control/instance bypass is active), and malformed, empty, oversized, symlinked,
or out-of-temp requests exit nonzero with a diagnostic without changing the
primary stack.

## 4. Framing

One request per line, one response per line, UTF-8, max 1 MiB per line.
Input is read in bounded chunks and queued replies are capped, so an oversize
line or a burst of pipelined requests cannot grow memory without limit; an
oversize response is returned as a small `internal` error. Clients match the
response `id` and discard a late reply after a timeout.

```json
{"id":"1","token":"…","cmd":"app.info","args":{}}
{"id":"1","ok":true,"result":{…},"elapsed_ms":2.1}
{"id":"1","ok":false,"error":{"code":"not_found","message":"…","hint":"…"}}
```

Responses always carry the request `id`. `ui.trigger` schedules the action and
returns before it runs, because menu actions may open a modal dialog.

Errors: `bad_request`, `unauthorized`, `not_found`, `invalid_argument`,
`busy`, `confirm_required`, `insufficient_storage`, `unsupported`, `internal`,
`not_running`. An error may carry a `details` object with structured data;
`confirm_required` and `insufficient_storage` for temporary storage put the
assessment under `details.storage` (see Render).

## 5. Commands

All commands run on the GUI thread. Long operations (render, batch, project
load, stack decode) return immediately; poll `app.state`/`render.state`/
`batch.state`, or use `--wait` in the client.

### Application

| Command | Args | Result |
|---|---|---|
| `ping` | — | `{pong:true, version}` |
| `app.info` | — | version, pid, platform, python, methods, registrations, capabilities, control |
| `app.state` | — | stack, method, alignment, options, render, outputs, dialogs, view, context |
| `app.quit` | `force?` | `{quitting:true, force}`; `force:true` discards prompts/work |

`app.info.methods` mirrors the registry (id, label, category, neural,
order_sensitive, depth_map, weights, parameters, experimental, legacy, available,
unavailable_reason). `capabilities` reports torch,
gpu, heic, raw, dtcwt and pyqt without importing the optional packages. `gpu`
is `null` until a background device probe or OS hardware query has completed.

### Stack

| Command | Args | Result |
|---|---|---|
| `stack.load` | `folder` (sorted near to far when every file records its focus position and the near end is known) \| `files` (kept in the given order) \| `video`, `scale`, `append`, `linear_raw?` | `{loading:true, source, load_id}` |
| `stack.frames` | — | `{count, names, included, folder, scale, shape, dtype, load:{id,active,finished,error}}` |
| `stack.clear` | — | `{cleared:true}` |
| `stack.include` | `indices`, `include` | current stack info |

`stack.load` uses the same worker as the Open button. Loads started from the
menu or a drag-drop advance the same `load_id`, so a wait can bind to one
request instead of any non-empty stack. Poll `stack.frames` until
`load.finished` is true and inspect `load.error`; a failed or cancelled decode
reports `finished:true` with the reason and leaves the previous frames alone.
A successful load reports `finished:true` once the desktop has released the
loader and can accept a new load or render. An earlier `render.start`
returns `busy` while the stack is loading.

`linear_raw` is a boolean, default `false`, passed to folder and file loads.
`linear_raw:true` with video returns `invalid_argument`.
`stack.include` validates every index before changing any inclusion state.

### Method, alignment and options

| Command | Args | Result |
|---|---|---|
| `method.set` | `id`, `parameters?` | current method + resolved parameters |
| `method.parameters` | `id?` | `{id, parameters, specs, depth}` |
| `align.set` | `id`, `parameters?` | current alignment + parameters |
| `option.set` | `name`, `value` | `{name, value}` |

For alignment-only mode (`id: "none"`), `method.parameters` returns empty
`parameters` and `specs` with `depth: false`.

`method.set` and `align.set` validate the selector and all parameters before
mutating state. `option.set` requires `value`: boolean options accept JSON
booleans, and integer options accept integers or integer-valued floats. Thread
count is at least 0, tile block size at least 64, overlap at least 0 and less
than block size, tile threshold and AI batch size at least 1, and registration
downscale width at least 64. Invalid values leave the option unchanged.

`option.set` names: `base_correct`, `exposure_match`, `reverse_order`,
`sharpen_output`, `sharpen_strength`, `thread_count`, `use_gpu`, `tile_enabled`,
`tile_block_size`, `tile_overlap`, `tile_threshold`, `preview`, `ai_batch_size`,
`resource_preference`, `reg_downscale_width`, `profile_performance`,
`debug_logging`, `storage_directory`. `sharpen_output` is a boolean and
`sharpen_strength` accepts an integer percentage from `0` to `200` (default `100`).
`thread_count`, `ai_batch_size`, `profile_performance` and `debug_logging` are
typed control options outside the Advanced Settings dialog. The two diagnostics
options require JSON booleans and apply to the current session.
`profile_performance` profiles subsequent renders. `debug_logging` selects
`DEBUG` (the default) or `INFO` for the window and its render process.
`storage_directory` accepts a writable directory path,
normalized to an absolute path, or `null`/`""` for the system default; it is
validated like the Advanced Settings field (`invalid_argument` when it cannot
be written), persisted and applied to the next render. `app.state` reports it.

The `preview` option supplies a session default for `render.start` when the
request omits `preview`. It starts as `false`. The desktop Start Render button
always requests a full-resolution result.

### Render

| Command | Args | Result |
|---|---|---|
| `render.start` | `preview?`, `confirm?`, `roi_mode?`, `roi_base_index?` | `{started, render_id, method, alignment, preview, storage?}` |
| `render.cancel` | — | `{cancelling:true}` |
| `render.state` | — | `{state, render_id, busy, stage, progress:{done,total}, method, result, error}` |
| `render.result` | — | result metadata + selected output record + `performance?` |

`performance` is the report of the most recent profiled render (see
`docs/PERFORMANCE.md`), present once a render has run with
`profile_performance` on. A cancelled or failed render reports the part that
ran, with `outcome` set accordingly.

`state` is `idle`, `rendering`, `done`, `cancelled`, `discarded` or `error`.
`stage` is the last reported active worker stage (`waiting`, `prepare`, `align`,
`fuse` or `cancelling`), or `null` when no worker is running. It
helps identify where a render is waiting; it is not an exact call stack.

A cancelled render and a result discarded because the stack changed while it
ran are terminal failures, not `done`, even when an older `fusion_result`
still exists. `render.start` answers `confirm_required` instead of opening the
CPU-AI or ROI modal; retry with `confirm:true` or `roi_mode` plus
`roi_base_index`. Renders started by the render button advance the same
`render_id`, so `--wait` never accepts a previous render's completion.

Before a full render (not a preview, ROI or compare run) the GUI estimates the
temporary storage it needs. The assessment is an object with `status`
(`ok`, `advisory`, `critical` or `unknown`), `directory`, `explicit`,
`free_bytes`, `reserve_bytes`, `available_bytes` (after OpenFocus's safety
reserve), `minimum_bytes`, `expected_bytes`, `optional_bytes` and
`required_bytes`. It is an estimate, not a reservation. Whenever it was
computed, a successful reply includes it as `storage`, so a client that passed
`confirm:true` still sees it.

- `advisory` (the render can run, but optional caches will be disabled or the
  staging reserve may run out) answers `confirm_required` with the assessment
  in `details.storage`. Choose another directory with
  `option.set name=storage_directory`, then retry; or retry with `confirm:true`.
- `critical` (the job's own admission would reject it) answers
  `insufficient_storage` with `details.storage`. `confirm:true` does not override
  it; choose another directory and retry.
- A render that runs out of space later still fails with the existing
  actionable error. Nothing restarts automatically.

### Outputs and export

| Command | Args | Result |
|---|---|---|
| `output.list` | — | records with index, label, kind, exported, retouchable, shape, dtype, export_path |
| `output.select` | `index` | `{selected, label}` |
| `output.display` | `index` | `{displayed:true}` |
| `output.export` | `path`, `index?` | `{path, written:true}` |
| `output.delete` | `index`, `force?` | `{deleted:true}`; protected unexported retouch/compare outputs require `force:true` |

`output.export` writes the selected (or given) output without a file dialog,
through the export manager's normal writer (labels, scale bar, bit depth). For
an aligned-stack output it writes the frame folder and returns
`kind:"aligned"`; layered TIFF is not part of this command. For layered TIFF,
right-click the desired output, open its Export submenu through `ui.menu`, and
select Save As. Wait for the picker, discover `fileTypeCombo` with `ui.find` or
`ui.tree`, select the returned localized layered TIFF filter
with `ui.set`, then submit the path with `dialog.file`. Ordinary TIFF uses the
same extension, so the filter matters. Check source provenance and watermark
restrictions first. Picker acceptance does not mean export succeeded: wait for
the export progress to finish or report an error. Cancellation before commit
preserves the existing target and unsaved protection; an encoding call may need
to finish before cancellation takes effect, and a committed file is not undone.

### Project

| Command | Args | Result |
|---|---|---|
| `project.save` | `path?` | `{saved:true, path}`; without `path` saves the open project |
| `project.open` | `path`, `force?` | `{loading:true, path, load_id, discarded_unsaved}` |

Both commands share the GUI's project lifecycle: `project.save` updates
`project_path` and clears the dirty marker, `project.open` refuses with
`confirm_required` while the current project has unsaved changes and only
proceeds with `force:true` (which discards them), then tracks the new path
and clears the dirty marker once loaded.
Omitting `project.save`'s path uses the current project; an explicit `null` or
blank path is invalid.

### Dialogs

| Command | Args | Result |
|---|---|---|
| `dialog.open` | `name`, plus name-specific arguments | `{opened, title}` |
| `dialog.list` | — | every visible top-level window: `index`, `root`, `title`, `class`, `visible`, `modal`, `popup`, `managed`, `active`, `busy` |
| `dialog.close` | `index?`, `title?`, `root?` | `{closed}` |
| `dialog.accept` | `index?`, `title?` | `{accepted:true}`; applies pending edits and clicks the dialog's own OK/Apply action instead of raw `accept()` — refuses when busy or the commit action is disabled |
| `dialog.reject` | `index?`, `title?`, `root?` | `{rejected, title}` |
| `dialog.file` | `path`, `index?`, `title?`, `cancel?` | answers a `QFileDialog` by path (or cancels it) |
| `dialog.color` | `color`, `index?` | answers a `QColorDialog` with `#rrggbb` |

Names: `settings`, `batch`, `compare`, `depth`, `feedback`, `scalebar`,
`watermark`, `converter`, `retouch`, `welcome`,
`environment`, `contact`, `mosaic` (Stitch Images). Opening `mosaic` requires
**Enable experimental features** in **Settings → Advanced Settings… → General**.
`dialog.open` returns `invalid_argument` for `mosaic` when experimental features
are off and for `dust` in all cases.

`dialog.list` is not limited to these named dialogs: it includes **every
visible Qt top-level window**, including file pickers, message boxes,
`QInputDialog`, `QColorDialog`, label/scale/ROI dialogs opened by actions, and
menus (`popup[N]`). Entries carry `root` (`dialog[N]`/`popup[N]`), `active`
(the window that would receive input) and `managed` (opened through
`dialog.open`). Startup prompts such as Session Recovery appear here too;
handle them before starting a workflow.

File and folder pickers opened by control-triggered actions or clicks use Qt
dialogs so `dialog.list` and `dialog.file` can select or cancel them. Ordinary
desktop interactions continue to use native system pickers; those native
windows are not addressable through the control channel.
The helper's native branch may expose an outer `QFileDialog` without exposing
its native internal controls. Finish that interaction normally before reopening
it through a control action, or use an applicable typed command such as
`stack.load` or `output.export`. Rediscover the dialog after reopening.

Managed dialogs and `dialog.open` are modeless so commands continue to flow.
Dialogs opened by a menu action with `exec()` are reachable in the same way:
`ui.trigger` returns, then `dialog.list`, `ui.find`, `ui.click` and
`dialog.accept` operate their widgets from inside the nested Qt loop.

Start a conversion by clicking Convert with `ui.click`, then poll `dialog.list`
for `busy`. The converter returns `unsupported` for `dialog.accept`. Close
it with `dialog.close` or `dialog.reject`, which can return `false` while its
workers stop. In the watermark dialog, `dialog.accept` applies the draft,
and preview cleanup may delay closure.

Closing or rejecting a dirty Retouch dialog returns `closed: false` or
`rejected: false` while its confirmation is open. Discover the confirmation
with `dialog.list` and click Apply, Discard Changes, or Continue Editing.

Dialog controls carry `controlId` values such as `method_combo`,
`compute_btn`, `btn_save_3d`, `btn_run`, `btn_adopt_output`, `btn_start`,
`fusion_combo` and `method_<id>` checkboxes. `dialog.accept` drives the normal
accept path, so an accepted batch dialog starts its batch exactly like the
menu action.

`dialog.open --name settings` opens Advanced Settings on General. Find the
`advanced_settings_tabs` control and pass its path and a zero-based index to
`ui.set`. The order is stable across languages.

| Index | Page | Controls |
|---|---|---|
| 0 | General | Experimental features, separate error and usage reporting preferences, working storage directory, output name prefix |
| 1 | Fusion | Resource mode, saved tile dimensions and threshold, current method’s tiling status, sensor cleanup for desktop renders (collapsed) |
| 2 | Registration | Downscale width, OpenFocus reference and search limits (collapsed) |
| 3 | Startup & updates | Restore last stack, load scale, automatic update downloads, beta updates |

On Fusion, enable external tiling to edit the saved block size and overlap for
methods that use them. The status describes the **current** method. OpenFocus
A/B/C use full-image desktop fusion, alignment-only skips fusion, and DT-CWT
uses its own memory decision and disables the threshold field.

The checkable `QToolButton` controls `sensor_cleanup_disclosure` (Fusion) and
`registration_options_disclosure` (Registration) start collapsed. Find the
button on its tab, then `ui.click` its path or send `ui.key` with `key="Space"`
to it. A fresh `ui.find` reports `checked:true` and `visible:true` on the button
and `visible:true` on its revealed controls. Activate the button again to collapse.

Switching tabs keeps the settings draft open. Use `dialog.accept` to save or
`dialog.reject` to discard it. Open `dialog.open` with `name="feedback"` to
access the **Open Logs Folder** button next to **Close**.

### UI surface (any capability)

| Command | Args | Result |
|---|---|---|
| `ui.actions` | — | every menu action: key, text, enabled, checkable, checked, shortcut, source, menu |
| `ui.trigger` | `key` | `{scheduled:true}` (runs after a short flush delay) |
| `ui.tree` | `window?`, `depth?` | nested widgets: path, class, objectName, controlId, text, enabled, visible, focus, checked, value, geometry, global origin, children |
| `ui.find` | `object_name?` (also matches controlId), `control_id?`, `class?`, `text?`, `window?` | matching nodes |
| `ui.click` | `path`, `async?` | `{clicked:true}`; with `async:true` returns `{scheduled:true}` before the slot runs |
| `ui.set` | `path`, `value` | written value |
| `ui.grab` | `path?`, `output` | `{path, width, height}` |
| `ui.context` | — | level, active window, focused widget, roots, dialogs, view, stack, render |
| `ui.focus` | `path` | `{focused:true}` |
| `ui.mouse` | `path`, `action`, `x?`, `y?`, `to_x?`, `to_y?`, `steps?`, `button?`, `modifiers?`, `delta?` | real mouse click/drag/wheel events |
| `ui.key` | `path?`, `key`, `action?`, `modifiers?` | real key press/click/release |
| `ui.type` | `path?`, `text`, `submit?` | types text; optional Enter |
| `ui.menu` | `action?` or `index?` | lists the open menu, opens a selected submenu, or triggers a selected leaf |

The action list marks submenus with `submenu:true`. Selecting one returns
`{opened, index}`. Call `ui.menu` again for its child actions. Selecting a
leaf retains the usual scheduled-action behavior.

`ui.mouse` defaults `steps` to 12 and requires 1–1024 inclusive for every
action; invalid steps are rejected before resolving the widget.

In `ui.type` and text sent by `ui.key`, LF, CRLF and lone CR each send one
Return; Tab keeps its native behavior. Other C0 controls and DEL are rejected
atomically with `invalid_argument` before focus or visibility changes; the
error identifies only the codepoint. Only `ui.type` accepts `submit:true`,
which sends one additional Return after the text.

Paths are stable within a snapshot: `main/<controlId or objectName or
Class[n]>/…`; dialog roots are `dialog[0]`, `dialog[1]`, … in title order and
menu roots are `popup[0]`, … `controlId` is a dynamic property used for the
right-panel controls whose `objectName` is reserved by the stylesheet
(`btn_render`, `combo_fusion`, `output_list`, …). `ui.find` matches
`object_name`/`control_id` against either identifier.
`ui.actions` keys are the `ui_objs` keys (`action_open_folder`, `action_save`,
…) for fixed actions, which do not change with language. Dynamic leaves such
as recent files/projects (and any action added directly to a menu) get
`menu_action_<n>` keys with `source:"menu"` and a `menu` path; the index is
stable for the current menu. `ui.trigger` resolves both kinds.

Duplicate sibling identifiers are disambiguated with an occurrence suffix, so
the source and result panels are `panelRoot[0]` and `panelRoot[1]`. Always
copy a path from `ui.find`/`ui.tree`; never guess a bare duplicate name.

For `QTabWidget`, `value` is the current zero-based index. The `tabs` array
lists `{text, enabled, visible}` in index order, using the active GUI language.
`ui.set` on the tab widget selects a visible, enabled tab by index. An invalid
or unavailable index returns `invalid_argument` and leaves the selection intact.

`ui.tree`/`ui.find` nodes include `geometry` and `global_origin`. Use these
to aim `ui.mouse` at a canvas: coordinates in `ui.mouse` are relative to the
addressed widget. `ui.context` is the level indicator: `level` is `main`,
`dialog`, `popup` or `modal`; `active.root` is the topmost input target; `focus.path`
is the keyboard target. This is how an agent knows whether it is typing into
the main window, a dialog, or a message box.

Because every menu action and every dialog widget is addressable, the surface
covers capabilities that have no dedicated command (labels, retouch, dust map,
multi-page TIFF, updates, help, …).

### Batch

| Command | Args | Result |
|---|---|---|
| `batch.state` | — | `{busy, results, error}` |
| `batch.cancel` | — | `{cancelling:true}` while running, `{cancelling:false}` when idle |

Start a batch by opening the dialog (`dialog.open --name batch`), filling it
through `ui.set`, and clicking Start (or `dialog.accept`); both paths run the
dialog's validation before the server forwards settings to `BatchManager`.
`dialog.open --name batch`
also accepts `folders` (a list of stack folders) and `output_dir` (switches to
the custom output folder). For grouped processing, set `chk_grouping` to true
before `group_size_spin`/`group_overlap_spin`; those controls are hidden while
the checkbox is off. Grouped fusion is approximate, uses temporary disk space,
and produces no original-frame depth, provenance or aligned-frame export.

## 6. Security

- The desktop GUI starts the control channel automatically.
- Local IPC only; no TCP port.
- Every request carries a 128-bit token stored in the per-user data directory.
- The token file has owner-only permissions. Any process running as the same
  user can read it, so a shared account also shares control of the GUI.
- The channel exposes file reads/writes the GUI itself can perform; it does not
  add privileges beyond the user's own.
- Install scope: the pip wheel is headless-only and cannot launch the desktop
  app. Use the packaged desktop build (download it from
  **https://openfocus.top**) or a source checkout to start the GUI. To use the
  wheel's `ctl` command against that running GUI, install PyQt6 separately
  with `pip install PyQt6`. The windowed desktop executable can return CLI
  output through inherited standard handles, such as pipes supplied by a
  subprocess; without usable handles it discards output and opens no console.

## 7. CLI additions

```
openfocus version
openfocus describe                 # JSON capabilities/methods/commands
openfocus gui [--control] [--socket NAME] [--native-gui] [paths…]
openfocus ctl <command> [flags] [--json|--pretty] [--launch] [--timeout N]
openfocus ctl raw '<json request>'
openfocus ctl render.start --wait
openfocus ctl ui.tree --pretty
openfocus ctl stack.include --indices '[0,2]' --include false
openfocus ctl dialog.open --name batch --folders '["/data/stack-a","/data/stack-b"]'
openfocus ctl ui.find --object-name combo_fusion
openfocus ctl ui.click --path 'main/…/QPushButton[0]'
openfocus ctl ui.trigger --key action_open_folder
```

Pass a JSON array for list arguments such as `indices`, `files`, `folders` or
`modifiers`. To supply the entire argument object, use
`openfocus ctl stack.include --args-json '{"indices":[0,2],"include":false}'`.

`--json-progress` keeps stdout pure NDJSON; human progress and engine prints
are redirected to stderr, and events are written to the stream saved at CLI
startup. Batch folder events and result summaries are emitted with
`json.dumps`, so names with quotes or backslashes cannot corrupt the stream.
`--version` and `--describe` work without an input.
`describe` also lists available CLI subcommands and long options, including
grouped fusion, cleanup, depth and calibration exports.

After a `start` event, the stream ends with exactly one `done` event on success,
failure, usage error or cancellation, including dry runs and fully skipped
batches. It contains `ok`, `mode`, `duration_s` and `exit_code`; batch events
also contain `total`, `succeeded`, `failed` and `skipped_existing`. Cancellation
sets `cancelled:true` and `code:"cancelled"`; a usage error after start sets
`code:"usage_error"`. Errors before start do not open an event stream. A closed
stdout pipe can prevent delivery of the terminal event.

`ctl --launch` starts the GUI when no live discovery file exists.
`OPENFOCUS_CONTROL_FILE` isolates the discovery file for tests or parallel
sessions; `OPENFOCUS_INSTANCE_NAME` separates single-instance guards.

## 8. Completeness and verification

Completeness argument: typed commands cover the pipeline (load → method →
options → render → outputs/export → project) and batch/depth/compare dialogs;
the generic UI layer covers every menu action and every widget in every dialog,
including state mutation and screenshots. Nothing in the GUI is unreachable.

Verification:

- Protocol tests: framing, token rejection, unknown command, invalid args.
- Server tests on a real offscreen `OpenFocus` window: load, method/params,
  render + poll, export to a path, project save/open, dialog open/close,
  `ui.actions/tree/find/click/set/trigger`, screenshot.
- Client tests: discovery parsing, request/response round-trip, `--launch`.
- Native session: an agent command sequence drives a visible window end to end.
- Cross-process tests exercise default GUI startup and authenticated control.

Completeness has since been extended to human input: real Qt mouse
click/drag/wheel and key/text events (`ui.mouse`, `ui.key`, `ui.type`), all
top-level dialogs/popups (`dialog.list`, `dialog.file`, `dialog.color`,
`ui.menu`), duplicate-safe paths, and `ui.context` level reporting. The
menu-action sweep drives every enabled action (including save/open project,
GIF, multi-page TIFF, stack folders, labels, resize, scale bar, depth/dust,
compare, retouch and settings) and resolves the dialogs each one opens.

Known limits: `ui.trigger` is asynchronous by design (the response is flushed
before the action runs). `ui.click` is synchronous, so a button whose slot
opens a modal `exec()` dialog blocks that command until the dialog closes —
use `ui.click --async` or `ui.trigger`. Set `OPENFOCUS_CONTROL_WATCHDOG=1`
to have the app dump the GUI stack if the thread stalls. Screenshots capture
Qt-rendered pixels, not the OS desktop. `ui.mouse` targets Qt widgets;
external OS drag-and-drop from Explorer is not simulated (use `stack.load`).

See `skills/openfocus-control/SKILL.md` for the agent-facing workflow.
