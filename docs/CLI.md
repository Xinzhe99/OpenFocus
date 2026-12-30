# OpenFocus Command-Line Interface (CLI)

OpenFocus provides one unified `openfocus` command for **headless batch/scripting** and **live desktop GUI control** (`openfocus ctl`), designed for both human operators and AI agents.

## Quickstart

```bash
# 1. Check native C++17 kernels, OpenCL GPU, memory and codecs
openfocus doctor

# 2. Inspect a focus stack (frame count, size, bit depth, scratch estimate)
openfocus inspect ./stack

# 3. Render a fast proxy preview to tune parameters in <1 second
openfocus preview ./stack -m openfocus_a -r 1 -s 1

# 4. Fuse full-resolution (defaults to OpenFocus B + OpenFocus alignment + auto filename)
openfocus fuse ./stack -m openfocus_a -r 1 -s 1

# 5. Batch-fuse multiple folders with resume support
openfocus batch ./stackA ./stackB -d ./results --resume
```

> Legacy flat invocations (`openfocus -i ./stack -o out.png`) remain 100% supported for existing scripts and keep `--align none` by default. New subcommands (`fuse`, `batch`, `preview`) default to `--align openfocus` to match the desktop app.

---

## Subcommands

| Command | Purpose | Default alignment |
|---|---|---|
| `openfocus fuse <input...> [-o out]` | Align & fuse one stack (folder, files, or video). Omits `-o` to auto-name `<date>_<time>_<method>[_<params>].png`. | `openfocus` |
| `openfocus batch <dirs...> -d <dir>` | Batch-fuse folders/videos with `--resume` and per-folder `--config`. | `openfocus` |
| `openfocus preview <input...> [-o out]` | Fast downscaled proxy preview using the Live Preview engine (`--size`, `--draft`, `--substack`). | `openfocus` |
| `openfocus inspect <input...>` | Zero-fusion stack inspection: frames, dimensions, bit depth, EXIF order, scratch estimate. | `openfocus` |
| `openfocus video <input...> -o <file>` | Export focus-sweep MP4/WebM/GIF stack video (`--fps`, `--codec`, `--quality`, `--playback`). | `none` |
| `openfocus doctor` | Environment, C++17 native kernel, OpenCL GPU, RAM, and AI weight check. | — |
| `openfocus describe [subcommand]` | Machine-readable JSON capabilities, method parameters, exit codes, and subcommand schemas. | — |
| `openfocus ctl <cmd> \| commands` | Drive a running desktop GUI session over local IPC (`openfocus ctl --help`). | — |
| `openfocus gui [paths...]` | Launch the desktop app (detached, `--control` to wait for the IPC socket, or `--native-gui` for the optional native Qt6 frontend; `--control`/`--socket` enable its opt-in workflow subset, including stack load/clear/include, method/alignment/option setting, full render, output select/export, and project save/open). | — |
| `openfocus recipe create\|run <file>` | Capture or replay a portable processing recipe JSON file. | — |
| `openfocus retouch replay <ckpt>` | Replay a saved retouch checkpoint archive headlessly. | — |
| `openfocus version` | Print the installed version. | — |

### Common shortcut flags

- `-m, --method`: `openfocus_b` (default), `openfocus_a`, `openfocus_c`, `guided_filter`, `gfgfgf`, `dct`, `dtcwt`, `stackmffv4` (`--experimental`), `stackmff`/`stackmffv2`/`stackmffv3` (`--legacy`)
- `-a, --align`: `openfocus`, `ecc`, `center_crop`, `none`, `homography`/`both` (`--legacy`)
- `-r, --radius PX`: OpenFocus A/B focus radius (`1–50`, default `8`)
- `-s, --smoothing LEVEL`: OpenFocus A (`1–8`), B (`1–34`), C (`1–14`) smoothing (default `4`)
- `--feather PX`: OpenFocus B transition feather (`0–10`, default `3`)
- `-k, --kernel K`: odd kernel size for Guided Filter / GFG-FGF / DCT
- `--param KEY=JSON_VALUE`: explicit algorithm parameter override (always wins over shortcut flags)

---

## Agent & Automation Contract

### Recommended agent loop

```bash
openfocus describe --pretty                     # discover methods, bounds & subcommands
openfocus doctor --json                         # verify native C++17 / GPU / RAM
openfocus inspect ./stack --json                # read frame count, geometry & scratch estimate
openfocus preview ./stack -m openfocus_a -r 1 -s 1 --json   # fast proxy check
openfocus fuse ./stack -m openfocus_a -r 1 -s 1 --json      # full-resolution render
```

### Stdout JSON & Error Envelopes

- Pass bare `--json` (or `--json -`) on `fuse`, `batch`, `video`, `preview`, `inspect`, or `doctor` to redirect all human progress logs to `stderr` and emit one structured JSON object to `stdout`.
- Pass `--json report.json` on `fuse`/`batch`/`video` to write the JSON summary to a file.
- Pass `--json-progress` to stream newline-delimited JSON (NDJSON) progress events (`start`, `progress`, `done`) to `stdout`.
- On failure under stdout `--json` mode, OpenFocus prints a structured `openfocus/error/1` envelope to `stdout`:

```json
{
  "schema": "openfocus/error/1",
  "ok": false,
  "exit_code": 2,
  "error": {
    "code": "usage_error",
    "message": "..."
  }
}
```

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Processing / runtime error (`processing_error`, `cancelled`, `not_running`) |
| `2` | Invalid arguments or usage error (`usage_error`) |

### Live GUI control

Use `openfocus ctl` to drive a running desktop session over local IPC (see [AGENT_CONTROL_SPEC.md](AGENT_CONTROL_SPEC.md)):

```bash
openfocus ctl commands --pretty
openfocus ctl stack.load --folder ./stack --launch --wait
openfocus ctl render.start --method openfocus_a --param radius=1 --param smoothing=1 --wait
```

---

## Standalone native CLI (`openfocus-native`)

`openfocus-native` is an optional pure-C++17 executable (`OPENFOCUS_BUILD_NATIVE_CLI=ON`,
built separately from the Python package) with zero Python, Qt, or OpenCV runtime
dependencies. It provides `devices`, `info`, `inspect`, `doctor`, and `fuse`.

```bash
openfocus-native devices --json
openfocus-native info --json ./stack/frame_00.tif
openfocus-native inspect ./stack --json
openfocus-native doctor --json
openfocus-native fuse -m b --align ecc -o fused.tif ./stack
openfocus-native fuse -m b -o fused.png ./stack
```

### Native `fuse` output

`openfocus-native fuse` writes RGB TIFF by default. An output path ending in
`.png` selects PNG, or pass `--format png` explicitly (this overrides the
output extension). `--format` also accepts `tif`/`tiff`, and unsupported
formats or output extensions are rejected as usage errors (exit `2`). Both
formats write 8-bit or 16-bit RGB matching the input stack depth, using an
atomic sibling temp file replaced on success. The `--json` summary includes
`format` (`tiff` or `png`).

### Native `inspect`

`openfocus-native inspect [--json] <file.tif|dir> [file2.tif ...]` performs a
header-only (`IFD0`) scan (only RGB with four samples per pixel and no
`ExtraSamples` tag is decoded, to check the fourth channel), caps the expanded input at
65536 files, sorts directory entries naturally by filename, and preserves explicit
file order. It supports TIFF files only; RAW, video, and mixed folder/file inputs
are not part of this native subset.

`--json` emits one `openfocus-native/inspect/1` object with these fields:
`schema`, `ok`, `input_kind` (`folder` or `files`), `inputs`, `file_count`,
`frame_count` (one IFD0 header per file; multi-page TIFFs are counted once and
reported in `multi_page_file_count`), `frame_order` (`name` or `explicit`),
`width`, `height` (first file), `uniform_size`, `unique_sizes` (sorted
`{height, width}` objects), `dtype`, `dtypes`, `bit_depth`, `channels`,
`has_alpha`, `raw_file_count` (always 0), `multi_page_file_count`,
`streamable_count` (files directly usable by native `fuse`), `storage_estimate`
(always `null`; no scratch estimate is computed natively), and `recommendation`
(`method`, `align`, and `notes` for native `fuse` defaults `b`/`none`).

### Native `doctor`

`openfocus-native doctor [--json]` reports the environment without loading Python:
`--json` emits an `openfocus-native/doctor/1` object with `schema`, `ok`,
`version`, `platform`, `machine`, `cpu_count`, `cpu` (`simd`, `threads`),
`ram` (`total_mb`, `available_mb`, `percent_used`; empty object when the OS does
not expose RAM), `native_extension` (`available`, `simd` for the built-in C++17
kernel core), and `opencl` (`available`, `device_count`, `gpu_devices` with
`platform`, `name`, and `vram_mb`). Python-only diagnostics (`python`, `packages`,
`ai_weights`) are omitted because the standalone binary has no Python dependencies.

Both commands exit `0` on success, `1` on processing/read errors, and `2` on
usage errors. When `--json` is present, failures emit the documented
`openfocus/error/1` envelope to stdout (`schema`, `ok: false`, `exit_code`,
`error: {code, message}`, and `command`); otherwise diagnostics go to stderr.
