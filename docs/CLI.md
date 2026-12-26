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
