<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>A new era for professional focus stacking workstations.</strong></p>

<p align="center">
  Eleven fusion algorithms, five alignment choices, interactive Live Preview, 3D depth surfaces, and a source-locked retouch workspace for macro, microscopy, and industrial stacks — 16-bit end to end, with a headless CLI and a UI in twelve languages.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3fb950" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%26%20Intel-000000?logo=apple&logoColor=white" alt="macOS (Apple Silicon / Intel)">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 desktop and CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Download</a> ·
  <a href="./docs/USER_MANUAL_EN.md">Docs</a> ·
  <a href="./CHANGELOG.md">Changelog</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <strong>English</strong> ·
  <a href="docs/readme/README.zh-CN.md">简体中文</a> ·
  <a href="docs/readme/README.ja.md">日本語</a> ·
  <a href="docs/readme/README.es.md">Español</a> ·
  <a href="docs/readme/README.de.md">Deutsch</a> ·
  <a href="docs/readme/README.fr.md">Français</a> ·
  <a href="docs/readme/README.ru.md">Русский</a> ·
  <a href="docs/readme/README.ko.md">한국어</a> ·
  <a href="docs/readme/README.pt.md">Português</a> ·
  <a href="docs/readme/README.it.md">Italiano</a> ·
  <a href="docs/readme/README.nl.md">Nederlands</a> ·
  <a href="docs/readme/README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="assets/ui.png" alt="OpenFocus workspace showing a 29-frame 2K stack and wipe comparison" width="880"><br>
  <sub>Demo stack photography © 悦悦GAKU · available in-app via <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 News

> [!NOTE]
> **OpenFocus 2.2.3** adds multi-instance desktop windows (`File → New Window` / `Ctrl+Shift+N`) with OS-locked crash recovery, session-only secondary queues, and cross-process resource leases, per-stack Batch Frame Range & Head/Tail Trim with an interactive sharpness-curve preview dialog, a Time-Series Fused vs. Unfused Comparison Video tool, an overhauled interactive HTML5 WebGL & desktop 3D viewer with confidence-aware depth despiking, live 60 fps surface smoothing, LOD, and studio controls, `Ctrl+Wheel` source thumbnail zoom (`24–160 px`) with live swipe preview, 34.6× faster instant flicker-free registered stack scrubbing (`~2.2 ms/frame` for `Align & Crop`), unlimited batch output retention in the Output list, exposure matching and inter-frame RGB balancing for alignment-only outputs, dual-stack IPv6-to-IPv4 HTTPS fallback, OpenFocus B/A 4-edge border sharpness fixes under focus breathing, comprehensive fixes across stack exports, scale bars, annotations, streaming align+fuse, CLI, UI dialogs, control channel, Retouch, Depth Map, recovery, Gallery Hub, and settings, plus in-app incremental updates for the five latest stable releases (2.1.8–2.2.2 across Windows x64, macOS Apple silicon, macOS Intel, and Linux x86-64). [Download](https://openfocus.top/#download) · [Changelog](./CHANGELOG.md)

📸 If you publish images created with OpenFocus, please consider adding a note such as:

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

This is not mandatory, but highly appreciated.

<a id="features"></a>
## Features

<table>
<tr>
<td width="46%" valign="middle">

### Fast fusion &amp; Live Preview

Tune OpenFocus A/B/C radius, smoothing, and feather parameters in real time with split comparison before committing a full-resolution render.

[Fusion methods →](docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="assets/readme/live-preview.mp4"><picture><source srcset="assets/readme/live-preview.gif" type="image/gif"><img src="assets/readme/live-preview_poster.jpg" alt="Interactive Live Preview tuning OpenFocus B parameters in real time" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Wipe compare &amp; 1:1 inspection

Scrub through source frames along the sharpness curve, drag the A/B divider between any source frame and the fused output, and inspect true 1:1 pixels.

[Manual →](./docs/USER_MANUAL_EN.md)

</td>
<td width="54%">

<a href="assets/readme/wipe.mp4"><picture><source srcset="assets/readme/wipe.gif" type="image/gif"><img src="assets/readme/wipe_poster.jpg" alt="Draggable A/B wipe comparison and 1:1 pixel inspection" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Method comparison

Render classical and AI methods once and inspect every result side by side at a shared detail crop. Adopt the winner or copy its parameters back to the main window.

[Benchmark →](tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="assets/readme/method-comparison.mp4"><picture><source srcset="assets/readme/method-comparison.gif" type="image/gif"><img src="assets/readme/method-comparison_poster.jpg" alt="Side-by-side comparison across fusion methods at a shared crop" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Depth map, 3D surface &amp; measurements

Estimate depth across eight methods, calibrate physical Z, measure line profiles and step heights (CSV), and export 32-bit float TIFF, textured OBJ, stereo, turntable, or interactive 3D HTML.

</td>
<td width="54%">

<a href="assets/readme/depth.mp4"><picture><source srcset="assets/readme/depth.gif" type="image/gif"><img src="assets/readme/depth_poster.jpg" alt="Colorized depth map and interactive 3D surface viewer" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Source-locked retouch &amp; Auto Background

Paint details directly from contributing source frames onto the fused result with synchronized pan/zoom, whole-stroke undo, sharpness/depth overlays, Auto Background cleaning, and resumable retouch projects.

</td>
<td width="54%">

<a href="assets/readme/retouch.mp4"><picture><source srcset="assets/readme/retouch.gif" type="image/gif"><img src="assets/readme/retouch_poster.jpg" alt="Source-locked retouch workspace with dual canvases and filmstrip" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Exclusion masks &amp; stack curation

Curate frames with range selection and exposure-reference picking, and paint per-frame exclusion masks directly on the source canvas to keep unwanted regions out of fusion.

</td>
<td width="54%">

<a href="assets/readme/masks.mp4"><picture><source srcset="assets/readme/masks.gif" type="image/gif"><img src="assets/readme/masks_poster.jpg" alt="Per-frame exclusion mask brush and stack curation" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Batch processing, Queue &amp; Watch Folder

Process multiple stack folders and video files together with optional grouped substack fusion, persistent Render Queue scheduling, and Watch Folder arrival review.

</td>
<td width="54%">

<a href="assets/readme/batch.mp4"><picture><source srcset="assets/readme/batch.gif" type="image/gif"><img src="assets/readme/batch_poster.jpg" alt="Batch processing dialog with stack folders and video inputs" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Stack video, scale bars &amp; overlays

Add calibrated publication scale bars, styled labels, and watermarks with live preview, or export input and registered stacks as MP4/HEVC/ProRes/GIF and multi-page TIFF.

</td>
<td width="54%">

<a href="assets/readme/overlays.mp4"><picture><source srcset="assets/readme/overlays.gif" type="image/gif"><img src="assets/readme/overlays_poster.jpg" alt="Scale bar, watermark, and stack video export dialogs" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Agent-drivable desktop

Automate the live desktop app through a token-protected local channel (`openfocus ctl`): load stacks, configure methods, render, open dialogs, and capture screenshots.

[Protocol →](docs/AGENT_CONTROL_SPEC.md) · [Skill →](skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="assets/readme/agent.mp4"><picture><source srcset="assets/readme/agent.gif" type="image/gif"><img src="assets/readme/agent_poster.jpg" alt="An agent driving the live OpenFocus GUI via openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Also included:**

- **Microscopy &amp; stitching** — 16-bit OME-TIFF Z-stacks, calibrated microscope scan stitching (TIFF/BigTIFF), and automatic persistent sensor defect repair. Enable experimental features in Advanced Settings to use desktop stitching.
- **RAW &amp; color management** — camera RAW/HEIC decoding, native AHD demosaicing, monitor ICC display management, and mixed-profile 16-bit wide-gamut fusion.
- **Headless CLI &amp; darktable** — reusable recipes, EXIF focus ordering, video inputs, darktable export/re-import, `--dry-run`, `--resume`, and JSON output.
- **Projects &amp; recovery** — saved exclusion masks, resumable retouch projects, undo/redo, crash recovery, and 12 UI languages.

**Methods &amp; runtime:**

- **Fusion &amp; alignment** — 7 stable classical methods (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), experimental neural **StackMFF V4** (`--experimental`), legacy **StackMFF V1–V3** (`--legacy`), and 5 alignment modes. See [fusion methods](docs/FUSION_METHODS.md).
- **Acceleration** — OpenCL GPU + native CPU kernels for classical fusion/alignment; bundled ONNX Runtime plus optional TensorRT, PyTorch CUDA, and PyTorch MPS packs for neural models, with automatic CPU fallback. See [GPU support](docs/GPU_SUPPORT.md).
- **Large-stack pipeline** — full-source decoding (never substituted with display previews), adaptive tiling, and disk-backed intermediates keep memory bounded on deep or high-megapixel stacks.

<a id="install"></a>
## ⬇️ Install

Download desktop builds for Windows x64, macOS (Apple Silicon and Intel), and Linux x86-64 from the [OpenFocus website](https://openfocus.top/#download) or [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases). Desktop updates use the stable channel by default, with optional beta opt-in in Advanced Settings.

On macOS (Apple Silicon or Intel) or Linux (headless CLI), install from a terminal:

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

On Windows, install from PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

To download the Windows installer without running it:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

For first-launch notes, see the [user manual](./docs/USER_MANUAL_EN.md#16-troubleshooting).

### 🤖 Agent integration

The desktop app starts a token-protected local control channel automatically. Use `openfocus ctl` (with `PyQt6` installed if calling from the headless PyPI package) to drive the live GUI, or run the built-in verification tools:

- Skill: [`skills/openfocus-control/SKILL.md`](skills/openfocus-control/SKILL.md)
- Protocol &amp; command reference: [`docs/AGENT_CONTROL_SPEC.md`](docs/AGENT_CONTROL_SPEC.md)
- Automated smoke &amp; sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Command Line Usage

Install the headless CLI on Windows, macOS, or Linux:

```bash
pip install openfocus
openfocus inspect ./stack_folder                  # check frames, bit depth & RAM estimate
openfocus preview ./stack_folder -m openfocus_a -r 1 -s 1   # fast proxy preview
openfocus fuse ./stack_folder -m openfocus_a -r 1 -s 1      # full-res (auto-aligned & named)
openfocus batch ./stackA ./stackB -d ./results --resume     # batch folders
openfocus doctor --json                                     # hardware & C++17 kernel check
```

Legacy flat syntax (`openfocus -i ./stack_folder -o ./result/fused.png`) stays 100% supported. Pass bare `--json` to any subcommand for structured JSON stdout output (human- and agent-ready). See the [CLI Guide](./docs/CLI.md) and [User Manual](./docs/USER_MANUAL_EN.md#14-command-line-interface).

<a id="community"></a>
## Community &amp; Support

Questions, ideas, or tricky stacks? Join our Discord or WeChat communities below (replies from Beijing, UTC+8).

- **Docs** — [User Manual](./docs/USER_MANUAL_EN.md) (12 languages) · [Changelog](./CHANGELOG.md) · [Performance](./docs/PERFORMANCE.md) · [Fusion methods](./docs/FUSION_METHODS.md) · [Privacy](./docs/PRIVACY.md)
- **Citation** — [CITATION.cff](./CITATION.cff); releases are archived on Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Feedback** — open an [issue](https://github.com/Xinzhe99/OpenFocus/issues) for bugs, stacks, and feature requests

<table>
  <tr>
    <th align="center">WeChat group</th>
    <th align="center">Official account</th>
    <th align="center">Discord</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-group" alt="QR code for the OpenFocus WeChat group" width="260"></td>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-official-account" alt="QR code for the OpenFocus WeChat official account" width="260"></td>
    <td align="center" valign="top"><a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="QR code to join the OpenFocus Discord community" width="260"></a></td>
  </tr>
</table>

**Support OpenFocus:** If OpenFocus saves you time, you can buy us a coffee via Alipay or [PayPal](https://paypal.me/XinZEN0602). Include your username in the note for permanent project acknowledgment.

<table>
  <tr>
    <th align="center">Alipay · China</th>
    <th align="center">PayPal · International</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/alipay" alt="Alipay QR code to support OpenFocus" width="260"></td>
    <td align="center" valign="top"><a href="https://paypal.me/XinZEN0602"><img src="https://account.openfocus.top/v1/qr/paypal" alt="PayPal QR code with the PayPal mark; scan or click to support OpenFocus" width="260"></a><br><a href="https://paypal.me/XinZEN0602">Scan or click to donate via PayPal</a></td>
  </tr>
</table>

<a id="license"></a>
## License

OpenFocus — including the desktop and CLI application, **OpenFocus A, B, and C**, and the bundled **StackMFF** series (V1–V4) models and wrappers — is released under the [Apache License, Version 2.0](./LICENSE). See [NOTICE](./NOTICE).

Other bundled fusion and registration algorithms (such as Guided Filter, GFG-FGF, DCT, DTCWT, and OpenCV-based registration methods) and third-party dependencies remain governed by their respective licenses; see [THIRD_PARTY_NOTICES.md](./docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Developing

Run from a checkout:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Install development dependencies and run tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Or run the parallel test runner used by CI:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

Unified verification gate (CI and agents):

```bash
python tools/verify.py arch            # static guardrails, ruff, mypy, manuals, static tests — no GUI
python tools/verify.py fast --changed  # arch plus targeted tests for changed paths
```

Profiles: `arch`, `fast`, `headless`, `gui`, `full`; layer boundaries in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

On a headless host, set `QT_QPA_PLATFORM=offscreen`. Keep algorithm descriptors in `core/algorithms.py`, shared processing in `core`/`utils`, and UI orchestration in `controllers`.

- Packaging with PyInstaller: [docs/BUILD_COMMANDS.md](./docs/BUILD_COMMANDS.md)
- Adding an algorithm: [CONTRIBUTING.md](./CONTRIBUTING.md) · [Extensibility spec](./docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
