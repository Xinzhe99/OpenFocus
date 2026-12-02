<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Every pixel, its sharpest frame.</strong></p>

<p align="center">
  Eleven fusion algorithms, five alignment choices and a source-locked retouch workspace for macro, microscopy and industrial stacks. 16-bit end to end, a headless CLI, and a UI in twelve languages.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="./docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="License: Apache-2.0 and model terms"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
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
  <img src="assets/ui.png" alt="OpenFocus interface" width="880">
</p>

## 📢 News

> [!NOTE]
> **OpenFocus 2.1.2** adds video files alongside image-stack folders in Batch Processing (desktop and CLI), maximizable and F11 fullscreen workspace dialogs with a preview-first Depth Map layout and collapsible lighting controls, faster large-stack previews with on-demand 1:1 native detail, faster interactive Depth Map, Compare, Retouch, and Live Preview workflows, accelerated RAW decoding, fusion, alignment, and StackMFF V4 CUDA streaming, upgraded persistent defect cluster repair, opaque-alpha PNG handling, and smaller in-app updates from 2.1.1 on Windows, macOS Apple Silicon, and Linux x86-64. [Download](https://openfocus.top/#download) · [Changelog](./CHANGELOG.md#212---2026-12-02)

Earlier releases are in the [Changelog](./CHANGELOG.md).

📸 If you publish images created with OpenFocus, please consider adding a note such as:

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

This is not mandatory, but highly appreciated.

<a id="features"></a>
## Features

<table>
<tr>
<td width="46%" valign="middle">

### AI fusion

StackMFF V4 blends or selects sharply focused source pixels and estimates focus depth. The demo shows StackMFF V3.

[Fusion methods →](docs/FUSION_METHODS.md) · [Benchmark →](tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="assets/readme/ai.mp4"><picture><source srcset="assets/readme/ai.gif" type="image/gif"><img src="assets/readme/ai_poster.jpg" alt="StackMFF V3 versus Guided Filter on the same stack" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Wipe compare

Compare a source frame with the result using a draggable divider.

[Manual →](./docs/USER_MANUAL_EN.md)

</td>
<td width="54%">

<a href="assets/readme/wipe.mp4"><picture><source srcset="assets/readme/wipe.gif" type="image/gif"><img src="assets/readme/wipe_poster.jpg" alt="A/B wipe between a source frame and the fused result" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Method comparison

Compare methods side by side and reuse the best result or settings.

</td>
<td width="54%">

<a href="assets/readme/method-comparison.mp4"><picture><source srcset="assets/readme/method-comparison.gif" type="image/gif"><img src="assets/readme/method-comparison_poster.jpg" alt="Side-by-side comparison of fusion methods" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Depth map &amp; 3D

Create depth maps across eight depth-capable methods, calibrate physical Z, measure calibrated line profiles and step heights (CSV), export color PNG or 32-bit float TIFF depth maps, and export textured 3D OBJ surfaces.

</td>
<td width="54%">

<a href="assets/readme/depth.mp4"><picture><source srcset="assets/readme/depth.gif" type="image/gif"><img src="assets/readme/depth_poster.jpg" alt="Depth map and 3D surface of the same stack" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Source-locked retouch

Paint details from contributing source frames onto the fused result, mask out unwanted regions per frame before fusion, and save resumable retouch projects with full undo/redo history. Auto background swaps a messy stacked background for one real frame and shows where no frame saw the scene clearly.

</td>
<td width="54%">

<a href="assets/readme/retouch.mp4"><picture><source srcset="assets/readme/retouch.gif" type="image/gif"><img src="assets/readme/retouch_poster.jpg" alt="Retouch workspace with source frame and result" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Batch processing

Process multiple stack folders and video files (MP4, AVI, MOV, MKV, WMV, FLV, WebM) at once, with optional grouped fusion for large stacks and Watch Folder arrival review.

</td>
<td width="54%">

<a href="assets/readme/batch.mp4"><picture><source srcset="assets/readme/batch.gif" type="image/gif"><img src="assets/readme/batch_poster.jpg" alt="Batch processing dialog" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Publication scale bars

Add calibrated scale bars to images and exports.

[Manual →](./docs/USER_MANUAL_EN.md)

</td>
<td width="54%">

<a href="assets/readme/scalebar.mp4"><picture><source srcset="assets/readme/scalebar.gif" type="image/gif"><img src="assets/readme/scalebar_poster.jpg" alt="Scale bar dialog with a live preview" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Captions and labels

Add styled labels and captions to source frames, aligned stacks, or results.

</td>
<td width="54%">

<a href="assets/readme/labels.mp4"><picture><source srcset="assets/readme/labels.gif" type="image/gif"><img src="assets/readme/labels_poster.jpg" alt="Label manager with a live preview" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Agent-drivable

Control the desktop app through a token-protected local channel.

[Protocol →](docs/AGENT_CONTROL_SPEC.md) · [Skill →](skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="assets/readme/agent.mp4"><picture><source srcset="assets/readme/agent.gif" type="image/gif"><img src="assets/readme/agent_poster.jpg" alt="An agent drives the live GUI: load, AI render, compare, retouch, wipe, depth, labels" width="100%" /></picture></a>

</td>
</tr>
</table>

**Also in the box:**

- **Workflow** — stack browser, sharpness curve, original-pixel zoom and loupe, ROI, per-frame exclusion masks, exposure reference selection, Watch Folder arrival review, and reusable settings.
- **Microscopy** — 16-bit processing, TIFF &amp; OME-TIFF Z-stacks, calibrated microscope scan stitching (TIFF/BigTIFF), per-channel RGB exposure balancing, automatic persistent defect repair, calibration, and dust correction.
- **Image formats** — monitor ICC display color management, wide-gamut 16-bit mixed-profile fusion, supported transparent &amp; opaque RGBA PNG stacks, RAW/HEIC, video files, and ICC profile preservation.
- **Headless CLI** — batch folders and video files, darktable CLI export/re-import integration, reusable recipes, EXIF focus ordering, auto background, `--experimental` / `--legacy` tiers, and JSON output.
- **Projects and recovery** — session files, resumable retouch projects, saved per-frame exclusion masks, undo/redo, and crash recovery.
- **Languages** — twelve UI languages with automatic locale detection.
- **Memory** — bounded frame/tile work, disk-backed intermediates and neural models loaded only when selected.

OpenFocus A, B and C, Guided Filter, GFG-FGF, DCT and DTCWT are the stable
fusion methods. StackMFF V4 requires **Enable experimental features** in
Advanced Settings or `--experimental` in the CLI. For StackMFF V1/V2/V3,
choose **Enable legacy features** or pass `--legacy`.

StackMFF V1–V4 run with the bundled ONNX Runtime. **Settings → AI acceleration
components** can install TensorRT and PyTorch CUDA on compatible Windows NVIDIA
systems, PyTorch CUDA on Linux NVIDIA systems, and PyTorch MPS on Apple Silicon.
With GPU acceleration enabled, OpenFocus tries the installed native engine,
then an available ONNX Runtime accelerator, then CPU. Diagnostics record the
engine used by the model. See [GPU support](docs/GPU_SUPPORT.md).

Neural inference adapts spatial tile size to available resources while keeping
all focal frames in each inference. Imported frames and alignment scratch can
use disk-backed storage. Large stacks still require enough free temporary disk
space and available memory for decoding, model workspaces and full-size output;
they may be rejected when those resources are insufficient. StackMFF V2's
spatial tiling is an approximation of whole-image inference and can change the
result. See [fusion methods](docs/FUSION_METHODS.md).

JPEG/RAW display previews use embedded data when available. Processing and
original-pixel inspection decode the source independently; a small preview never
replaces the pixels used for fusion. Keep enough free RAM and temporary disk
space for the selected source, processing workspace and full-size result.

<a id="install"></a>
## ⬇️ Install

The OpenFocus website offers stable desktop builds for Windows x64, macOS Apple Silicon and Linux x86-64. Extract the Linux archive and run `OpenFocus/OpenFocus`. Desktop updates use the stable channel by default. Enable beta updates in Advanced Settings or the welcome dialog to receive newer prereleases. Linux desktop updates are installed manually from the download page. [Desktop downloads](https://openfocus.top/#download) · [Release history](https://github.com/Xinzhe99/OpenFocus/releases)

On macOS (Apple Silicon) or Linux, install from a terminal. On Linux this
command installs the headless CLI; on macOS it installs the app in `~/Applications`.

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

On Windows, run the installer from PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

To download the Windows installer without running it:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

For installation and first-launch help, see the [user manual](./docs/USER_MANUAL_EN.md#16-troubleshooting).

### 🤖 Agent integration

The desktop app starts a token-protected local agent channel automatically.
Use `openfocus ctl` for typed commands or generic UI actions against the live
window. Agents can load stacks, render, export, open and fill dialogs,
answer file pickers, send mouse/keyboard events and take screenshots.

The `pip install openfocus` package is headless. To use its `ctl` command
with a separately running desktop app, also install PyQt6 (`pip install PyQt6`).
The wheel cannot launch the desktop app; use the desktop build or a checkout.

- Skill: [`skills/openfocus-control/SKILL.md`](skills/openfocus-control/SKILL.md)
- Protocol and command reference: [`docs/AGENT_CONTROL_SPEC.md`](docs/AGENT_CONTROL_SPEC.md)
- End-to-end runner: `python tools/agent_gui_smoke.py --launch`
- Every-action sweep: `python tools/agent_action_sweep.py --launch`

With `--launch`, these tools read the current desktop's saved sign-in or the
one in `--account-profile DIRECTORY`. They start a private desktop profile,
disable automatic reports and usage sharing, and remove the private copy of
the credential after startup.


### 💻 Command Line Usage

Or install the CLI on Windows, macOS and Linux — the same pipeline, no GUI stack:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

For unattended background replacement while retaining the original fusion and
its missing-data map:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Folder inputs use EXIF focus steps when every frame supplies them and the
near-to-far step direction is known; otherwise they keep natural filename order. Use `--frame-order name` to force filename order;
explicitly listed files retain their supplied order.

Recipes preserve native RAW conversion mode and batch output format. Run
transient duplicate and alignment reports through direct CLI invocations.

See the [CLI manual](./docs/USER_MANUAL_EN.md#14-command-line-interface).

<a id="community"></a>
## Community & Support

Questions, ideas or feedback? Scan the Discord QR code to join our community. We reply as soon as we can from Beijing (UTC+8).

- **Docs** — [User Manual](./docs/USER_MANUAL_EN.md) (twelve languages) · [Changelog](./CHANGELOG.md) · [Performance](./docs/PERFORMANCE.md) · [Fusion methods](./docs/FUSION_METHODS.md)
- [Privacy policy](./docs/PRIVACY.md)
- **Citation** — [CITATION.cff](./CITATION.cff); every release is archived on Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Feedback** — open an [issue](https://github.com/Xinzhe99/OpenFocus/issues) for bugs, ideas and algorithm work
- **Credits** — each fusion/registration algorithm keeps its original research licence; StackMFF V3 lives at [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

Scan a QR code to join the OpenFocus Discord or WeChat group, or follow our official WeChat account.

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

**Support OpenFocus:** If you enjoy the software, you can buy us a coffee via Alipay in China or [PayPal](https://paypal.me/XinZEN0602) internationally. Include your username in the payment note and we will permanently acknowledge it in the project as a thank-you.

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

The OpenFocus application is released under the [Apache License, Version 2.0](./LICENSE).
See [NOTICE](./NOTICE). StackMFF components have their own license terms.

The retrained StackMFF V1 and V2 models, weights, and associated wrapper and
inference code are governed by the [StackMFF V3 License 1.0](./docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives).
The licensor's prior written permission is required to redistribute these
components, including copies extracted from OpenFocus, to incorporate them into
projects made available outside your organization, or to use them commercially.

The bundled original StackMFF V3 v2.0 snapshot is licensed under MIT. See
[THIRD_PARTY_NOTICES](./docs/THIRD_PARTY_NOTICES.md) for full provenance and
third-party license terms.

<a id="developing"></a>
## Developing

Run from a checkout:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Install the shared development tools and run the regression suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

CI runs the full suite as consecutive slices, one pytest process per CPU core,
which takes a fraction of the single-process time:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

Add `--jobs N` to use fewer processes than cores.

On a headless host, set `QT_QPA_PLATFORM=offscreen`. CI uses these same dependency
files on Windows, macOS and Linux. A change to processing, cancellation or GUI
state also needs a real CLI/desktop smoke run; tests alone do not exercise the
packaged application.

Keep algorithm descriptors in `core/algorithms.py`, shared processing in
`core`/`utils`, and UI snapshots/dialog orchestration in the controllers. New
methods declare parameters, resource estimates and capabilities once; consumers
derive their choices from that descriptor. Preserve bit depth, source order,
cooperative cancellation and the admitted thread/RAM limits.

Packaging with PyInstaller: [docs/BUILD_COMMANDS.md](./docs/BUILD_COMMANDS.md).

Adding a fusion or registration algorithm: [CONTRIBUTING.md](./CONTRIBUTING.md).
The [extensibility specification](./docs/ALGORITHM_EXTENSIBILITY_SPEC.md) defines
the shared registration, parameter, execution and persistence contracts.

<a id="star-history"></a>
## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
