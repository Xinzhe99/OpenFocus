<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Een nieuw tijdperk voor professionele focus-stacking-workstations.</strong></p>

<p align="center">
  Elf fusie-algoritmen, vijf uitlijningsmodi, interactieve Live Preview, 3D-diepteoppervlakken en brongebonden retouche voor macro, microscopie en industrie — 16-bit van begin tot eind, headless CLI en UI in twaalf talen.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3fb950" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%26%20Intel-000000?logo=apple&logoColor=white" alt="macOS (Apple Silicon / Intel)">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Downloaden</a> ·
  <a href="../USER_MANUAL_NL.md">Docs</a> ·
  <a href="../../CHANGELOG.md">Changelog</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.pt.md">Português</a> ·
  <a href="README.it.md">Italiano</a> ·
  <strong>Nederlands</strong> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="OpenFocus-werkruimte met 2K-demostapel van 29 frames en veegvergelijking" width="880"><br>
  <sub>Demostapelfotografie © 悦悦GAKU · beschikbaar in de app via <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 Nieuws

> [!NOTE]
> **OpenFocus 2.1.4** biedt GPU-versnelde OpenFocus A/B/C-fusie, interactieve Live Preview, 3D-oppervlak en HTML5-diepte-export, uitsluitingsmaskers per frame, stapelvideo-export, OME-TIFF & gekalibreerde microscoop-stitching, ICC-kleurbeheer, darktable CLI-integratie en de 2K-demostapel op aanvraag. [Downloaden](https://openfocus.top/#download) · [Changelog](../../CHANGELOG.md)

📸 Als je beelden publiceert die met OpenFocus zijn gemaakt, stellen we een vermelding zoals deze erg op prijs (optioneel):

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Functies

<table>
<tr>
<td width="46%" valign="middle">

### Snelle fusie & Live Preview

Stel straal, smoothing en feather voor OpenFocus A/B/C realtime bij met gesplitste weergave vóór de volledige render.

[Fusiemethoden →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Live Preview past OpenFocus B-parameters realtime aan" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Veegvergelijking & 1:1-inspectie

Blader langs de scherptecurve, sleep de A/B-scheidingslijn tussen bronframe en resultaat en bekijk echte 1:1-pixels.

[Handleiding →](../USER_MANUAL_NL.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Versleepbare A/B-veegvergelijking en 1:1-inspectie" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Methodevergelijking

Render klassieke en AI-methoden eenmaal en vergelijk ze naast elkaar op dezelfde uitsnede. Neem het beste resultaat of de instellingen over.

[Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Zij-aan-zij vergelijking van fusiemethoden" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Dieptekaart, 3D & metingen

Schat diepte met acht methoden, kalibreer fysieke Z, meet lijnprofielen en staphoogten (CSV) en exporteer 32-bit float TIFF, OBJ, stereo of 3D HTML.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Ingekleurde dieptekaart en 3D-oppervlakviewer" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Brongebonden retouche & Auto Background

Schilder details terug uit echte bronframes met gesynchroniseerde zoom/pan, ongedaan maken per streek, scherpte-/diepte-overlays en hervatbare projecten.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Retouchewerkruimte met dubbele weergave en filmstrip" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Uitsluitingsmaskers & stapelselectie

Kies bereikselecties en belichtingsreferenties en schilder uitsluitingsmaskers per frame vóór de fusie.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Penseel voor uitsluitingsmaskers per frame" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Batch, Renderwachtrij & Watch Folder

Verwerk meerdere mappen en videobestanden samen met gegroepeerde substack-fusie, persistente wachtrij en aankomstcontrole.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Batchverwerking met stapelmappen en videobestanden" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Stapelvideo, schaalbalken & overlays

Voeg gekalibreerde schaalbalken, bijschriften en watermerken met live voorvertoning toe of exporteer stapels als MP4/HEVC/ProRes/GIF en TIFF.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Schaalbalk, watermerk en stapelvideo-export" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Bestuurbaar door agents

Automatiseer de desktop-app via een met token beveiligd lokaal kanaal (<code>openfocus ctl</code>).

[Protocol →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Een agent bestuurt de live GUI via openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Ook inbegrepen:**

- **Microscopie & stitching** — 16-bit OME-TIFF Z-stapels, gekalibreerde scan-stitching (TIFF/BigTIFF) en automatisch herstel van vaste sensordefecten. Schakel experimentele functies in de geavanceerde instellingen in om te kunnen stitchen.
- **RAW & kleurbeheer** — RAW/HEIC-decodering, native AHD-demosaicing, monitor-ICC en 16-bit fusie van gemengde profielen.
- **Headless CLI & darktable** — herbruikbare recepten, EXIF-focussortering, video-invoer, darktable-koppeling, `--dry-run`, `--resume` en JSON.
- **Projecten & herstel** — opgeslagen maskers, hervatbare retoucheprojecten, ongedaan maken/opnieuw, crashherstel en 12 UI-talen.

**Methoden & runtime:**

- **Fusie & uitlijning** — 7 stabiele klassieke methoden (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), experimentele **StackMFF V4** (`--experimental`), legacy **StackMFF V1–V3** (`--legacy`) en 5 uitlijningsmodi. Zie [fusiemethoden](../../docs/FUSION_METHODS.md).
- **Versnelling** — OpenCL GPU + native CPU-kernels voor klassieke methoden; ingebouwde ONNX Runtime plus optionele TensorRT-, PyTorch CUDA- en MPS-pakketten met automatische CPU-fallback. Zie [GPU-ondersteuning](../../docs/GPU_SUPPORT.md).
- **Grote stapels** — volledige decodering van bronbestanden (nooit vervangen door voorvertoningen), adaptieve tiling en schijfbuffers houden het geheugen begrensd.

<a id="install"></a>
## ⬇️ Installeren

Download builds voor Windows x64, macOS (Apple Silicon / Intel) en Linux x86-64 via de [OpenFocus-website](https://openfocus.top/#download) of [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Terminalinstallatie op macOS (Apple Silicon / Intel) of Linux (headless CLI):

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

PowerShell-installatie op Windows:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Alleen het Windows-installatieprogramma downloaden:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Zie de [gebruikershandleiding](../USER_MANUAL_NL.md#16-troubleshooting) voor hulp bij de eerste start.

### 🤖 Agent-integratie

De desktop-app start automatisch een met token beveiligd lokaal besturingskanaal. Gebruik `openfocus ctl` (met `PyQt6` bij aanroep via PyPI).

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Opdrachtregel

Installeer de headless CLI op Windows, macOS of Linux:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Automatische achtergrondopschoning met behoud van de originele fusie en ontbrekende-datakaart:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Mappen gebruiken EXIF-focusstappen indien aanwezig, anders natuurlijke bestandsnaamvolgorde (`--frame-order name`). Zie de [CLI-handleiding](../USER_MANUAL_NL.md#14-command-line-interface).

<a id="community"></a>
## Community & Ondersteuning

Vragen of feedback? Word lid van Discord of WeChat (antwoorden vanuit Peking, UTC+8).

- **Docs** — [User Manual](../USER_MANUAL_NL.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Citeren** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **Feedback** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

<table>
  <tr>
    <th align="center">WeChat group</th>
    <th align="center">Official account</th>
    <th align="center">Discord</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-group" alt="WeChat group QR" width="260"></td>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-official-account" alt="WeChat official account QR" width="260"></td>
    <td align="center" valign="top"><a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Discord QR" width="260"></a></td>
  </tr>
</table>

**Steun OpenFocus:** Bespaart OpenFocus je tijd? Trakteer ons op een kop koffie via Alipay of [PayPal](https://paypal.me/XinZEN0602) met je gebruikersnaam in de opmerking.

<table>
  <tr>
    <th align="center">Alipay · China</th>
    <th align="center">PayPal · International</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/alipay" alt="Alipay QR" width="260"></td>
    <td align="center" valign="top"><a href="https://paypal.me/XinZEN0602"><img src="https://account.openfocus.top/v1/qr/paypal" alt="PayPal QR" width="260"></a><br><a href="https://paypal.me/XinZEN0602">PayPal</a></td>
  </tr>
</table>

<a id="license"></a>
## Licentie

OpenFocus — inclusief de desktop- en CLI-applicatie, **OpenFocus A, B en C**, en de meegeleverde **StackMFF**-modellen en -wrappers (V1–V4) — is uitgebracht onder de [Apache License, Version 2.0](../../LICENSE). Zie [NOTICE](../../NOTICE).

Overige meegeleverde fusie- en registratie-algoritmen (zoals Guided Filter, GFG-FGF, DCT, DTCWT en op OpenCV gebaseerde methoden) en bibliotheken van derden blijven onder hun eigen licenties vallen; zie [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Ontwikkeling

Uitvoeren vanuit broncode:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Ontwikkeltools installeren en tests draaien:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Parallelle CI-testrunner:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

Stel op een headless host `QT_QPA_PLATFORM=offscreen` in. Houd algoritmedescriptors in `core/algorithms.py`, gedeelde verwerking in `core`/`utils` en UI-orkestratie in `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Stergeschiedenis

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
