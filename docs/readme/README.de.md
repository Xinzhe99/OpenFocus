<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Eine neue Ära für professionelle Focus-Stacking-Workstations.</strong></p>

<p align="center">
  Elf Fusionsalgorithmen, fünf Ausrichtungsmodi, interaktive Live-Vorschau, 3D-Tiefenflächen und quellgesicherte Retusche für Makro, Mikroskopie und Industrie — durchgehend 16 Bit, Headless-CLI und UI in zwölf Sprachen.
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
  <a href="#install">Download</a> ·
  <a href="../USER_MANUAL_DE.md">Doku</a> ·
  <a href="../../CHANGELOG.md">Änderungsprotokoll</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.es.md">Español</a> ·
  <strong>Deutsch</strong> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.pt.md">Português</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="OpenFocus-Arbeitsbereich mit 29-Aufnahmen-2K-Stapel und Schieberegler-Vergleich" width="880"><br>
  <sub>Beispielstapel-Fotografie © 悦悦GAKU · in der App über <b>File → Load Demo Stack</b> abrufbar.</sub>
</p>

## 📢 Neuigkeiten

> [!NOTE]
> **OpenFocus 2.1.4** bringt GPU-beschleunigtes OpenFocus A/B/C, interaktive Live-Vorschau, 3D-Oberflächen & interaktiven HTML5-Tiefenexport, bildweise Ausschlussmasken, Stapel-Videoexport, OME-TIFF & kalibriertes Scan-Stitching, Monitor-ICC-Farbmanagement, darktable-CLI-Integration und einen 2K-Demostapel auf Abruf. [Download](https://openfocus.top/#download) · [Änderungsprotokoll](../../CHANGELOG.md)

📸 Wenn du mit OpenFocus erstellte Bilder veröffentlichst, freuen wir uns (optional) über diesen Hinweis:

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Funktionen

<table>
<tr>
<td width="46%" valign="middle">

### Schnelle Fusion & Live-Vorschau

Passe Radius, Glättung und Feather für OpenFocus A/B/C in Echtzeit mit Split-Vergleich an, bevor du in voller Auflösung renderst.

[Fusionsverfahren →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Live-Vorschau passt OpenFocus-B-Parameter in Echtzeit an" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Schieberegler & 1:1-Prüfung

Durchsuche Quellbilder entlang der Schärfekurve, ziehe die A/B-Trennlinie zwischen Einzelbild und Fusion und prüfe echte 1:1-Pixel.

[Handbuch →](../USER_MANUAL_DE.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Verschiebbarer A/B-Vergleich und 1:1-Pixelprüfung" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Verfahrensvergleich

Rendere klassische und KI-Verfahren einmal und vergleiche alle Ergebnisse nebeneinander im selben Ausschnitt. Übernimm den Sieger oder seine Parameter.

[Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Direkter Vergleich mehrerer Fusionsverfahren" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Tiefenkarte, 3D-Fläche & Messung

Tiefe mit acht Verfahren, physische Z-Kalibrierung, Linienprofile & Stufenhöhen (CSV) sowie Export als 32-Bit-Float-TIFF, texturiertes OBJ, Stereo, Turntable und 3D-HTML.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Farbige Tiefenkarte und interaktive 3D-Ansicht" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Quellgesicherte Retusche & Auto-Hintergrund

Male Details direkt aus den beteiligten Quellaufnahmen ins Ergebnis mit synchronem Zoom/Pan, strichweisem Rückgängig, Schärfe-/Tiefen-Overlay und fortsetzbaren Projekten.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Retusche-Arbeitsbereich mit Doppelansicht und Filmstreifen" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Ausschlussmasken & Stapelkuratierung

Wähle Bereiche und Belichtungsreferenzen und male bildweise Ausschlussmasken direkt auf dem Quellbild, um Störungen vor der Fusion auszuschließen.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Bildweise Ausschlussmaske und Stapelauswahl" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Stapelverarbeitung, Queue & Watch-Folder

Verarbeite mehrere Stapelordner und Videodateien gleichzeitig, mit optionaler Teil-Stapel-Fusion, Render-Queue und Watch-Folder-Eingangsprüfung.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Stapelverarbeitung mit Ordnern und Videoeingaben" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Stapel-Video, Maßstäbe & Overlays

Füge kalibrierte Maßstabsbalken, Beschriftungen und Wasserzeichen mit Live-Vorschau hinzu oder exportiere Stapel als MP4/HEVC/ProRes/GIF und Multi-Page-TIFF.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Dialoge für Maßstabsbalken, Wasserzeichen und Videoexport" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Agentensteuerbare Desktop-App

Steuere die laufende Desktop-App automatisiert über einen token-geschützten lokalen Kanal (<code>openfocus ctl</code>).

[Protokoll →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Ein Agent steuert die laufende GUI per openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Ebenfalls enthalten:**

- **Mikroskopie & Stitching** — 16-Bit-OME-TIFF-Z-Stapel, kalibriertes Scan-Stitching (TIFF/BigTIFF) und automatische Reparatur dauerhafter Sensorfehler. Aktivieren Sie für das Stitching die experimentellen Funktionen in den erweiterten Einstellungen.
- **RAW & Farbmanagement** — Kamera-RAW/HEIC-Dekodierung, natives AHD-Demosaicing, Monitor-ICC-Vorschau und 16-Bit-Fusion gemischter Profile.
- **Headless-CLI & darktable** — wiederverwendbare Rezepte, EXIF-Fokusreihenfolge, Videoeingaben, darktable-Workflow, `--dry-run`, `--resume` und JSON.
- **Projekte & Wiederherstellung** — gespeicherte Ausschlussmasken, fortsetzbare Retuscheprojekte, Undo/Redo, Absturzwiederherstellung und 12 UI-Sprachen.

**Verfahren & Laufzeit:**

- **Fusion & Ausrichtung** — 7 stabile klassische Verfahren (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), experimentelles **StackMFF V4** (`--experimental`), Legacy **StackMFF V1–V3** (`--legacy`) und 5 Ausrichtungsmodi. Siehe [Fusionsverfahren](../../docs/FUSION_METHODS.md).
- **Beschleunigung** — OpenCL-GPU + native CPU-Kerne für klassische Verfahren; integrierte ONNX Runtime sowie optionale TensorRT-, PyTorch-CUDA- und MPS-Pakete für neuronale Modelle mit CPU-Fallback. Siehe [GPU-Unterstützung](../../docs/GPU_SUPPORT.md).
- **Große Stapel** — Unabhängige Volldekodierung der Originaldaten (nie durch Vorschaubilder ersetzt), adaptives Tiling und datenträgergestützte Zwischenspeicher begrenzen den RAM-Bedarf.

<a id="install"></a>
## ⬇️ Installation

Desktop-Pakete für Windows x64, macOS (Apple Silicon / Intel) und Linux x86-64 findest du auf der [OpenFocus-Website](https://openfocus.top/#download) oder bei [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Terminal-Installation unter macOS (Apple Silicon / Intel) oder Linux (Headless-CLI):

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

PowerShell-Installation unter Windows:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Windows-Installer nur herunterladen:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Hinweise zum ersten Start siehe [Benutzerhandbuch](../USER_MANUAL_DE.md#16-troubleshooting).

### 🤖 Agenten-Integration

Die Desktop-App startet automatisch einen token-geschützten lokalen Steuerkanal. Nutze `openfocus ctl` (mit installiertem `PyQt6` bei Aufruf über das PyPI-Paket).

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Kommandozeile

Headless-CLI unter Windows, macOS oder Linux installieren:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Unbeaufsichtigte Auto-Background-Bereinigung mit Erhalt der Originalfusion und Fehldatenkarte:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Ordner nutzen EXIF-Fokusschritte sofern vorhanden, sonst natürliche Dateinamenreihenfolge (`--frame-order name`). Siehe [CLI-Handbuch](../USER_MANUAL_DE.md#14-command-line-interface).

<a id="community"></a>
## Community & Support

Fragen, Ideen oder knifflige Stapel? Tritt unserer Discord- oder WeChat-Community bei (Antworten aus Peking, UTC+8).

- **Doku** — [User Manual](../USER_MANUAL_DE.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Zitieren** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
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

**OpenFocus unterstützen:** Wenn dir OpenFocus Zeit spart, kannst du uns über Alipay oder [PayPal](https://paypal.me/XinZEN0602) einen Kaffee spendieren (Benutzername im Verwendungszweck wird dauerhaft gewürdigt).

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
## Lizenz

OpenFocus — einschließlich Desktop- und CLI-Anwendung, **OpenFocus A, B und C** sowie den integrierten **StackMFF**-Modellen und -Wrappern (V1–V4) — steht unter der [Apache License, Version 2.0](../../LICENSE). Siehe [NOTICE](../../NOTICE).

Weitere enthaltene Fusions- und Ausrichtungsverfahren (Guided Filter, GFG-FGF, DCT, DTCWT sowie OpenCV-basierte Registrierungen) und Drittanbieterbibliotheken unterliegen ihren jeweiligen Lizenzen; siehe [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Entwicklung

Aus dem Repository starten:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Entwicklungswerkzeuge installieren und Tests ausführen:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Paralleler CI-Testlauf:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

Setze auf Headless-Systemen `QT_QPA_PLATFORM=offscreen`. Algorithmus-Deskriptoren gehören nach `core/algorithms.py`, Kernlogik nach `core`/`utils` und UI-Orchestrierung in `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Star-Verlauf

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
