<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Jedes Pixel aus seinem schärfsten Bild.</strong></p>

<p align="center">
  Elf Fusionsverfahren, fünf Ausrichtungsoptionen (einschließlich keiner Ausrichtung) und eine quellengebundene Retusche für Makro-, Mikroskopie- und Industriestapel. 16 Bit durchgängig, eine Headless-CLI und eine Oberfläche in zwölf Sprachen.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Lizenz: Apache 2.0 und Modellbedingungen"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 für Desktop und CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Download</a> ·
  <a href="../USER_MANUAL_DE.md">Dokumentation</a> ·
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
  <img src="../../assets/ui.png" alt="OpenFocus-Oberfläche" width="880">
</p>

## 📢 News

> [!NOTE]
> **OpenFocus 2.1.2** unterstützt Videodateien neben Bildstapel-Ordnern in der Stapelverarbeitung (Desktop und CLI), maximierbare und per F11 im Vollbild nutzbare Arbeitsdialoge mit vorschauorientierter Tiefenkarte und ausklappbarer Beleuchtungssteuerung, schnellere Vorschauen großer Stapel mit 1:1-Detailabruf bei Bedarf, flüssigere Abläufe in Tiefenkarte, Vergleich, Retusche und Live-Vorschau, beschleunigte RAW-Dekodierung, Fusion, Ausrichtung und StackMFF-V4-CUDA-Streaming, verbesserte Reparatur dauerhafter Defektcluster, Behandlung deckender Alpha-PNGs sowie kleinere In-App-Updates von 2.1.1 unter Windows, macOS Apple Silicon und Linux x86-64. [Download](https://openfocus.top/#download) · [Änderungsprotokoll](../../CHANGELOG.md#212---2026-12-02)

Ältere Versionen stehen im [Änderungsprotokoll](../../CHANGELOG.md).

📸 Wenn Sie mit OpenFocus erstellte Bilder veröffentlichen, freuen wir uns über einen Hinweis wie:

> Erstellt mit OpenFocus — https://github.com/Xinzhe99/OpenFocus

Das ist nicht verpflichtend, aber sehr willkommen.

<a id="features"></a>
## Funktionen

<table>
<tr>
<td width="46%" valign="middle">

### KI-Fusion

StackMFF V4 wählt oder mischt im Streaming-Verfahren scharfe Quellpixel und schätzt die Fokustiefe. Die Demo zeigt StackMFF V3.

[Fusionsverfahren →](../../docs/FUSION_METHODS.md) · [Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 gegen Guided Filter auf demselben Stapel" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Wischvergleich

Vergleichen Sie Quellbild und Fusionsergebnis mit einem verschiebbaren Trenner.

[Handbuch →](../USER_MANUAL_DE.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="A/B-Wischvergleich zwischen Quellbild und Fusionsergebnis" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Methodenvergleich

Vergleichen Sie Verfahren nebeneinander und übernehmen Sie das Ergebnis oder seine Einstellungen.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Acht Fusionsverfahren im direkten Vergleich" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Tiefenkarte &amp; 3D

Erstellen Sie Tiefenkarten mit acht tiefenfähigen Verfahren, kalibrieren Sie physisches Z, messen Sie kalibrierte Linienprofile und Stufenhöhen (CSV), exportieren Sie Farb-PNG- oder 32-Bit-Float-TIFF-Tiefenkarten sowie texturierte 3D-OBJ-Oberflächen.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Tiefenkarte und 3D-Oberfläche desselben Stapels" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Quellengebundene Retusche

Malen Sie Details aus Quellbildern direkt ins Ergebnis, maskieren Sie unerwünschte Bereiche pro Bild vor der Fusion und speichern Sie fortsetzbare Retusche-Projekte samt Rückgängig/Wiederholen-Verlauf. Der automatische Hintergrund ersetzt einen unruhigen gestackten Hintergrund durch ein echtes Einzelbild und markiert Bereiche ohne scharfes Quellbild.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Retusche mit Quellbild und Ergebnis" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Stapelverarbeitung

Verarbeiten Sie mehrere Stapelordner und Videodateien (MP4, AVI, MOV, MKV, WMV, FLV, WebM) auf einmal — mit optionaler Gruppenfusion und Prüfung neuer Dateien im Überwachungsordner.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Dialog für Stapelverarbeitung" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Maßstabsbalken für Publikationen

Fügen Sie anhand von TIFF-Metadaten oder manuell kalibrierte Maßstabsbalken zu Exporten hinzu.

[Handbuch →](../USER_MANUAL_DE.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Maßstabsbalken-Dialog mit Live-Vorschau" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Beschriftungen und Legenden

Verwalten Sie Beschriftungen und Legenden mit eigenem Geltungsbereich und Stil.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Beschriftungsverwaltung mit Live-Vorschau" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Agent-steuerbar

Steuern Sie die Desktop-App über einen token-geschützten lokalen Agent-Kanal.

[Protokoll →](../AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Ein Agent steuert die laufende GUI: laden, KI-Rendern, vergleichen, retuschieren, wischen, Tiefe, Beschriftungen" width="100%" /></picture></a>

</td>
</tr>
</table>

**Außerdem enthalten:**

- **Workflow** — Stapelbrowser, Schärfekurve, Originalpixel-Zoom und Lupe, ROI, bildweise Ausschlussmasken, Belichtungsreferenz-Auswahl, Prüfung im Überwachungsordner und wiederverwendbare Vorlagen.
- **Mikroskopie** — 16-Bit-Verarbeitung, TIFF- und OME-TIFF-Z-Stapel, kalibriertes Mikroskop-Scan-Stitching (TIFF/BigTIFF), kanalweiser RGB-Belichtungsabgleich, automatische Reparatur persistenter Sensordefekte, Kalibrierung und Staubkorrektur.
- **Bildformate &amp; Farbe** — Monitor-ICC-Farbmanagement, 16-Bit-Weitfarbraum-Fusion gemischter Profile, transparente und opake RGBA-PNG-Stapel, RAW/HEIC, Videodateien sowie ICC-Profilerhalt.
- **Headless-CLI** — Stapelordner und Videodateien, darktable-CLI-Integration, wiederverwendbare Rezepte, EXIF-Fokussortierung, automatischer Hintergrund, `--experimental` / `--legacy` sowie JSON-Ausgabe.
- **Projekte und Wiederherstellung** — `.ofproj`-Sitzungen, fortsetzbare Retusche-Projekte, gespeicherte Ausschlussmasken, Rückgängig/Wiederholen und Absturzwiederherstellung.
- **Zwölf UI-Sprachen** — automatische Erkennung; neue Sprachen ergänzen Sie in `locales/<code>.py`.
- **Speicher** — begrenzte Frame-/Kachel-Arbeit, datenträgergestützte Zwischenspeicher und Laden neuronaler Modelle erst bei Auswahl.

OpenFocus A, B und C, Guided Filter, GFG-FGF, DCT und DTCWT sind die stabilen Fusionsverfahren. StackMFF V4 erfordert **Experimentelle Funktionen aktivieren** in den Erweiterten Einstellungen oder `--experimental` in der CLI; für StackMFF V1/V2/V3 wählen Sie **Legacy-Funktionen aktivieren** oder `--legacy`.

StackMFF V1–V4 laufen mit der mitgelieferten ONNX Runtime. Über **Einstellungen → KI-Beschleunigungskomponenten** lassen sich TensorRT und PyTorch CUDA auf kompatiblen Windows-NVIDIA-Systemen, PyTorch CUDA unter Linux NVIDIA und PyTorch MPS auf Apple Silicon installieren. Bei aktivierter GPU-Beschleunigung testet OpenFocus zuerst die native Engine, dann verfügbare ONNX-Runtime-Beschleuniger und schließlich CPU; die Diagnose protokolliert die verwendete Engine. Siehe [GPU-Unterstützung](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Installation

Auf der [Downloadseite von OpenFocus](https://openfocus.top/#download) finden Sie die jeweils neueste stabile Desktop-Version für Windows, macOS und Linux x86_64. Entpacken Sie das Linux-Archiv und starten Sie `OpenFocus/OpenFocus`. Installieren Sie Linux-Desktop-Updates manuell über die Downloadseite.

Desktop-Updates nutzen standardmäßig den stabilen Kanal. Aktivieren Sie **Beta-Updates erhalten** in den erweiterten Einstellungen oder im Willkommensdialog, um Vorabversionen zu beziehen. Ältere Versionen und Vorabversionen finden Sie unter [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Hinweise zur Installation und Fehlerbehebung stehen im [Handbuch](../USER_MANUAL_DE.md).

macOS erfordert Apple Silicon. Die DMG-App wird nach `/Applications`, die Terminal-Version nach `~/Applications` installiert. Unter Linux installiert der folgende Terminalbefehl die Headless-CLI.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run
curl -fsSL https://openfocus.top/install.sh | sh
```

Unter Windows führen Sie den Installer aus PowerShell aus:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Das Windows-Setup direkt herunterladen:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Agent-Integration

Die Desktop-App startet automatisch einen token-geschützten lokalen Agent-Kanal. Verwenden Sie `openfocus ctl` für typisierte Befehle oder generische UI-Aktionen gegen das laufende Fenster. Agenten können Stapel laden, rendern, exportieren, Dialoge öffnen und ausfüllen, Dateiauswahl-Dialoge beantworten, Maus- und Tastaturereignisse senden und Screenshots aufnehmen.

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Protokoll und Befehlsreferenz: [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- End-to-End-Runner: `python tools/agent_gui_smoke.py --launch`
- Durchlauf aller Aktionen: `python tools/agent_action_sweep.py --launch`

### 💻 Kommandozeile

Installieren Sie die separate Headless-CLI mit `pip` unter Windows, macOS oder Linux. Sie bietet dieselbe Verarbeitung ohne grafische Oberfläche.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Siehe das [CLI-Handbuch](../USER_MANUAL_DE.md#14-kommandozeilenschnittstelle).

<a id="community"></a>
## Community & Support

Fragen, Ideen oder Feedback? Scannen Sie den QR-Code, um unserer Discord-Community beizutreten. Wir antworten so schnell wie möglich. Durch die Zeitverschiebung zu Peking (UTC+8) kann es zu Verzögerungen kommen.

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="QR-Code für die OpenFocus-Discord-Community" width="260"></a>

- **Dokumentation** — [Benutzerhandbuch](../USER_MANUAL_DE.md) (zwölf Sprachen) · [Änderungsprotokoll](../../CHANGELOG.md) · [Leistung](../PERFORMANCE.md) · [Fusionsverfahren](../FUSION_METHODS.md)
- **Zitation** — [CITATION.cff](../../CITATION.cff); jede Version wird auf Zenodo archiviert ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Feedback** — eröffnen Sie ein [Issue](https://github.com/Xinzhe99/OpenFocus/issues) für Fehler, Ideen und Algorithmusarbeit
- **Danksagung** — jedes Fusions- und Registrierungsverfahren behält seine ursprüngliche Forschungslizenz; StackMFF V3 liegt unter [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Lizenz

Die OpenFocus-Anwendung steht unter der [Apache-Lizenz, Version 2.0](../../LICENSE). Siehe [NOTICE](../../NOTICE). Für die StackMFF-Komponenten gelten eigene Lizenzbedingungen.

Die neu trainierten StackMFF-V1- und -V2-Modelle, Gewichte und der zugehörige Wrapper- und Inferenzcode unterliegen der [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). Die Weitergabe dieser Komponenten, auch von aus OpenFocus entnommenen Kopien, die Einbindung in Projekte, die außerhalb der eigenen Organisation verfügbar sind, und die kommerzielle Nutzung erfordern die vorherige schriftliche Genehmigung des Lizenzgebers.

Die mitgelieferte Originalversion StackMFF V3 v2.0 steht unter der MIT-Lizenz. Herkunft und vollständige Lizenzbedingungen stehen in [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Entwicklung

Aus dem Checkout starten:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Paketierung mit PyInstaller: [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Ein Fusions- oder Registrierungsverfahren hinzufügen: [CONTRIBUTING.md](../../CONTRIBUTING.md).
Die [Erweiterungsspezifikation](../ALGORITHM_EXTENSIBILITY_SPEC.md) definiert die gemeinsamen Verträge für Registrierung, Parameter, Ausführung und Persistenz.

<a id="star-history"></a>
## ⭐ Star-Verlauf

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
