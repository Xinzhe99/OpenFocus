<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Una nuova era per le workstation professionali di focus stacking.</strong></p>

<p align="center">
  Undici algoritmi di fusione, cinque modalità di allineamento, Live Preview interattivo, superfici 3D di profondità e ritocco ancorato alle sorgenti per macro, microscopia e industria — 16 bit end-to-end, CLI headless e UI in dodici lingue.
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
  <a href="#install">Scarica</a> ·
  <a href="../USER_MANUAL_IT.md">Documentazione</a> ·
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
  <strong>Italiano</strong> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="Area di lavoro OpenFocus con stack demo 2K da 29 fotogrammi e confronto a tendina" width="880"><br>
  <sub>Fotografie dello stack demo © 悦悦GAKU · disponibili in-app tramite <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 Novità

> [!NOTE]
> **OpenFocus 2.1.4** introduce OpenFocus A/B/C accelerato da GPU, Live Preview interattivo, esportazione di profondità 3D e HTML5, maschere di esclusione per fotogramma, esportazione video dello stack, OME-TIFF e stitching calibrato da microscopio, gestione colore ICC, integrazione CLI darktable e stack demo 2K su richiesta. [Scarica](https://openfocus.top/#download) · [Changelog](../../CHANGELOG.md)

📸 Se pubblichi immagini create con OpenFocus, considera di aggiungere una nota come:

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Funzionalità

<table>
<tr>
<td width="46%" valign="middle">

### Fusione rapida e Live Preview

Regola raggio, levigatura e sfumatura di OpenFocus A/B/C in tempo reale con confronto diviso prima del render completo.

[Metodi →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Live Preview con regolazione in tempo reale di OpenFocus B" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Confronto a tendina e ispezione 1:1

Scorri i fotogrammi sulla curva di nitidezza, trascina il divisore A/B tra sorgente e risultato ed esamina i pixel reali 1:1.

[Manuale →](../USER_MANUAL_IT.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Confronto A/B trascinabile e ispezione 1:1" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Confronto metodi

Elabora metodi classici e AI in un'unica passata e confrontali fianco a fianco sullo stesso ritaglio. Adotta il migliore o i suoi parametri.

[Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Confronto affiancato tra i metodi di fusione" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mappa di profondità, 3D e misure

Stima la profondità su otto metodi, calibra l'asse Z fisico, misura profili e gradini (CSV) ed esporta TIFF float 32-bit, OBJ testurizzato, stereo o HTML 3D.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Mappa di profondità e visualizzatore 3D" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Ritocco ancorato e Auto Background

Dipingi dettagli dai fotogrammi sorgenti con zoom/pan sincronizzati, annulla per tratto, mappe di nitidezza/profondità, pulizia sfondo e progetti riprendibili.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Spazio di ritocco con doppia vista e pellicola" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Maschere di esclusione e selezione stack

Seleziona intervalli e riferimento di esposizione e dipingi maschere di esclusione per fotogramma prima della fusione.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Pennello maschera di esclusione per fotogramma" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Batch, Coda render e Cartella osservata

Elabora più cartelle e video insieme con fusione a substack, Coda persistente e controllo arrivi della Cartella osservata.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Elaborazione batch con cartelle e file video" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Video dello stack, scale e sovrapposizioni

Aggiungi barre di scala calibrate, etichette e filigrane con anteprima dal vivo, o esporta stack in MP4/HEVC/ProRes/GIF e TIFF multipagina.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Barra di scala, filigrana ed esportazione video stack" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Desktop controllabile da agenti

Automatizza l'app desktop tramite un canale locale protetto da token (<code>openfocus ctl</code>).

[Protocollo →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agente che guida la GUI tramite openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Inoltre:**

- **Microscopia e stitching** — stack Z OME-TIFF 16 bit, stitching calibrato (TIFF/BigTIFF) e riparazione automatica dei difetti persistenti del sensore. Attiva le funzioni sperimentali nelle impostazioni avanzate per usare lo stitching.
- **RAW e gestione colore** — decodifica RAW/HEIC, demosaicizzazione AHD nativa, profili ICC monitor e fusione 16 bit a profili misti.
- **CLI headless e darktable** — ricette riutilizzabili, ordinamento EXIF, input video, flusso darktable, `--dry-run`, `--resume` e JSON.
- **Progetti e ripristino** — maschere salvate, progetti di ritocco riprendibili, annulla/ripeti, ripristino crash e 12 lingue.

**Metodi e runtime:**

- **Fusione e allineamento** — 7 metodi classici stabili (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), neurale sperimentale **StackMFF V4** (`--experimental`), legacy **StackMFF V1–V3** (`--legacy`) e 5 modalità di allineamento. Vedi [metodi](../../docs/FUSION_METHODS.md).
- **Accelerazione** — GPU OpenCL + CPU nativa per i metodi classici; ONNX Runtime integrato e pacchetti opzionali TensorRT, PyTorch CUDA e MPS con fallback CPU automatico. Vedi [supporto GPU](../../docs/GPU_SUPPORT.md).
- **Stack grandi** — decodifica completa indipendente dei file sorgenti (mai sostituita dalle anteprime), tiling adattivo e file temporanei su disco.

<a id="install"></a>
## ⬇️ Installazione

Scarica le build per Windows x64, macOS (Apple Silicon / Intel) e Linux x86-64 dal [sito OpenFocus](https://openfocus.top/#download) o da [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Installazione da terminale su macOS (Apple Silicon / Intel) o Linux (CLI headless):

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Installazione PowerShell su Windows:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Scarica solo l'installer Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Vedi il [manuale utente](../USER_MANUAL_IT.md#16-troubleshooting) per il primo avvio.

### 🤖 Integrazione agenti

L'app avvia automaticamente un canale locale protetto da token. Usa `openfocus ctl` (con `PyQt6` se usato da PyPI).

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Riga di comando

Installa la CLI headless su Windows, macOS o Linux:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Pulizia automatica dello sfondo mantenendo fusione originale e mappa dati mancanti:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Le cartelle usano i passi EXIF se presenti o l'ordine naturale dei nomi (`--frame-order name`). Vedi il [manuale CLI](../USER_MANUAL_IT.md#14-command-line-interface).

<a id="community"></a>
## Comunità e Supporto

Domande o idee? Unisciti a Discord o WeChat (rispondiamo da Pechino, UTC+8).

- **Docs** — [User Manual](../USER_MANUAL_IT.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Citazione** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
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

**Sostieni OpenFocus:** Se OpenFocus ti fa risparmiare tempo, offrici un caffè via Alipay o [PayPal](https://paypal.me/XinZEN0602) indicando il tuo username.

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
## Licenza

OpenFocus — inclusi l'app desktop e CLI, **OpenFocus A, B e C** e i modelli e wrapper **StackMFF** (V1–V4) — è rilasciato sotto [Apache License, Version 2.0](../../LICENSE). Vedi [NOTICE](../../NOTICE).

Gli altri algoritmi di fusione e registrazione inclusi (Guided Filter, GFG-FGF, DCT, DTCWT e metodi basati su OpenCV) e le librerie di terze parti restano soggetti alle rispettive licenze; vedi [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Sviluppo

Avvio da sorgente:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Installa gli strumenti di sviluppo ed esegui i test:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Esecuzione parallela usata in CI:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

Su host senza schermo imposta `QT_QPA_PLATFORM=offscreen`. Mantieni i descrittori in `core/algorithms.py`, l'elaborazione in `core`/`utils` e la logica UI in `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Cronologia stelle

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
