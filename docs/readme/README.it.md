<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Ogni pixel, dal suo fotogramma più nitido.</strong></p>

<p align="center">
  Undici algoritmi di fusione, cinque opzioni di allineamento (inclusa nessuna) e uno spazio di ritocco legato alla sorgente per macro, microscopia e stack industriali. 16 bit end-to-end, una CLI senza interfaccia e un'interfaccia in dodici lingue.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Versione"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stelle"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Licenza: Apache 2.0 e condizioni dei modelli"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 per desktop e CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Download</a> ·
  <a href="../USER_MANUAL_IT.md">Documentazione</a> ·
  <a href="../../CHANGELOG.md">Registro modifiche</a> ·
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
  <img src="../../assets/ui.png" alt="Interfaccia di OpenFocus" width="880">
</p>

## 📢 Novità

> [!NOTE]
> **OpenFocus 2.1.2** aggiunge il supporto ai file video accanto alle cartelle di stack nell’elaborazione in serie (desktop e CLI), finestre di lavoro massimizzabili e a schermo intero con F11 con mappa di profondità orientata all’anteprima e controlli luce espandibili, anteprime più rapide per grandi stack con dettaglio 1:1 su richiesta, maggiore reattività in Mappa di profondità, Confronto, Ritocco e Anteprima dal vivo, decodifica RAW, fusione, allineamento e streaming CUDA StackMFF V4 più veloci, riparazione potenziata dei cluster di difetti persistenti, gestione dei PNG opachi con canale alfa e aggiornamenti in-app più compatti dalla 2.1.1 su Windows, macOS Apple Silicon e Linux x86-64. [Scarica](https://openfocus.top/#download) · [Modifiche](../../CHANGELOG.md#212---2026-12-02)

Le versioni precedenti sono nel [registro delle modifiche](../../CHANGELOG.md).

📸 Se pubblichi immagini create con OpenFocus, valuta una nota come:

> Creato con OpenFocus — https://github.com/Xinzhe99/OpenFocus

Non è obbligatorio, ma è molto apprezzato.

<a id="features"></a>
## Funzionalità

<table>
<tr>
<td width="46%" valign="middle">

### Fusione IA

StackMFF V4 seleziona o fonde in streaming i pixel sorgente nitidi e stima la profondità focale. La demo mostra StackMFF V3.

[Metodi di fusione →](../../docs/FUSION_METHODS.md) · [Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 contro il filtro guidato sullo stesso stack" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Confronto Wipe (a tendina)

Trascina il divisore per confrontare un fotogramma sorgente con il risultato fuso.

[Manuale →](../USER_MANUAL_IT.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Confronto A/B tra un fotogramma sorgente e il risultato fuso" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Confronto metodi

Confronta i metodi affiancati e riutilizza il risultato o le impostazioni che preferisci.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Confronto affiancato di otto metodi di fusione" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mappa di profondità e 3D

Crea mappe di profondità con otto metodi compatibili, calibra la quota Z fisica, misura profili lineari e dislivelli (CSV), esporta mappe PNG a colori o TIFF float a 32 bit ed esporta superfici 3D OBJ texturizzate.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Mappa di profondità e superficie 3D dello stesso stack" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Ritocco legato alla sorgente

Dipingi dettagli dai fotogrammi sorgente sul risultato, maschera le aree indesiderate fotogramma per fotogramma prima della fusione e salva progetti di ritocco riprendibili con cronologia annulla/ripeti. Lo sfondo automatico sostituisce uno sfondo impilato irregolare con un fotogramma reale e mostra dove nessun fotogramma era nitido.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Spazio di ritocco con fotogramma sorgente e risultato" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Elaborazione batch

Elabora più cartelle di stack e file video (MP4, AVI, MOV, MKV, WMV, FLV, WebM) insieme, con fusione raggruppata opzionale e revisione degli arrivi nella Cartella osservata.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Finestra di elaborazione batch" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Barre di scala per pubblicazione

Aggiungi barre di scala calibrate dai metadati TIFF o inserite manualmente.

[Manuale →](../USER_MANUAL_IT.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Finestra della barra di scala con anteprima" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Didascalie ed etichette

Aggiungi didascalie ed etichette definendone ambito, intervallo di fotogrammi e stile.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Gestore delle etichette con anteprima" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Controllabile da un agente

Un agente può controllare l'applicazione tramite un canale locale protetto da token.

[Protocollo →](../AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Un agente pilota l'interfaccia dal vivo" width="100%" /></picture></a>

</td>
</tr>
</table>

**In dotazione anche:**

- **Flusso di lavoro** — browser degli stack, curva di nitidezza, zoom a pixel originali e lente, ROI, maschere di esclusione per fotogramma, scelta del riferimento di esposizione, controllo arrivi nella Cartella osservata e impostazioni riutilizzabili.
- **Microscopia** — elaborazione a 16 bit, stack Z TIFF e OME-TIFF, stitching calibrato di scansioni al microscopio (TIFF/BigTIFF), bilanciamento esposizione RGB per canale, riparazione automatica dei difetti persistenti, calibrazione e rimozione polvere.
- **Formati e colore** — gestione colore ICC del monitor, fusione a 16 bit wide-gamut per profili misti, stack PNG RGBA trasparenti e opachi, RAW/HEIC, video e conservazione dei profili ICC.
- **CLI senza interfaccia** — cartelle e video in batch, integrazione CLI con darktable, ricette riutilizzabili, ordinamento EXIF dei passi di fuoco, sfondo automatico, modalità `--experimental` / `--legacy` e output JSON.
- **Progetti e recupero** — sessioni `.ofproj`, progetti di ritocco riprendibili, maschere di esclusione salvate, annulla/ripeti e ripristino da arresto anomalo.
- **Dodici lingue** — rilevamento automatico e aggiunta tramite file `locales/<code>.py`.
- **Memoria** — elaborazione limitata per fotogrammi/riquadri, file intermedi su disco e modelli neurali caricati solo se selezionati.

OpenFocus A, B e C, Filtro guidato, GFG-FGF, DCT e DTCWT sono i metodi di fusione stabili. StackMFF V4 richiede **Attiva funzioni sperimentali** nelle Impostazioni avanzate o `--experimental` nella CLI; StackMFF V1/V2/V3 richiedono **Abilita funzionalità legacy** o `--legacy`.

StackMFF V1–V4 girano sull’ONNX Runtime incluso. **Impostazioni → Componenti di accelerazione IA** installa TensorRT e PyTorch CUDA su sistemi Windows NVIDIA compatibili, PyTorch CUDA su Linux NVIDIA e PyTorch MPS su Apple Silicon. Con accelerazione GPU attiva, OpenFocus prova il motore nativo installato, poi un acceleratore ONNX Runtime disponibile e quindi la CPU; la diagnostica registra il motore usato. Vedi [supporto GPU](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Installazione

La [pagina di download di OpenFocus](https://openfocus.top/#download) offre l’ultima versione stabile dell’app desktop per Windows, macOS e Linux x86_64. Estrai l’archivio Linux e avvia `OpenFocus/OpenFocus`. Su Linux, installa manualmente gli aggiornamenti desktop dalla stessa pagina.

Gli aggiornamenti desktop usano il canale stabile per impostazione predefinita. Per ricevere le versioni preliminari, attiva **Ricevi aggiornamenti beta** nelle impostazioni avanzate o nella finestra di benvenuto. Le versioni precedenti e preliminari sono disponibili su [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Consulta il [manuale](../USER_MANUAL_IT.md) per l'installazione e la risoluzione dei problemi.

Su macOS con Apple Silicon, il comando seguente installa l’app in `~/Applications`. Su Linux installa la CLI senza interfaccia grafica.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run # facoltativo: anteprima
curl -fsSL https://openfocus.top/install.sh | sh
```

Su Windows, esegui il programma di installazione da PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Download diretto del programma di installazione Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Integrazione con agenti

L'app desktop avvia automaticamente un canale agente locale protetto da token. Usa `openfocus ctl` per comandi tipizzati o azioni UI generiche sulla finestra in tempo reale. Gli agenti possono caricare stack, renderizzare, esportare, aprire e compilare dialoghi, rispondere ai selettori di file, inviare eventi di mouse e tastiera e acquisire screenshot.

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Protocollo e riferimento comandi: [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- Esecutore end-to-end: `python tools/agent_gui_smoke.py --launch`
- Scansione di tutte le azioni: `python tools/agent_action_sweep.py --launch`

### 💻 Uso da riga di comando

Installa separatamente la CLI con `pip` su Windows, macOS o Linux. Offre la stessa elaborazione senza interfaccia grafica.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Consulta il [manuale della CLI](../USER_MANUAL_IT.md#14-interfaccia-a-riga-di-comando).

<a id="community"></a>
## Community e supporto

Domande, idee o suggerimenti? Scansiona il codice QR per unirti alla nostra community su Discord. Rispondiamo appena possibile da Pechino (UTC+8).

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Codice QR della community OpenFocus su Discord" width="260"></a>

- **Documentazione** — [Manuale](../USER_MANUAL_IT.md) (dodici lingue) · [Registro modifiche](../../CHANGELOG.md) · [Prestazioni](../PERFORMANCE.md) · [Metodi di fusione](../FUSION_METHODS.md)
- **Citazione** — [CITATION.cff](../../CITATION.cff); ogni versione è archiviata su Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Feedback** — apri una [issue](https://github.com/Xinzhe99/OpenFocus/issues) per bug, idee e lavoro sugli algoritmi
- **Crediti** — ogni algoritmo di fusione e registrazione conserva la propria licenza di ricerca originale; StackMFF V3 si trova su [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Licenza

L’applicazione OpenFocus è distribuita con la [licenza Apache, versione 2.0](../../LICENSE). Vedi [NOTICE](../../NOTICE). I componenti StackMFF hanno condizioni di licenza proprie.

I modelli riaddestrati StackMFF V1 e V2, i relativi pesi e il codice di integrazione e inferenza associato sono soggetti alla [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). La ridistribuzione di questi componenti, comprese le copie estratte da OpenFocus, l’integrazione in progetti disponibili al di fuori della propria organizzazione e l’uso commerciale richiedono l’autorizzazione scritta preventiva del licenziante.

La versione originale di StackMFF V3 v2.0 inclusa è distribuita con licenza MIT. Vedi [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md) per la provenienza e le condizioni di licenza complete.

<a id="developing"></a>
## Sviluppo

Esegui da un clone:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Packaging con PyInstaller: [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Aggiungere un algoritmo di fusione o registrazione: [CONTRIBUTING.md](../../CONTRIBUTING.md).
La [specifica di estensibilità](../ALGORITHM_EXTENSIBILITY_SPEC.md) definisce i contratti condivisi di registrazione, parametri, esecuzione e persistenza.

<a id="star-history"></a>
## ⭐ Cronologia delle stelle

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
