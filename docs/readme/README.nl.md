<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Elke pixel uit zijn scherpste frame.</strong></p>

<p align="center">
  Elf fusiemethoden, vijf uitlijningsopties (inclusief geen uitlijning) en een bronvaste retoucheerwerkruimte voor macro-, microscopie- en industriële stapels. 16-bit van begin tot eind, een headless CLI en een interface in twaalf talen.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Licentie: Apache 2.0 en modelvoorwaarden"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 voor desktop en CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Download</a> ·
  <a href="../USER_MANUAL_NL.md">Documentatie</a> ·
  <a href="../../CHANGELOG.md">Wijzigingen</a> ·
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
  <img src="../../assets/ui.png" alt="OpenFocus-interface" width="880">
</p>

## 📢 News

> [!NOTE]
> **OpenFocus 2.1.2** voegt video-invoer naast stapelmappen toe aan batchverwerking (desktop en CLI), maximaliseerbare en met F11 volledig scherm bruikbare werkvensters met een voorvertoning-gerichte dieptekaart en uitklapbare belichting, snellere voorvertoningen voor grote stapels met 1:1-details op aanvraag, vlottere respons in Dieptekaart, Vergelijken, Retoucheren en Live-voorvertoning, versnelde RAW-decodering, samenvoeging, uitlijning en StackMFF V4 CUDA-streaming, verbeterd herstel van blijvende defectclusters, verwerking van volledig ondoorzichtige alfa-PNG’s en kleinere in-app updates vanaf 2.1.1 op Windows, macOS Apple Silicon en Linux x86-64. [Downloaden](https://openfocus.top/#download) · [Wijzigingslogboek](../../CHANGELOG.md#212---2026-12-02)

Oudere versies staan in het [wijzigingslogboek](../../CHANGELOG.md).

📸 Als je afbeeldingen publiceert die met OpenFocus zijn gemaakt, stellen we een vermelding zoals deze op prijs:

> Gemaakt met OpenFocus — https://github.com/Xinzhe99/OpenFocus

Dit is niet verplicht, maar wel zeer gewaardeerd.

<a id="features"></a>
## Functies

<table>
<tr>
<td width="46%" valign="middle">

### AI-fusie

StackMFF V4 selecteert of mengt in streaming scherpe bronpixels en schat de focusdiepte. De demo toont StackMFF V3.

[Fusiemethoden →](../../docs/FUSION_METHODS.md) · [Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 tegen Guided Filter op dezelfde stapel" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Veegvergelijking

Vergelijk een bronframe en het fusieresultaat met een versleepbare scheiding.

[Handleiding →](../USER_MANUAL_NL.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="A/B-veegvergelijking tussen bronframe en fusieresultaat" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Methodenvergelijking

Vergelijk methoden naast elkaar en neem het resultaat of de instellingen over.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Acht fusiemethoden naast elkaar" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Dieptekaart en 3D

Maak dieptekaarten met acht geschikte methoden, kalibreer fysieke Z-waarden, meet gekalibreerde lijnprofielen en hoogteverschillen (CSV), exporteer kleuren-PNG- of 32-bits float-TIFF-dieptekaarten en exporteer getextureerde 3D-OBJ-oppervlakken.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Dieptekaart en 3D-oppervlak van dezelfde stapel" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Bronvaste retouche

Schilder details uit bronframes op het resultaat, maskeer ongewenste delen per frame vóór de fusie en sla hervatbare retoucheerprojecten met volledige geschiedenis op. De automatische achtergrond vervangt een onrustige gestapelde achtergrond door één echt frame en toont waar geen enkel frame scherp was.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Retoucheerwerkruimte met bronframe en resultaat" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Batchverwerking

Verwerk meerdere stapelmappen en videobestanden (MP4, AVI, MOV, MKV, WMV, FLV, WebM) tegelijk, met optionele groepsfusie en controle van binnenkomende bestanden in de bewaakte map.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Dialoog voor batchverwerking" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Schaalbalken voor publicaties

Voeg schaalbalken toe aan exports, gekalibreerd met TIFF-metadata of handmatig.

[Handleiding →](../USER_MANUAL_NL.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Schaalbalkdialoog met live voorbeeld" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Labels en bijschriften

Beheer labels en bijschriften met een eigen bereik en stijl.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Labelbeheer met live voorbeeld" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Aanstuurbare agent

Bestuur de desktopapp via een tokenbeveiligd lokaal agentkanaal.

[Protocol →](../AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Een agent bestuurt de live GUI: laden, AI-render, vergelijken, retoucheren, vegen, diepte, labels" width="100%" /></picture></a>

</td>
</tr>
</table>

**Ook inbegrepen:**

- **Workflow** — stapelbrowser, scherptecurve, zoom op originele pixels en loep, ROI, uitsluitingsmaskers per frame, keuze voor belichtingsreferentie, controle van de bewaakte map en herbruikbare instellingen.
- **Microscopie** — 16-bits verwerking, TIFF- en OME-TIFF-Z-stapels, gekalibreerd stitchen van microscoopscans (TIFF/BigTIFF), RGB-belichtingsbalans per kanaal, automatisch herstel van blijvende defecten, kalibratie en stofcorrectie.
- **Beeldformaten &amp; kleur** — monitor-ICC-kleurbeheer, 16-bits fusie met breed kleurbereik voor gemengde profielen, transparante en ondoorzichtige RGBA-PNG-stapels, RAW/HEIC, videobestanden en behoud van ICC-profielen.
- **Headless CLI** — batchmappen en videobestanden, darktable-CLI-integratie, herbruikbare recepten, EXIF-focussortering, automatische achtergrond, `--experimental` / `--legacy` en JSON-uitvoer.
- **Projecten en herstel** — `.ofproj`-sessies, hervatbare retoucheerprojecten, opgeslagen uitsluitingsmaskers, ongedaan maken/opnieuw en crashherstel.
- **Twaalf UI-talen** — automatische detectie; voeg nieuwe talen toe in `locales/<code>.py`.
- **Geheugen** — begrensd frame-/tegelwerk, tussenopslag op schijf en neurale modellen pas geladen bij selectie.

OpenFocus A, B en C, Guided Filter, GFG-FGF, DCT en DTCWT zijn de stabiele fusiemethoden. StackMFF V4 vereist **Experimentele functies inschakelen** in Geavanceerde instellingen of `--experimental` in de CLI; voor StackMFF V1/V2/V3 kies je **Verouderde functies inschakelen** of `--legacy`.

StackMFF V1–V4 draaien op de meegeleverde ONNX Runtime. Via **Instellingen → AI-versnellingscomponenten** installeer je TensorRT en PyTorch CUDA op geschikte Windows NVIDIA-systemen, PyTorch CUDA op Linux NVIDIA en PyTorch MPS op Apple Silicon. Met GPU-versnelling aan probeert OpenFocus eerst de geïnstalleerde native engine, daarna een beschikbare ONNX Runtime-versneller en daarna CPU; de diagnostiek legt de gebruikte engine vast. Zie [GPU-ondersteuning](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Installatie

Op de [downloadpagina van OpenFocus](https://openfocus.top/#download) vind je de nieuwste stabiele desktopversie voor Windows, macOS en Linux x86_64. Pak het Linux-archief uit en start `OpenFocus/OpenFocus`. Installeer updates voor de Linux-desktopapp handmatig via dezelfde pagina.

Desktopupdates volgen standaard het stabiele kanaal. Schakel **Bèta-updates ontvangen** in bij de geavanceerde instellingen of in het welkomstvenster om voorversies te ontvangen. Eerdere versies en voorversies staan op [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Zie de [handleiding](../USER_MANUAL_NL.md) voor installatie en probleemoplossing.

Op macOS is Apple Silicon vereist. De DMG installeert de app in `/Applications`. De onderstaande terminalopdracht installeert op macOS de app in `~/Applications` en op Linux de headless CLI.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run
curl -fsSL https://openfocus.top/install.sh | sh
```

Voer op Windows de installer uit vanuit PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

De Windows-setup rechtstreeks downloaden:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Agentintegratie

De desktopapp start automatisch een tokenbeveiligd lokaal agentkanaal. Gebruik `openfocus ctl` voor getypte opdrachten of generieke UI-acties op het draaiende venster. Agenten kunnen stapels laden, renderen, exporteren, dialoogen openen en invullen, bestandskiezers beantwoorden, muis- en toetsgebeurtenissen sturen en schermafbeeldingen maken.

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Protocol en opdrachtenreferentie: [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- End-to-end-runner: `python tools/agent_gui_smoke.py --launch`
- Scan van elke actie: `python tools/agent_action_sweep.py --launch`

### 💻 Opdrachtregel

Installeer de afzonderlijke headless CLI met `pip` op Windows, macOS of Linux. Die gebruikt dezelfde verwerking zonder grafische interface.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Zie de [CLI-handleiding](../USER_MANUAL_NL.md#14-opdrachtregelinterface).

<a id="community"></a>
## Community en ondersteuning

Vragen, ideeën of feedback? Scan de QR-code om lid te worden van onze Discord-community. We reageren zo snel mogelijk vanuit Beijing (UTC+8).

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="QR-code voor de OpenFocus-community op Discord" width="260"></a>

- **Documentatie** — [Gebruikershandleiding](../USER_MANUAL_NL.md) (twaalf talen) · [Wijzigingen](../../CHANGELOG.md) · [Prestaties](../PERFORMANCE.md) · [Fusiemethoden](../FUSION_METHODS.md)
- **Citeren** — [CITATION.cff](../../CITATION.cff); elke versie wordt gearchiveerd op Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Feedback** — open een [issue](https://github.com/Xinzhe99/OpenFocus/issues) voor bugs, ideeën en algoritmewerk
- **Credits** — elk fusie- en registratiealgoritme behoudt zijn oorspronkelijke onderzoekslicentie; StackMFF V3 staat op [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Licentie

De OpenFocus-toepassing valt onder de [Apache-licentie, versie 2.0](../../LICENSE). Zie [NOTICE](../../NOTICE). Voor StackMFF-componenten gelden eigen licentievoorwaarden.

De opnieuw getrainde StackMFF V1- en V2-modellen, gewichten en bijbehorende wrapper- en inferentiecode vallen onder de [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). Voor herdistributie van deze componenten, inclusief kopieën uit OpenFocus, opname in projecten die buiten de eigen organisatie beschikbaar zijn en commercieel gebruik is voorafgaande schriftelijke toestemming van de licentiegever vereist.

De meegeleverde originele StackMFF V3 v2.0-snapshot valt onder de MIT-licentie. Zie [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md) voor de herkomst en volledige licentievoorwaarden.

<a id="developing"></a>
## Ontwikkeling

Start vanuit de checkout:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Verpakken met PyInstaller: [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Een fusie- of registratiealgoritme toevoegen: [CONTRIBUTING.md](../../CONTRIBUTING.md).
De [uitbreidingsspecificatie](../ALGORITHM_EXTENSIBILITY_SPEC.md) definieert de gedeelde contracten voor registratie, parameters, uitvoering en persistentie.

<a id="star-history"></a>
## ⭐ Sterrengeschiedenis

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
