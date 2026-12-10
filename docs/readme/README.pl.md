<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Nowa era profesjonalnych stacji roboczych do składania ostrości.</strong></p>

<p align="center">
  Jedenaście algorytmów fuzji, pięć trybów wyrównania, interaktywny Live Preview, powierzchnie głębi 3D oraz retusz z blokadą źródła do makro, mikroskopii i przemysłu — 16 bitów od początku do końca, CLI headless i interfejs w dwunastu językach.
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
  <a href="#install">Pobierz</a> ·
  <a href="../USER_MANUAL_PL.md">Dokumentacja</a> ·
  <a href="../../CHANGELOG.md">Lista zmian</a> ·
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
  <a href="README.nl.md">Nederlands</a> ·
  <strong>Polski</strong>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="Obszar roboczy OpenFocus ze stosem demo 2K z 29 klatek i porównaniem suwakiem" width="880"><br>
  <sub>Fotografie stosu demo © 悦悦GAKU · dostępne w aplikacji przez <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 Aktualności

> [!NOTE]
> **OpenFocus 2.1.4** wprowadza akcelerację GPU dla OpenFocus A/B/C, interaktywny Live Preview, eksport głębi 3D i HTML5, maski wykluczeń na klatkę, eksport wideo stosu, OME-TIFF i kalibrowane zszywanie mikroskopowe, zarządzanie kolorem ICC, integrację darktable CLI oraz stos demo 2K na żądanie. [Pobierz](https://openfocus.top/#download) · [Lista zmian](../../CHANGELOG.md)

📸 Publikując obrazy utworzone w OpenFocus, rozważ dodanie adnotacji (opcjonalnie):

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Funkcje

<table>
<tr>
<td width="46%" valign="middle">

### Szybka fuzja i Live Preview

Reguluj promień, wygładzanie i wtapianie OpenFocus A/B/C w czasie rzeczywistym z podglądem dzielonym przed pełnym renderem.

[Metody fuzji →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Live Preview regulujący parametry OpenFocus B w czasie rzeczywistym" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Porównanie suwakiem i podgląd 1:1

Przewijaj klatki wzdłuż krzywej ostrości, przesuwaj linię A/B między klatką a wynikiem i sprawdzaj prawdziwe piksele 1:1.

[Podręcznik →](../USER_MANUAL_PL.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Przesuwane porównanie A/B i podgląd 1:1" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Porównanie metod

Wyrenderuj metody klasyczne i AI naraz i porównaj ten sam wycinek obok siebie. Zastosuj zwycięzcę lub jego parametry.

[Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Porównanie metod fuzji obok siebie" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mapa głębi, 3D i pomiary

Szacuj głębię ośmioma metodami, kalibruj oś Z, mierz profile linii i wysokości stopni (CSV) oraz eksportuj 32-bit float TIFF, teksturowane OBJ, stereo i HTML 3D.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Kolorowa mapa głębi i przeglądarka 3D" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retusz źródłowy i Auto Background

Maluj detale z rzeczywistych klatek przy zsynchronizowanym zbliżeniu, cofaniu pociągnięć, nakładkach ostrości/głębi i wznawialnych projektach.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Przestrzeń retuszu z dwoma widokami i paskiem klatek" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Maski wykluczeń i selekcja stosu

Wybieraj zakresy i klatkę odniesienia ekspozycji oraz maluj maski wykluczeń dla poszczególnych klatek przed fuzją.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Pędzel maski wykluczeń dla pojedynczej klatki" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Przetwarzanie wsadowe, Kolejka i Watch Folder

Przetwarzaj wiele folderów i plików wideo jednocześnie z grupowaniem podstosów, trwałą Kolejką renderowania i kontrolą nowych plików.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Przetwarzanie wsadowe z folderami i plikami wideo" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Wideo stosu, podziałki i nakładki

Dodawaj skalibrowane podziałki, etykiety i znaki wodne z podglądem na żywo lub eksportuj stosy jako MP4/HEVC/ProRes/GIF i wielostronicowy TIFF.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Okna podziałki, znaku wodnego i eksportu wideo stosu" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Pulpit sterowany przez agentów

Automatyzuj aplikację przez lokalny kanał chroniony tokenem (<code>openfocus ctl</code>).

[Protokół →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agent sterujący GUI przez openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Dodatkowo w pakiecie:**

- **Mikroskopia i zszywanie** — 16-bitowe stosy Z OME-TIFF, kalibrowane zszywanie skanów (TIFF/BigTIFF) i automatyczna naprawa stałych defektów matrycy. Aby korzystać z łączenia obrazów, włącz funkcje eksperymentalne w ustawieniach zaawansowanych.
- **RAW i zarządzanie kolorem** — dekodowanie RAW/HEIC, natywne demozaikowanie AHD, profile ICC monitora i 16-bitowa fuzja mieszanych profili.
- **CLI headless i darktable** — przepisy, sortowanie kroków ostrości EXIF, wejście wideo, integracja darktable, `--dry-run`, `--resume` i JSON.
- **Projekty i odzyskiwanie** — zapisane maski wykluczeń, wznawialne projekty retuszu, cofnij/ponów, odzyskiwanie po awarii i 12 języków.

**Metody i środowisko uruchomieniowe:**

- **Fuzja i wyrównanie** — 7 stabilnych metod klasycznych (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), eksperymentalny **StackMFF V4** (`--experimental`), starsze **StackMFF V1–V3** (`--legacy`) i 5 trybów wyrównania. Zobacz [metody fuzji](../../docs/FUSION_METHODS.md).
- **Akceleracja** — OpenCL GPU + natywne jądra CPU dla metod klasycznych; wbudowany ONNX Runtime oraz opcjonalne pakiety TensorRT, PyTorch CUDA i MPS z automatycznym powrotem na CPU. Zobacz [wsparcie GPU](../../docs/GPU_SUPPORT.md).
- **Duże stosy** — niezależne pełne dekodowanie źródeł (podglądy nigdy nie zastępują pikseli do fuzji), adaptacyjny podział na kafelki i bufory dyskowe ograniczają użycie RAM.

<a id="install"></a>
## ⬇️ Instalacja

Pobierz kompilacje dla Windows x64, macOS (Apple Silicon / Intel) i Linux x86-64 ze [strony OpenFocus](https://openfocus.top/#download) lub [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Instalacja z terminala na macOS (Apple Silicon / Intel) lub Linux (headless CLI):

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Instalacja PowerShell w systemie Windows:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Pobierz sam instalator Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Pomoc przy pierwszym uruchomieniu znajdziesz w [podręczniku użytkownika](../USER_MANUAL_PL.md#16-troubleshooting).

### 🤖 Integracja z agentami

Aplikacja automatycznie uruchamia chroniony tokenem lokalny kanał sterowania. Użyj `openfocus ctl` (z zainstalowanym `PyQt6`, jeśli korzystasz z pakietu PyPI).

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Wiersz poleceń

Zainstaluj headless CLI w systemach Windows, macOS i Linux:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Automatyczne czyszczenie tła z zachowaniem oryginalnej fuzji i mapy brakujących danych:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Foldery używają kroków ostrości EXIF, jeśli są dostępne, lub naturalnej kolejności nazw (`--frame-order name`). Zobacz [podręcznik CLI](../USER_MANUAL_PL.md#14-command-line-interface).

<a id="community"></a>
## Społeczność i wsparcie

Masz pytania lub pomysły? Dołącz do społeczności na Discordzie lub WeChat (odpowiadamy z Pekinu, UTC+8).

- **Dokumentacja** — [User Manual](../USER_MANUAL_PL.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Cytowanie** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **Zgłoszenia** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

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

**Wesprzyj OpenFocus:** Jeśli OpenFocus oszczędza Ci czas, postaw nam kawę przez Alipay lub [PayPal](https://paypal.me/XinZEN0602), podając swój nick w opisie.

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
## Licencja

OpenFocus — w tym aplikacja desktopowa i CLI, algorytmy **OpenFocus A, B i C** oraz wbudowane modele i wrappery **StackMFF** (V1–V4) — jest udostępniany na licencji [Apache License, Version 2.0](../../LICENSE). Zobacz [NOTICE](../../NOTICE).

Pozostałe zawarte algorytmy fuzji i wyrównania (Guided Filter, GFG-FGF, DCT, DTCWT oraz metody oparte na OpenCV) i biblioteki firm trzecich podlegają własnym licencjom; szczegóły w [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Rozwój

Uruchomienie ze źródeł:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Instalacja zależności deweloperskich i uruchomienie testów:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Równoległe uruchamianie testów używane w CI:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

Na hoście bez ekranu ustaw `QT_QPA_PLATFORM=offscreen`. Deskryptory algorytmów umieszczaj w `core/algorithms.py`, wspólną logikę w `core`/`utils`, a orkiestrację UI w `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Historia gwiazdek

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
