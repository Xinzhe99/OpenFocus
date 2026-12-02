<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Każdy piksel z najostrzejszej klatki.</strong></p>

<p align="center">
  Jedenaście algorytmów fuzji, pięć opcji wyrównania (w tym brak wyrównania) i przestrzeń retuszu powiązana ze źródłami dla makrofotografii, mikroskopii i stosów przemysłowych. 16 bitów na całej ścieżce, headless CLI i interfejs w dwunastu językach.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Licencja: Apache 2.0 i warunki dotyczące modeli"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 — aplikacja desktopowa i CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Pobierz</a> ·
  <a href="../USER_MANUAL_PL.md">Dokumentacja</a> ·
  <a href="../../CHANGELOG.md">Historia zmian</a> ·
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
  <img src="../../assets/ui.png" alt="Interfejs OpenFocus" width="880">
</p>

## 📢 Aktualności

> [!NOTE]
> **OpenFocus 2.1.2** wprowadza obsługę plików wideo obok folderów ze stosami w przetwarzaniu wsadowym (aplikacja i CLI), okna robocze z maksymalizacją i trybem pełnoekranowym F11 oraz mapą głębi z większym podglądem i rozwijanym oświetleniem, szybsze podglądy dużych stosów z pobieraniem szczegółów 1:1 na żądanie, większą responsywność Mapy głębi, Porównania, Retuszu i Podglądu na żywo, przyspieszone dekodowanie RAW, składanie, wyrównywanie i strumieniowanie CUDA StackMFF V4, ulepszoną naprawę skupisk trwałych defektów, obsługę w pełni nieprzezroczystych PNG z kanałem alfa oraz mniejsze aktualizacje w aplikacji z wersji 2.1.1 dla Windows, macOS Apple Silicon i Linux x86-64. [Pobierz](https://openfocus.top/#download) · [Historia zmian](../../CHANGELOG.md#212---2026-12-02)

Wcześniejsze wydania opisuje [historia zmian](../../CHANGELOG.md).

📸 Jeśli publikujesz obrazy utworzone w OpenFocus, rozważ dodanie notki:

> Utworzono w OpenFocus — https://openfocus.top

Nie jest to obowiązkowe, ale bardzo mile widziane.

<a id="features"></a>
## Funkcje

<table>
<tr>
<td width="46%" valign="middle">

### Fuzja AI

StackMFF V4 strumieniowo wybiera lub łączy ostre piksele źródłowe i szacuje głębię ostrości. Wersja demonstracyjna prezentuje StackMFF V3.

[Metody fuzji →](../../docs/FUSION_METHODS.md) · [Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 i Guided Filter na tym samym stosie" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Porównanie suwakiem

Porównuj klatkę źródłową z wynikiem fuzji za pomocą przesuwanego podziału.

[Podręcznik →](../USER_MANUAL_PL.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Porównanie suwakiem klatki źródłowej i wyniku" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Porównanie metod

Porównuj metody obok siebie i wykorzystaj wybrany wynik lub jego ustawienia.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Osiem metod fuzji obok siebie" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mapa głębi i 3D

Twórz mapy głębi ośmioma metodami obsługującymi głębię, kalibruj oś Z, mierz skalibrowane profile liniowe i uskoki wysokości (CSV), eksportuj kolorowe mapy PNG lub 32-bitowe float TIFF oraz teksturowane powierzchnie 3D OBJ.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Mapa głębi i powierzchnia 3D tego samego stosu" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retusz powiązany ze źródłami

Domalowuj detale z klatek źródłowych na wynik, maskuj niepożądane obszary dla każdej klatki przed fuzją i zapisuj wznawialne projekty retuszu z pełną historią cofania/ponawiania. Automatyczne tło zastępuje niespokojne tło ze stosu jedną prawdziwą klatką i wskazuje miejsca bez ostrej klatki.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Przestrzeń retuszu z klatką źródłową i wynikiem" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Przetwarzanie wsadowe

Przetwarzaj jednocześnie wiele folderów stosów i plików wideo (MP4, AVI, MOV, MKV, WMV, FLV, WebM), z opcjonalną fuzją grupową oraz kontrolą napływających plików w Folderze obserwowanym.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Okno przetwarzania wsadowego" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Paski skali publikacyjnej

Dodawaj do eksportów paski skali kalibrowane ręcznie lub na podstawie metadanych TIFF.

[Podręcznik →](../USER_MANUAL_PL.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Okno paska skali z podglądem na żywo" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Etykiety i adnotacje

Zarządzaj etykietami i adnotacjami o własnym zakresie i stylu.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Menedżer etykiet z podglądem na żywo" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Sterowanie przez agenta

Steruj aplikacją przez lokalny kanał agenta chroniony tokenem.

[Protokół →](../AGENT_CONTROL_SPEC.md) · [Umiejętność →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agent steruje działającym interfejsem: ładowanie, render AI, porównanie, retusz, suwak, głębia, etykiety" width="100%" /></picture></a>

</td>
</tr>
</table>

**W zestawie także:**

- **Przepływ pracy** — przeglądarka stosu, krzywa ostrości, powiększenie 1:1 i lupa, ROI, maski wykluczenia dla klatek, wybór referencji ekspozycji, sprawdzanie przychodzących plików w Folderze obserwowanym i ustawienia wielokrotnego użytku.
- **Mikroskopia** — przetwarzanie 16-bitowe, stosy Z TIFF i OME-TIFF, kalibrowane zszywanie skanów mikroskopowych (TIFF/BigTIFF), kanałowe wyrównanie ekspozycji RGB, automatyczna naprawa trwałych defektów, kalibracja skali i korekcja kurzu.
- **Formaty i barwa** — zarządzanie barwą ICC monitora, 16-bitowa fuzja mieszanych profili w szerokiej przestrzeni barw, przezroczyste i nieprzezroczyste stosy PNG RGBA, RAW/HEIC, pliki wideo oraz zachowanie profili ICC.
- **Headless CLI** — przetwarzanie wsadowe folderów i wideo, integracja CLI z darktable, receptury, sortowanie po krokach ostrości EXIF, automatyczne tło, tryby `--experimental` / `--legacy` i wyjście JSON.
- **Projekty i odzyskiwanie** — sesje `.ofproj`, wznawialne projekty retuszu, zapisane maski wykluczenia, cofanie/ponawianie oraz odzyskiwanie po awarii.
- **Dwanaście języków interfejsu** — automatyczne wykrywanie; nowe języki można dodać w `locales/<code>.py`.
- **Pamięć** — przetwarzanie klatek i kafelków w granicach budżetu, pliki tymczasowe na dysku oraz ładowanie modeli neuronowych dopiero po ich wybraniu.

OpenFocus A, B i C, Guided Filter, GFG-FGF, DCT i DTCWT to stabilne metody fuzji. StackMFF V4 wymaga włączenia **Włącz funkcje eksperymentalne** w Ustawieniach zaawansowanych lub `--experimental` w CLI; StackMFF V1/V2/V3 wymagają opcji **Włącz starsze funkcje** lub `--legacy`.

Modele StackMFF V1–V4 działają w oparciu o dołączone ONNX Runtime. **Ustawienia → Komponenty akceleracji AI** instaluje TensorRT i PyTorch CUDA na zgodnych systemach Windows NVIDIA, PyTorch CUDA w Linux NVIDIA oraz PyTorch MPS na Apple Silicon. Przy włączonej akceleracji GPU OpenFocus próbuje kolejno zainstalowanego silnika natywnego, dostępnego akceleratora ONNX Runtime oraz CPU; diagnostyka zapisuje faktycznie użyty silnik. Zobacz [wsparcie GPU](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Instalacja

Na [stronie pobierania OpenFocus](https://openfocus.top/#download) znajdziesz najnowszą stabilną wersję aplikacji desktopowej dla systemów Windows, macOS i Linux x86_64. Rozpakuj archiwum dla systemu Linux i uruchom `OpenFocus/OpenFocus`. Aplikację desktopową w systemie Linux aktualizuj ręcznie z tej samej strony.

Aktualizacje aplikacji domyślnie korzystają z kanału stabilnego. Aby otrzymywać wydania wstępne, włącz **Otrzymuj aktualizacje beta** w ustawieniach zaawansowanych lub w oknie powitalnym. Poprzednie wersje i wydania wstępne znajdziesz w [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Informacje o instalacji i rozwiązywaniu problemów zawiera [podręcznik](../USER_MANUAL_PL.md).

Aplikacja na macOS wymaga układu Apple Silicon. Aplikacja z DMG trafia do `/Applications`. Poniższe polecenie instaluje aplikację na macOS w `~/Applications`, a w systemie Linux instaluje CLI bez interfejsu graficznego.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run
curl -fsSL https://openfocus.top/install.sh | sh
```

W systemie Windows uruchom instalator z PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Bezpośrednie pobranie instalatora Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Integracja z agentami

Aplikacja desktopowa automatycznie uruchamia lokalny kanał agenta chroniony
tokenem. Użyj `openfocus ctl` do poleceń typowanych lub ogólnych działań na
działającym oknie. Agenci mogą ładować stosy, renderować, eksportować, otwierać i
wypełniać okna dialogowe, odpowiadać na wybór plików, wysyłać zdarzenia myszy i
klawiatury oraz robić zrzuty ekranu.

- Umiejętność: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Protokół i opis poleceń: [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- Runner end-to-end: `python tools/agent_gui_smoke.py --launch`
- Przemarsz po wszystkich akcjach: `python tools/agent_action_sweep.py --launch`

### 💻 Korzystanie z wiersza poleceń

Osobny pakiet CLI zainstalujesz za pomocą `pip` w systemie Windows, macOS lub Linux. Udostępnia ten sam proces przetwarzania bez interfejsu graficznego.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Zobacz [podręcznik CLI](../USER_MANUAL_PL.md#14-interfejs-wiersza-poleceń).

<a id="community"></a>
## Społeczność i wsparcie

Masz pytania, pomysły lub uwagi? Zeskanuj kod QR, aby dołączyć do naszej społeczności na Discordzie. Odpowiadamy tak szybko, jak to możliwe, według czasu pekińskiego (UTC+8).

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Kod QR społeczności OpenFocus na Discordzie" width="260"></a>

- **Dokumentacja** — [podręcznik użytkownika](../USER_MANUAL_PL.md) (dwanaście języków) · [historia zmian](../../CHANGELOG.md) · [wydajność](../PERFORMANCE.md) · [metody fuzji](../FUSION_METHODS.md)
- **Cytowanie** — [CITATION.cff](../../CITATION.cff); każde wydanie jest archiwizowane na Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Opinie** — [issue](https://github.com/Xinzhe99/OpenFocus/issues) dla błędów, pomysłów i prac nad algorytmami
- **Podziękowania** — każdy algorytm fuzji i rejestracji zachowuje swoją oryginalną licencję badawczą; StackMFF V3 mieszka w [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Licencja

Aplikacja OpenFocus jest udostępniana na [licencji Apache, wersja 2.0](../../LICENSE). Zobacz [NOTICE](../../NOTICE). Komponenty StackMFF mają odrębne warunki licencji.

Ponownie wytrenowane modele StackMFF V1 i V2, ich wagi oraz powiązany kod integracji i wnioskowania podlegają [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). Ponowne rozpowszechnianie tych komponentów, w tym kopii wyodrębnionych z OpenFocus, włączanie ich do projektów udostępnianych poza własną organizacją oraz użycie komercyjne wymagają uprzedniej pisemnej zgody licencjodawcy.

Dołączona oryginalna wersja StackMFF V3 v2.0 jest objęta licencją MIT. Pochodzenie i pełne warunki licencji opisano w [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Rozwój

Uruchomienie z repozytorium:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Pakowanie przez PyInstaller: [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Dodawanie algorytmu fuzji lub rejestracji: [CONTRIBUTING.md](../../CONTRIBUTING.md).
[Specyfikacja rozszerzalności](../ALGORITHM_EXTENSIBILITY_SPEC.md) określa wspólne
kontrakty rejestracji, parametrów, wykonania i zapisu.

<a id="star-history"></a>
## ⭐ Historia gwiazdek

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
