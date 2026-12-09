<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Новая эра профессиональных рабочих станций для фокус-стекинга.</strong></p>

<p align="center">
  Одиннадцать алгоритмов слияния, пять режимов выравнивания, интерактивный Live Preview, 3D-карты глубины и ретушь с привязкой к исходным кадрам — 16 бит от начала до конца, headless CLI и интерфейс на 12 языках.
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
  <a href="#install">Скачать</a> ·
  <a href="../USER_MANUAL_RU.md">Документация</a> ·
  <a href="../../CHANGELOG.md">Изменения</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <strong>Русский</strong> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.pt.md">Português</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="Рабочее окно OpenFocus с 2K-стеком из 29 кадров и шторкой сравнения" width="880"><br>
  <sub>Фотографии демо-стека © 悦悦GAKU · доступны в приложении через <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 Новости

> [!NOTE]
> **OpenFocus 2.1.4** добавляет GPU-ускорение OpenFocus A/B/C, интерактивный Live Preview, экспорт 3D-поверхностей и HTML5-глубины, покадровые маски исключения, видеоэкспорт стеков, OME-TIFF и калиброванную сшивку микроскопии, управление цветом ICC, интеграцию с darktable CLI и загрузку 2K-демостека по требованию. [Скачать](https://openfocus.top/#download) · [Журнал изменений](../../CHANGELOG.md)

📸 Если вы публикуете изображения, созданные в OpenFocus, будем признательны за упоминание (необязательно):

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Возможности

<table>
<tr>
<td width="46%" valign="middle">

### Быстрое слияние и Live Preview

Настраивайте радиус, сглаживание и растушёвку OpenFocus A/B/C в реальном времени с разделённым сравнением до полного рендера.

[Методы →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Live Preview с настройкой параметров OpenFocus B в реальном времени" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Шторка сравнения и осмотр 1:1

Пролистывайте кадры вдоль кривой резкости, перетягивайте разделитель A/B между кадром и результатом и проверяйте пиксели 1:1.

[Руководство →](../USER_MANUAL_RU.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Шторка A/B сравнения и просмотр 1:1" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Сравнение методов

Выполните классические и ИИ-методы за один запуск и сравните общий фрагмент бок о бок. Примените лучший результат или его параметры.

[Бенчмарк →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Сравнение методов слияния рядом" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Карта глубины, 3D и измерения

Оценка глубины 8 методами, калибровка оси Z, измерение профилей и ступенек (CSV), экспорт 32-bit float TIFF, текстурированного OBJ, стерео и 3D HTML.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Цветная карта глубины и 3D-просмотр поверхности" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Ретушь по исходникам и Auto Background

Переносите детали с исходных кадров при синхронном масштабе, с отменой по штриху, наложением резкости/глубины и возобновляемыми проектами.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Рабочая область ретуши с двумя холстами и лентой кадров" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Маски исключения и отбор кадров

Выделяйте диапазоны, задавайте опорный кадр экспозиции и рисуйте покадровые маски исключения прямо на исходнике до слияния.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Кисть покадровой маски исключения" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Пакетная обработка, Очередь и Папка наблюдения

Обрабатывайте папки и видеофайлы вместе с группировкой подстеков, постоянной очередью рендера и проверкой новых поступлений.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Пакетная обработка папок и видео" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Видео стека, масштабные линейки и наложения

Добавляйте калиброванные масштабные линейки, подписи и водяные знаки с предпросмотром или экспортируйте стеки в MP4/HEVC/ProRes/GIF и многостраничный TIFF.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Масштабная линейка, водяной знак и экспорт видео стека" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Управление для агентов

Автоматизируйте настольное приложение через локальный канал с токеном (<code>openfocus ctl</code>).

[Протокол →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Агент управляет GUI через openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Также в комплекте:**

- **Микроскопия и сшивка** — 16-битные Z-стеки OME-TIFF, калиброванная сшивка сканов (TIFF/BigTIFF) и автоустранение постоянных дефектов матрицы. Чтобы использовать сшивку, включите экспериментальные функции в дополнительных настройках.
- **RAW и цвет** — декодирование RAW/HEIC, нативный дебайеринг AHD, профили ICC монитора и 16-битное слияние в широком охвате.
- **Headless CLI и darktable** — рецепты, сортировка по шагам EXIF, видеовход, интеграция с darktable, `--dry-run`, `--resume` и JSON.
- **Проекты и восстановление** — сохранение масок, возобновляемая ретушь, отмена/повтор, аварийное восстановление и 12 языков.

**Методы и среда выполнения:**

- **Слияние и выравнивание** — 7 стабильных классических методов (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), экспериментальный **StackMFF V4** (`--experimental`), устаревшие **StackMFF V1–V3** (`--legacy`) и 5 режимов выравнивания. См. [методы слияния](../../docs/FUSION_METHODS.md).
- **Ускорение** — OpenCL GPU + нативные CPU-ядра для классики; встроенный ONNX Runtime и опциональные пакеты TensorRT, PyTorch CUDA и MPS для нейросетей с переходом на CPU. См. [поддержку GPU](../../docs/GPU_SUPPORT.md).
- **Большие стеки** — независимое полное декодирование исходников (превью никогда не подменяют данные), адаптивное разбиение на тайлы и дисковый буфер ограничивают память.

<a id="install"></a>
## ⬇️ Установка

Скачайте сборки для Windows x64, macOS (Apple Silicon / Intel) и Linux x86-64 на [сайте OpenFocus](https://openfocus.top/#download) или в [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Установка из терминала на macOS (Apple Silicon / Intel) или Linux (headless CLI):

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Установка в Windows через PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Скачать только установщик Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Подробности первого запуска — в [руководстве пользователя](../USER_MANUAL_RU.md#16-troubleshooting).

### 🤖 Интеграция с агентами

Приложение автоматически запускает защищённый токеном локальный канал. Используйте `openfocus ctl` (с `PyQt6` при запуске из PyPI).

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Командная строка

Установите headless CLI на Windows, macOS или Linux:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Автоматическая очистка фона с сохранением исходного слияния и карты пропусков:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Папки сортируются по шагам фокуса EXIF или по естественному порядку имён (`--frame-order name`). См. [руководство CLI](../USER_MANUAL_RU.md#14-command-line-interface).

<a id="community"></a>
## Сообщество и поддержка

Вопросы или предложения? Присоединяйтесь к Discord или WeChat (отвечаем из Пекина, UTC+8).

- **Документация** — [User Manual](../USER_MANUAL_RU.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Цитирование** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **Обратная связь** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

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

**Поддержать OpenFocus:** Если проект оказался полезен, угостите нас кофе через Alipay или [PayPal](https://paypal.me/XinZEN0602), указав никнейм в комментарии.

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
## Лицензия

OpenFocus — включая настольное приложение и CLI, **OpenFocus A, B и C**, а также встроенные модели и обёртки **StackMFF** (V1–V4) — распространяется по лицензии [Apache License, Version 2.0](../../LICENSE). См. [NOTICE](../../NOTICE).

Прочие включённые алгоритмы слияния и выравнивания (Guided Filter, GFG-FGF, DCT, DTCWT и методы на базе OpenCV) и сторонние библиотеки подчиняются своим собственным лицензиям; подробности см. в [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Разработка

Запуск из исходников:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Установка dev-зависимостей и запуск тестов:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Параллельный запуск, используемый в CI:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

На хосте без дисплея задайте `QT_QPA_PLATFORM=offscreen`. Дескрипторы алгоритмов — в `core/algorithms.py`, общая обработка — в `core`/`utils`, логика UI — в `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ История звёзд

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
